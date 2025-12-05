import io
import os
import asyncio
import logging
from contextlib import asynccontextmanager

import torchaudio
from fastapi import FastAPI, Request, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from tts import TextToSpeech

API_KEY = os.getenv("API_KEY")
MAX_TEXT_LENGTH = int(os.getenv("MAX_TEXT_LENGTH", "4000"))
MAX_CONCURRENT_INFERENCES = int(os.getenv("MAX_CONCURRENT_INFERENCES", "2"))
INFER_TIMEOUT_SECONDS = int(os.getenv("INFER_TIMEOUT_SECONDS", "30"))

TTS_FRONTEND = os.getenv("TTS_FRONTEND", "fastspeech2")
TTS_VOCODER = os.getenv("TTS_VOCODER", "hifigan-ljspeech")

TTS_STATE_KEY = "tts_model"
SEMAPHORE_STATE_KEY = "semaphore"

logger = logging.getLogger("tts_service")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)


class TTSInput(BaseModel):
    text: str = Field(..., max_length=MAX_TEXT_LENGTH)

    @field_validator("text")
    @classmethod
    def validate_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Input text cannot be empty.")
        return v


def require_api_key(x_api_key: str | None = Header(None)) -> None:
    if not API_KEY:
        # API key auth disabled
        return
    if x_api_key is None or x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Unauthorized")


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI):
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_INFERENCES)
    setattr(fastapi_app.state, SEMAPHORE_STATE_KEY, semaphore)

    logger.info(
        "Worker starting: loading TTS model frontend=%s vocoder=%s",
        TTS_FRONTEND,
        TTS_VOCODER,
    )
    try:
        tts = await run_in_threadpool(
            lambda: TextToSpeech(
                frontend=TTS_FRONTEND,
                vocoder=TTS_VOCODER,
                sample_rate=None,
                device=None,
            )
        )
        setattr(fastapi_app.state, TTS_STATE_KEY, tts)
        logger.info("TTS model loaded successfully.")
    except Exception as e:  # defensive
        logger.exception("TTS model load failed.")
        raise e

    # Application running
    yield

    # Shutdown
    setattr(fastapi_app.state, TTS_STATE_KEY, None)
    setattr(fastapi_app.state, SEMAPHORE_STATE_KEY, None)
    logger.info("Worker shutting down.")


app = FastAPI(title="TTS Service", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/healthz")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> dict[str, bool]:
    model = getattr(request.app.state, TTS_STATE_KEY, None)
    semaphore = getattr(request.app.state, SEMAPHORE_STATE_KEY, None)

    if model is None or semaphore is None:
        raise HTTPException(status_code=503, detail="Service not ready")
    return {"ready": True}


@app.post(
    "/synthesize",
    dependencies=[Depends(require_api_key)],
)
async def synthesize(payload: TTSInput, request: Request) -> StreamingResponse:
    model: TextToSpeech | None = getattr(request.app.state, TTS_STATE_KEY, None)
    semaphore: asyncio.Semaphore | None = getattr(
        request.app.state, SEMAPHORE_STATE_KEY, None
    )

    if model is None or semaphore is None:
        raise HTTPException(status_code=503, detail="Service not initialized")

    try:
        async with semaphore:
            waveform = await asyncio.wait_for(
                run_in_threadpool(
                    lambda: model.synthesize_waveform(
                        payload.text,
                        pace=1.0,
                        pitch_rate=1.0,
                        energy_rate=1.0,
                    )
                ),
                timeout=INFER_TIMEOUT_SECONDS,
            )
    except asyncio.TimeoutError:
        logger.warning("Timeout processing text length %s", len(payload.text))
        raise HTTPException(status_code=504, detail="Inference timed out")
    except Exception:  # defensive
        logger.exception("Unexpected inference error")
        raise HTTPException(status_code=500, detail="Internal processing error") from None

    buffer = io.BytesIO()
    torchaudio.save(buffer, waveform, model.sample_rate, format="wav")
    buffer.seek(0)

    return StreamingResponse(
        buffer,
        media_type="audio/wav",
        headers={"Content-Disposition": 'attachment; filename="speech.wav"'},
    )
