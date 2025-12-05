# SpeechBrain TTS Service

A containerized Text-to-Speech (TTS) service built with [SpeechBrain](https://speechbrain.github.io/) TTS models and
[FastAPI](https://fastapi.tiangolo.com/).

The service can be run in two ways:

- **Conda** – for local Python environment setup
    - **CLI**
    - **FastAPI HTTP service**
- **Docker** – for containerized deployment
    - **FastAPI HTTP service**

Audio is synthesized using a configurable text-to-mel frontend and vocoder backend, and returned as a WAV stream over
HTTP. The service supports the following models:

- Frontends (text → mel, configured via `TTS_FRONTEND`):
    - [tts-tacotron2-ljspeech](https://huggingface.co/speechbrain/tts-tacotron2-ljspeech)
    - [tts-fastspeech2-ljspeech](https://huggingface.co/speechbrain/tts-fastspeech2-ljspeech)
    - [tts-fastspeech2-internal-alignment-ljspeech](https://huggingface.co/speechbrain/tts-fastspeech2-internal-alignment-ljspeech)
- Vocoders (mel → waveform, configured via `TTS_VOCODER`):
    - [tts-hifigan-ljspeech](https://huggingface.co/speechbrain/tts-hifigan-ljspeech)
    - [tts-hifigan-libritts-22050Hz](https://huggingface.co/speechbrain/tts-hifigan-libritts-22050Hz)
    - [tts-hifigan-libritts-16kHz](https://huggingface.co/speechbrain/tts-hifigan-libritts-16kHz)
    - [tts-diffwave-ljspeech](https://huggingface.co/speechbrain/tts-diffwave-ljspeech)

---

## Run with Conda

### 1. Create and activate the environment

```bash
conda create -n tts-service python=3.10 -y
conda activate tts-service
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the pretrained TTS models

```bash
export TTS_FRONTEND=fastspeech2
export TTS_VOCODER=hifigan-ljspeech

python src/download_model.py
```

This will download the selected frontend and vocoder into `pretrained_models/`.

---

### 4. Run the Service (two options)

#### 4.1 Run locally as a CLI (no API)

Default demo text:

```bash
python src/main.py
```

Custom text:

```bash
python src/main.py "This is a custom TTS example."
```

Custom output path:

```bash
python src/main.py "Another example" -o custom_output.wav
```

---

#### 4.2 Run as FastAPI HTTP Service

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload --app-dir src
```

Test with curl:

```bash
curl -X POST "http://127.0.0.1:8000/synthesize" \
     -H "Content-Type: application/json" \
     -d '{"text": "hello"}' \
     --output speech.wav
```

---

## Run with Docker

### Build the Docker image

```bash
docker build -t tts-service .
````

### Configuration

| Environment Variable        | Default            | Description                                                                                 |
|-----------------------------|--------------------|---------------------------------------------------------------------------------------------|
| `API_KEY`                   | `None`             | If set, requires `x-api-key` header for access. If unset, access is open.                   |
| `MAX_CONCURRENT_INFERENCES` | `2`                | Maximum parallel model inferences to prevent out-of-memory errors.                          |
| `INFER_TIMEOUT_SECONDS`     | `30`               | Maximum duration (seconds) allowed for a single inference request.                          |
| `MAX_TEXT_LENGTH`           | `4000`             | Maximum character length allowed for input text.                                            |
| `TTS_FRONTEND`              | `fastspeech2`      | TTS frontend: `tacotron2`, `fastspeech2`, or `fastspeech2-align`.                           |
| `TTS_VOCODER`               | `hifigan-ljspeech` | Vocoder: `hifigan-ljspeech`, `hifigan-libritts-22k`, `hifigan-libritts-16k`, or `diffwave`. |

Optionally, you can configure the service via environment variables or a `.env` file.
Rename `.env.example` to `.env` and pass `--env-file .env` when running Docker:

```bash
docker run --rm -p 8000:8000 --env-file .env tts-service
```

The service supports Dev mode (no API key required) and Prod mode (API key enforced).

### Dev Mode (No API Key)

```bash
docker run --rm -p 8000:8000 tts-service
```

Test with curl:

```bash
curl -X POST "http://localhost:8000/synthesize" \
     -H "Content-Type: application/json" \
     -d '{"text": "Hello world"}' \
     --output speech.wav
```

### Prod Mode (API Key Required)

```bash
docker run -d -p 8000:8000 \
  -e API_KEY="secret-key" \
  tts-service
```

Test with curl:

```bash
curl -X POST "http://localhost:8000/synthesize" \
     -H "Content-Type: application/json" \
     -H "x-api-key: secret-key" \
     -d '{"text": "Secure text"}' \
     --output speech.wav
```

---

## API Endpoints

### 1. Health Check

**GET** `/healthz`

```json
{
  "status": "ok"
}
```

---

### 2. Readiness Check

**GET** `/ready`

```json
{
  "ready": true
}
```

HTTP 503 if not ready.

---

### 3. Synthesize Audio

**POST** `/synthesize`

Request headers (Prod mode):

```
x-api-key: <your-api-key>
Content-Type: application/json
```

Request body:

```json
{
  "text": "Hello world"
}
```

Response:

* `audio/wav`
* Saves to file when using curl: `--output speech.wav`

---

## Errors

| HTTP Status | Cause                                               |
|-------------|-----------------------------------------------------|
| `400`       | Invalid request body (empty or too long text).      |
| `401`       | Missing or invalid API key (when `API_KEY` is set). |
| `503`       | Service not ready or TTS model not initialized.     |
| `504`       | Inference timed out.                                |
| `500`       | Internal processing error.                          |

---

## Implementation Notes

* A single TTS model is loaded at startup and stored in `app.state`.
* Inference concurrency is controlled using `MAX_CONCURRENT_INFERENCES`.
* Per-request timeout is enforced using `INFER_TIMEOUT_SECONDS`.
* Output sample rate is determined by the selected vocoder:
    * `hifigan-ljspeech`, `hifigan-libritts-22k`, `diffwave`: 22050 Hz
    * `hifigan-libritts-16k`: 16000 Hz
* `src/download_model.py` ensures the required models are downloaded before serving.
