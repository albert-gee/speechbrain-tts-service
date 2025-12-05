import os
import shutil
import tempfile
from pathlib import Path

from speechbrain.inference.TTS import (
    Tacotron2,
    FastSpeech2,
    FastSpeech2InternalAlignment,
)
from speechbrain.inference.vocoders import (
    HIFIGAN,
    DiffWaveVocoder,
)

ROOT_DIR = Path("pretrained_models")


FRONTEND_CONFIG = {
    "tacotron2": {
        "cls": Tacotron2,
        "source": "speechbrain/tts-tacotron2-ljspeech",
        "dest": ROOT_DIR / "tts-tacotron2-ljspeech",
    },
    "fastspeech2": {
        "cls": FastSpeech2,
        "source": "speechbrain/tts-fastspeech2-ljspeech",
        "dest": ROOT_DIR / "tts-fastspeech2-ljspeech",
    },
    "fastspeech2-align": {
        "cls": FastSpeech2InternalAlignment,
        "source": "speechbrain/tts-fastspeech2-internal-alignment-ljspeech",
        "dest": ROOT_DIR / "tts-fastspeech2-internal-alignment-ljspeech",
    },
}

VOCODER_CONFIG = {
    "hifigan-ljspeech": {
        "cls": HIFIGAN,
        "source": "speechbrain/tts-hifigan-ljspeech",
        "dest": ROOT_DIR / "tts-hifigan-ljspeech",
    },
    "hifigan-libritts-22k": {
        "cls": HIFIGAN,
        "source": "speechbrain/tts-hifigan-libritts-22050Hz",
        "dest": ROOT_DIR / "tts-hifigan-libritts-22050Hz",
    },
    "hifigan-libritts-16k": {
        "cls": HIFIGAN,
        "source": "speechbrain/tts-hifigan-libritts-16kHz",
        "dest": ROOT_DIR / "tts-hifigan-libritts-16kHz",
    },
    "diffwave": {
        "cls": DiffWaveVocoder,
        "source": "speechbrain/tts-diffwave-ljspeech",
        "dest": ROOT_DIR / "tts-diffwave-ljspeech",
    },
}


def _download_one(cls, source: str, dest_dir: Path) -> None:
    print(f"[download_model] {source} -> {dest_dir}")
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_model_dir = Path(tmp_dir) / "model"

        cls.from_hparams(
            source=source,
            savedir=str(tmp_model_dir),
            run_opts={"device": "cpu"},
        )

        if dest_dir.exists():
            shutil.rmtree(dest_dir)

        dest_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(tmp_model_dir, dest_dir, symlinks=False)

    print(f"[download_model] done: {dest_dir}")


def download_selected() -> None:
    frontend_name = os.getenv("TTS_FRONTEND", "fastspeech2")
    vocoder_name = os.getenv("TTS_VOCODER", "hifigan-ljspeech")

    if frontend_name not in FRONTEND_CONFIG:
        raise ValueError(
            f"Invalid TTS_FRONTEND='{frontend_name}'. "
            f"Valid: {list(FRONTEND_CONFIG.keys())}"
        )
    if vocoder_name not in VOCODER_CONFIG:
        raise ValueError(
            f"Invalid TTS_VOCODER='{vocoder_name}'. "
            f"Valid: {list(VOCODER_CONFIG.keys())}"
        )

    f_cfg = FRONTEND_CONFIG[frontend_name]
    v_cfg = VOCODER_CONFIG[vocoder_name]

    _download_one(f_cfg["cls"], f_cfg["source"], f_cfg["dest"])
    _download_one(v_cfg["cls"], v_cfg["source"], v_cfg["dest"])


if __name__ == "__main__":
    download_selected()
