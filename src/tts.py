import torch
import torchaudio

from speechbrain.inference.TTS import (
    Tacotron2,
    FastSpeech2,
    FastSpeech2InternalAlignment,
)
from speechbrain.inference.vocoders import (
    HIFIGAN,
    DiffWaveVocoder,
)


class TextToSpeech:
    """
    Unified interface around SpeechBrain TTS + vocoders, following the official docs.

    Supported frontends (text -> mel):
      - "tacotron2"              -> speechbrain/tts-tacotron2-ljspeech
      - "fastspeech2"            -> speechbrain/tts-fastspeech2-ljspeech
      - "fastspeech2-align"      -> speechbrain/tts-fastspeech2-internal-alignment-ljspeech

    Supported vocoders (mel -> waveform):
      - "hifigan-ljspeech"       -> speechbrain/tts-hifigan-ljspeech          (22,050 Hz)
      - "hifigan-libritts-22k"   -> speechbrain/tts-hifigan-libritts-22050Hz  (22,050 Hz)
      - "hifigan-libritts-16k"   -> speechbrain/tts-hifigan-libritts-16kHz    (16,000 Hz)
      - "diffwave"               -> speechbrain/tts-diffwave-ljspeech         (22,050 Hz)

    Methods:
      - synthesize(text, output_path, ...): save waveform to a file.
      - synthesize_waveform(text, ...): return waveform tensor for in-memory use.
    """

    FRONTEND_CONFIG = {
        "tacotron2": {
            "cls": Tacotron2,
            "source": "speechbrain/tts-tacotron2-ljspeech",
            "savedir": "pretrained_models/tts-tacotron2-ljspeech",
        },
        "fastspeech2": {
            "cls": FastSpeech2,
            "source": "speechbrain/tts-fastspeech2-ljspeech",
            "savedir": "pretrained_models/tts-fastspeech2-ljspeech",
        },
        "fastspeech2-align": {
            "cls": FastSpeech2InternalAlignment,
            "source": "speechbrain/tts-fastspeech2-internal-alignment-ljspeech",
            "savedir": "pretrained_models/tts-fastspeech2-internal-alignment-ljspeech",
        },
    }

    VOCODER_CONFIG = {
        "hifigan-ljspeech": {
            "cls": HIFIGAN,
            "source": "speechbrain/tts-hifigan-ljspeech",
            "savedir": "pretrained_models/tts-hifigan-ljspeech",
            "type": "hifigan",
            "sample_rate": 22050,
        },
        "hifigan-libritts-22k": {
            "cls": HIFIGAN,
            "source": "speechbrain/tts-hifigan-libritts-22050Hz",
            "savedir": "pretrained_models/tts-hifigan-libritts-22050Hz",
            "type": "hifigan",
            "sample_rate": 22050,
        },
        "hifigan-libritts-16k": {
            "cls": HIFIGAN,
            "source": "speechbrain/tts-hifigan-libritts-16kHz",
            "savedir": "pretrained_models/tts-hifigan-libritts-16kHz",
            "type": "hifigan",
            "sample_rate": 16000,
        },
        "diffwave": {
            "cls": DiffWaveVocoder,
            "source": "speechbrain/tts-diffwave-ljspeech",
            "savedir": "pretrained_models/tts-diffwave-ljspeech",
            "type": "diffwave",
            "sample_rate": 22050,
        },
    }

    def __init__(
        self,
        frontend: str = "fastspeech2",
        vocoder: str = "hifigan-ljspeech",
        sample_rate: int | None = None,
        device: str | None = None,
    ) -> None:
        if frontend not in self.FRONTEND_CONFIG:
            raise ValueError(
                f"Unsupported frontend '{frontend}'. Supported: {list(self.FRONTEND_CONFIG.keys())}"
            )
        if vocoder not in self.VOCODER_CONFIG:
            raise ValueError(
                f"Unsupported vocoder '{vocoder}'. Supported: {list(self.VOCODER_CONFIG.keys())}"
            )

        self.frontend_name = frontend
        self.vocoder_name = vocoder
        self.frontend_model = None
        self.vocoder_model = None

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        vocoder_cfg = self.VOCODER_CONFIG[vocoder]
        vocoder_sr = vocoder_cfg["sample_rate"]

        if sample_rate is None:
            self.sample_rate = vocoder_sr
        else:
            if sample_rate != vocoder_sr:
                print(
                    f"[TextToSpeech] Warning: requested sample_rate={sample_rate}, "
                    f"but vocoder '{vocoder}' is trained at {vocoder_sr} Hz. "
                    f"Using {vocoder_sr}."
                )
            self.sample_rate = vocoder_sr

        self._load_frontend()
        self._load_vocoder()

    def _load_frontend(self) -> None:
        cfg = self.FRONTEND_CONFIG[self.frontend_name]
        cls = cfg["cls"]
        source = cfg["source"]
        savedir = cfg["savedir"]

        self.frontend_model = cls.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": self.device},
        )

    def _load_vocoder(self) -> None:
        cfg = self.VOCODER_CONFIG[self.vocoder_name]
        cls = cfg["cls"]
        source = cfg["source"]
        savedir = cfg["savedir"]

        self.vocoder_type = cfg["type"]
        self.vocoder_model = cls.from_hparams(
            source=source,
            savedir=savedir,
            run_opts={"device": self.device},
        )

    def synthesize(
        self,
        text: str,
        output_path: str,
        pace: float = 1.0,
        pitch_rate: float = 1.0,
        energy_rate: float = 1.0,
    ) -> None:
        if not isinstance(text, str):
            raise TypeError("TextToSpeech.synthesize expects a single text string.")

        mel = self._text_to_mel(text, pace, pitch_rate, energy_rate)
        waveform = self._mel_to_waveform(mel)
        waveform = waveform.detach().cpu()
        torchaudio.save(output_path, waveform, self.sample_rate)

    def synthesize_waveform(
        self,
        text: str,
        pace: float = 1.0,
        pitch_rate: float = 1.0,
        energy_rate: float = 1.0,
    ) -> torch.Tensor:
        """Generate a waveform tensor for the given text without writing to disk."""
        if not isinstance(text, str):
            raise TypeError(
                "TextToSpeech.synthesize_waveform expects a single text string."
            )

        mel = self._text_to_mel(text, pace, pitch_rate, energy_rate)
        waveform = self._mel_to_waveform(mel)
        return waveform.detach().cpu()

    def _text_to_mel(
        self,
        text: str,
        pace: float,
        pitch_rate: float,
        energy_rate: float,
    ) -> torch.Tensor:
        if self.frontend_name == "tacotron2":
            mel_output, mel_length, alignment = self.frontend_model.encode_text(text)
            return mel_output

        if self.frontend_name in ("fastspeech2", "fastspeech2-align"):
            mel_output, durations, pitch, energy = self.frontend_model.encode_text(
                [text],
                pace=pace,
                pitch_rate=pitch_rate,
                energy_rate=energy_rate,
            )
            return mel_output

        raise RuntimeError(f"Unsupported frontend '{self.frontend_name}'")

    def _mel_to_waveform(self, mel: torch.Tensor) -> torch.Tensor:
        if self.vocoder_type == "hifigan":
            waveforms = self.vocoder_model.decode_batch(mel)
            waveforms = waveforms.squeeze(1)  # [B, T]
            waveform = waveforms[0].unsqueeze(0)  # [1, T]
            return waveform

        if self.vocoder_type == "diffwave":
            waveforms = self.vocoder_model.decode_batch(
                mel,
                hop_len=256,
                fast_sampling=True,
                fast_sampling_noise_schedule=[
                    0.0001,
                    0.001,
                    0.01,
                    0.05,
                    0.2,
                    0.5,
                ],
            )
            waveforms = waveforms.squeeze(1)  # [B, T]
            waveform = waveforms[0].unsqueeze(0)  # [1, T]
            return waveform

        raise RuntimeError(f"Unsupported vocoder type '{self.vocoder_type}'")
