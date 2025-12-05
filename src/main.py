import argparse

from tts import TextToSpeech

DEFAULT_TEXT = (
    "There are fifty states in the United States of America. "
    "Two of these states, Alaska and Hawaii, are not connected to the other states."
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Simple TTS CLI")
    parser.add_argument(
        "text",
        nargs="?",
        help="Text to synthesize. If omitted, a demo paragraph is used.",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output.wav",
        help="Output WAV file path (default: output.wav)",
    )
    args = parser.parse_args()

    text = args.text or DEFAULT_TEXT

    tts = TextToSpeech(
        frontend="fastspeech2",
        vocoder="hifigan-ljspeech",
        sample_rate=None,
        device=None,
    )
    tts.synthesize(text, args.output)


if __name__ == "__main__":
    main()
