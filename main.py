"""Main entry point for Whisper transcription application."""

import os
import sys
from pathlib import Path

# Add .deps to path if it exists
DEPS_DIR = Path(__file__).parent / ".deps"
if DEPS_DIR.exists():
    sys.path.insert(0, str(DEPS_DIR))

# Disable GPU devices - run entirely on CPU
os.environ["CUDA_VISIBLE_DEVICES"] = ""

from audio.recorder import record_audio, SAMPLE_RATE, CHANNELS
from transcription.transcriber import Transcriber
from models.config import MODEL_NAME, DEVICE, FP16_INFERENCE


def transcribe_and_display(audio, transcriber: Transcriber) -> str:
    """Transcribe audio and return the text.

    Args:
        audio: Audio data as numpy array.
        transcriber: Transcriber instance.

    Returns:
        Transcribed text string.
    """
    text, _ = transcriber.transcribe(audio, fp16=FP16_INFERENCE)
    return text if text else "[No speech detected]"


def main() -> None:
    """Main entry point."""
    try:
        # Record audio from microphone
        print("Initializing...")
        audio_data, _ = record_audio(sample_rate=SAMPLE_RATE, channels=CHANNELS)

        # Create transcriber and transcribe
        transcriber = Transcriber(model_name=MODEL_NAME, device=DEVICE)
        text = transcribe_and_display(audio_data, transcriber)

        print("\nTranscription:")
        print(text)

    except KeyboardInterrupt:
        print("\nInterrupted.")
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
