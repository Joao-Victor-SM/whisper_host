import os
import queue
import sys
from pathlib import Path

DEPS_DIR = Path(__file__).with_name(".deps")
if DEPS_DIR.exists():
    sys.path.insert(0, str(DEPS_DIR))

# Hide GPU devices entirely; the script also loads the model on CPU explicitly.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import sounddevice as sd
import whisper


SAMPLE_RATE = 16_000
CHANNELS = 1
MODEL_NAME = "small"
model = whisper.load_model(MODEL_NAME, device="cpu")

def record_until_enter(sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> np.ndarray:
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def callback(indata, frames, time_info, status):
        if status:
            print(f"[audio status] {status}", file=sys.stderr)
        audio_queue.put(indata.copy())

    input("Press Enter to start recording...")
    print("Recording... Press Enter again to stop.")

    with sd.InputStream(samplerate=sample_rate, channels=channels, dtype="float32", callback=callback):
        input()

    chunks = []
    while not audio_queue.empty():
        chunks.append(audio_queue.get())

    if not chunks:
        return np.array([], dtype=np.float32)

    audio = np.concatenate(chunks, axis=0).squeeze()
    return audio.astype(np.float32)


def transcribe_audio(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> str:
    if audio.size == 0:
        return ""

    
    result = model.transcribe(audio, fp16=False)
    return result.get("text", "").strip()


def main() -> None:
    try:
        audio = record_until_enter()
        print(f"Transcribing with Whisper ({MODEL_NAME}), CPU)...")
        text = transcribe_audio(audio)
        print("\nTranscription:")
        print(text if text else "[No speech detected]")
    except KeyboardInterrupt:
        print("\nInterrupted.")


if __name__ == "__main__":
    main()
