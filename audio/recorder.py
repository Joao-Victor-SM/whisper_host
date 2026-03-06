"""Audio recording module for microphone capture."""

import queue
from typing import Tuple
import numpy as np
import sounddevice as sd


SAMPLE_RATE = 16_000
CHANNELS = 1


class AudioRecorder:
    """Handles microphone audio recording."""

    def __init__(self, sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS):
        self.sample_rate = sample_rate
        self.channels = channels
        self.audio_queue: queue.Queue[np.ndarray] = queue.Queue()

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: dict, status) -> None:
        """Callback function for sounddevice stream."""
        if status:
            print(f"[audio status] {status}", file=__import__('sys').stderr)
        self.audio_queue.put(indata.copy())

    def record_until_enter(self) -> Tuple[np.ndarray, bool]:
        """Record audio from microphone until Enter is pressed twice.

        Returns:
            A tuple of (audio_data, was_interrupted). Audio data may be empty if no speech detected.
        """
        input("Press Enter to start recording...")
        print("Recording... Press Enter again to stop.")

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=self.channels,
            dtype="float32",
            callback=self._audio_callback
        ):
            input()

        chunks = []
        while not self.audio_queue.empty():
            chunks.append(self.audio_queue.get())

        if not chunks:
            return np.array([], dtype=np.float32), False

        audio = np.concatenate(chunks, axis=0).squeeze()
        return audio.astype(np.float32), False


def record_audio(sample_rate: int = SAMPLE_RATE, channels: int = CHANNELS) -> Tuple[np.ndarray, bool]:
    """Convenience function to record audio.

    Returns:
        A tuple of (audio_data, was_interrupted).
    """
    recorder = AudioRecorder(sample_rate=sample_rate, channels=channels)
    return recorder.record_until_enter()
