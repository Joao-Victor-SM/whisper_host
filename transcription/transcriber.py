"""Transcription module for Whisper model."""

from typing import Optional, Tuple
import numpy as np


class Transcriber:
    """Handles audio transcription using Whisper model."""

    def __init__(self, model_name: str = "small", device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        self._model = None

    @property
    def model(self):
        """Lazy load the Whisper model."""
        if self._model is None:
            import whisper
            self._model = whisper.load_model(self.model_name, device=self.device)
        return self._model

    def transcribe(
        self,
        audio: np.ndarray,
        fp16: bool = False,
        language: Optional[str] = None
    ) -> Tuple[str, dict]:
        """Transcribe audio to text.

        Args:
            audio: NumPy array of audio data (16kHz mono).
            fp16: Whether to use half-precision for faster inference on GPU.
            language: Language code for multilingual models.

        Returns:
            A tuple of (transcribed_text, metadata_dict).
        """
        if audio.size == 0:
            return "", {}

        result = self.model.transcribe(audio, fp16=fp16, language=language)
        text = result.get("text", "").strip()
        return text, result
