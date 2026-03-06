"""Model and audio configuration."""

from pathlib import Path

# Audio settings
SAMPLE_RATE = 16_000
CHANNELS = 1

# Model settings
MODEL_NAME = "small"
DEVICE = "cpu"
FP16_INFERENCE = False

# Paths
DEPS_DIR = Path(__file__).parent.parent / ".deps"
