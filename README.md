# Whisper Transcription

A modular microphone-to-text transcription application using OpenAI's Whisper model.

## Features

- Real-time audio recording from microphone
- Speech-to-text conversion using Whisper
- CPU-only inference (GPU disabled by default)
- Modular architecture with clear separation of concerns

## Installation

### Prerequisites

- Python 3.8+
- pip or uv package manager

### Setup Options

#### Option 1: Using the init script (recommended)

```bash
cd whisper
python scripts/init.py
```

This will:
- Create necessary cache directories
- Install all dependencies from `requirements.txt`

#### Option 2: Manual installation

```bash
cd whisper
pip install -r requirements.txt
```

## Usage

Run the transcription application:

```bash
python main.py
```

You'll be prompted to start recording by pressing Enter, then press Enter again to stop and transcribe.

## Project Structure

```
whisper/
├── main.py                    # Entry point
├── requirements.txt           # Python dependencies
├── .gitignore                # Git ignore rules
├── README.md                 # This file
├── audio/                    # Recording module
│   ├── __init__.py
│   └── recorder.py          # Microphone capture logic
├── transcription/            # Transcription module
│   ├── __init__.py
│   └── transcriber.py       # Whisper model wrapper
├── models/                   # Configuration module
│   ├── __init__.py
│   └── config.py            # Settings and constants
└── scripts/
    └── init.py              # Setup script
```

## Configuration

Edit `models/config.py` to customize:
- `MODEL_NAME`: Whisper model size ("tiny", "small", "medium", "large")
- `DEVICE`: Inference device ("cpu" or "cuda")
- `SAMPLE_RATE`: Audio sample rate (default: 16000 Hz)

## License

MIT License
