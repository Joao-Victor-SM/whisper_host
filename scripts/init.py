#!/usr/bin/env python3
"""Initialize the Whisper transcription project."""

import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
DEPS_DIR = ROOT_DIR / ".deps"
CACHE_DIR = ROOT_DIR / ".cache"
TMP_DIR = ROOT_DIR / ".tmp"
REQ_FILE = ROOT_DIR / "requirements.txt"


def install_dependencies():
    """Install dependencies into the project-local .deps directory."""
    if not REQ_FILE.exists():
        print(f"Error: {REQ_FILE} not found!")
        sys.exit(1)

    print("Installing dependencies...")
    env = os.environ.copy()
    env["PIP_CACHE_DIR"] = str(CACHE_DIR)
    env["TMPDIR"] = str(TMP_DIR)

    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(DEPS_DIR),
            "--index-url",
            "https://download.pytorch.org/whl/cpu",
            "torch",
        ],
        env=env,
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(DEPS_DIR),
            "-r",
            str(REQ_FILE),
        ],
        env=env,
    )
    subprocess.check_call(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--target",
            str(DEPS_DIR),
            "--no-deps",
            "openai-whisper",
        ],
        env=env,
    )


def setup_cache_dirs():
    """Create necessary cache directories."""
    dirs = [CACHE_DIR, DEPS_DIR, TMP_DIR]
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)
        print(f"Created directory: {d}")


def main():
    """Run initialization."""
    print("Initializing Whisper transcription project...")
    
    try:
        setup_cache_dirs()
        install_dependencies()
        print("\nInitialization complete!")
        print("Note: microphone capture also requires the system PortAudio library.")
        print("On Nobara/Fedora, install it with: sudo dnf install -y portaudio")
    except subprocess.CalledProcessError as e:
        print(f"Error during installation: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
