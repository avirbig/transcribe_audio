#!/usr/bin/env python3
r"""Quick wrapper to transcribe + diarize a single audio file with sensible defaults.

Usage:
    python scripts/quick_transcribe.py "C:\path\to\file.m4a"

Behavior:
 - Loads project settings from settings.json (falls back to example).
 - Enables diarization, word timestamps, and writes txt,srt outputs by default.
 - Uses HF token from env var HUGGING_FACE_HUB_TOKEN (or --hf-token or .hf_token).
 - Picks GPU when available (device 'cuda') and float16 compute; falls back to CPU int8.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from transcribe_audio.config import load_settings
from transcribe_audio.transcriber import Transcriber


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quick_transcribe")
    parser.add_argument("input", type=Path, help="File or folder to transcribe")
    parser.add_argument("--hf-token", dest="hf_token", help="Hugging Face token (optional)")
    parser.add_argument("--show-settings", action="store_true", help="Print merged settings and exit")
    args = parser.parse_args(argv)

    settings = load_settings()

    # This quick wrapper only supports CUDA runs. Fail fast with a clear error
    # if CUDA is not available or if a CUDA-backed model cannot be initialized.
    try:
        import torch
    except Exception as exc:  # pragma: no cover - environment dependent
        print("ERROR: PyTorch is not available in the environment. CUDA-only quick runner requires PyTorch.")
        print(f"Details: {exc}")
        return 2

    if not torch.cuda.is_available():
        print("ERROR: CUDA is not available (torch.cuda.is_available() is False). quick_transcribe requires an NVIDIA GPU and working CUDA/cuDNN.")
        return 3

    # Try a lightweight CUDA probe: attempt to load a small faster-whisper model on CUDA to verify runtime libs.
    try:
        from faster_whisper import WhisperModel

        probe = WhisperModel("small", device="cuda", compute_type="float16")
        try:
            if hasattr(probe, "close"):
                probe.close()
        except Exception:
            pass
    except Exception as exc:
        print("ERROR: failed to initialize a CUDA-backed faster-whisper model. CUDA/cuDNN may be misconfigured.")
        print("Exception:")
        print(exc)
        return 4

    # Disable JSON by default for quick runs to avoid creating large JSON files.
    overrides = {
        "diarization": {"enabled": True},
        "output_formats": ["txt", "srt"],
        "word_timestamps": True,
        "device": "cuda",
        "compute_type": "float16",
    }

    merged = settings.merge(overrides)

    if args.show_settings:
        print(merged.model_dump(mode="json"))
        return 0

    hf_token = args.hf_token or os.getenv("HUGGING_FACE_HUB_TOKEN")
    # If not provided by env or CLI, check for a local .hf_token file in the project root.
    if not hf_token:
        token_file = Path(".hf_token")
        if token_file.exists():
            try:
                hf_token = token_file.read_text(encoding="utf-8").strip()
            except Exception:
                hf_token = None

    if not hf_token:
        print("Warning: no Hugging Face token provided. Diarization may fail. Set HUGGING_FACE_HUB_TOKEN env, pass --hf-token, or create a .hf_token file in the project root.")

    transcriber = Transcriber(merged)
    inputs = [args.input]

    results = transcriber.transcribe(
        inputs=inputs,
        subject_from_parent=True,
        output_formats=set(merged.output_formats),
        hf_token=hf_token,
    )

    if not results:
        print("No transcripts produced.")
        return 2

    for r in results:
        print(f"Wrote outputs for: {r.audio_path} -> subject folder: {r.subject_folder}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
