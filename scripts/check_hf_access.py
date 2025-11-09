#!/usr/bin/env python3
"""Check Hugging Face access to pyannote/speaker-diarization-3.1.

Reads token from HUGGING_FACE_HUB_TOKEN or .hf_token in project root.
Prints one of:
 - NO_TOKEN
 - ACCESS_OK
 - ACCESS_FORBIDDEN
 - ACCESS_ERROR (with DETAILS)

This script intentionally does NOT print the token.
"""
from __future__ import annotations
import os
import sys
from pathlib import Path

REPO = "pyannote/speaker-diarization-3.1"


def get_token() -> str | None:
    token = os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    p = Path(".hf_token")
    if p.exists():
        try:
            return p.read_text(encoding="utf-8").strip()
        except Exception:
            return None
    return None


def main() -> int:
    token = get_token()
    if not token:
        print("NO_TOKEN")
        return 0

    print("Token present — checking model access (will not reveal token)")
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        print("ACCESS_ERROR")
        print("DETAILS: huggingface_hub not available in the venv:", exc)
        return 2

    api = HfApi()
    try:
        # Query model info with token; if forbidden this will raise an HTTPError with 403
        info = api.model_info(REPO, token=token)
        # If we get here, access is OK
        print("ACCESS_OK")
        # print a small public metadata hint (do not leak token)
        print("Model id:", info.modelId if hasattr(info, 'modelId') else getattr(info, 'id', REPO))
        return 0
    except Exception as e:
        msg = str(e)
        low = msg.lower()
        if "403" in msg or "forbidden" in low or "not authorized" in low:
            print("ACCESS_FORBIDDEN")
            print("DETAILS:", msg[:1000])
            return 0
        else:
            print("ACCESS_ERROR")
            print("DETAILS:", msg[:1000])
            return 3


if __name__ == "__main__":
    raise SystemExit(main())
