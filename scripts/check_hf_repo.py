#!/usr/bin/env python3
"""Check Hugging Face access to a repo passed as argument.

Usage: python scripts/check_hf_repo.py <repo-id>
Prints one of: NO_TOKEN / ACCESS_OK / ACCESS_FORBIDDEN / ACCESS_ERROR + DETAILS
"""
from __future__ import annotations
import sys
import os
from pathlib import Path

if len(sys.argv) < 2:
    print("Usage: check_hf_repo.py <repo-id>")
    raise SystemExit(2)

REPO = sys.argv[1]


def get_token() -> str | None:
    token = os.getenv("HUGGING_FACE_HUB_TOKEN")
    if token:
        return token.strip()
    p = Path('.hf_token')
    if p.exists():
        try:
            return p.read_text(encoding='utf-8').strip()
        except Exception:
            return None
    return None


def main() -> int:
    token = get_token()
    if not token:
        print('NO_TOKEN')
        return 0

    print('Token present — checking access for', REPO)
    try:
        from huggingface_hub import HfApi
    except Exception as exc:
        print('ACCESS_ERROR')
        print('DETAILS: huggingface_hub not available in the venv:', exc)
        return 2

    api = HfApi()
    try:
        api.model_info(REPO, token=token)
        print('ACCESS_OK')
        return 0
    except Exception as e:
        s = str(e)
        low = s.lower()
        if '403' in s or 'forbidden' in low or 'not authorized' in low:
            print('ACCESS_FORBIDDEN')
            print('DETAILS:', s[:1000])
            return 0
        print('ACCESS_ERROR')
        print('DETAILS:', s[:1000])
        return 3


if __name__ == '__main__':
    raise SystemExit(main())
