from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Set

from .models import TranscriptSegment, TranscriptionResult


def ensure_directory(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def write_outputs(result: TranscriptionResult, output_root: Path, formats: Set[str]) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    stem = result.audio_path.stem
    if "txt" in formats:
        write_text(result, output_root / f"{stem}.txt")
    if "srt" in formats:
        write_srt(result, output_root / f"{stem}.srt")
    if "json" in formats:
        write_json(result, output_root / f"{stem}.json")


def write_text(result: TranscriptionResult, path: Path) -> None:
    ensure_directory(path)
    lines = [
        f"Source: {result.audio_path.name}",
        f"Subject: {result.subject}",
        f"Language: {result.language}",
        f"Duration: {result.duration:.2f}s",
        "",
    ]
    for segment in result.segments:
        prefix = f"{segment.speaker}: " if segment.speaker else ""
        lines.append(f"{prefix}{segment.text.strip()}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_srt(result: TranscriptionResult, path: Path) -> None:
    ensure_directory(path)
    with path.open("w", encoding="utf-8") as handle:
        for index, segment in enumerate(result.segments, start=1):
            handle.write(f"{index}\n")
            handle.write(f"{format_timestamp(segment.start)} --> {format_timestamp(segment.end)}\n")
            prefix = f"{segment.speaker}: " if segment.speaker else ""
            handle.write(f"{prefix}{segment.text.strip()}\n\n")


def write_json(result: TranscriptionResult, path: Path) -> None:
    ensure_directory(path)
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")


def format_timestamp(seconds: float) -> str:
    millis = int(round(seconds * 1000))
    hours, remainder = divmod(millis, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    secs, millis = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"
