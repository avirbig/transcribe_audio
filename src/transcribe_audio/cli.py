from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Sequence, Set

import click

from .config import Settings, load_settings
from .transcriber import Transcriber


def _parse_formats(value: Optional[str]) -> Set[str]:
    if not value:
        return set()
    return {item.strip().lower() for item in value.split(",") if item.strip()}


@click.command()
@click.argument("inputs", nargs=-1, type=click.Path(path_type=Path, exists=True))
@click.option("--config", "config_path", type=click.Path(path_type=Path), default=None, help="Override settings file path")
@click.option("--subject", type=str, help="Override subject name for all outputs")
@click.option(
    "--subject-from-parent/--no-subject-from-parent",
    default=False,
    help="Use parent folder name as subject for each file",
)
@click.option("--device", type=str, help="Force device (cpu, cuda, auto)")
@click.option("--compute-type", type=str, help="Override compute type (int8_float16, float16, float32, ...)")
@click.option("--language", type=str, help="Force language instead of auto-detection")
@click.option("--initial-prompt", type=str, help="Pre-seed Whisper with context text")
@click.option("--formats", type=str, help="Comma-separated output formats (txt,srt,json)")
@click.option("--word-timestamps/--no-word-timestamps", default=None, help="Include word-level timing")
@click.option("--beam-size", type=int, help="Override beam search size")
@click.option("--vad-threshold", type=float, help="Voice activity detection energy threshold")
@click.option("--chunk-length", type=int, help="Max chunk length in seconds")
@click.option("--diarize/--no-diarize", default=None, help="Enable or disable speaker diarization")
@click.option("--hf-token", type=str, help="Hugging Face token for diarization pipeline")
@click.option("--show-settings", is_flag=True, help="Print merged settings then exit")
def app(
    inputs: Sequence[Path],
    config_path: Optional[Path],
    subject: Optional[str],
    subject_from_parent: bool,
    # model parameter removed: repository now uses large-v3 only
    device: Optional[str],
    compute_type: Optional[str],
    language: Optional[str],
    initial_prompt: Optional[str],
    formats: Optional[str],
    word_timestamps: Optional[bool],
    beam_size: Optional[int],
    vad_threshold: Optional[float],
    chunk_length: Optional[int],
    diarize: Optional[bool],
    hf_token: Optional[str],
    show_settings: bool,
) -> None:
    """Offline transcription toolkit for Hebrew/English `.m4a` recordings.

    Pass one or more files or folders as INPUTS. Example:
      transcribe-audio "C:\\path\\to\\recordings" --subject-from-parent --formats txt
    """
    if not inputs:
        raise click.UsageError("Provide at least one input path")

    settings: Settings = load_settings(config_path)
    overrides = {
        # model_size intentionally not exposed: use large-v3 only
        "device": device,
        "compute_type": compute_type,
        "language": language,
        "initial_prompt": initial_prompt,
        "word_timestamps": word_timestamps,
        "beam_size": beam_size,
        "vad_threshold": vad_threshold,
        "chunk_length": chunk_length,
    }
    if diarize is not None:
        overrides["diarization"] = {"enabled": diarize}

    merged = settings.merge(overrides)
    if formats:
        merged = merged.merge({"output_formats": list(_parse_formats(formats))})

    if show_settings:
        click.echo(json.dumps(merged.model_dump(mode="json"), indent=2, default=str))
        return

    transcriber = Transcriber(merged)
    results = transcriber.transcribe(
        inputs=list(inputs),
        subject_override=subject,
        subject_from_parent=subject_from_parent,
        output_formats=_parse_formats(formats) or None,
        hf_token=hf_token,
    )
    click.echo(f"Completed {len(results)} transcription(s)")
