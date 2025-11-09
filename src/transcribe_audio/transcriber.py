from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Set

from rich.console import Console
from rich.progress import Progress

from faster_whisper import WhisperModel

from .config import Settings
from .diarization import DiarizationUnavailable, Diarizer
from .models import TranscriptSegment, TranscriptionResult, WordTiming
from .writer import write_outputs

AUDIO_EXTENSIONS = {
    ".aac",
    ".flac",
    ".m4a",
    ".m4b",
    ".mp3",
    ".ogg",
    ".opus",
    ".wav",
    ".wma",
    ".webm",
}


@dataclass
class SubjectAssignment:
    display: str
    folder: str


class Transcriber:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.console = Console()
        self._model: Optional[WhisperModel] = None
        self._diarizer: Optional[Diarizer] = None

    def transcribe(
        self,
        inputs: Sequence[Path],
        subject_override: Optional[str] = None,
        subject_from_parent: bool = False,
        output_formats: Optional[Set[str]] = None,
        hf_token: Optional[str] = None,
    ) -> List[TranscriptionResult]:
        files = self._collect_audio_files(inputs)
        if not files:
            self.console.print("[yellow]No audio files detected. Supported extensions: {0}".format(
                ", ".join(sorted(AUDIO_EXTENSIONS))
            ))
            return []

        formats = {fmt.lower() for fmt in (output_formats or self.settings.output_formats)}
        outputs: List[TranscriptionResult] = []

        diarizer: Optional[Diarizer] = None
        if self.settings.diarization.enabled:
            token = hf_token or os.getenv(self.settings.diarization.auth_token_env)
            try:
                diarizer = self._ensure_diarizer(token)
            except DiarizationUnavailable as exc:
                self.console.print(f"[yellow]{exc} -- continuing without diarization.[/]")
                diarizer = None

        progress = Progress(console=self.console)
        with progress:
            task_id = progress.add_task("Transcribing", total=len(files))
            for audio_path in files:
                assignment = self._resolve_subject(audio_path, subject_override, subject_from_parent)
                try:
                    result = self._transcribe_file(audio_path, assignment, diarizer)
                except Exception as exc:  # pragma: no cover - safeguard
                    self.console.print(f"[red]Failed to transcribe {audio_path.name}: {exc}")
                    progress.advance(task_id)
                    continue
                subject_dir = (self.settings.output_root / assignment.folder)
                try:
                    write_outputs(result, subject_dir, formats)
                except Exception as exc:  # pragma: no cover - disk errors
                    self.console.print(f"[red]Failed to write outputs for {audio_path.name}: {exc}")
                outputs.append(result)
                progress.advance(task_id)

        return outputs

    def _collect_audio_files(self, inputs: Sequence[Path]) -> List[Path]:
        collected: List[Path] = []
        for path in inputs:
            if path.is_dir():
                for candidate in sorted(path.rglob("*")):
                    if candidate.is_file() and candidate.suffix.lower() in AUDIO_EXTENSIONS:
                        collected.append(candidate)
            elif path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                collected.append(path)
        unique: List[Path] = []
        seen: Set[Path] = set()
        for item in collected:
            if item not in seen:
                unique.append(item)
                seen.add(item)
        return unique

    def _resolve_subject(
        self,
        audio_path: Path,
        subject_override: Optional[str],
        subject_from_parent: bool,
    ) -> SubjectAssignment:
        if subject_override:
            display = subject_override
        elif subject_from_parent:
            display = audio_path.parent.name or self.settings.default_subject
        else:
            display = self.settings.default_subject
        folder = slugify(display)
        return SubjectAssignment(display=display, folder=folder)

    def _transcribe_file(
        self,
        audio_path: Path,
        assignment: SubjectAssignment,
        diarizer: Optional[Diarizer],
    ) -> TranscriptionResult:
        model = self._ensure_model()
        language = None if self.settings.language == "auto" else self.settings.language
        vad_filter = self.settings.vad_threshold is not None
        vad_parameters = None
        if vad_filter:
            vad_parameters = {"threshold": self.settings.vad_threshold}

        # Ensure we transcribe in the original language(s) rather than translating to English.
        segments_iter, info = model.transcribe(
            str(audio_path),
            beam_size=self.settings.beam_size,
            language=language,
            initial_prompt=self.settings.initial_prompt or None,
            word_timestamps=self.settings.word_timestamps,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters,
            chunk_length=self.settings.chunk_length,
            task="transcribe",
        )

        segments: List[TranscriptSegment] = []
        for piece in segments_iter:
            words = None
            if self.settings.word_timestamps and piece.words:
                words = [WordTiming(start=w.start, end=w.end, word=w.word) for w in piece.words]
            segments.append(
                TranscriptSegment(
                    start=piece.start,
                    end=piece.end,
                    text=piece.text.strip(),
                    words=words,
                )
            )

        result = TranscriptionResult(
            audio_path=audio_path,
            subject=assignment.display,
            subject_folder=assignment.folder,
            language=info.language or self.settings.language,
            duration=info.duration,
            segments=segments,
            model_size=self.settings.model_size,
            compute_type=self.settings.compute_type,
        )

        if diarizer is not None:
            try:
                diarizer.process(str(audio_path), result.segments)
            except DiarizationUnavailable as exc:
                self.console.print(f"[yellow]{exc} -- skipping diarization for {audio_path.name}.[/]")
            except Exception as exc:  # pragma: no cover - diarization runtime errors
                self.console.print(f"[yellow]Diarization failed for {audio_path.name}: {exc}")

        return result

    def _ensure_model(self) -> WhisperModel:
        if self._model is not None:
            return self._model
        device = self._resolve_device()
        self.console.log(
            f"Loading Whisper model '{self.settings.model_size}' on {device} ({self.settings.compute_type})"
        )
        self._model = WhisperModel(
            self.settings.model_size,
            device=device,
            compute_type=self.settings.compute_type,
        )
        return self._model

    def _ensure_diarizer(self, token: Optional[str]) -> Diarizer:
        if not self.settings.diarization.enabled:
            raise DiarizationUnavailable("Diarization is disabled in settings.")
        if self._diarizer is None:
            self._diarizer = Diarizer(self.settings.diarization, token)
        return self._diarizer

    def _resolve_device(self) -> str:
        if self.settings.device != "auto":
            return self.settings.device
        try:
            import torch  # type: ignore

            if torch.cuda.is_available():  # pragma: no cover - depends on runtime
                return "cuda"
        except Exception:
            pass
        return "cpu"


# Allow ASCII alphanumerics and Hebrew code points while sanitizing other characters.
SUBJECT_RE = re.compile(r"[^0-9A-Za-z\u0590-\u05FF\-]+")


def slugify(value: str) -> str:
    cleaned = SUBJECT_RE.sub("_", value.strip())
    cleaned = cleaned.strip("_")
    return cleaned or "subject"
