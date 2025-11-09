from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, Optional

from .config import DiarizationConfig
from .models import TranscriptSegment


@dataclass
class SpeakerMapper:
    labels: Dict[str, str] = field(default_factory=dict)

    def label(self, raw: str) -> str:
        if raw not in self.labels:
            self.labels[raw] = f"Speaker {len(self.labels) + 1}"
        return self.labels[raw]


class DiarizationUnavailable(RuntimeError):
    """Raised when diarization dependencies are missing."""


class Diarizer:
    def __init__(self, config: DiarizationConfig, token: Optional[str]) -> None:
        self.config = config
        self.token = token
        self._pipeline = None

    def _ensure_pipeline(self):
        if self._pipeline is not None:
            return self._pipeline
        if not self.token:
            raise DiarizationUnavailable(
                "Diarization requested but no Hugging Face token provided."
            )
        try:
            from pyannote.audio import Pipeline  # type: ignore
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise DiarizationUnavailable(
                "pyannote.audio is not installed. Install the 'diarization' extra to enable this feature."
            ) from exc

        # Modern Hugging Face auth: prefer logging in via huggingface_hub.login()
        # to avoid passing the removed `use_auth_token` kwarg to Pipeline.from_pretrained.
        if self.token:
            try:
                # lazy import so we don't add a hard dependency at module import time
                from huggingface_hub import login as _hf_login  # type: ignore

                _hf_login(token=self.token)
            except Exception:
                # If login fails for any reason, proceed and let the underlying
                # Pipeline.from_pretrained raise a clear error (it will indicate auth issues).
                pass

        # Call from_pretrained without `use_auth_token` (auth handled via huggingface_hub.login)
        self._pipeline = Pipeline.from_pretrained(self.config.pipeline)
        if self.config.device:
            self._pipeline.to(self.config.device)
        return self._pipeline

    def process(self, audio_path: str, segments: Iterable[TranscriptSegment]) -> None:
        annotation = self._ensure_pipeline()(
            audio_path,
            min_speakers=self.config.min_speakers,
            max_speakers=self.config.max_speakers,
        )
        self.assign_speakers(segments, annotation)

    def assign_speakers(self, segments: Iterable[TranscriptSegment], annotation) -> None:
        from collections import defaultdict

        from pyannote.core import Segment  # type: ignore

        mapper = SpeakerMapper()
        for segment in segments:
            focus = Segment(segment.start, segment.end)
            crop = annotation.crop(focus)
            if crop.is_empty():
                continue
            coverage: Dict[str, float] = defaultdict(float)
            for piece, _, speaker in crop.itertracks(yield_label=True):
                overlap = piece & focus
                if overlap is None or overlap.duration <= 0:
                    continue
                coverage[speaker] += overlap.duration
            if not coverage:
                continue
            top_speaker = max(coverage, key=coverage.get)
            segment.speaker = mapper.label(top_speaker)
