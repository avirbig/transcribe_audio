from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class WordTiming:
    start: float
    end: float
    word: str

    def to_dict(self) -> Dict[str, Any]:
        return {"start": self.start, "end": self.end, "word": self.word}


@dataclass
class TranscriptSegment:
    start: float
    end: float
    text: str
    speaker: Optional[str] = None
    words: Optional[List[WordTiming]] = None

    def to_dict(self) -> Dict[str, Any]:
        data: Dict[str, Any] = {
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }
        if self.speaker:
            data["speaker"] = self.speaker
        if self.words:
            data["words"] = [word.to_dict() for word in self.words]
        return data


@dataclass
class TranscriptionResult:
    audio_path: Path
    subject: str
    subject_folder: str
    language: str
    duration: float
    segments: List[TranscriptSegment] = field(default_factory=list)
    model_size: str = ""
    compute_type: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "audio_path": str(self.audio_path),
            "subject": self.subject,
            "subject_folder": self.subject_folder,
            "language": self.language,
            "duration": self.duration,
            "model_size": self.model_size,
            "compute_type": self.compute_type,
            "segments": [segment.to_dict() for segment in self.segments],
        }
