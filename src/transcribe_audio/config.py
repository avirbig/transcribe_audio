from __future__ import annotations

from pathlib import Path
from typing import Any, Dict

import json

from pydantic import BaseModel, Field, ValidationError

DEFAULT_CONFIG_PATH = Path("settings.json")
EXAMPLE_CONFIG_PATH = Path("settings.example.json")


class DiarizationConfig(BaseModel):
    enabled: bool = False
    pipeline: str = "pyannote/speaker-diarization-3.1"
    auth_token_env: str = "HUGGING_FACE_HUB_TOKEN"
    min_speakers: int | None = None
    max_speakers: int | None = None
    device: str | None = None


class Settings(BaseModel):
    # Use the large-v3 model by default for best multilingual accuracy (cached locally)
    model_size: str = "large-v3"
    device: str = "auto"
    # Prefer int8 for large models on CPU by default (fallbacks handled at runtime)
    compute_type: str = "int8"
    language: str = "auto"
    initial_prompt: str | None = None
    default_subject: str = "uncategorized"
    output_root: Path = Field(default_factory=lambda: Path("subjects"))
    output_formats: set[str] = Field(default_factory=lambda: {"txt", "srt"})
    word_timestamps: bool = False
    beam_size: int = 5
    vad_threshold: float | None = None
    chunk_length: int = 30
    diarization: DiarizationConfig = Field(default_factory=DiarizationConfig)

    model_config = {"arbitrary_types_allowed": True}

    def merge(self, overrides: Dict[str, Any]) -> "Settings":
        """Return a copy of the settings with override values applied."""
        data = _drop_none(dict(overrides))
        # If diarization overrides were passed as a plain dict, convert to DiarizationConfig
        if "diarization" in data and isinstance(data["diarization"], dict):
            try:
                data["diarization"] = DiarizationConfig.model_validate(data["diarization"])
            except Exception:
                # leave as-is; model_copy will raise a ValidationError if invalid
                pass
        return self.model_copy(update=data)


def _drop_none(data: Dict[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in data.items() if value is not None}


def load_settings(config_path: Path | None = None) -> Settings:
    """Load configuration from JSON, falling back to defaults when missing."""
    path = config_path or DEFAULT_CONFIG_PATH
    data: Dict[str, Any] = {}
    if path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
    elif EXAMPLE_CONFIG_PATH.exists():
        data = json.loads(EXAMPLE_CONFIG_PATH.read_text(encoding="utf-8"))
    try:
        return Settings.model_validate(data)
    except ValidationError as exc:
        raise RuntimeError(f"Invalid configuration in {path if path.exists() else EXAMPLE_CONFIG_PATH}: {exc}") from exc
