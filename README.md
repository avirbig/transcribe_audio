# Transcribe Audio CLI
## Quick start — Hebrew (GPU)

If most of your recording is Hebrew and you have an NVIDIA GPU with CUDA/cuDNN installed, use the GPU for faster and more accurate transcription. Example PowerShell commands:

```powershell
# Quick GPU check (ensure drivers + CUDA are available)
nvidia-smi

# Transcribe a Hebrew recording using the GPU (float16)
transcribe-audio "C:\path\to\file.m4a" --device cuda --compute-type float16 --language he --formats txt --subject-from-parent

# If GPU isn't available, use CPU fallback (int8 is faster on CPU; float32 is more accurate but slower)
transcribe-audio "C:\path\to\file.m4a" --device cpu --compute-type int8 --language he --formats txt --subject-from-parent
```

Notes:
- GPU transcription requires a working NVIDIA driver, a compatible CUDA toolkit, and cuDNN installed and discoverable on PATH. If you get errors about missing cudnn DLLs (for example `cudnn_ops64_*.dll`), install the matching cuDNN for your CUDA version and add its `bin` folder to your PATH before retrying.
- The examples above force the language to Hebrew (`--language he`) so the model preserves Hebrew script rather than translating it.

Offline-first transcription tool for `.m4a` recordings with multilingual (Hebrew/English) support, optional speaker diarization, and subject-based organization.

## Features

- Run locally with [faster-whisper](https://github.com/guillaumekln/faster-whisper) multilingual models (MIT license).
- Optional speaker diarization via [pyannote.audio](https://github.com/pyannote/pyannote-audio) when a free Hugging Face token is provided.
- Categorize transcripts into subject folders (for example `meeting_with_x/`, `course_y/`).
- Export plain text and subtitle (`.srt`) files per recording.
- Configurable defaults stored in `settings.json` (model size, language hints, diarization toggles, output paths).

## Getting Started

1. Install Python 3.10 or newer.
2. (Recommended) Create and activate a virtual environment.
3. Install FFmpeg (Windows builds available at https://www.gyan.dev/ffmpeg/builds/ ) and add its `bin` to `PATH`.
4. Install dependencies:

```powershell
pip install -e .
```

To enable diarization and speaker labeling, also install the optional extras and export a Hugging Face access token (free tier works):

```powershell
pip install -e .[diarization]
$env:HUGGING_FACE_HUB_TOKEN = "hf_your_token_here"
```

## Usage

```powershell
transcribe-audio input\folder --subject "meeting_with_x" --model medium --diarize
```

- `--subject-from-parent` lets each file inherit its parent folder name (useful for nested course folders).
- `--formats txt,srt,json` controls which artifacts are written.
- `--show-settings` prints the merged runtime configuration and exits.

Outputs appear under `subjects/meeting_with_x/` by default. Use `--help` for the full option list.

To customize defaults, copy `settings.example.json` to `settings.json` and adjust values (model size, diarization toggle, output root, etc.).

## Roadmap

- CLI to quickly set default subjects.
- CSV export summarizing diarized segments.
- Basic Gradio UI on top of the CLI.
