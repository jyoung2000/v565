# ClipAI Reframer

Automated 16:9 → 9:16 video reframing with face tracking, audio transcription, and translation.

## Quick Start

### Windows
Double-click `start.bat`

### Mac / Linux
```bash
chmod +x start.sh
./start.sh
```

### Manual (any platform)
```bash
python install.py
```

The installer checks your system, installs all dependencies, downloads face detection models, and launches the GUI. First run takes 3-10 minutes. Subsequent runs start in seconds.

## Requirements

- Python 3.10+
- FFmpeg (for export and audio playback)
- NVIDIA GPU optional (enables CUDA for faster transcription)

## Controls

| Key | Action |
|-----|--------|
| Space | Play / Pause |
| Left / Right arrow | Step one frame |
| Hold Left / Right | Scrub through video |
| Hold Down arrow | Frame-by-frame with audio |
| Double-click canvas | Fullscreen (Esc to exit) |
