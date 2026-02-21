# Qwen3-TTS Voice Cloning

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Youngkwon-Lee/qwen3_tts/blob/main/qwen3_tts_colab.ipynb)

Qwen3-TTS based voice cloning and text-to-speech project.

## Features

- **Voice Cloning** - Clone any voice from 3s audio
- **10 Languages** - Korean, English, Japanese, Chinese, etc.
- **YouTube Narration** - Generate narration from scripts
- **Batch Generation** - Multiple sentences with one voice

## Quick Start (Colab)

1. Click the **Open in Colab** badge above
2. Set runtime to **T4 GPU**
3. Run all cells

## Local Setup

```bash
git clone https://github.com/Youngkwon-Lee/qwen3_tts.git
cd qwen3_tts
pip install -U qwen-tts
```

## Models

| Model | Size | Use |
|-------|------|-----|
| `Qwen/Qwen3-TTS-12Hz-0.6B-Base` | 1.2GB | Lightweight voice cloning |
| `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | 3.4GB | High quality voice cloning |

## Requirements

- Python >= 3.9
- GPU: NVIDIA with 8GB+ VRAM (recommended)
- CPU: 8GB+ RAM (slower)

## License

Apache 2.0
