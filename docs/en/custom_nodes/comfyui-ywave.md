# ComfyUI-YWave

## Overview

[ComfyUI-YWave](https://github.com/yuanweizhang94-crypto/ComfyUI-YWave) is an MIT-licensed ComfyUI custom node pack (published on [Comfy Registry](https://registry.comfy.org/publishers/ywave-studio/nodes/comfyui-ywave)) that connects ComfyUI graphs directly to [YWave Global Studio](https://studio.imzyw.com) (`https://studio.imzyw.com/api/open/v1`) or any Open v1-compatible video/image generation endpoint.

It supports Text-to-Video (T2V), Image-to-Video (I2V), Text-to-Image (T2I), and Image-to-Image (I2I) workflows with native ComfyUI `IMAGE` tensor conversion, automatic reference upload, per-run `Idempotency-Key` protection, `ProgressBar` status polling, and automatic MP4 download to `ComfyUI/output/ywave/`.

## Included Nodes (`YWave Studio` Category)

- **`YWaveVideoGenerator` (T2V / I2V)**: Supports flat-rate 30s/45s pools and per-second models including Seedance 2.6 Pro/Flash, Seedance 2.5, Seedance 2.0 Fast, HappyWan 45s, MAGI 2.5 1080P, Kling 4.5, and PixVerse V7, plus `custom_model_code` override. Accepts ComfyUI `IMAGE` tensors for reference-guided, first-frame, or last-frame video generation.
- **`YWaveImageGenerator` (T2I / I2I)**: Supports Nano Banana 3, Midjourney v9, YW Image 2.6 Pro/Fast, and Seedream 5.5, outputting native ComfyUI `IMAGE` tensors ready for `SaveImage` or direct wiring into `YWaveVideoGenerator`.
- **`YWaveBalanceChecker`**: Queries live credit balance and estimated remaining clips via `GET /api/open/v1/balance`.

## Installation

### Via ComfyUI Registry CLI

```bash
comfy node registry-install comfyui-ywave
```

### Manual Installation

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/yuanweizhang94-crypto/ComfyUI-YWave.git
cd ComfyUI-YWave
pip install -r requirements.txt
```

## Links

- GitHub Repository: <https://github.com/yuanweizhang94-crypto/ComfyUI-YWave>
- Comfy Registry: <https://registry.comfy.org/publishers/ywave-studio/nodes/comfyui-ywave>
- Platform & API Docs: <https://studio.imzyw.com>
