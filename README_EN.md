<p align="center">
  <img src="assets/banner.png" alt="lanjuanAI Single-GPU Real-Time Live Engine" width="100%">
</p>

<h1 align="center">Open-Source Local AI Streamer &amp; Live Avatar on a Single 12GB / 16GB Consumer GPU</h1>

<p align="center">
  <b>No multi-GPU cluster, no cloud server farm — a source-available (non-commercial) local AI streamer, live avatar &amp; digital human live streaming engine for home gaming GPUs.</b><br>
  Real-time talking · streaming output · live chat &amp; danmaku replies · dancing &amp; singing from a prompt · 24/7 OBS / RTMP streaming | by 懒卷AI (lanjuanAI)
</p>

<p align="center">
  <a href="https://pdd.lanjuan.xin/ai/#/enterprise"><img src="https://img.shields.io/badge/Website-lanjuanAI-ff6a00?style=flat" alt="Website"></a>
  <a href="https://pdd.lanjuan.xin/ai/#/enterprise"><img src="https://img.shields.io/badge/Zero--GPU%20Cloud-From%20%C2%A53.98%2Fh-2ea44f?style=flat" alt="Cloud"></a>
  <a href="https://www.bilibili.com/video/BV1FGkozSE9K"><img src="https://img.shields.io/badge/Bilibili%20Demo-1--Min%203--Tier%20Comparison-fb7299?style=flat&logo=bilibili&logoColor=white" alt="Bilibili Demo"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Non--Commercial%20Only-red?style=flat" alt="License"></a>
</p>

<p align="center"><a href="README.md">中文</a> | <b>English</b></p>

---

## Live Demos: 3-Tier Side-by-Side Comparison (Same Portrait, Same Voice, Frame-Synced)

<p align="center">
  <img src="assets/tier_compare_preview.gif" alt="3-Tier Side-by-Side Comparison" width="100%">
</p>

<p align="center">
  Left: Tier 1 540P Talking · Center: Tier 2 720P 48fps Interactive · Right: Tier 3 1080P 60fps Flagship<br>
  ▶ <a href="https://www.bilibili.com/video/BV1FGkozSE9K">Watch 1-Min Full Audio HD on Bilibili</a> &nbsp;·&nbsp; <a href="assets/tier_compare_full_with_audio.mp4">Direct MP4 in Repo</a>
</p>

### Real Live Stream Recording: Singing + Live Chat Interaction

<p align="center">
  <img src="assets/live_demo_preview.gif" alt="Real Live Stream Recording: Singing & Chat Interaction" width="45%">
</p>

<p align="center">
  Real Douyin live room recording (lanjuanAI Cloud Tier 3, ¥19.98/h): viewers send song requests & fun triggers in chat, the character sings and responds live.<br>
  ▶ <a href="assets/live_demo_cloud_tier3.mp4">Watch 18s Full Video with Audio</a>
</p>

---

## Why lanjuanAI

- 🖥️ **Runs on One Consumer Gaming GPU**: Works on a single 12GB / 16GB NVIDIA GPU — no 8-GPU server cluster required.
- ⚡ **Single-GPU Real-Time Streaming Output**: Mode 1 streams frames sequentially in sync with driving audio, automatically trimming cross-sentence overlap frames so consecutive utterances stay smooth without stutter.
- 🎬 **Seamless Frame-Continuous Streaming**: Mode 2 locks both start and end frames to the same anchor portrait (`SE` mode) and pipes clips into **one persistent FFmpeg RTMP process** (MPEG-TS stdin) so transitions never disconnect or flash black.
- 💬 **Resident Live Chat Replies**: Mode 2 keeps `WanGPSession` resident in standby; incoming chat prompts enter a background queue and insert seamlessly into the next broadcast slot once ready.
- 💃 **Any Action from a Text Prompt**: Waving, dancing, eating, throwing props, singing — generate actions on demand and seamlessly play them back in your live stream.
- 🧠 **12GB Low-VRAM Support**: Powered by `Wan2GP` (`shared.api.WanGPSession`) + `mmgp` tiered VRAM/RAM offloading and quantized `Qwen3-VL` text encoders (`nvfp4_awq` auto-selected on RTX 50 series; `gguf_q2_k` / `gguf_q4_k_m` auto-selected on RTX 40 series / 12GB GPUs).
- 📺 **Battle-Tested in Live Rooms**: The same architecture already runs live on Douyin (see the real recording above).

---

## Two Independent Modes

Pick whichever mode fits your GPU and streaming style:

### Mode 1 · Real-Time Talking (`SoulX-FlashHead-1_3B Pro`)

- **Real-time streaming output**: Full-sentence `once` audio encoding for rock-solid lip-sync, locked official 4-step sampling (preventing blink-gray artifacts), native Ada/Blackwell FP8 linear acceleration, and `LightTAE` fast decoding.
- **Cross-sentence continuity**: Automatically strips the 5-frame motion overlap between consecutive utterances when `reset_state=False`.
- **Hardware**: Single **12GB+ GPU** (RTX 40 / 50 series), outputs up to **1080P** (bicubic upscaling by default; optional NVIDIA VFX SDK AI super-resolution).

### Mode 2 · Interactive Live (`MiniMax-H3` + `Wan2GP` / `mmgp` + 4-Step LoRA)

- **Pre-render + live reply**: Batch pre-render talking, daily replies, dances, and songs before going live; loop continuously through a single persistent FFmpeg RTMP pipe.
- **Resident chat & action worker**: Keeps `WanGPSession` loaded and generates prompted actions or voice-driven replies in the background, inserting them seamlessly at the next slot.
- **Auto GPU quantization**: Automatically picks `nvfp4_awq,bf16` on RTX 50-series GPUs and `gguf_q2_k,bf16` / `gguf_q4_k_m,bf16` on RTX 40-series and 12GB GPUs.
- **Hardware**: Single **12GB+ GPU**.

### Mode Comparison & GPU Reference

| | Mode 1 · Real-Time Talking | Mode 2 · Interactive Live |
|---|---|---|
| Generation | Real-time streaming while speaking | Pre-rendered playlist + live action/reply generation |
| Actions / Singing | Natural micro-expressions | ✅ Dancing, singing, eating & prompted actions |
| Chat Replies | ✅ Fast, flows into next sentence | ✅ Generated by resident worker, inserted seamlessly |
| Minimum GPU | Single 12GB+ (RTX 40/50) | Single 12GB+ (Wan2GP / `mmgp` offload + quantized `Qwen3-VL`) |
| Base Model | SoulX-FlashHead-1_3B Pro | MiniMax-H3 (INT8 / NVFP4 + 4-step LoRA) |

| GPU | Mode 1 · Real-Time Talking | Mode 2 · Interactive Live |
|---|---|---|
| RTX 5090 / 5090 D (32GB) | ✅ Real-time | ✅ 576×1024, 8s clip in ~41s (measured) |
| RTX 4090 (24GB) | ✅ Real-time (~80s video/min, measured) | ✅ Supported |
| RTX 5080 (16GB) | ✅ Real-time (~65s video/min, measured) | ✅ 480×832, 5s clip in ~40s (measured) |
| 12GB GPUs (4070 / 4070 Ti / 5070) | ✅ Supported | ✅ Supported (`gguf_q2_k` quantized text encoder + `mmgp` profile 4) |

---

## Don't Want to Buy a GPU or Need Commercial Streaming? Use lanjuanAI Cloud

Zero GPU, zero setup, **full commercial license included**, built right into the WebUI:

| Tier | Resolution & FPS | Capabilities | Price |
|---|---|---|---|
| **Tier 1 · Talking** | `540P @ 25fps` | Crisp real-time talking & accurate lip-sync | **¥3.98 / hour** |
| **Tier 2 · Interactive** | `720P @ 48fps` | Multi-GPU real-time dancing, singing, eating, product showcase, outfit swap & live chat replies | **¥9.98 / hour** |
| **Tier 3 · Flagship** | `1080P @ 60fps` | All Tier 2 features + ultra-sharp hair/skin detail and dynamic motion | **¥19.98 / hour** |

👉 [**Try lanjuanAI Cloud directly in your browser**](https://pdd.lanjuan.xin/ai/#/enterprise)

---

## Quick Start

### Prerequisites
- Python 3.10+ and CUDA-enabled PyTorch (e.g. `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`)
- System **Git** and **FFmpeg** (`git`, `ffmpeg`, and `ffprobe` on PATH)

```bash
git clone https://github.com/lanjuanAI/12GB-Realtime-Live-Avatar.git
cd 12GB-Realtime-Live-Avatar
pip install -r requirements.txt

# Clone upstream inference repos, install upstream dependencies, and fetch official weights
# (This repository contains NO third-party model weights)
python scripts/download_models.py --mode realtime --install-deps
python scripts/download_models.py --mode interactive --install-deps

# Option A: Launch the single-GPU WebUI (preview, chat reply queue & persistent RTMP controls)
python app.py

# Option B: Persistent single-FFmpeg RTMP broadcast loop from CLI
python scripts/live_stream.py --mode interactive \
  --anchor portrait.png --prebuilt-dir outputs/prebuilt --rtmp rtmp://127.0.0.1/live/lanjuan
```

Open `http://localhost:7860` in your browser to start.

---

## FAQ (Local AI Streamer, OBS & Commercial Licensing)

**How do I run an open-source local AI streamer / live avatar on a single 12GB consumer GPU?**
Clone this repository, install dependencies, and run `scripts/download_models.py` to fetch the official upstream weights (`SoulX-FlashHead-1_3B Pro` for Mode 1 real-time talking, or `MiniMax-H3` + `Wan2GP` / `mmgp` offloading for Mode 2 interactive actions). Launch `python app.py` for the local WebUI or `scripts/live_stream.py` for persistent RTMP output.

**Can it connect to OBS for 24/7 live streaming and real-time chat replies?**
Yes. Both modes pipe into a single persistent FFmpeg RTMP stream (`ContinuousRTMPSink`) compatible with OBS, Twitch, YouTube Live, TikTok, Bilibili, and Douyin. Mode 2 keeps `WanGPSession` resident in standby and anchors every clip to the same start/end portrait (`SE` mode), so incoming viewer chat replies and prompted actions (singing, dancing, props) insert seamlessly without disconnecting or flashing black.

**What GPUs are supported? Can I run it on an 8GB GPU?**
A single **12GB+ NVIDIA CUDA GPU** (RTX 4070 / 4070 Ti / 5070 / 5080 / 4090 / 5090) is required. 8GB GPUs (such as RTX 4060 8GB) do not have enough VRAM; if you have no GPU or need higher framerates, use [lanjuanAI Cloud](https://pdd.lanjuan.xin/ai/#/enterprise).

**Open-source local edition vs. lanjuanAI Cloud: which should I choose?**
- Choose the **local open-source edition** for personal learning, academic research, or non-profit testing on your own 12GB+ GPU.
- Choose [**lanjuanAI Cloud**](https://pdd.lanjuan.xin/ai/#/enterprise) (from **¥3.98/hour**, zero GPU needed) for **legal commercial live streaming**, watermark-free branding, and multi-GPU **720P 48fps / 1080P 60fps** ultra-smooth real-time interaction.

---

## Watermark & License (Source-Available · Non-Commercial Only)

Every output frame carries a `"懒卷AI"` brand watermark and an `"AI生成"` (AI-generated) compliance label — removing or obscuring either is strictly prohibited.

This repository is governed by the [**lanjuanAI Non-Commercial License**](LICENSE):
- ✅ Free for personal learning, academic research, and non-profit evaluation.
- ✅ Modifications and derivative works allowed (must remain non-commercial and keep attribution).
- ❌ **All commercial use is strictly prohibited** without prior written authorization from Guangzhou Lanjuan Trading Co., Ltd. (commercial live streaming, e-commerce selling, monetization, hosted SaaS/API, selling packaged bundles/deployment services, or removing the brand watermark).
- 💼 For legal commercial live streaming, white-labeling, or on-premise deployment, use [**lanjuanAI Cloud**](https://pdd.lanjuan.xin/ai/#/enterprise) or contact `1361705661@qq.com`.

Upstream models and libraries are governed by their own licenses — see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and `third_party_licenses/`.

---

## Contact

- Technical & Commercial Licensing / On-Premise: `1361705661@qq.com`
- Website & Cloud Studio: https://pdd.lanjuan.xin/ai/#/enterprise
- Official Bilibili Demo: https://www.bilibili.com/video/BV1FGkozSE9K

If you find this project helpful, please give us a ⭐ Star!
