<p align="center">
  <img src="assets/banner.png" alt="懒卷AI 单卡互动直播" width="100%">
</p>

<h1 align="center">家用电脑也能开的开源 AI 直播：12G / 16G 单卡本地部署 · 实时直播 · 弹幕互动</h1>

<p align="center">
  <b>不用多卡服务器，不用租云机房｜普通游戏显卡本地部署的开源 AI 直播与虚拟主播引擎</b><br>
  单卡实时口播 · 实时流式输出 · 实时弹幕互动 · 跳舞唱歌等任意动作 · OBS 推流 7×24 小时无缝衔接｜by 懒卷AI (lanjuanAI)<br>
  <sub>Open-Source Local AI Streamer, Live Avatar &amp; Digital Human on a single 12GB / 16GB consumer GPU (SoulX-FlashHead &amp; MiniMax-H3).</sub>
</p>

<p align="center">
  <a href="https://pdd.lanjuan.xin/ai/#/enterprise"><img src="https://img.shields.io/badge/官网-懒卷AI-ff6a00?style=flat" alt="官网"></a>
  <a href="https://pdd.lanjuan.xin/ai/#/enterprise"><img src="https://img.shields.io/badge/免显卡云端体验-¥3.98%2F小时起-2ea44f?style=flat" alt="云端体验"></a>
  <a href="https://www.bilibili.com/video/BV1FGkozSE9K"><img src="https://img.shields.io/badge/B站演示-1分钟三档同屏对比-fb7299?style=flat&logo=bilibili&logoColor=white" alt="B站演示"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-非商业许可（禁商用）-red?style=flat" alt="License"></a>
</p>

<p align="center"><b>简体中文</b> | <a href="README_EN.md">English (Full Documentation)</a></p>

---

## 先看效果：三档同屏对比（同一个形象、同一段配音、同步播放）

<p align="center">
  <img src="assets/tier_compare_preview.gif" alt="三档同屏对比" width="100%">
</p>

<p align="center">
  左：一档 540P 纯口播 · 中：二档 720P 48fps 高清互动 · 右：三档 1080P 60fps 旗舰<br>
  ▶ <a href="https://www.bilibili.com/video/BV1FGkozSE9K">B站高清直看（1 分钟带声完整版）</a>　·　<a href="assets/tier_compare_full_with_audio.mp4">仓库内直下 MP4</a>
</p>

### 真实开播录屏：唱歌 + 弹幕互动

<p align="center">
  <img src="assets/live_demo_preview.gif" alt="真实开播录屏：唱歌与弹幕互动" width="45%">
</p>

<p align="center">
  抖音直播间真实录屏（懒卷AI 云端三档，¥19.98/小时）：观众发弹幕点歌、扔鸡蛋，形象实时接话、唱歌<br>
  ▶ <a href="assets/live_demo_cloud_tier3.mp4">看带声完整版（18 秒）</a>
</p>

---

## 为什么选懒卷AI

- 🖥️ **一张家用显卡就能开播**：12G、16G 显卡单卡就能跑，不用多卡服务器，不用租机房；
- ⚡ **单卡实时流式输出**：模式一支持帧级流式产出与连续推流，画面跟着声音实时开口，跨句自动去重叠不回跳；
- 🎬 **每一帧无缝衔接**：模式二锚定同一首尾底图（SE 锚点）并配单条常驻 FFmpeg 不断流管道，口播、回复、动作之间不跳帧、不断流；
- 💬 **弹幕常驻实时响应**：模式二基于 `WanGPSession` 常驻热备，收到弹幕立刻排队生成回复，生成完自动排入下一播位无缝插播；
- 💃 **任意动作实时生成**：跳舞、唱歌、吃东西、扔鸡蛋、倒水……一句提示词就能生成，短暂延迟后无缝插播进直播；
- 🧠 **12G 小显存跑大模型**：对接 Wan2GP / mmgp 分级显存卸载（按需在内存与显卡间搬运）+ 量化版 Qwen3-VL，RTX 50 系自动用 NVFP4、RTX 40 系 / 12G 自动用 GGUF 量化；
- 📺 **真实直播间验证**：同一套技术已经在抖音直播间连续开播，上面就是真实录屏。

## 这是什么

**懒卷AI 单卡互动直播**是一套非商业开源直播框架：给一张形象图和一段声音（或提示词），就能生成会开口说话、会做动作的直播画面，并通过单条常驻 FFmpeg 管道持续推流到 OBS / RTMP 直播间。

**不需要多卡集群，家里一张显卡就能开播。** 提供两种模式，按你的需求和显卡任选其一：

### 模式一 · 实时口播

- **实时流式输出**：帧级流式生成，形象跟着声音实时开口，整句编码精准对口型、4 步防发灰；
- **跨句无缝衔接**：连续多句保持姿态连贯，自动裁掉 5 帧重叠缓冲，不回跳；
- **持续推流脚本**：配套 `scripts/live_stream.py --mode realtime`，监听音频队列持续不断流推往 RTMP；
- 适合 7×24 小时口播、带货讲解、知识直播；
- 显卡：**单卡 12GB 起**（RTX 40 / 50 系原生 FP8 加速），输出最高 **1080P**（默认双三次插值，可选装 NVIDIA VFX SDK 开启 AI 超分）。

### 模式二 · 互动直播（预制素材 + 实时动作 + 弹幕回复）

- **开播前预制**：提前批量生成口播内容、日常回复、动作片和唱歌片，建好自己的素材库；
- **小显存也能跑**：基于 Wan2GP（`shared.api.WanGPSession`）与 `mmgp` 低显存分级卸载，按需在内存与显卡间搬运模型，并按显卡架构自动选用量化版文字模型（50 系用 `nvfp4_awq`，40 系 / 12G 自动回退 `gguf_q2_k` / `gguf_q4_k_m`）；
- **开播不断流轮播**：单条常驻 FFmpeg 推流管道循环播放素材库，切段不黑屏、不重连；
- **弹幕实时回复**：开播期间 `WanGPSession` 常驻热备，收到弹幕立刻生成回复，完成后自动插入下一播位；
- **每一帧无缝衔接**：所有预制片、回复片与动作片均锁定同一首尾锚点底图，插播切换自然回位不跳帧；
- **任意动作实时生成**：跳舞、吃东西、扔鸡蛋、倒水、唱歌……输入一段动作提示词就能生成（支持不传外接音频由 H3 原生音视频联合生成，或传音频对口型），短暂延迟后无缝插播进直播；
- **清晰度自选**：按显卡配置选择原生分辨率，显卡越好越清晰；
- 显卡：**单卡 12GB 起**。

### 两种模式怎么选

| | 模式一 · 实时口播 | 模式二 · 互动直播 |
|---|---|---|
| 画面生成 | 实时流式，边生成边播 | 预制素材轮播 + 实时生成动作和回复 |
| 动作 / 唱歌 | 自然微表情 | ✅ 跳舞、唱歌、吃东西等任意动作实时生成 |
| 弹幕回复 | ✅ 实时，接到下一句 | ✅ 实时生成，无缝插播 |
| 显卡 | 12GB 起 | 12GB 起 |
| 基座 | SoulX-FlashHead | MiniMax-H3（量化 + 加速） |

> 想要**更高清、更丝滑（48 / 60 帧）、动作反应更快**？用下方的懒卷AI 云端，多卡集群加速，开箱即播。

### 显卡参考

| 显卡 | 模式一 · 实时口播 | 模式二 · 互动直播 |
|---|---|---|
| RTX 5090 / 5090 D 32GB | ✅ 实时 | ✅ 576×1024，8 秒片约 41 秒（实测） |
| RTX 4090 24GB | ✅ 实时（每分钟出约 80 秒视频，实测） | ✅ 可跑 |
| RTX 5080 16GB | ✅ 实时（每分钟出约 65 秒视频，实测） | ✅ 480×832，5 秒片约 40 秒（实测） |
| 12GB 显卡（4070 / 4070 Ti / 5070 等） | ✅ 可跑 | ✅ 可跑（使用量化文字模型，模型逐个加载） |

> 模式一“每分钟出多少秒视频”≥ 60 即可实时直播。
> 模式二：能跑 MiniMax-H3 的显卡都能用，显存不够时自动在内存和显卡之间调度模型。

---

## 不想买显卡、不想配环境？用懒卷AI 云端

框架里内置了 **懒卷AI 云端** 接口，界面上点一下就能切过去，**0 显卡、开箱即播**：

| 档位 | 画质 | 能力 | 价格 |
|---|---|---|---|
| **一档 · 纯口播** | 540P 清晰 | 实时口播、精准对口型 | **¥3.98 / 小时** |
| **二档 · 高清互动** | 720P **48fps** | **实时**动作、跳舞、唱歌、吃播道具、手举商品、换装 + 实时回弹幕 | **¥9.98 / 小时** |
| **三档 · 旗舰超清** | 1080P **60fps** | 二档全部能力 + 发丝级细节与更大动作幅度 | **¥19.98 / 小时** |

👉 [**打开懒卷AI 创作中心，网页上直接体验**](https://pdd.lanjuan.xin/ai/#/enterprise)

### 自己买卡，还是用云端？

| | 自己买卡 | 懒卷AI 云端 |
|---|---|---|
| 前期投入 | 一张 RTX 4090 一万多元，RTX 5090 两万左右 | **0 元**，按小时付费 |
| 一档口播 | — | ¥3.98/小时：一万三千元够开播 **3000 多小时** |
| 二档高清互动 | 单卡跑不出 720P 48 帧实时互动 | ¥9.98/小时，多卡集群实时出片 |
| 电费、散热、维护 | 自己承担 | 不用管 |
| 环境配置 | 自己装驱动、装依赖、下几十 GB 模型 | 打开网页就能播 |

**算下来，大多数直播间用云端更划算。** 想先试试效果？👉 [打开懒卷AI 创作中心](https://pdd.lanjuan.xin/ai/#/enterprise)
一句话区别：**开源版让你用一张显卡在家开播；云端版用多卡集群把清晰度、帧率和反应速度全部拉满。**

---

## 常见问题（家用电脑部署 · OBS 推流 · 选型参考）

**普通家用电脑 / 低配置显卡怎么开开源 AI 直播（本地部署）？**
只要有一张 12GB 或 16GB 显存的 NVIDIA 家用显卡（如 RTX 4070 / 4070 Ti / 5070 / 5080 / 4090 / 5090），按下方[快速开始](#快速开始)拉取代码并下载上游官方权重即可在本地一键启动 WebUI，无需多卡服务器或云机房。模式一适合实时口播，模式二适合带动作、唱歌与实时弹幕回复的互动直播。

**如何解决传统录播 / 无人直播无互动问题？能不能边做动作边实时回弹幕？**
可以。传统录播或纯循环无人直播最大的问题是画面僵硬、无法响应观众。本项目的模式二采用 `WanGPSession` 常驻热备 + 首尾帧锚点锁死（SE 锚点）+ 单条常驻 FFmpeg 不断流管道：平时无缝轮播预制内容，收到观众弹幕或点歌/动作指令后立即在后台实时生成回复与动作片段，并无缝插播进下一播位，切段不黑屏、不跳帧。如果需要更低延迟和 48/60 帧丝滑互动，可直接使用 [懒卷AI 云端](https://pdd.lanjuan.xin/ai/#/enterprise) 二档（¥9.98/小时）。

**怎么用 OBS 推流到抖音、快手、视频号、B站做虚拟主播或 7×24 小时开播？**
内置的 `ContinuousRTMPSink` 支持单条常驻 FFmpeg 推流，直接输出标准 RTMP 流或本地画布，配合 OBS 即可接入抖音、快手、视频号、B站等主流平台，适合作为本地虚拟主播或 7×24 小时无人值守直播方案（开播前请务必遵守对应平台规则，完成 AI 虚拟形象声明与合规标识）。

**我的显卡能跑吗？需要买多卡服务器吗？**
不需要多卡服务器，开源版专为单张消费级显卡设计。具体对照上方[显卡参考](#显卡参考)：**12GB 显存起步**；8GB 显存的显卡（如 RTX 4060 8G）显存不足，建议改用云端版。

**个人开源本地部署 vs 懒卷AI 云端版，应该怎么选？**
- **个人学习 / 技术折腾 / 非盈利测试**且手里已有 12G+ 显卡：直接用本开源仓免费本地部署（须遵守非商业许可并保留水印）。
- **商业直播带货 / 0 显卡开播 / 需要 720P 48fps 或 1080P 60fps 实时互动 / 需要去水印与合法商用授权**：直接用 [懒卷AI 云端](https://pdd.lanjuan.xin/ai/#/enterprise)，一档纯口播 **¥3.98/小时**起，打开网页就能播，自带完整商用授权。

---

## 快速开始

### 环境准备
- Python 3.10+、对应本机 CUDA 版本的 PyTorch（如 `pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128`）
- 系统级 **Git** 与 **FFmpeg**（确保 `git`、`ffmpeg`、`ffprobe` 已加入系统 PATH）

```bash
git clone https://github.com/lanjuanAI/12GB-Realtime-Live-Avatar.git
cd 12GB-Realtime-Live-Avatar
pip install -r requirements.txt

# 克隆上游推理仓库、安装上游依赖并拉取官方权重（本仓库不含任何模型权重）
python scripts/download_models.py --mode realtime --install-deps     # 模式一 · 实时口播
python scripts/download_models.py --mode interactive --install-deps  # 模式二 · 互动直播

# 方式 A：启动单机 WebUI（含实时预览、弹幕队列消费与 RTMP 持续推流控制）
python app.py

# 方式 B：命令行单条常驻 FFmpeg 持续推流（支持终端实时输入弹幕/动作无缝插播）
python scripts/live_stream.py --mode interactive \
  --anchor portrait.png --prebuilt-dir outputs/prebuilt --rtmp rtmp://127.0.0.1/live/lanjuan
```

浏览器打开 `http://localhost:7860`，上传形象图和音频即可开始。

---

## 水印说明

所有输出画面右下角会烧录 **“懒卷AI”** 水印和 **“AI生成”** 标识：

- “AI生成”标识是法律要求（《人工智能生成合成内容标识办法》），**任何情况下都不能去除**；
- “懒卷AI”品牌水印受非商业许可协议保护。需要商用、去水印或换成自己的品牌，请直接使用 [懒卷AI 云端](https://pdd.lanjuan.xin/ai/#/enterprise) 或[联系我们](#联系我们)获取商业授权。

---

## 许可协议（仅限学习研究 · 禁止商用）

本项目采用 [**懒卷AI 非商业许可协议**](LICENSE)：

- ✅ 个人学习、学术研究、非盈利技术测试免费使用；
- ✅ 允许修改、二次开发（衍生作品同样仅限非商业用途）；
- 📌 对外展示或分发时，界面须显著标注“懒卷AI / Powered by lanjuanAI”；
- ❌ **严禁一切商业用途**（包括但不限于商业直播带货、打赏/引流变现、对外托管 SaaS/API、淘宝/闲鱼打包售卖整合包、收费代部署）；
- ❌ 严禁去除“AI生成”标识，严禁未经授权去除“懒卷AI”品牌水印；
- 💼 **需要合法商用开播？** 直接使用 [**懒卷AI 云端**](https://pdd.lanjuan.xin/ai/#/enterprise)（¥3.98 / 小时起，自带完整商用授权），或[联系我们](#联系我们)购买商业授权 / 私有化部署。

第三方模型的使用以其各自协议为准，见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 在线体验

不用装环境，打开 [懒卷AI 创作中心](https://pdd.lanjuan.xin/ai/#/enterprise) 就能直接在网页上体验三档效果。

## 联系我们

- 技术交流：1361705661@qq.com
- 商业授权 / 私有化部署 / 代理合作：1361705661@qq.com
- 官网：https://pdd.lanjuan.xin/ai/#/enterprise
- B站官方演示：[懒卷AI（三档对比视频）](https://www.bilibili.com/video/BV1FGkozSE9K)

## 路线图

- [x] 模式一：单卡实时口播
- [x] 模式二：单卡互动直播（实时动作 / 唱歌 / 弹幕回复）
- [ ] 更多显卡实测与低显存优化
- [ ] 更多动作与唱歌模板
- [ ] OBS / 抖音 / 快手推流插件

如果这个项目对你有帮助，请点个 ⭐ Star，这是我们持续更新的最大动力。

<p align="center"><sub>本项目输出内容均为 AI 生成，请遵守所在地法律法规，不得用于冒充他人、虚假宣传等违法用途。</sub></p>
