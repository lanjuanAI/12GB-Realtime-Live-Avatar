#!/usr/bin/env python3
# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""懒卷AI 单卡持续推流与终端弹幕交互脚本（单条常驻 FFmpeg 不断流管道）。

用法示例：
  # 模式二：轮播预制素材库 + 终端实时输入弹幕/动作指令 + 持续推流至 OBS / RTMP
  python scripts/live_stream.py --mode interactive \\
      --anchor path/to/portrait.png \\
      --prebuilt-dir outputs/prebuilt \\
      --rtmp rtmp://127.0.0.1/live/lanjuan

  # 模式一：监听音频目录，按音频文件实时流式生成并不断流推往 RTMP
  python scripts/live_stream.py --mode realtime \\
      --anchor path/to/portrait.png \\
      --audio-dir outputs/audio_queue \\
      --rtmp rtmp://127.0.0.1/live/lanjuan
"""
from __future__ import annotations

import argparse
import logging
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from lanjuan.config import load_yaml_config
from lanjuan.live import ContinuousRTMPSink, PlaylistLiveController

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")
LOG = logging.getLogger("lanjuan.live_stream")


def run_interactive_live(args: argparse.Namespace) -> int:
    from lanjuan.engines.interactive_h3 import InteractiveH3Config, InteractiveH3Engine

    cfg = InteractiveH3Config(**load_yaml_config(args.config or "configs/interactive_h3_12gb.yaml"))
    eng = InteractiveH3Engine(cfg)
    eng.start_resident()

    ctrl = PlaylistLiveController(
        anchor_image=args.anchor,
        prebuilt_dir=args.prebuilt_dir,
        reply_out_dir=args.reply_dir,
        generator_fn=eng.generate_clip,
    )
    sink = ContinuousRTMPSink(args.rtmp, width=cfg.output_width, height=cfg.output_height, fps=cfg.fps)
    ctrl.start_worker()
    ctrl.start_streaming(sink)

    print("持续推流已启动！在下方输入弹幕或动作提示词回车即可无缝插播，输入 `quit` 退出：", flush=True)
    try:
        for line in sys.stdin:
            text = line.strip()
            if not text:
                continue
            if text.lower() in {"quit", "exit", "q"}:
                break
            req = ctrl.submit_request(text)
            print(f"  -> 已入队 [{req.request_id}]，当前状态: {ctrl.status()}", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        ctrl.stop()
        eng.close()
    return 0


def run_realtime_live(args: argparse.Namespace) -> int:
    from lanjuan.engines.realtime_stream import RealtimeStreamConfig, RealtimeStreamEngine

    cfg = RealtimeStreamConfig(**load_yaml_config(args.config or "configs/realtime_stream.yaml"))
    eng = RealtimeStreamEngine(cfg)
    eng.load()
    eng.set_portrait(args.anchor)

    audio_dir = Path(args.audio_dir).resolve()
    audio_dir.mkdir(parents=True, exist_ok=True)
    sink = ContinuousRTMPSink(args.rtmp, width=cfg.output_width, height=cfg.output_height, fps=cfg.fps)
    sink.start()
    seen: set[Path] = set()

    print(f"模式一实时流式推流已启动！向目录 `{audio_dir}` 放入 .wav/.mp3 即可连续无缝播报（Ctrl+C 退出）：", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="lanjuan_rt_") as tmp_dir:
            while True:
                pending = sorted(
                    p for p in audio_dir.iterdir() if p.suffix.lower() in {".wav", ".mp3", ".m4a"} and p not in seen
                )
                if not pending:
                    time.sleep(0.3)
                    continue
                for audio_file in pending:
                    seen.add(audio_file)
                    clip = Path(tmp_dir) / f"{audio_file.stem}.mp4"
                    # reset_state=False 保持跨句姿态连续并自动裁掉 5 帧重叠
                    eng.render_to_mp4(args.anchor, audio_file, clip, reset_state=False)
                    sink.feed_clip(clip)
    except KeyboardInterrupt:
        pass
    finally:
        sink.close()
        eng.close()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="懒卷AI 单条常驻 FFmpeg 持续推流脚本")
    parser.add_argument("--mode", choices=("realtime", "interactive"), required=True, help="推流模式")
    parser.add_argument("--anchor", required=True, help="形象底图路径（9:16 竖屏 PNG/JPG）")
    parser.add_argument("--rtmp", required=True, help="推流目标（rtmp://... 或本地输出 .flv/.mp4 路径）")
    parser.add_argument("--config", default="", help="可选覆盖 YAML 配置路径")
    parser.add_argument("--prebuilt-dir", default="outputs/prebuilt", help="模式二预制素材库目录")
    parser.add_argument("--reply-dir", default="outputs/replies", help="模式二回复成片输出目录")
    parser.add_argument("--audio-dir", default="outputs/audio_queue", help="模式一监听音频目录")
    args = parser.parse_args()

    if args.mode == "interactive":
        return run_interactive_live(args)
    return run_realtime_live(args)


if __name__ == "__main__":
    raise SystemExit(main())
