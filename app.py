#!/usr/bin/env python3
# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""懒卷AI · 单张 12G / 16G 显卡实时直播引擎 WebUI 启动入口。

用法：
  python app.py
  python app.py --host 0.0.0.0 --port 7860
"""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

from lanjuan import __brand__, __version__, __website__
from lanjuan.cloud import CLOUD_URL, get_cloud_summary_markdown
from lanjuan.config import REPO_ROOT, load_yaml_config
from lanjuan.engines import InteractiveH3Config, InteractiveH3Engine, RealtimeStreamConfig, RealtimeStreamEngine
from lanjuan.live import PlaylistLiveController

LOG = logging.getLogger("lanjuan.app")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

OUTPUT_DIR = REPO_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class AppState:
    def __init__(self, rt_cfg_path: str, h3_cfg_path: str) -> None:
        self.rt_cfg_path = rt_cfg_path
        self.h3_cfg_path = h3_cfg_path
        self.rt_engine: RealtimeStreamEngine | None = None
        self.h3_engine: InteractiveH3Engine | None = None
        self.live_ctrl: PlaylistLiveController | None = None

    def get_rt_engine(self) -> RealtimeStreamEngine:
        if self.rt_engine is None:
            raw = load_yaml_config(self.rt_cfg_path)
            self.rt_engine = RealtimeStreamEngine(RealtimeStreamConfig(**raw))
        return self.rt_engine

    def get_h3_engine(self) -> InteractiveH3Engine:
        if self.h3_engine is None:
            raw = load_yaml_config(self.h3_cfg_path)
            self.h3_engine = InteractiveH3Engine(InteractiveH3Config(**raw))
        return self.h3_engine


def _load_example_prompts() -> list[dict[str, Any]]:
    p = REPO_ROOT / "configs" / "prompts_example.json"
    if not p.is_file():
        return []
    return json.loads(p.read_text(encoding="utf-8")).get("examples", [])


def build_ui(state: AppState):
    import gradio as gr

    examples = _load_example_prompts()
    default_prompt = examples[0]["prompt"] if examples else "A host speaks naturally to the camera."

    with gr.Blocks(title=f"{__brand__} · 单卡 12G 实时直播引擎 v{__version__}") as demo:
        gr.Markdown(
            f"# {__brand__} · 12G / 16G 单卡实时直播引擎（开源非商业版 v{__version__}）\n"
            f"**Powered by 懒卷AI (lanjuanAI)** ｜ 仅限个人学习与研究，严禁未经授权商用 ｜ "
            f"[👉 0 显卡合法商用：懒卷AI 云端 ¥3.98/小时起]({CLOUD_URL})"
        )

        with gr.Tabs():
            # -------------------- Tab 1: 模式一 实时口播 --------------------
            with gr.Tab("模式一 · 单卡实时口播（12G 起 · 1080P 流式输出）"):
                gr.Markdown(
                    "基于 SoulX-FlashHead-1_3B Pro（整句编码 + 4步防发灰 + FP8 + LightTAE），输出强制烧录「懒卷AI + AI生成」水印。"
                )
                with gr.Row():
                    with gr.Column():
                        rt_img = gr.Image(label="形象底图（建议 9:16 竖屏）", type="filepath")
                        rt_aud = gr.Audio(label="驱动语音（WAV / MP3）", type="filepath")
                        rt_btn = gr.Button("开始流式生成（1080P 带水印）", variant="primary")
                        rt_status = gr.Textbox(label="运行状态", interactive=False)
                    with gr.Column():
                        rt_video = gr.Video(label="输出成片预览")

                def run_mode1(img_path: str | None, aud_path: str | None):
                    if not img_path or not aud_path:
                        return None, "请先上传形象底图和驱动语音。"
                    try:
                        t0 = time.perf_counter()
                        eng = state.get_rt_engine()
                        out_mp4 = OUTPUT_DIR / f"mode1_stream_{int(time.time())}.mp4"
                        eng.render_to_mp4(img_path, aud_path, out_mp4)
                        return str(out_mp4), f"生成完成：{out_mp4.name}（总耗时 {time.perf_counter() - t0:.2f}s）"
                    except Exception as exc:
                        LOG.exception("模式一运行失败")
                        return None, f"运行失败：{exc}"

                rt_btn.click(run_mode1, inputs=[rt_img, rt_aud], outputs=[rt_video, rt_status])

            # -------------------- Tab 2: 模式二 互动直播 --------------------
            with gr.Tab("模式二 · 单卡互动直播（预制 + 常驻弹幕回复 + 任意动作）"):
                gr.Markdown(
                    "基于原版 MiniMax-H3 + int8 / nvfp4 + 4步加速 + 自研显存/内存搬运调度；"
                    "所有片段锚定同一首尾帧，插播每一帧无缝衔接。输出强制烧录「懒卷AI + AI生成」水印。"
                )
                with gr.Row():
                    with gr.Column():
                        h3_img = gr.Image(label="锚点形象底图（首尾帧锁死防跳帧）", type="filepath")
                        h3_aud = gr.Audio(label="可选驱动语音（留空则按下方时长生成动作/口播）", type="filepath")
                        h3_prompt = gr.Textbox(label="动作 / 唱歌 / 弹幕回复画面提示词", value=default_prompt, lines=3)
                        if examples:
                            with gr.Row():
                                for ex in examples:
                                    b = gr.Button(f"填入示例：{ex['category']}", size="sm")
                                    b.click(lambda p=ex["prompt"]: p, outputs=h3_prompt)
                        h3_dur = gr.Slider(label="无外接音频时的默认时长（秒）", minimum=2.0, maximum=10.0, value=5.0, step=0.5)
                        with gr.Row():
                            h3_gen_btn = gr.Button("生成单条互动/动作片", variant="primary")
                            h3_resident_btn = gr.Button("启动常驻弹幕监听")
                        h3_status = gr.Textbox(label="引擎与队列状态", interactive=False)
                    with gr.Column():
                        h3_video = gr.Video(label="最新生成片段预览")
                        dm_input = gr.Textbox(label="模拟观众弹幕 / 实时动作指令", placeholder="例如：跳一段轻快的舞，挥手打招呼")
                        dm_btn = gr.Button("提交到常驻弹幕队列")

                def run_mode2_single(img_path: str | None, aud_path: str | None, prompt: str, dur: float):
                    if not img_path or not prompt.strip():
                        return None, "请先上传锚点底图并填写提示词。"
                    try:
                        t0 = time.perf_counter()
                        eng = state.get_h3_engine()
                        out_mp4 = OUTPUT_DIR / f"mode2_clip_{int(time.time())}.mp4"
                        eng.generate_clip(
                            anchor_image=img_path,
                            prompt=prompt.strip(),
                            audio_path=aud_path,
                            duration_sec=dur if not aud_path else None,
                            output_mp4=out_mp4,
                        )
                        return str(out_mp4), f"生成完成：{out_mp4.name}（耗时 {time.perf_counter() - t0:.1f}s）"
                    except Exception as exc:
                        LOG.exception("模式二生成失败")
                        return None, f"生成失败：{exc}"

                def start_resident_worker(img_path: str | None):
                    if not img_path:
                        return "请先上传锚点形象底图，再启动常驻监听。"
                    try:
                        eng = state.get_h3_engine()
                        eng.start_resident()
                        state.live_ctrl = PlaylistLiveController(
                            anchor_image=img_path,
                            prebuilt_dir=OUTPUT_DIR / "prebuilt",
                            reply_out_dir=OUTPUT_DIR / "replies",
                            generator_fn=eng.generate_clip,
                        )
                        state.live_ctrl.start_worker()
                        return f"常驻模型与弹幕工作线程已就绪：{state.live_ctrl.status()}"
                    except Exception as exc:
                        LOG.exception("启动常驻失败")
                        return f"启动常驻失败：{exc}"

                def submit_danmaku(text: str):
                    if state.live_ctrl is None:
                        return "请先点击「启动常驻弹幕监听」。"
                    if not text.strip():
                        return "弹幕或动作指令不能为空。"
                    req = state.live_ctrl.submit_request(text.strip())
                    return f"已入队 [{req.request_id}]，后台常驻引擎正在生成：{state.live_ctrl.status()}"

                h3_gen_btn.click(run_mode2_single, inputs=[h3_img, h3_aud, h3_prompt, h3_dur], outputs=[h3_video, h3_status])
                h3_resident_btn.click(start_resident_worker, inputs=[h3_img], outputs=[h3_status])
                dm_btn.click(submit_danmaku, inputs=[dm_input], outputs=[h3_status])

            # -------------------- Tab 3: 懒卷AI 云端商用入口 --------------------
            with gr.Tab("懒卷AI 云端开播（0 显卡 · 商用推荐 · ¥3.98 起）"):
                gr.Markdown(get_cloud_summary_markdown())

        gr.Markdown(
            f"---\n<sub>Powered by **{__brand__} (lanjuanAI)** · 官网：[{__website__}]({__website__}) · "
            "本开源仓库遵循《懒卷AI 非商业许可协议》，禁止用于任何未经授权的商业用途。</sub>"
        )
    return demo


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{__brand__} 单卡 12G 实时直播引擎 WebUI")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址")
    parser.add_argument("--port", type=int, default=7860, help="监听端口")
    parser.add_argument("--realtime-config", default="configs/realtime_stream.yaml", help="模式一配置文件")
    parser.add_argument("--interactive-config", default="configs/interactive_h3_12gb.yaml", help="模式二配置文件")
    parser.add_argument("--share", action="store_true", help="是否开启 Gradio 临时分享链接")
    args = parser.parse_args()

    state = AppState(args.realtime_config, args.interactive_config)
    demo = build_ui(state)
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
