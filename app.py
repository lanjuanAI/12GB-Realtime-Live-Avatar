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
from lanjuan.live import ContinuousRTMPSink, PlaylistLiveController

LOG = logging.getLogger("lanjuan.app")
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(name)s: %(message)s")

OUTPUT_DIR = REPO_ROOT / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


class AppState:
    def __init__(self, rt_cfg_path: str, h3_cfg_path: str) -> None:
        self.rt_cfg_path = rt_cfg_path
        self.h3_cfg_path = h3_cfg_path
        self.rt_engine: Any = None
        self.h3_engine: Any = None
        self.live_ctrl: PlaylistLiveController | None = None

    def get_rt_engine(self):
        if self.rt_engine is None:
            from lanjuan.engines.realtime_stream import RealtimeStreamConfig, RealtimeStreamEngine

            raw = load_yaml_config(self.rt_cfg_path)
            self.rt_engine = RealtimeStreamEngine(RealtimeStreamConfig(**raw))
        return self.rt_engine

    def get_h3_engine(self):
        if self.h3_engine is None:
            from lanjuan.engines.interactive_h3 import InteractiveH3Config, InteractiveH3Engine

            raw = load_yaml_config(self.h3_cfg_path)
            self.h3_engine = InteractiveH3Engine(InteractiveH3Config(**raw))
        return self.h3_engine

    def replace_live_controller(self, new_ctrl: PlaylistLiveController) -> PlaylistLiveController:
        """替换控制器前先安全停掉旧的后台工作线程与推流线程，防止线程泄漏。"""
        if self.live_ctrl is not None:
            self.live_ctrl.stop()
        self.live_ctrl = new_ctrl
        return self.live_ctrl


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
            with gr.Tab("模式一 · 单卡实时口播（12G 起 · 1080P 输出）"):
                gr.Markdown(
                    "基于 SoulX-FlashHead-1_3B Pro（整句编码 + 4 步防发灰 + FP8 + LightTAE），"
                    "默认双三次插值输出 1080P（可选装 NVIDIA VFX SDK 开启 AI 超分），强制烧录「懒卷AI + AI生成」水印。\n"
                    "持续推流到 OBS/RTMP 可运行命令行脚本：`python scripts/live_stream.py --mode realtime ...`"
                )
                with gr.Row():
                    with gr.Column():
                        rt_img = gr.Image(label="形象底图（建议 9:16 竖屏）", type="filepath")
                        rt_aud = gr.Audio(label="驱动语音（WAV / MP3）", type="filepath")
                        rt_cont = gr.Checkbox(label="保持跨句姿态连续（不重置首帧，自动去除 5 帧重叠）", value=False)
                        rt_btn = gr.Button("生成 1080P 口播成片（带水印）", variant="primary")
                        rt_status = gr.Textbox(label="运行状态", interactive=False)
                    with gr.Column():
                        rt_video = gr.Video(label="输出成片预览")

                def run_mode1(img_path: str | None, aud_path: str | None, keep_continuous: bool):
                    if not img_path or not aud_path:
                        return None, "请先上传形象底图和驱动语音。"
                    try:
                        t0 = time.perf_counter()
                        eng = state.get_rt_engine()
                        out_mp4 = OUTPUT_DIR / f"mode1_stream_{int(time.time())}.mp4"
                        eng.render_to_mp4(img_path, aud_path, out_mp4, reset_state=not keep_continuous)
                        return str(out_mp4), f"生成完成：{out_mp4.name}（耗时 {time.perf_counter() - t0:.2f}s）"
                    except Exception as exc:
                        LOG.exception("模式一运行失败")
                        return None, f"运行失败：{exc}"

                rt_btn.click(run_mode1, inputs=[rt_img, rt_aud, rt_cont], outputs=[rt_video, rt_status])

            # -------------------- Tab 2: 模式二 互动直播 --------------------
            with gr.Tab("模式二 · 单卡互动直播（预制 + 常驻弹幕回复 + 持续推流）"):
                gr.Markdown(
                    "基于原版 MiniMax-H3 + Wan2GP (`WanGPSession` / mmgp 低显存分级卸载) + 4 步加速；"
                    "所有片段首尾帧锁死同一锚点底图，插播不跳帧。不传外接音频时由 MiniMax-H3 原生音视频联合生成；"
                    "传入音频时按真实音轨对口型。输出强制烧录「懒卷AI + AI生成」水印。"
                )
                with gr.Row():
                    with gr.Column():
                        h3_img = gr.Image(label="锚点形象底图（首尾帧锁死防跳帧）", type="filepath")
                        h3_aud = gr.Audio(label="可选驱动语音（留空则由 H3 原生音视频联合生成）", type="filepath")
                        h3_prompt = gr.Textbox(label="动作 / 唱歌 / 弹幕回复画面提示词", value=default_prompt, lines=3)
                        if examples:
                            with gr.Row():
                                for ex in examples:
                                    b = gr.Button(f"填入示例：{ex['category']}", size="sm")
                                    b.click(lambda p=ex["prompt"]: p, outputs=h3_prompt)
                        h3_dur = gr.Slider(label="无外接音频时的默认时长（秒）", minimum=2.0, maximum=10.0, value=5.0, step=0.5)
                        with gr.Row():
                            h3_gen_btn = gr.Button("生成单条并加入预制库", variant="primary")
                            h3_resident_btn = gr.Button("启动/重启常驻弹幕监听")
                        h3_status = gr.Textbox(label="引擎与队列状态", interactive=False)
                    with gr.Column():
                        h3_video = gr.Video(label="当前播位 / 最新回复预览")
                        dm_input = gr.Textbox(label="观众弹幕 / 实时动作指令", placeholder="例如：挥手打招呼并跳一段轻快的舞")
                        with gr.Row():
                            dm_btn = gr.Button("提交到常驻弹幕队列")
                            next_btn = gr.Button("播放下一播位（优先播弹幕回复）")
                        rtmp_url = gr.Textbox(label="持续推流目标（单条常驻 FFmpeg 不断流）", value="rtmp://127.0.0.1/live/lanjuan")
                        with gr.Row():
                            rtmp_start_btn = gr.Button("开启持续 RTMP 推流")
                            rtmp_stop_btn = gr.Button("停止推流")

                def run_mode2_single(img_path: str | None, aud_path: str | None, prompt: str, dur: float):
                    if not img_path or not prompt.strip():
                        return None, "请先上传锚点底图并填写提示词。"
                    try:
                        t0 = time.perf_counter()
                        eng = state.get_h3_engine()
                        pre_dir = OUTPUT_DIR / "prebuilt"
                        pre_dir.mkdir(parents=True, exist_ok=True)
                        out_mp4 = pre_dir / f"mode2_clip_{int(time.time())}.mp4"
                        eng.generate_clip(
                            anchor_image=img_path,
                            prompt=prompt.strip(),
                            audio_path=aud_path,
                            duration_sec=dur if not aud_path else None,
                            output_mp4=out_mp4,
                        )
                        if state.live_ctrl is not None:
                            state.live_ctrl.reload_prebuilt()
                        return str(out_mp4), (
                            f"生成完成并已加入预制库：{out_mp4.name}（耗时 {time.perf_counter() - t0:.1f}s，"
                            f"量化方案 {eng.effective_quantization_config}）"
                        )
                    except Exception as exc:
                        LOG.exception("模式二生成失败")
                        return None, f"生成失败：{exc}"

                def start_resident_worker(img_path: str | None):
                    if not img_path:
                        return "请先上传锚点形象底图，再启动常驻监听。"
                    try:
                        eng = state.get_h3_engine()
                        eng.start_resident()
                        ctrl = PlaylistLiveController(
                            anchor_image=img_path,
                            prebuilt_dir=OUTPUT_DIR / "prebuilt",
                            reply_out_dir=OUTPUT_DIR / "replies",
                            generator_fn=eng.generate_clip,
                        )
                        state.replace_live_controller(ctrl)
                        ctrl.start_worker()
                        return f"常驻 WanGPSession 与弹幕线程已就绪（量化 {eng.effective_quantization_config}）：{ctrl.status()}"
                    except Exception as exc:
                        LOG.exception("启动常驻失败")
                        return f"启动常驻失败：{exc}"

                def submit_danmaku(text: str, aud_path: str | None):
                    if state.live_ctrl is None:
                        return "请先点击「启动/重启常驻弹幕监听」。"
                    if not text.strip():
                        return "弹幕或动作指令不能为空。"
                    req = state.live_ctrl.submit_request(text.strip(), audio_path=aud_path)
                    return f"已入队 [{req.request_id}]，后台常驻引擎正在生成：{state.live_ctrl.status()}"

                def pull_next_clip():
                    if state.live_ctrl is None:
                        return None, "请先点击「启动/重启常驻弹幕监听」。"
                    try:
                        kind, clip = state.live_ctrl.next_clip()
                        label = "最新弹幕/动作回复" if kind == "reply" else "预制库轮播"
                        return str(clip), f"正在播放 [{label}]：{clip.name} ｜ 队列状态：{state.live_ctrl.status()}"
                    except Exception as exc:
                        return None, f"取片失败：{exc}"

                def start_rtmp(url: str):
                    if state.live_ctrl is None:
                        return "请先点击「启动/重启常驻弹幕监听」。"
                    if not url.strip():
                        return "请填写 RTMP 推流地址或本地输出路径。"
                    try:
                        cfg = state.get_h3_engine().cfg
                        sink = ContinuousRTMPSink(url.strip(), width=cfg.output_width, height=cfg.output_height, fps=cfg.fps)
                        state.live_ctrl.start_streaming(sink)
                        return f"单条常驻推流管道已启动 -> {url.strip()} ｜ 状态：{state.live_ctrl.status()}"
                    except Exception as exc:
                        LOG.exception("启动推流失败")
                        return f"启动推流失败：{exc}"

                def stop_rtmp():
                    if state.live_ctrl is None:
                        return "当前未运行推流。"
                    state.live_ctrl.stop_streaming()
                    return f"持续推流已安全停止 ｜ 状态：{state.live_ctrl.status()}"

                h3_gen_btn.click(run_mode2_single, inputs=[h3_img, h3_aud, h3_prompt, h3_dur], outputs=[h3_video, h3_status])
                h3_resident_btn.click(start_resident_worker, inputs=[h3_img], outputs=[h3_status])
                dm_btn.click(submit_danmaku, inputs=[dm_input, h3_aud], outputs=[h3_status])
                next_btn.click(pull_next_clip, outputs=[h3_video, h3_status])
                rtmp_start_btn.click(start_rtmp, inputs=[rtmp_url], outputs=[h3_status])
                rtmp_stop_btn.click(stop_rtmp, outputs=[h3_status])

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
