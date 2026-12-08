# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""模式二 · 单卡互动直播引擎（原版 MiniMax-H3 + int8 + nvfp4 + 4步加速）。

核心开源特性：
1. 自研显存/内存分段搬运调度（StagedVRAMOffloader）：
   文字编码器（支持 Qwen3-VL 量化版）、主 DiT 模型、视频/音频 VAE 按推理阶段依次在内存与显存间搬运，
   12GB / 16GB 单卡即可完成预制素材与动作片生成。
2. 开播常驻待命（Resident Standby）：
   直播期间模型常驻内存/显存热备，收到弹幕或动作提示词后立即响应生成，无需冷重启进程。
3. 首尾锚点帧无缝衔接（SE Anchor Relay）：
   所有预制口播、弹幕回复与动作/唱歌片段均锚定同一张首尾参考帧（image_prompt_type="SE"），
   每段首尾画面与姿态自然回位，插播切换不跳帧。
4. 强制烧录「懒卷AI + AI生成」中文水印。

说明：开源社区版不包含私有提示词编码缓存，每次生成均现场独立编码提示词。
"""
from __future__ import annotations

import gc
import json
import logging
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

from ..watermark import Watermarker

LOG = logging.getLogger(__name__)


class StagedVRAMOffloader:
    """自研显存/内存分阶段搬运调度器（面向 12GB / 16GB 消费级单卡）。

    MiniMax-H3 由「文字编码器（Qwen3-VL）→ 主扩散模型（DiT + 4步 LoRA）→ 视频/音频 VAE」三段组成。
    12G/16G 显存无法同时常驻全部权重；本调度器负责在每阶段前把目标模块搬进 CUDA，
    阶段完成后立即搬回固定页 CPU 内存（pinned RAM）并释放显存碎片，确保低显存不 OOM。
    """

    def __init__(self, device: str = "cuda:0", vram_budget_gb: float = 11.0, pin_memory: bool = True) -> None:
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.vram_budget_gb = vram_budget_gb
        self.pin_memory = pin_memory
        self._modules: dict[str, Any] = {}
        self._active_name: str | None = None
        self._lock = threading.Lock()

    def register(self, name: str, module: Any) -> None:
        """注册受管模块，默认停放在 CPU 内存，不占显存。"""
        with self._lock:
            self._offload_module(module)
            self._modules[name] = module

    def _offload_module(self, module: Any) -> None:
        if hasattr(module, "to"):
            module.to("cpu")
        if self.pin_memory and hasattr(module, "parameters"):
            for param in module.parameters():
                if param.device.type == "cpu" and not param.is_pinned():
                    try:
                        param.data = param.data.pin_memory()
                    except RuntimeError:
                        break

    def _clear_cuda(self) -> None:
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()

    @contextmanager
    def activate(self, name: str):
        """上下文进入时把指定模块搬进显存，其余模块先搬回内存；退出时释放活跃显存。"""
        with self._lock:
            if name not in self._modules:
                raise KeyError(f"未注册的模型阶段: {name}")
            for other_name, other_mod in self._modules.items():
                if other_name != name:
                    self._offload_module(other_mod)
            self._clear_cuda()

            target = self._modules[name]
            t0 = time.perf_counter()
            if hasattr(target, "to"):
                target.to(self.device)
            self._active_name = name
            LOG.debug("阶段 [%s] 已搬入显存 %s (%.2fs)", name, self.device, time.perf_counter() - t0)
        try:
            yield target
        finally:
            with self._lock:
                self._offload_module(target)
                self._active_name = None
                self._clear_cuda()

    def snapshot_stats(self) -> dict[str, Any]:
        allocated_gb = torch.cuda.memory_allocated(self.device) / (1024**3) if torch.cuda.is_available() else 0.0
        reserved_gb = torch.cuda.memory_reserved(self.device) / (1024**3) if torch.cuda.is_available() else 0.0
        return {
            "active_stage": self._active_name,
            "registered_stages": list(self._modules.keys()),
            "vram_budget_gb": self.vram_budget_gb,
            "vram_allocated_gb": round(allocated_gb, 2),
            "vram_reserved_gb": round(reserved_gb, 2),
        }


@dataclass
class InteractiveH3Config:
    wangp_dir: str = "third_party/Wan2GP"
    checkpoints_dir: str = "models/minimax_h3/ckpts"
    loras_dir: str = "models/minimax_h3/loras"
    device: str = "cuda:0"
    # 12GB 推荐 memory_profile=4（激进显存/内存搬运），16GB 可用 3，24GB+ 可用 2
    memory_profile: int = 4
    vram_budget_gb: float = 11.0
    attention_mode: str = "sage2"  # sage2 | sdpa
    model_type: str = "minimax_h3_fl2va_pruned"
    quantization_config: str = "nvfp4_awq,bf16"  # 50系用 nvfp4_awq；40系可改为 int8_convrot,bf16
    transformer_quantization: str = "int8"
    text_encoder_quant: str = "qwen3vl_quantized"  # 引导使用社区量化版 Qwen3-VL
    turbo_lora: str = "minimax_h3_lightx2v_fl2v_turbo_4step_alpha8_v1.2_768p_bf16.safetensors"
    num_inference_steps: int = 4
    flow_shift: float = 6.0
    guidance_scale: float = 1.0
    audio_guidance_scale: float = 1.0
    native_width: int = 480
    native_height: int = 832
    output_width: int = 1080
    output_height: int = 1920
    fps: int = 24
    seed: int = 42
    keep_resident: bool = True  # 开播期间保持推理进程常驻待命


def probe_audio_duration(audio_path: str | Path) -> float:
    """严格按实际音频时长定片长（视频跟着声音走）。"""
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(audio_path),
        ]
    ).decode("utf-8").strip()
    return max(0.5, float(out))


def align_h3_frame_count(duration_sec: float, fps: int = 24) -> int:
    """对齐 MiniMax-H3 的 4n+1 合法帧数，确保单窗内完整覆盖音频时长。"""
    raw = max(25, int(round(duration_sec * fps)))
    aligned = ((raw - 1 + 3) // 4) * 4 + 1
    return aligned


class InteractiveH3Engine:
    """模式二单卡互动直播推理引擎（原版 H3 + int8/nvfp4 + 4步加速 + 常驻待命 + 无缝锚点）。"""

    def __init__(self, cfg: InteractiveH3Config) -> None:
        self.cfg = cfg
        self.offloader = StagedVRAMOffloader(device=cfg.device, vram_budget_gb=cfg.vram_budget_gb)
        self._watermarker = Watermarker(cfg.output_width, cfg.output_height)
        self._session: Any = None
        self._resident_lock = threading.Lock()
        self._ready = False

    @property
    def is_resident(self) -> bool:
        return self._ready and self._session is not None

    def _build_runtime_config(self) -> dict[str, Any]:
        return {
            "checkpoints_paths": [str(Path(self.cfg.checkpoints_dir).resolve())],
            "loras_root": str(Path(self.cfg.loras_dir).resolve()),
            "profile": self.cfg.memory_profile,
            "attention_mode": self.cfg.attention_mode,
            "transformer_quantization": self.cfg.transformer_quantization,
            "text_encoder_quantization": self.cfg.text_encoder_quant,
            "preload_in_VRAM": 0,  # 由内存/显存自动搬运按需加载，适配 12G / 16G 单卡
        }

    def start_resident(self) -> None:
        """启动常驻推理会话：模型热备等待预制任务或实时弹幕触发。"""
        with self._resident_lock:
            if self._ready and self._session is not None:
                return
            wangp_root = Path(self.cfg.wangp_dir).resolve()
            if not wangp_root.exists():
                raise FileNotFoundError(
                    f"未找到 Wan2GP 推理后端目录: {wangp_root}。\n"
                    "请先克隆官方 Wan2GP（https://github.com/deepbeepmeep/Wan2GP）"
                    "并运行 `python scripts/download_models.py --mode interactive`。"
                )
            if str(wangp_root) not in sys.path:
                sys.path.insert(0, str(wangp_root))

            # 以 Wan2GP 的无界面会话 API 启动，开启低显存内存搬运模式
            from shared.utils import headless as wgp_headless  # type: ignore

            cfg_file = Path(tempfile.gettempdir()) / "lanjuan_h3_wgp_config.json"
            cfg_file.write_text(json.dumps(self._build_runtime_config(), indent=2), encoding="utf-8")
            cli_args = (
                "--profile",
                str(self.cfg.memory_profile),
                "--attention",
                self.cfg.attention_mode,
                "--vae-config",
                "0",
            )
            self._session = wgp_headless.HeadlessSession(config_path=str(cfg_file), cli_args=cli_args)
            self._ready = True
            LOG.info(
                "模式二 H3 引擎已常驻就绪 (profile=%d, %dx%d -> %dx%d)。",
                self.cfg.memory_profile,
                self.cfg.native_width,
                self.cfg.native_height,
                self.cfg.output_width,
                self.cfg.output_height,
            )

    def build_generation_settings(
        self,
        *,
        anchor_image: str | Path,
        prompt: str,
        audio_path: str | Path | None = None,
        duration_sec: float | None = None,
        end_image: str | Path | None = None,
        seed: int | None = None,
    ) -> dict[str, Any]:
        """组装原版 H3 + 4步加速 + 首尾锚点无缝衔接的推理参数（每次独立编码提示词，无私有缓存）。"""
        if audio_path is not None:
            actual_sec = probe_audio_duration(audio_path)
        elif duration_sec is not None:
            actual_sec = max(1.0, float(duration_sec))
        else:
            actual_sec = 5.0

        frames = align_h3_frame_count(actual_sec, self.cfg.fps)
        start_img = str(Path(anchor_image).resolve())
        stop_img = str(Path(end_image).resolve()) if end_image is not None else start_img

        settings: dict[str, Any] = {
            "model_type": self.cfg.model_type,
            "resolution": f"{self.cfg.native_width}x{self.cfg.native_height}",
            "video_length": frames,
            # 单窗覆盖整段，防止多窗滑窗截断造成尾帧冻结
            "sliding_window_size": max(124, frames),
            "image_start": start_img,
            "image_end": stop_img,
            "image_prompt_type": "SE",  # 首尾双锚点锁死，保证插播回归首帧不跳帧
            "prompt": prompt,
            "num_inference_steps": self.cfg.num_inference_steps,
            "flow_shift": self.cfg.flow_shift,
            "guidance_scale": self.cfg.guidance_scale,
            "audio_guidance_scale": self.cfg.audio_guidance_scale,
            "activated_loras": [self.cfg.turbo_lora],
            "loras_multipliers": "1.0",
            "config": self.cfg.quantization_config,
            "seed": self.cfg.seed if seed is None else seed,
            "overrides": (
                f"memory_profile={self.cfg.memory_profile}, "
                f"compilation='disabled', "
                f"attention_mode='{self.cfg.attention_mode}', "
                f"transformer_quantization='{self.cfg.transformer_quantization}'"
            ),
        }
        if audio_path is not None:
            settings["audio_prompt_type"] = "AS"
            settings["audio_guide"] = str(Path(audio_path).resolve())
        else:
            settings["audio_prompt_type"] = ""
            settings["audio_guide"] = None
        return settings

    def _postprocess_and_watermark(
        self, raw_mp4: Path, output_mp4: Path, *, audio_override: Path | None = None
    ) -> Path:
        """常规超分至目标分辨率（最高 1080P @ 24fps）并逐帧烧录强制水印。"""
        output_mp4.parent.mkdir(parents=True, exist_ok=True)
        w, h = self.cfg.output_width, self.cfg.output_height
        dec_cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(raw_mp4),
            "-vf",
            f"fps={self.cfg.fps},scale={w}:{h}:flags=lanczos",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        audio_src = str(audio_override) if audio_override is not None else str(raw_mp4)
        enc_cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(self.cfg.fps),
            "-i",
            "pipe:0",
            "-i",
            audio_src,
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "192k",
            "-shortest",
            "-movflags",
            "+faststart",
            str(output_mp4),
        ]
        frame_bytes = w * h * 3
        dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE)
        enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE)
        assert dec.stdout is not None and enc.stdin is not None
        try:
            while True:
                buf = dec.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                frame = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3).copy()
                self._watermarker.apply(frame)
                enc.stdin.write(frame.tobytes())
        finally:
            dec.stdout.close()
            enc.stdin.close()
        dec.wait()
        if enc.wait() != 0:
            raise RuntimeError("后处理与水印烧录失败")
        return output_mp4

    def generate_clip(
        self,
        *,
        anchor_image: str | Path,
        prompt: str,
        output_mp4: str | Path,
        audio_path: str | Path | None = None,
        duration_sec: float | None = None,
        seed: int | None = None,
        on_progress: Callable[[str], None] | None = None,
    ) -> Path:
        """生成单条首尾无缝衔接的互动/口播/动作/唱歌视频并自动烧录水印。"""
        if not self.is_resident:
            self.start_resident()

        settings = self.build_generation_settings(
            anchor_image=anchor_image,
            prompt=prompt,
            audio_path=audio_path,
            duration_sec=duration_sec,
            seed=seed,
        )
        with self._resident_lock:
            if on_progress:
                on_progress("模型推理中（显存/内存自动搬运）...")
            with tempfile.TemporaryDirectory(prefix="lanjuan_h3_") as tmp_dir:
                raw_path = Path(tmp_dir) / "raw_h3.mp4"
                result = self._session.generate(settings=settings, output_path=str(raw_path))
                generated = Path(result["video_path"]) if isinstance(result, dict) and "video_path" in result else raw_path
                if not generated.is_file():
                    raise RuntimeError(f"H3 未产出有效视频文件: {generated}")
                if on_progress:
                    on_progress("超分至目标分辨率并烧录懒卷AI水印...")
                return self._postprocess_and_watermark(
                    generated,
                    Path(output_mp4).resolve(),
                    audio_override=Path(audio_path).resolve() if audio_path else None,
                )

    def batch_prebuild(self, anchor_image: str | Path, items: list[dict[str, Any]], out_dir: str | Path) -> list[Path]:
        """开播前批量预制口播、日常回复、跳舞、唱歌素材库（全部锚定同一首尾帧）。"""
        target_dir = Path(out_dir).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        outputs: list[Path] = []
        for idx, item in enumerate(items, start=1):
            clip_id = item.get("id") or f"clip_{idx:03d}"
            out_file = target_dir / f"{clip_id}.mp4"
            LOG.info("预制素材 [%d/%d] %s ...", idx, len(items), clip_id)
            outputs.append(
                self.generate_clip(
                    anchor_image=anchor_image,
                    prompt=item["prompt"],
                    audio_path=item.get("audio"),
                    duration_sec=item.get("duration"),
                    output_mp4=out_file,
                    seed=item.get("seed"),
                )
            )
        return outputs

    def close(self) -> None:
        with self._resident_lock:
            if self._session is not None and hasattr(self._session, "close"):
                self._session.close()
            self._session = None
            self._ready = False
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
