# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""模式二 · 单卡互动直播引擎（基于原版 MiniMax-H3 + Wan2GP / mmgp 分级卸载 + 4 步加速）。

核心开源特性：
1. 真实对接上游 Wan2GP 官方 Python API（`shared.api.WanGPSession`），
   开启 mmgp 低显存分级卸载（`--profile 4`）与量化版 Qwen3-VL 文字模型，
   按显卡架构自动选择最优量化格式（RTX 50 系选 `nvfp4_awq,bf16`，RTX 40 系及 12G 显存自动回退 `gguf_q2_k,bf16` / `gguf_q4_k_m,bf16`）；
2. 开播期间保持 `WanGPSession` 常驻热备，收到弹幕或动作提示词立即调用 `run_task` 生成；
3. 首尾锚点帧无缝衔接（`image_prompt_type="SE"`）：每段首尾帧锁死同一底图，插播切换不跳帧；
4. 强制烧录「懒卷AI + AI生成」中文水印。

说明：开源非商业版不包含私有提示词编码缓存，每次生成均现场独立编码提示词。
"""
from __future__ import annotations

import gc
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..config import resolve_repo_path
from ..watermark import Watermarker

LOG = logging.getLogger(__name__)


def _try_import_torch():
    try:
        import torch

        return torch
    except ImportError:
        return None


def select_quantization_config(device: str = "cuda:0", requested: str = "auto") -> str:
    """按显卡算力与显存自动选择上游 Wan2GP 合法的 MiniMax-H3 文字模型量化配置。

    - 用户显式指定（非 auto）时直接沿用；
    - RTX 50 系 Blackwell (SM >= 100)：使用 `nvfp4_awq,bf16`；
    - 12GB 及以下显卡：使用 `gguf_q2_k,bf16`（约 8GB 极低占用）；
    - RTX 40 系 16GB+ 等：使用 `gguf_q4_k_m,bf16`。
    """
    if requested and requested.lower() != "auto":
        return requested
    torch = _try_import_torch()
    if torch is None or not torch.cuda.is_available():
        return "gguf_q2_k,bf16"
    dev = torch.device(device)
    major, _ = torch.cuda.get_device_capability(dev)
    vram_gb = torch.cuda.get_device_properties(dev).total_memory / (1024**3)
    if major >= 10:
        return "nvfp4_awq,bf16"
    if vram_gb <= 13.5:
        return "gguf_q2_k,bf16"
    return "gguf_q4_k_m,bf16"


@dataclass
class InteractiveH3Config:
    wangp_dir: str = "third_party/Wan2GP"
    checkpoints_dir: str = "third_party/Wan2GP/ckpts"
    loras_dir: str = "third_party/Wan2GP/loras"
    device: str = "cuda:0"
    # Wan2GP / mmgp 显存与内存搬运分级：
    #   4 = 12GB 显存推荐（激进按需在内存与显卡间搬运）
    #   3 = 16GB 显存推荐
    #   2 = 24GB+ 显存推荐
    memory_profile: int = 4
    attention_mode: str = "sage2"  # sage2 | sdpa
    model_type: str = "minimax_h3_fl2va_pruned"
    # auto = 50系自动用 nvfp4_awq,bf16；40系/12G 自动用 gguf_q2_k,bf16 或 gguf_q4_k_m,bf16
    quantization_config: str = "auto"
    transformer_quantization: str = "int8"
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
    keep_resident: bool = True


def _require_tool(binary: str) -> None:
    if shutil.which(binary) is None:
        raise RuntimeError(f"系统未安装 `{binary}` 或未加入 PATH，请先安装 FFmpeg（含 ffmpeg 与 ffprobe）。")


def probe_audio_duration(audio_path: str | Path) -> float:
    """严格按实际音频时长定片长（视频跟着声音走）。"""
    _require_tool("ffprobe")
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
    return ((raw - 1 + 3) // 4) * 4 + 1


class InteractiveH3Engine:
    """模式二单卡互动直播引擎（真实对接 Wan2GP `shared.api.WanGPSession`）。"""

    def __init__(self, cfg: InteractiveH3Config) -> None:
        self.cfg = cfg
        self._watermarker = Watermarker(cfg.output_width, cfg.output_height)
        self._session: Any = None
        self._temp_dir: tempfile.TemporaryDirectory[str] | None = None
        self._resident_lock = threading.Lock()
        self._ready = False
        self._effective_quant_config: str = select_quantization_config(cfg.device, cfg.quantization_config)

    @property
    def is_resident(self) -> bool:
        return self._ready and self._session is not None

    @property
    def effective_quantization_config(self) -> str:
        return self._effective_quant_config

    def _build_wgp_config(self) -> dict[str, Any]:
        ckpts_dir = resolve_repo_path(self.cfg.checkpoints_dir)
        loras_dir = resolve_repo_path(self.cfg.loras_dir)
        ckpts_dir.mkdir(parents=True, exist_ok=True)
        loras_dir.mkdir(parents=True, exist_ok=True)
        return {
            "checkpoints_paths": [str(ckpts_dir)],
            "loras_root": str(loras_dir),
            "profile": self.cfg.memory_profile,
            "attention_mode": self.cfg.attention_mode,
            "transformer_quantization": self.cfg.transformer_quantization,
            "preload_in_VRAM": 0,  # 交由 Wan2GP / mmgp 分级卸载在内存与显存间按需搬运
        }

    def start_resident(self) -> None:
        """启动常驻 `WanGPSession`，等待预制批量任务或实时弹幕/动作请求。"""
        with self._resident_lock:
            if self._ready and self._session is not None:
                return
            _require_tool("ffmpeg")
            _require_tool("ffprobe")
            torch = _try_import_torch()
            if torch is None or not torch.cuda.is_available():
                raise RuntimeError("模式二需要已安装 CUDA 版 PyTorch 与 NVIDIA 显卡（建议 12GB 及以上显存）。")

            wangp_root = resolve_repo_path(self.cfg.wangp_dir)
            if not (wangp_root / "shared" / "api.py").is_file():
                raise FileNotFoundError(
                    f"未找到上游 Wan2GP 引擎（缺少 {wangp_root / 'shared' / 'api.py'}）。\n"
                    "请先运行 `python scripts/download_models.py --mode interactive --install-deps`。"
                )
            if str(wangp_root) not in sys.path:
                sys.path.insert(0, str(wangp_root))

            from shared.api import WanGPSession  # type: ignore

            self._temp_dir = tempfile.TemporaryDirectory(prefix="lanjuan_wgp_")
            tmp_root = Path(self._temp_dir.name)
            # Wan2GP 约定配置文件名必须为 wgp_config.json
            cfg_file = tmp_root / "wgp_config.json"
            cfg_file.write_text(json.dumps(self._build_wgp_config(), indent=2), encoding="utf-8")
            raw_out_dir = tmp_root / "raw_outputs"
            raw_out_dir.mkdir(parents=True, exist_ok=True)

            cli_args = (
                "--profile",
                str(self.cfg.memory_profile),
                "--attention",
                self.cfg.attention_mode,
                "--vae-config",
                "0",
            )
            session = WanGPSession(
                root=wangp_root,
                config_path=cfg_file,
                output_dir=raw_out_dir,
                cli_args=cli_args,
            )
            session.ensure_ready()
            self._session = session
            self._ready = True
            LOG.info(
                "模式二 WanGPSession 已常驻就绪 (profile=%d, quant=%s, %dx%d -> %dx%d)。",
                self.cfg.memory_profile,
                self._effective_quant_config,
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
        """组装原版 MiniMax-H3 + 4 步加速 + 首尾锚点无缝衔接的 WanGPSession 任务参数。

        说明：
        - 不使用私有文字缓存，每次任务均现场独立编码提示词；
        - 传入 `audio_path` 时按实际音轨时长定片长并驱动对口型（`AS`）；
        - 不传 `audio_path` 时由 MiniMax-H3 原生音视频联合生成画面与声音。
        """
        if audio_path is not None:
            actual_sec = probe_audio_duration(audio_path)
        elif duration_sec is not None:
            actual_sec = max(1.0, float(duration_sec))
        else:
            actual_sec = 5.0

        frames = align_h3_frame_count(actual_sec, self.cfg.fps)
        start_img = str(resolve_repo_path(anchor_image))
        stop_img = str(resolve_repo_path(end_image)) if end_image is not None else start_img

        settings: dict[str, Any] = {
            "model_type": self.cfg.model_type,
            "resolution": f"{self.cfg.native_width}x{self.cfg.native_height}",
            "video_length": frames,
            # 单窗覆盖整段，防止滑窗截断造成尾帧冻结
            "sliding_window_size": max(124, frames),
            "image_start": start_img,
            "image_end": stop_img,
            "image_prompt_type": "SE",  # 首尾双锚点锁死，保证无缝回归底图不跳帧
            "prompt": prompt,
            "num_inference_steps": self.cfg.num_inference_steps,
            "flow_shift": self.cfg.flow_shift,
            "guidance_scale": self.cfg.guidance_scale,
            "audio_guidance_scale": self.cfg.audio_guidance_scale,
            "activated_loras": [self.cfg.turbo_lora],
            "loras_multipliers": "1.0",
            "config": self._effective_quant_config,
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
            settings["audio_guide"] = str(resolve_repo_path(audio_path))
        else:
            settings["audio_prompt_type"] = ""
            settings["audio_guide"] = None
        return settings

    def _postprocess_and_watermark(
        self, raw_mp4: Path, output_mp4: Path, *, audio_override: Path | None = None
    ) -> Path:
        """双三次/Lanczos 超分至目标分辨率（24fps）并逐帧烧录强制水印。"""
        _require_tool("ffmpeg")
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
        """通过 WanGPSession 生成单条首尾锚点无缝衔接的互动视频并烧录强制水印。"""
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
                on_progress("WanGPSession 推理中（mmgp 显存/内存分级搬运）...")
            result = self._session.run_task(settings)
            if not getattr(result, "success", False):
                errs = "; ".join(str(e) for e in getattr(result, "errors", ())) or "未知错误"
                raise RuntimeError(f"WanGPSession 生成失败: {errs}")

            gen_files = list(getattr(result, "generated_files", ()) or ())
            if not gen_files:
                artifacts = getattr(result, "artifacts", ()) or ()
                gen_files = [a.path for a in artifacts if getattr(a, "path", None)]
            if not gen_files:
                raise RuntimeError("WanGPSession 返回成功但未包含输出视频路径。")

            generated = Path(gen_files[-1]).resolve()
            if not generated.is_file():
                raise RuntimeError(f"H3 输出文件不存在: {generated}")
            if on_progress:
                on_progress("超分至目标分辨率并烧录懒卷AI水印...")
            return self._postprocess_and_watermark(
                generated,
                resolve_repo_path(output_mp4),
                audio_override=resolve_repo_path(audio_path) if audio_path else None,
            )

    def batch_prebuild(self, anchor_image: str | Path, items: list[dict[str, Any]], out_dir: str | Path) -> list[Path]:
        """开播前批量预制口播、日常回复、跳舞、唱歌素材库（全部锚定同一首尾帧）。"""
        target_dir = resolve_repo_path(out_dir)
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
                try:
                    self._session.close()
                except Exception:
                    LOG.exception("关闭 WanGPSession 时出现异常")
            self._session = None
            self._ready = False
            if self._temp_dir is not None:
                self._temp_dir.cleanup()
                self._temp_dir = None
            gc.collect()
            torch = _try_import_torch()
            if torch is not None and torch.cuda.is_available():
                torch.cuda.empty_cache()
