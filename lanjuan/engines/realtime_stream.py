# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""模式一 · 单卡实时口播引擎（Realtime Streaming Mode）。

核心开源特性：
- 基于 SoulX-FlashHead-1_3B Pro（Apache-2.0），仅使用 Wan2.1 VAE 编码首图；
- 整句 once 音频编码（避免短窗切碎造成口型脱拍）；
- 原厂 4 步流式采样（避开上游 3 步发灰缺陷）；
- Ada / Blackwell 原生 FP8 线性层加速 + LightTAE 快速解码；
- 跨句连续流式生成自动去除 5 帧重叠缓冲，确保句间无缝不回跳；
- 逐帧输出最高 1080×1920（默认双三次插值，可选装 NVIDIA VFX SDK 开启 AI 超分）并强制烧录「懒卷AI + AI生成」水印。
"""
from __future__ import annotations

import logging
import shutil
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..config import resolve_repo_path
from ..watermark import Watermarker

LOG = logging.getLogger(__name__)


def _install_single_gpu_stubs() -> None:
    """单卡推理时屏蔽上游多卡并行与非必需视觉库依赖。"""
    for mod_name in (
        "mediapipe",
        "xfuser",
        "xfuser.core",
        "xfuser.core.distributed",
        "xfuser.core.long_ctx_attention",
    ):
        if mod_name not in sys.modules:
            sys.modules[mod_name] = types.ModuleType(mod_name)
    dist_mod = sys.modules["xfuser.core.distributed"]
    dist_mod.get_sequence_parallel_world_size = lambda: 1
    dist_mod.get_sp_group = lambda: None
    dist_mod.get_sequence_parallel_rank = lambda: 0
    dist_mod.get_ulysses_parallel_world_size = lambda: 1
    dist_mod.get_ring_parallel_world_size = lambda: 1
    dist_mod.init_distributed_environment = lambda *a, **k: None
    dist_mod.initialize_model_parallel = lambda *a, **k: None
    sys.modules["xfuser.core.long_ctx_attention"].xFuserLongContextAttention = object


class NativeFP8Linear(nn.Module):
    """面向 RTX 40 / 50 系的原生 FP8 线性层（自动 16 行对齐，兼容多版本 PyTorch 与任意 bias 精度）。"""

    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        weight = linear.weight.detach().float()
        scale_w = (weight.abs().amax() / 448.0).clamp(min=1e-12)
        self.register_buffer("w_fp8_t", (weight / scale_w).to(torch.float8_e4m3fn).t())
        self.register_buffer("sw", scale_w.float())
        if linear.bias is not None:
            self.bias = nn.Parameter(linear.bias.detach().to(torch.bfloat16).clone())
        else:
            self.bias = None
        self.in_features = linear.in_features
        self.out_features = linear.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        rows = x2d.shape[0]
        if rows < 64 or (self.in_features % 16 != 0) or (self.out_features % 16 != 0):
            w_cast = self.w_fp8_t.t().to(x.dtype) * self.sw.to(x.dtype)
            b_cast = self.bias.to(x.dtype) if self.bias is not None else None
            return F.linear(x, w_cast, b_cast)
        pad = (-rows) % 16
        if pad:
            x2d = F.pad(x2d, (0, 0, 0, pad))
        scale_x = (x2d.abs().amax().float() / 448.0).clamp(min=1e-12)
        x_fp8 = (x2d / scale_x.to(x2d.dtype)).to(torch.float8_e4m3fn)
        bias_bf16 = self.bias.to(torch.bfloat16) if self.bias is not None else None
        res = torch._scaled_mm(
            x_fp8,
            self.w_fp8_t,
            scale_a=scale_x,
            scale_b=self.sw,
            bias=bias_bf16,
            out_dtype=torch.bfloat16,
            use_fast_accum=True,
        )
        out = res[0] if isinstance(res, tuple) else res
        if pad:
            out = out[:rows]
        if out.dtype != x.dtype:
            out = out.to(x.dtype)
        return out.reshape(*orig_shape[:-1], self.out_features)


class LightTAEDecodeAdapter:
    """保留 Wan2.1 原版 VAE 编码首图，出帧使用开源 LightTAE 快速解码。"""

    def __init__(self, orig_vae, taehv_cls, lighttae_path: Path, device: torch.device, dtype: torch.dtype) -> None:
        from safetensors.torch import load_file

        self.orig_vae = orig_vae
        self.model = orig_vae.model
        self.scale = orig_vae.scale
        self.device = device
        self.dtype = dtype

        tae = taehv_cls(
            checkpoint_path=None,
            decoder_time_upscale=(True, True),
            decoder_space_upscale=(True, True, True),
            patch_size=1,
            latent_channels=16,
        )
        tae.load_state_dict(load_file(str(lighttae_path)), strict=True)
        self.tae = tae.eval().requires_grad_(False).to(device, dtype)

    def encode(self, videos):
        with torch.amp.autocast("cuda", dtype=self.dtype):
            if isinstance(videos, list):
                v = [x.to(self.device, self.dtype) for x in videos]
            else:
                v = videos.to(self.device, self.dtype)
            return self.orig_vae.encode(v)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast("cuda", dtype=self.dtype):
            mean = self.scale[0].view(16, 1, 1, 1).to(z.device, z.dtype)
            std = self.scale[1].view(16, 1, 1, 1).to(z.device, z.dtype)
            zn = (z / std + mean).permute(1, 0, 2, 3).unsqueeze(0).contiguous().to(self.dtype)
            out = self.tae.decode_video(zn, parallel=True, show_progress_bar=False)
            return (out * 2.0 - 1.0).permute(0, 2, 1, 3, 4).clamp_(-1, 1).to(self.dtype)


@dataclass
class RealtimeStreamConfig:
    flashhead_repo: str = "third_party/SoulX-FlashHead"
    taehv_repo: str = "third_party/taehv"
    checkpoint_dir: str = "models/SoulX-FlashHead-1_3B"
    wav2vec_dir: str = "models/wav2vec2-base-960h"
    lighttae_path: str = "models/fast_vae/lighttaew2_1_v2.safetensors"
    device: str = "cuda:0"
    native_width: int = 384
    native_height: int = 672
    output_width: int = 1080
    output_height: int = 1920
    fps: int = 25
    frame_num: int = 33
    motion_frames_num: int = 5
    sampling_steps: int = 4  # 锁定原厂 4 步，避免 3 步眨眼发灰
    shift: float = 5.0
    seed: int = 42
    use_fp8: bool = True
    use_lighttae: bool = True
    upscale_backend: str = "bicubic"  # bicubic | nvvfx（需用户自装 NVIDIA VFX SDK）


def load_audio_pcm_16k(audio_path: str | Path) -> tuple[np.ndarray, float]:
    """用 FFmpeg 读取任意常见音频为 16kHz 单声道 float32 PCM，并返回真实时长（秒）。"""
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("系统未安装 `ffmpeg` 或未加入 PATH，请先安装 FFmpeg。")
    pcm_bytes = subprocess.check_output(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(audio_path),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "f32le",
            "pipe:1",
        ]
    )
    pcm = np.frombuffer(pcm_bytes, dtype="<f4").copy()
    duration_sec = len(pcm) / 16000.0
    return pcm, duration_sec


def _crop_to_aspect(frames_cthw: torch.Tensor, target_w: int, target_h: int) -> torch.Tensor:
    _, _, h, w = frames_cthw.shape
    want_w = int(round(h * (target_w / target_h)))
    if 0 < want_w < w:
        c = (w - want_w) // 2
        return frames_cthw[..., c : c + want_w]
    return frames_cthw


class RealtimeStreamEngine:
    """模式一单卡实时流式口播引擎。"""

    def __init__(self, cfg: RealtimeStreamConfig) -> None:
        self.cfg = cfg
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.pipe = None
        self._portrait_path: Path | None = None
        self._has_emitted_first_chunk: bool = False
        self._watermarker = Watermarker(cfg.output_width, cfg.output_height)
        self._vsr = None

    def load(self) -> None:
        """加载模型到单张显卡。"""
        if self.pipe is not None:
            return
        if self.device.type != "cuda":
            raise RuntimeError("模式一实时口播需要 NVIDIA CUDA 显卡（建议 12GB+ RTX 40/50 系）。")

        _install_single_gpu_stubs()
        for repo_dir in (self.cfg.flashhead_repo, self.cfg.taehv_repo):
            p = resolve_repo_path(repo_dir)
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))

        try:
            from flash_head.src.pipeline import flash_head_pipeline as fhp
        except ImportError as exc:
            raise ImportError(
                "未找到 SoulX-FlashHead 代码库。请先运行 `python scripts/download_models.py --mode realtime --install-deps`。"
            ) from exc

        fhp.COMPILE_MODEL = False
        fhp.COMPILE_VAE = False

        ckpt_dir = resolve_repo_path(self.cfg.checkpoint_dir)
        w2v_dir = resolve_repo_path(self.cfg.wav2vec_dir)
        LOG.info("正在加载模式一 FlashHead Pro 到 %s ...", self.device)
        pipe = fhp.FlashHeadPipeline(
            checkpoint_dir=str(ckpt_dir),
            model_type="pro",
            wav2vec_dir=str(w2v_dir),
            device=self.device,
            use_usp=False,
        )

        # Ada (SM89) / Blackwell (SM120) 原生 FP8 加速
        if self.cfg.use_fp8:
            major, minor = torch.cuda.get_device_capability(self.device)
            if (major, minor) >= (8, 9):
                for name, mod in list(pipe.model.named_modules()):
                    if isinstance(mod, nn.Linear) and name.startswith("blocks."):
                        parent, attr = name.rsplit(".", 1)
                        setattr(pipe.model.get_submodule(parent), attr, NativeFP8Linear(mod).to(self.device))
                LOG.info("已启用原生 FP8 线性层加速 (SM%d%d)。", major, minor)
            else:
                LOG.warning("当前显卡算力 SM%d%d 不支持原生 FP8，回退 BF16 运行（可能达不到实时）。", major, minor)

        lighttae_file = resolve_repo_path(self.cfg.lighttae_path)
        if self.cfg.use_lighttae and lighttae_file.is_file():
            from taehv import TAEHV

            pipe.vae = LightTAEDecodeAdapter(pipe.vae, TAEHV, lighttae_file, pipe.device, pipe.param_dtype)
            LOG.info("已启用 LightTAE 快速解码器。")

        self.pipe = pipe
        if self.cfg.upscale_backend == "nvvfx":
            self._init_optional_vsr()

    def _init_optional_vsr(self) -> None:
        try:
            import nvvfx  # 用户自行安装的 NVIDIA Video Effects SDK

            vsr = nvvfx.VideoSuperRes(quality=nvvfx.QualityLevel.HIGH, strength=0.6, device=self.device.index or 0)
            vsr.output_width = self.cfg.output_width
            vsr.output_height = self.cfg.output_height
            vsr.load()
            self._vsr = vsr
            LOG.info("已启用可选 NVIDIA VSR 实时超分 -> %dx%d。", self.cfg.output_width, self.cfg.output_height)
        except Exception as exc:
            LOG.warning("未检测到 NVIDIA VFX SDK（%s），自动回退 PyTorch 双三次插值。", exc)
            self._vsr = None

    def set_portrait(self, portrait_path: str | Path) -> None:
        """设置并编码形象首帧，重置跨句流式状态。"""
        if self.pipe is None:
            self.load()
        p = resolve_repo_path(portrait_path)
        if not p.is_file():
            raise FileNotFoundError(f"形象底图不存在: {p}")
        self._portrait_path = p
        self._has_emitted_first_chunk = False
        self.pipe.prepare_params(
            cond_image_path_or_dir=str(p),
            target_size=(self.cfg.native_height, self.cfg.native_width),
            frame_num=self.cfg.frame_num,
            motion_frames_num=self.cfg.motion_frames_num,
            sampling_steps=self.cfg.sampling_steps,
            seed=self.cfg.seed,
            shift=self.cfg.shift,
            color_correction_strength=0.0,
            use_face_crop=False,
        )

    def _upscale_frame(self, frame_chw_01: torch.Tensor) -> np.ndarray:
        """将单帧 [3, H, W] float(0..1) 放大/超分到输出分辨率，并烧录强制水印。"""
        if self._vsr is not None:
            res = self._vsr.run(frame_chw_01.contiguous())
            torch.cuda.synchronize()
            up = torch.from_dlpack(res.image)
            rgb = up.movedim(0, -1).clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().numpy()
        else:
            up = F.interpolate(
                frame_chw_01.unsqueeze(0),
                size=(self.cfg.output_height, self.cfg.output_width),
                mode="bicubic",
                align_corners=False,
            )[0]
            rgb = up.movedim(0, -1).clamp_(0, 1).mul_(255).round_().to(torch.uint8).cpu().numpy()
        return self._watermarker.apply(rgb)

    @torch.no_grad()
    def stream_frames(
        self,
        portrait_path: str | Path,
        audio_path: str | Path,
        *,
        reset_state: bool = False,
    ) -> Iterator[np.ndarray]:
        """按实际音频时长流式逐帧产出 RGB uint8 画面（跨句自动去除 5 帧重叠，已烧录强制水印）。"""
        if self.pipe is None:
            self.load()
        portrait = resolve_repo_path(portrait_path)
        if self._portrait_path != portrait or reset_state:
            self.set_portrait(portrait)

        pcm, duration_sec = load_audio_pcm_16k(audio_path)
        valid_frames = max(1, int(round(duration_sec * self.cfg.fps)))
        stride = self.cfg.frame_num - self.cfg.motion_frames_num

        # 整句 once 编码，保证对口型零偏移
        emb = self.pipe.preprocess_audio(pcm, sr=16000, fps=self.cfg.fps)

        # 首句第 0 块可输出完整 frame_num 帧；后续句（reset_state=False）每块都需裁掉前 motion_frames_num 帧重叠
        if not self._has_emitted_first_chunk:
            block_count = 1 + max(0, (valid_frames - self.cfg.frame_num + stride - 1) // stride)
        else:
            block_count = max(1, (valid_frames + stride - 1) // stride)

        compute_frames = self.cfg.frame_num + (block_count - 1) * stride
        indices = torch.arange(compute_frames, device=self.device).unsqueeze(1)
        neighbors = torch.arange(-2, 3, device=self.device).unsqueeze(0)
        context = emb[(indices + neighbors).clamp(0, emb.shape[0] - 1)]

        self.pipe.generator = torch.Generator(device=self.device).manual_seed(self.cfg.seed)
        emitted = 0
        for idx in range(block_count):
            offset = idx * stride
            audio_slice = context[offset : offset + self.cfg.frame_num].unsqueeze(0).contiguous()
            gen = self.pipe.generate(audio_slice)
            drop = self.cfg.motion_frames_num if self._has_emitted_first_chunk else 0
            take = min(self.cfg.frame_num - drop, valid_frames - emitted)
            self._has_emitted_first_chunk = True
            if take <= 0:
                break
            clipped = _crop_to_aspect(gen[:, drop : drop + take], self.cfg.output_width, self.cfg.output_height)
            frames_01 = ((clipped + 1.0) * 0.5).clamp_(0.0, 1.0).float()
            for fr in frames_01.unbind(1):
                yield self._upscale_frame(fr)
            emitted += take

    def render_to_mp4(
        self,
        portrait_path: str | Path,
        audio_path: str | Path,
        output_mp4: str | Path,
        *,
        reset_state: bool = True,
    ) -> Path:
        """将流式帧与原声封装为带水印的 MP4 成片。"""
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("系统未安装 `ffmpeg` 或未加入 PATH。")
        out_path = resolve_repo_path(output_mp4)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.cfg.output_width}x{self.cfg.output_height}",
            "-r",
            str(self.cfg.fps),
            "-i",
            "pipe:0",
            "-i",
            str(audio_path),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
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
            str(out_path),
        ]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        assert proc.stdin is not None
        try:
            for rgb_frame in self.stream_frames(portrait_path, audio_path, reset_state=reset_state):
                proc.stdin.write(rgb_frame.tobytes())
        finally:
            proc.stdin.close()
        if proc.wait() != 0:
            raise RuntimeError(f"FFmpeg 封装失败，退出码: {proc.returncode}")
        return out_path

    def close(self) -> None:
        if self._vsr is not None:
            self._vsr.close()
            self._vsr = None
        self.pipe = None
        self._has_emitted_first_chunk = False
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
