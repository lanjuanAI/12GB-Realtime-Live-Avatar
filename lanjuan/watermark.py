# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
#
# 懒卷AI 输出水印模块
# ------------------------------------------------------------------
# 本模块为每一帧输出画面烧录「懒卷AI」品牌水印与「AI生成」显式标识。
# 根据《懒卷AI 非商业许可协议》第四条，以及《人工智能生成合成内容标识办法》
# 对显式标识的要求，禁止移除、遮挡、弱化或篡改本水印。
# ------------------------------------------------------------------
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

BRAND_TEXT = "懒卷AI"
LABEL_TEXT = "AI生成"

_HERE = Path(__file__).resolve().parent
# 开源仓自带字体请放 OFL 授权字体（如 Noto Sans SC / 思源黑体），不要打包微软雅黑等商业字体。
_FONT_CANDIDATES = [
    _HERE / "assets" / "fonts" / "NotoSansSC-Bold.otf",
    _HERE / "assets" / "fonts" / "SourceHanSansSC-Bold.otf",
    Path(os.environ.get("LANJUAN_WATERMARK_FONT", "")),
    Path("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/noto-cjk/NotoSansCJK-Bold.ttc"),
    Path("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc"),
    Path(r"C:\Windows\Fonts\msyhbd.ttc"),
    Path(r"C:\Windows\Fonts\simhei.ttf"),
]


def _find_font() -> str:
    for p in _FONT_CANDIDATES:
        if str(p) and p.is_file():
            return str(p)
    raise FileNotFoundError(
        "未找到中文字体：请把 NotoSansSC-Bold.otf 放到 lanjuan/assets/fonts/，"
        "或设置环境变量 LANJUAN_WATERMARK_FONT 指向任意中文字体文件。"
    )


@dataclass(frozen=True)
class WatermarkStyle:
    opacity: float = 0.55          # 主品牌字不透明度
    label_opacity: float = 0.50    # 「AI生成」标签不透明度
    scale: float = 0.045           # 品牌字高 ≈ 画面短边 × scale
    margin: float = 0.025          # 距右下角边距 ≈ 短边 × margin


@lru_cache(maxsize=16)
def render_watermark(width: int, height: int, style: WatermarkStyle = WatermarkStyle()) -> tuple[np.ndarray, int, int]:
    """渲染右下角水印贴片，返回 (RGBA uint8 贴片, x0, y0)。按分辨率缓存，只算一次。"""
    short = min(width, height)
    brand_px = max(14, int(round(short * style.scale)))
    label_px = max(10, int(round(brand_px * 0.48)))
    margin = max(6, int(round(short * style.margin)))
    font_path = _find_font()
    f_brand = ImageFont.truetype(font_path, brand_px)
    f_label = ImageFont.truetype(font_path, label_px)

    probe = ImageDraw.Draw(Image.new("RGBA", (8, 8)))
    bb_b = probe.textbbox((0, 0), BRAND_TEXT, font=f_brand, stroke_width=max(1, brand_px // 18))
    bb_l = probe.textbbox((0, 0), LABEL_TEXT, font=f_label)
    bw, bh = bb_b[2] - bb_b[0], bb_b[3] - bb_b[1]
    lw, lh = bb_l[2] - bb_l[0], bb_l[3] - bb_l[1]
    pad_x, pad_y = max(4, label_px // 3), max(2, label_px // 6)
    pill_w, pill_h = lw + 2 * pad_x, lh + 2 * pad_y
    gap = max(3, brand_px // 6)

    tile_w = max(bw, pill_w) + 4
    tile_h = bh + gap + pill_h + 4
    tile = Image.new("RGBA", (tile_w, tile_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(tile)

    a_brand = int(255 * style.opacity)
    a_label = int(255 * style.label_opacity)
    # 品牌字：白字 + 半透明深色描边，任何底色都可见
    bx = tile_w - bw - 2 - bb_b[0]
    d.text((bx, 2 - bb_b[1]), BRAND_TEXT, font=f_brand, fill=(255, 255, 255, a_brand),
           stroke_width=max(1, brand_px // 18), stroke_fill=(0, 0, 0, int(a_brand * 0.55)))
    # 「AI生成」显式标识：深色圆角胶囊 + 白字，右对齐
    py0 = 2 + bh + gap
    px0 = tile_w - pill_w - 2
    d.rounded_rectangle([px0, py0, px0 + pill_w, py0 + pill_h], radius=pill_h // 2,
                        fill=(0, 0, 0, int(a_label * 0.75)))
    d.text((px0 + pad_x - bb_l[0], py0 + pad_y - bb_l[1]), LABEL_TEXT, font=f_label,
           fill=(255, 255, 255, a_label))

    arr = np.asarray(tile, dtype=np.uint8).copy()
    x0 = width - tile_w - margin
    y0 = height - tile_h - margin
    return arr, x0, y0


class Watermarker:
    """逐帧烧录水印。CPU(numpy) 与 GPU(torch) 两种调用方式，开销均为毫秒级以下。"""

    def __init__(self, width: int, height: int, style: WatermarkStyle = WatermarkStyle()):
        tile, self.x0, self.y0 = render_watermark(width, height, style)
        self.h, self.w = tile.shape[:2]
        self.rgb = tile[..., :3].astype(np.float32)
        self.alpha = (tile[..., 3:4].astype(np.float32) / 255.0)
        self._torch_cache: dict = {}

    def apply(self, frame: np.ndarray) -> np.ndarray:
        """frame: HxWx3 uint8 (RGB)，原地写入并返回。"""
        ys, xs = slice(self.y0, self.y0 + self.h), slice(self.x0, self.x0 + self.w)
        roi = frame[ys, xs].astype(np.float32)
        frame[ys, xs] = (roi * (1.0 - self.alpha) + self.rgb * self.alpha + 0.5).astype(np.uint8)
        return frame

    def apply_torch(self, frame):
        """frame: torch 张量，HxWx3 uint8 或 3xHxW float[0,1]/[-1,1]（与输入同设备，原地写入）。"""
        import torch

        key = (frame.device, frame.dtype, tuple(frame.shape))
        if key not in self._torch_cache:
            rgb = torch.from_numpy(self.rgb).to(frame.device)
            a = torch.from_numpy(self.alpha).to(frame.device)
            self._torch_cache[key] = (rgb, a)
        rgb, a = self._torch_cache[key]
        ys, xs = slice(self.y0, self.y0 + self.h), slice(self.x0, self.x0 + self.w)
        if frame.dtype == torch.uint8 and frame.shape[-1] == 3:
            roi = frame[ys, xs].float()
            frame[ys, xs] = (roi * (1 - a) + rgb * a + 0.5).clamp(0, 255).to(torch.uint8)
            return frame
        # CHW 浮点
        lo = -1.0 if float(frame.min()) < 0 else 0.0
        rgb_n = (rgb / 255.0) * (1 - lo) + lo
        roi = frame[:, ys, xs]
        frame[:, ys, xs] = roi * (1 - a.permute(2, 0, 1)) + rgb_n.permute(2, 0, 1) * a.permute(2, 0, 1)
        return frame


def save_overlay_png(width: int, height: int, out_png: str | Path) -> tuple[int, int]:
    """导出整幅透明水印 PNG（供 ffmpeg overlay 使用），返回 (x0, y0)。"""
    tile, x0, y0 = render_watermark(width, height)
    canvas = np.zeros((height, width, 4), dtype=np.uint8)
    canvas[y0:y0 + tile.shape[0], x0:x0 + tile.shape[1]] = tile
    Path(out_png).parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(canvas, "RGBA").save(out_png)
    return x0, y0


def ffmpeg_overlay_args(overlay_png: str | Path) -> list[str]:
    """给 ffmpeg 编码命令追加的参数：第二路输入为全幅水印 PNG。"""
    return ["-i", str(overlay_png), "-filter_complex", "[0:v][1:v]overlay=0:0:format=auto[wm]", "-map", "[wm]"]
