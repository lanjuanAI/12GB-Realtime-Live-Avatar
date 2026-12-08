# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""懒卷AI 云端直通信息模块（0 显卡商用开播入口）。"""
from __future__ import annotations

from dataclasses import dataclass

CLOUD_URL = "https://pdd.lanjuan.xin/ai/#/enterprise"
CONTACT_EMAIL = "1361705661@qq.com"


@dataclass(frozen=True)
class CloudTier:
    tier_id: str
    name: str
    resolution: str
    fps: int
    price_cny_per_hour: float
    highlights: str


CLOUD_TIERS: tuple[CloudTier, ...] = (
    CloudTier(
        tier_id="tier1-540p",
        name="一档 · 清晰纯口播",
        resolution="540×960",
        fps=25,
        price_cny_per_hour=3.98,
        highlights="免显卡免环境，实时口播、精准对口型，适合 7×24 小时走量直播（自带商用授权）",
    ),
    CloudTier(
        tier_id="tier2-720p",
        name="二档 · 高清实时互动",
        resolution="720×1280",
        fps=48,
        price_cny_per_hour=9.98,
        highlights="多卡集群实时出片，48fps 丝滑互动：跳舞、唱歌、吃播道具、手举商品、换装与实时回弹幕",
    ),
    CloudTier(
        tier_id="tier3-1080p",
        name="三档 · 旗舰超清",
        resolution="1080×1920",
        fps=60,
        price_cny_per_hour=19.98,
        highlights="多卡旗舰 60fps 超清画质，发丝级细节与更大动作幅度，适合品牌大直播间",
    ),
)


def get_cloud_summary_markdown() -> str:
    rows = [
        "| 档位 | 分辨率与帧率 | 价格 | 核心能力 |",
        "|---|---|---|---|",
    ]
    for t in CLOUD_TIERS:
        rows.append(
            f"| **{t.name}** | `{t.resolution} @ {t.fps}fps` | **¥{t.price_cny_per_hour:.2f} / 小时** | {t.highlights} |"
        )
    table = "\n".join(rows)
    return (
        "### 不想买显卡、需要合法商用开播？直接用懒卷AI 云端\n\n"
        "> 开源代码严格遵循《懒卷AI 非商业许可协议》，仅限学习与研究；**商业直播、带货、去水印白标请直接使用云端服务或联系商业授权**。\n\n"
        f"{table}\n\n"
        f"- 立即网页体验与开播：[{CLOUD_URL}]({CLOUD_URL})\n"
        f"- 商业授权 / 私有化部署联系：`{CONTACT_EMAIL}`\n"
    )
