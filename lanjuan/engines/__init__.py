# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""懒卷AI 双模式引擎包（按需延迟加载，避免未装 CUDA PyTorch 时阻断 CLI 帮助与配置检查）。"""
from __future__ import annotations

__all__ = [
    "RealtimeStreamConfig",
    "RealtimeStreamEngine",
    "InteractiveH3Config",
    "InteractiveH3Engine",
    "select_quantization_config",
]


def __getattr__(name: str):
    if name in ("RealtimeStreamConfig", "RealtimeStreamEngine"):
        from . import realtime_stream

        return getattr(realtime_stream, name)
    if name in ("InteractiveH3Config", "InteractiveH3Engine", "select_quantization_config"):
        from . import interactive_h3

        return getattr(interactive_h3, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
