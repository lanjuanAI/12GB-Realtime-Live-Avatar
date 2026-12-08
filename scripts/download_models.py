#!/usr/bin/env python3
# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""官方源模型权重下载脚本（本仓库不包含、不分发任何第三方模型权重）。

用法示例：
  python scripts/download_models.py --mode realtime     # 下载模式一（实时口播）所需官方权重
  python scripts/download_models.py --mode interactive  # 下载模式二（互动直播）所需官方权重（含量化文字模型指引）
  python scripts/download_models.py --mode all --source modelscope
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def _ensure_pkg(import_name: str, pip_name: str) -> None:
    try:
        __import__(import_name)
    except ImportError:
        print(f"缺少依赖 `{pip_name}`，请先执行: pip install {pip_name}", file=sys.stderr)
        raise SystemExit(1)


def _download_modelscope(repo_id: str, local_dir: Path, allow_patterns: list[str] | None = None) -> None:
    _ensure_pkg("modelscope", "modelscope")
    from modelscope.hub.snapshot_download import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[ModelScope] 正在拉取 {repo_id} -> {local_dir}")
    snapshot_download(model_id=repo_id, local_dir=str(local_dir), allow_patterns=allow_patterns)


def _download_hf(repo_id: str, local_dir: Path, allow_patterns: list[str] | None = None) -> None:
    _ensure_pkg("huggingface_hub", "huggingface_hub")
    from huggingface_hub import snapshot_download

    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[HuggingFace] 正在拉取 {repo_id} -> {local_dir}")
    snapshot_download(repo_id=repo_id, local_dir=str(local_dir), allow_patterns=allow_patterns)


def _clone_if_missing(url: str, target_dir: Path) -> None:
    if target_dir.exists():
        print(f"[Git] 已存在，跳过克隆: {target_dir}")
        return
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"[Git] 正在克隆 {url} -> {target_dir}")
    subprocess.run(["git", "clone", "--depth", "1", url, str(target_dir)], check=True)


def download_realtime(source: str, dry_run: bool = False) -> None:
    print("=== 准备模式一 · 单卡实时口播（SoulX-FlashHead-1_3B Pro + Wan2.1 VAE + LightTAE） ===")
    tasks = [
        ("git", "https://github.com/Soul-AILab/SoulX-FlashHead.git", REPO_ROOT / "third_party/SoulX-FlashHead", None),
        ("git", "https://github.com/madebyollin/taehv.git", REPO_ROOT / "third_party/taehv", None),
        (
            "model",
            "Soul-AILab/SoulX-FlashHead-1_3B",
            REPO_ROOT / "models/SoulX-FlashHead-1_3B",
            ["Model_Pro/*", "VAE_Wan/*", "config*", "*.json"],
        ),
        (
            "model",
            "AI-ModelScope/wav2vec2-base-960h" if source == "modelscope" else "facebook/wav2vec2-base-960h",
            REPO_ROOT / "models/wav2vec2-base-960h",
            None,
        ),
        (
            "model",
            "lightx2v/Autoencoders" if source == "modelscope" else "lightx2v/Autoencoders",
            REPO_ROOT / "models/fast_vae",
            ["*lighttaew2_1_v2*"],
        ),
    ]
    for kind, ref, dst, patterns in tasks:
        if dry_run:
            print(f"  [DRY-RUN] {kind}: {ref} -> {dst} (patterns={patterns})")
            continue
        if kind == "git":
            _clone_if_missing(ref, dst)
        elif source == "modelscope":
            _download_modelscope(ref, dst, patterns)
        else:
            _download_hf(ref, dst, patterns)


def download_interactive(source: str, dry_run: bool = False) -> None:
    print("=== 准备模式二 · 单卡互动直播（原版 MiniMax-H3 + int8/nvfp4 + 4步加速 + 量化 Qwen3-VL） ===")
    print(
        "提示：使用 MiniMax-H3 前请先阅读 third_party_licenses/MiniMax-H3_ModelScope_LICENSE.txt "
        "与 Wan2GP_LICENSE.txt，并遵守其地域及使用条款。"
    )
    tasks = [
        ("git", "https://github.com/deepbeepmeep/Wan2GP.git", REPO_ROOT / "third_party/Wan2GP", None),
    ]
    for kind, ref, dst, _ in tasks:
        if dry_run:
            print(f"  [DRY-RUN] {kind}: {ref} -> {dst}")
        else:
            _clone_if_missing(ref, dst)

    print(
        "\n[模式二模型权重说明]\n"
        "  1. 启动 Wan2GP 后选择 `minimax_h3_fl2va_pruned`（INT8 ConvRot / NVFP4），会自动从官方源下载对应权重：\n"
        "     - 主模型：MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors\n"
        "     - 4 步加速 LoRA：minimax_h3_lightx2v_fl2v_turbo_4step_alpha8_v1.2_768p_bf16.safetensors\n"
        "     - 12GB 显存关键项：文字理解模型（Qwen3-VL-32B）请在 Wan2GP 权重选项中勾选**量化版本**（如 INT8 / GGUF Q2_K / NVFP4），\n"
        "       切勿加载未量化的 BF16 原始文字模型。\n"
        f"  2. 下载完成后确认权重路径位于 configs/interactive_h3_12gb.yaml 配置的 checkpoints_dir / loras_dir 中。\n"
        f"  3. 当前选择的下载源: {source}\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="懒卷AI 单卡实时直播引擎 · 官方权重拉取脚本")
    parser.add_argument("--mode", choices=("realtime", "interactive", "all"), required=True, help="选择要准备的模式")
    parser.add_argument("--source", choices=("modelscope", "huggingface"), default="modelscope", help="优先下载源（国内推荐 modelscope）")
    parser.add_argument("--dry-run", action="store_true", help="仅打印下载计划，不实际下载")
    args = parser.parse_args()

    if args.mode in ("realtime", "all"):
        download_realtime(args.source, dry_run=args.dry_run)
    if args.mode in ("interactive", "all"):
        download_interactive(args.source, dry_run=args.dry_run)
    print("\n准备完成。请查看 README.md 启动 `python app.py`。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
