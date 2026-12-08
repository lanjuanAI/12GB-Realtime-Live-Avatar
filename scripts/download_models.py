#!/usr/bin/env python3
# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""官方源模型权重与上游引擎准备脚本（本仓库不包含、不分发任何第三方模型权重）。

用法示例：
  python scripts/download_models.py --mode realtime --install-deps
  python scripts/download_models.py --mode interactive --install-deps
  python scripts/download_models.py --mode all --source modelscope --install-deps
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def check_system_tools(*, dry_run: bool = False) -> None:
    missing = [tool for tool in ("git", "ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        msg = f"检测到缺少系统工具: {', '.join(missing)}。请先安装 Git 与 FFmpeg 并加入 PATH。"
        if dry_run:
            print(f"[警告] {msg}")
        else:
            print(f"[错误] {msg}", file=sys.stderr)
            raise SystemExit(1)


def _ensure_pkg(import_name: str, pip_name: str) -> None:
    try:
        __import__(import_name)
    except ImportError:
        print(f"缺少 Python 依赖 `{pip_name}`，请先执行: pip install {pip_name}", file=sys.stderr)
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


def _install_upstream_reqs(req_file: Path, *, dry_run: bool = False) -> None:
    if dry_run:
        print(f"  [DRY-RUN] pip install -r {req_file}")
        return
    if req_file.is_file():
        print(f"[Pip] 正在安装上游依赖: {req_file}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(req_file)], check=True)


def download_realtime(source: str, *, install_deps: bool = False, dry_run: bool = False) -> None:
    print("=== 准备模式一 · 单卡实时口播（SoulX-FlashHead-1_3B Pro + Wan2.1 VAE + LightTAE） ===")
    fh_dir = REPO_ROOT / "third_party/SoulX-FlashHead"
    tasks = [
        ("git", "https://github.com/Soul-AILab/SoulX-FlashHead.git", fh_dir, None),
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
            "lightx2v/Autoencoders",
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
    if install_deps:
        _install_upstream_reqs(fh_dir / "requirements.txt", dry_run=dry_run)


def download_interactive(source: str, *, install_deps: bool = False, dry_run: bool = False) -> None:
    print("=== 准备模式二 · 单卡互动直播（Wan2GP + 原版 MiniMax-H3 + 4步加速 + 量化 Qwen3-VL） ===")
    print(
        "提示：使用 MiniMax-H3 与 Wan2GP 前请先阅读 third_party_licenses/MiniMax-H3_ModelScope_LICENSE.txt "
        "与 Wan2GP_LICENSE.txt，并遵守其地域及使用条款。"
    )
    wgp_dir = REPO_ROOT / "third_party/Wan2GP"
    if dry_run:
        print(f"  [DRY-RUN] git: https://github.com/deepbeepmeep/Wan2GP.git -> {wgp_dir}")
    else:
        _clone_if_missing("https://github.com/deepbeepmeep/Wan2GP.git", wgp_dir)
    if install_deps:
        _install_upstream_reqs(wgp_dir / "requirements.txt", dry_run=dry_run)

    print(
        "\n[模式二模型权重说明]\n"
        f"  1. 模式二已统一指向 Wan2GP 默认目录：{wgp_dir / 'ckpts'} 与 {wgp_dir / 'loras'}。\n"
        "  2. 首次运行模式二（`WanGPSession`）时，Wan2GP 会自动按显卡架构拉取官方 MiniMax-H3 量化权重：\n"
        "     - 主模型：MiniMax-H3-FL2VA-pruned_rank8_int8_convrot.safetensors\n"
        "     - 4 步加速 LoRA：minimax_h3_lightx2v_fl2v_turbo_4step_alpha8_v1.2_768p_bf16.safetensors\n"
        "     - 量化文字模型（Qwen3-VL-32B）：RTX 50 系自动选 `nvfp4_awq,bf16`；RTX 40 系 / 12GB 显存自动回退 `gguf_q2_k,bf16` 或 `gguf_q4_k_m,bf16`。\n"
        f"  3. 国内如直连 HuggingFace 较慢，可先配置 `HF_ENDPOINT=https://hf-mirror.com`（当前 source={source}）。\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="懒卷AI 单卡实时直播引擎 · 官方权重与上游依赖准备脚本")
    parser.add_argument("--mode", choices=("realtime", "interactive", "all"), required=True, help="选择要准备的模式")
    parser.add_argument("--source", choices=("modelscope", "huggingface"), default="modelscope", help="优先下载源（国内推荐 modelscope）")
    parser.add_argument("--install-deps", action="store_true", help="克隆上游仓库后同时安装其 requirements.txt 依赖")
    parser.add_argument("--dry-run", action="store_true", help="仅打印下载计划，不实际下载")
    args = parser.parse_args()

    check_system_tools(dry_run=args.dry_run)
    if args.mode in ("realtime", "all"):
        download_realtime(args.source, install_deps=args.install_deps, dry_run=args.dry_run)
    if args.mode in ("interactive", "all"):
        download_interactive(args.source, install_deps=args.install_deps, dry_run=args.dry_run)
    print("\n准备完成。可运行 `python app.py` 启动 WebUI，或 `python scripts/live_stream.py --help` 查看持续推流用法。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
