# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""模式二直播轮播与无缝弹幕插播调度器（基础 FIFO 开源版）。

工作原理：
1. 开播前将锚定同一首尾帧的预制素材（口播、日常回复、跳舞、唱歌）放入素材目录；
2. 开播后轮播循环播放预制素材，确保直播不断流；
3. 模型常驻后台线程监听弹幕/动作队列，收到新请求立刻按 FIFO 顺序生成首尾无缝衔接的片段；
4. 新片段一旦完成，立刻排入下一播位无缝接力播放，播放完毕后自动回归预制库轮播。
"""
from __future__ import annotations

import logging
import queue
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

LOG = logging.getLogger(__name__)


@dataclass
class LiveRequest:
    """单条弹幕回复或实时动作生成请求。"""

    request_id: str
    prompt: str
    audio_path: Path | None = None
    duration_sec: float | None = None
    created_at: float = field(default_factory=time.time)


class PlaylistLiveController:
    """基础轮播 + 常驻弹幕回复无缝插播控制器（先来先做 FIFO）。"""

    def __init__(
        self,
        *,
        anchor_image: str | Path,
        prebuilt_dir: str | Path,
        reply_out_dir: str | Path,
        generator_fn: Callable[..., Path],
        max_pending_requests: int = 8,
    ) -> None:
        self.anchor_image = Path(anchor_image).resolve()
        self.prebuilt_dir = Path(prebuilt_dir).resolve()
        self.reply_out_dir = Path(reply_out_dir).resolve()
        self.reply_out_dir.mkdir(parents=True, exist_ok=True)
        self._generator_fn = generator_fn

        self._pending_requests: queue.Queue[LiveRequest] = queue.Queue(maxsize=max_pending_requests)
        self._ready_replies: queue.Queue[Path] = queue.Queue()
        self._prebuilt_clips: list[Path] = []
        self._cursor = 0
        self._stop_event = threading.Event()
        self._worker_thread: threading.Thread | None = None
        self.reload_prebuilt()

    def reload_prebuilt(self) -> list[Path]:
        """扫描预制素材目录中的所有 MP4 文件。"""
        if not self.prebuilt_dir.exists():
            self._prebuilt_clips = []
            return []
        self._prebuilt_clips = sorted(p for p in self.prebuilt_dir.glob("*.mp4") if p.stat().st_size > 0)
        return list(self._prebuilt_clips)

    def submit_request(
        self,
        prompt: str,
        *,
        audio_path: str | Path | None = None,
        duration_sec: float | None = None,
        request_id: str | None = None,
    ) -> LiveRequest:
        """提交弹幕回复或实时动作请求（队列满时丢弃最旧未开始项，保证响应新鲜度）。"""
        req = LiveRequest(
            request_id=request_id or f"reply_{int(time.time() * 1000)}",
            prompt=prompt.strip(),
            audio_path=Path(audio_path).resolve() if audio_path else None,
            duration_sec=duration_sec,
        )
        if not req.prompt:
            raise ValueError("提示词不能为空")
        if self._pending_requests.full():
            try:
                dropped = self._pending_requests.get_nowait()
                LOG.warning("弹幕回复队列已满，跳过较早排队请求: %s", dropped.request_id)
            except queue.Empty:
                pass
        self._pending_requests.put_nowait(req)
        return req

    def start_worker(self) -> None:
        """启动常驻生成工作线程。"""
        if self._worker_thread is not None and self._worker_thread.is_alive():
            return
        self._stop_event.clear()
        self._worker_thread = threading.Thread(target=self._worker_loop, name="lanjuan-reply-worker", daemon=True)
        self._worker_thread.start()
        LOG.info("弹幕常驻生成线程已启动，等待请求...")

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                req = self._pending_requests.get(timeout=0.3)
            except queue.Empty:
                continue
            out_file = self.reply_out_dir / f"{req.request_id}.mp4"
            t0 = time.perf_counter()
            try:
                clip = self._generator_fn(
                    anchor_image=self.anchor_image,
                    prompt=req.prompt,
                    output_mp4=out_file,
                    audio_path=req.audio_path,
                    duration_sec=req.duration_sec,
                )
                self._ready_replies.put(clip)
                LOG.info("弹幕/动作片已就绪并排入下一播位: %s (耗时 %.1fs)", clip.name, time.perf_counter() - t0)
            except Exception:
                LOG.exception("生成请求 %s 失败", req.request_id)

    def next_clip(self) -> tuple[str, Path]:
        """获取下一段要播的视频：优先取出已生成的回复/动作片，否则按顺序轮播预制库。"""
        try:
            reply_clip = self._ready_replies.get_nowait()
            if reply_clip.is_file():
                return "reply", reply_clip
        except queue.Empty:
            pass

        if not self._prebuilt_clips:
            self.reload_prebuilt()
        if not self._prebuilt_clips:
            raise RuntimeError(f"预制素材目录为空: {self.prebuilt_dir}，请先预制至少 1 条口播或待机素材。")

        clip = self._prebuilt_clips[self._cursor % len(self._prebuilt_clips)]
        self._cursor += 1
        return "prebuilt", clip

    def status(self) -> dict[str, int | bool]:
        return {
            "worker_alive": self._worker_thread is not None and self._worker_thread.is_alive(),
            "prebuilt_count": len(self._prebuilt_clips),
            "pending_requests": self._pending_requests.qsize(),
            "ready_replies": self._ready_replies.qsize(),
        }

    def stop(self) -> None:
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None


class RTMPStreamSink:
    """将连续的 MP4 片段或原始 RGB 帧稳定推流至 RTMP（OBS / 本地流媒体服务器）。"""

    def __init__(self, rtmp_url: str, width: int = 1080, height: int = 1920, fps: int = 24) -> None:
        self.rtmp_url = rtmp_url
        self.width = width
        self.height = height
        self.fps = fps

    def push_clip_blocking(self, clip_mp4: str | Path) -> None:
        """按真实播放倍率将单段成片推送到 RTMP / FLV 端点（供持续管道外层串联调用）。"""
        cmd = [
            "ffmpeg",
            "-re",
            "-v",
            "error",
            "-i",
            str(clip_mp4),
            "-vf",
            f"scale={self.width}:{self.height}:flags=lanczos,fps={self.fps}",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-tune",
            "zerolatency",
            "-b:v",
            "4500k",
            "-maxrate",
            "5000k",
            "-bufsize",
            "9000k",
            "-g",
            str(self.fps * 2),
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-b:a",
            "128k",
            "-f",
            "flv",
            self.rtmp_url,
        ]
        subprocess.run(cmd, check=True)
