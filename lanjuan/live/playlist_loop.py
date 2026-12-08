# Copyright (c) 2026 广州市懒卷商贸有限公司（懒卷AI / lanjuanAI）. All rights reserved.
# Licensed under the lanjuanAI Non-Commercial License. See LICENSE.
"""模式二直播轮播、常驻弹幕插播与单条常驻 FFmpeg 不断流 RTMP 推流管道。

核心设计：
1. PlaylistLiveController：轮播预制素材库，常驻后台线程按 FIFO 生成弹幕/动作片，完成后自动排入下一播位；
2. ContinuousRTMPSink：维护**唯一一条常驻 FFmpeg 推流主进程**（stdin 接收统一参数的 MPEG-TS 流），
   每播完一段成片无缝向同一管道喂入下一段（若缺音轨自动补齐等长静音），
   彻底避免每段重启 FFmpeg 引起的断流、黑屏与重连。
"""
from __future__ import annotations

import logging
import queue
import shutil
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
        self._stream_stop_event = threading.Event()
        self._stream_thread: threading.Thread | None = None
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

    def start_streaming(self, sink: "ContinuousRTMPSink") -> None:
        """在后台线程中以单条常驻推流管道持续轮播 + 无缝插播弹幕回复。"""
        if self._stream_thread is not None and self._stream_thread.is_alive():
            return
        self._stream_stop_event.clear()
        sink.start()

        def _loop() -> None:
            try:
                while not self._stream_stop_event.is_set():
                    kind, clip = self.next_clip()
                    LOG.info("持续推流当前播位 [%s]: %s", kind, clip.name)
                    sink.feed_clip(clip, stop_event=self._stream_stop_event)
            except Exception:
                LOG.exception("持续推流循环异常中止")
            finally:
                sink.close()

        self._stream_thread = threading.Thread(target=_loop, name="lanjuan-rtmp-loop", daemon=True)
        self._stream_thread.start()

    def stop_streaming(self) -> None:
        self._stream_stop_event.set()
        if self._stream_thread is not None:
            self._stream_thread.join(timeout=8.0)
            self._stream_thread = None

    def status(self) -> dict[str, int | bool]:
        return {
            "worker_alive": self._worker_thread is not None and self._worker_thread.is_alive(),
            "streaming_alive": self._stream_thread is not None and self._stream_thread.is_alive(),
            "prebuilt_count": len(self._prebuilt_clips),
            "pending_requests": self._pending_requests.qsize(),
            "ready_replies": self._ready_replies.qsize(),
        }

    def stop(self) -> None:
        self.stop_streaming()
        self._stop_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None


def _clip_has_audio(clip_path: Path) -> bool:
    if shutil.which("ffprobe") is None:
        return True
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index",
            "-of",
            "csv=p=0",
            str(clip_path),
        ]
    ).decode("utf-8").strip()
    return bool(out)


class ContinuousRTMPSink:
    """单条常驻 FFmpeg 不断流推流管道（基于持久 MPEG-TS stdin -> 单路 FLV/RTMP 输出）。

    - 推流主进程全程只启动一次，多段视频无缝拼接喂入，绝不断流重连或黑屏；
    - `output_target` 可为 `rtmp://...` 推流地址，也可为本地 `.flv` / `.mp4` 路径便于本地验证。
    """

    def __init__(
        self,
        output_target: str,
        *,
        width: int = 1080,
        height: int = 1920,
        fps: int = 24,
        video_bitrate: str = "4500k",
        realtime_pace: bool = True,
    ) -> None:
        self.output_target = output_target
        self.width = width
        self.height = height
        self.fps = fps
        self.video_bitrate = video_bitrate
        self.realtime_pace = realtime_pace
        self._pub_proc: subprocess.Popen[bytes] | None = None
        self._write_lock = threading.Lock()

    def start(self) -> None:
        """启动唯一常驻的 FFmpeg 推流主进程。"""
        if self._pub_proc is not None and self._pub_proc.poll() is None:
            return
        if shutil.which("ffmpeg") is None:
            raise RuntimeError("系统未安装 `ffmpeg` 或未加入 PATH，请先安装 FFmpeg。")

        is_rtmp = self.output_target.lower().startswith(("rtmp://", "rtmps://"))
        out_format = ["-f", "flv"] if is_rtmp else []
        cmd = [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            *(["-re"] if self.realtime_pace else []),
            "-fflags",
            "+genpts+discardcorrupt",
            "-f",
            "mpegts",
            "-i",
            "pipe:0",
            "-c:v",
            "copy",
            "-c:a",
            "copy",
            "-bsf:a",
            "aac_adtstoasc",
            *out_format,
            self.output_target,
        ]
        self._pub_proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        LOG.info("单条常驻推流管道已启动 -> %s (%dx%d @ %dfps)", self.output_target, self.width, self.height, self.fps)

    def feed_clip(self, clip_mp4: str | Path, *, stop_event: threading.Event | None = None) -> None:
        """将单段成片规范化为统一 H.264 + AAC MPEG-TS 字节流并无缝写入常驻推流主进程。"""
        if self._pub_proc is None or self._pub_proc.poll() is not None:
            self.start()
        assert self._pub_proc is not None and self._pub_proc.stdin is not None

        clip_path = Path(clip_mp4).resolve()
        has_audio = _clip_has_audio(clip_path)
        if has_audio:
            feeder_cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(clip_path),
                "-map",
                "0:v:0",
                "-map",
                "0:a:0",
            ]
        else:
            feeder_cmd = [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(clip_path),
                "-f",
                "lavfi",
                "-i",
                "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-map",
                "0:v:0",
                "-map",
                "1:a:0",
                "-shortest",
            ]

        feeder_cmd.extend(
            [
                "-vf",
                f"scale={self.width}:{self.height}:flags=lanczos,fps={self.fps}",
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-tune",
                "zerolatency",
                "-b:v",
                self.video_bitrate,
                "-maxrate",
                self.video_bitrate,
                "-bufsize",
                "9000k",
                "-g",
                str(self.fps * 2),
                "-keyint_min",
                str(self.fps * 2),
                "-sc_threshold",
                "0",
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
                "mpegts",
                "-mpegts_flags",
                "+resend_headers",
                "pipe:1",
            ]
        )

        feeder = subprocess.Popen(feeder_cmd, stdout=subprocess.PIPE)
        assert feeder.stdout is not None
        try:
            with self._write_lock:
                while True:
                    if stop_event is not None and stop_event.is_set():
                        feeder.terminate()
                        break
                    chunk = feeder.stdout.read(65536)
                    if not chunk:
                        break
                    self._pub_proc.stdin.write(chunk)
                self._pub_proc.stdin.flush()
        finally:
            feeder.stdout.close()
            feeder.wait()

    def close(self) -> None:
        if self._pub_proc is None:
            return
        try:
            if self._pub_proc.stdin is not None:
                self._pub_proc.stdin.close()
        except OSError:
            pass
        try:
            self._pub_proc.wait(timeout=10.0)
        except subprocess.TimeoutExpired:
            self._pub_proc.kill()
            self._pub_proc.wait()
        self._pub_proc = None
        LOG.info("常驻推流管道已安全关闭。")


# 兼容别名
RTMPStreamSink = ContinuousRTMPSink
