"""HWND WGC capture through the project's isolated interpreter and bounded IPC.

This module is also the child entrypoint. Keep imports independent of Qt,
YAML, OCR and translation so .venv-wgc needs only its existing capture dependencies.
"""

import json
import os
import struct
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .capture_geometry import client_crop, window_surface

ROOT = Path(__file__).resolve().parents[2]
MAX_FRAME = 128 * 1024 * 1024
MAX_HEADER = 16384


def read_exact(stream, count):
    result = bytearray()
    while len(result) < count:
        part = stream.read(count - len(result))
        if not part:
            raise EOFError("WGC 捕获进程已关闭管道")
        result.extend(part)
    return bytes(result)


def read_packet(stream):
    length = struct.unpack("<I", read_exact(stream, 4))[0]
    if not 0 < length <= MAX_HEADER:
        raise ValueError("WGC 帧元数据长度异常")
    header = json.loads(read_exact(stream, length))
    count = header.get("bytes", 0)
    if type(count) is not int or not 0 <= count <= MAX_FRAME:
        raise ValueError("WGC 帧数据长度异常")
    return header, read_exact(stream, count)


def write_packet(stream, header, data=b""):
    encoded = json.dumps({**header, "bytes": len(data)}).encode("utf-8")
    if len(encoded) > MAX_HEADER or len(data) > MAX_FRAME:
        raise ValueError("WGC 数据超出大小限制")
    stream.write(struct.pack("<I", len(encoded)))
    stream.write(encoded)
    stream.write(data)
    stream.flush()


def local_roi(region, geometry):
    x, y, right, bottom = geometry.client
    a, b, c, d = region.crop
    mx, my = region.monitor[:2]
    roi = (a + mx - x, b + my - y, c + mx - x, d + my - y)
    if not (0 <= roi[0] < roi[2] <= right - x and 0 <= roi[1] < roi[3] <= bottom - y):
        raise ValueError("识别区域不在游戏客户区内")
    return roi


class WgcCapture:
    """One pending grab and one completed frame; never queue capture backlog."""

    def __init__(self, region, geometry, *, root=ROOT, process_factory=subprocess.Popen,
                 clock=time.monotonic, validator=window_surface, capture_hz=4):
        self.clock = clock
        self.validator = validator
        self.region, self.geometry = region, geometry
        self.roi = local_roi(region, geometry)
        self.generation = uuid.uuid4().hex
        self.lock = threading.Lock()
        self.closed = False
        self.pending = False
        self.latest = None
        self.error = ""
        self.started = self.last_reply = self.clock()
        self.received = False
        self.sequence = 0
        self.captured_at = None
        python = Path(root) / ".venv-wgc/Scripts/python.exe"
        if not python.exists():
            raise RuntimeError("缺少窗口捕获环境，请运行 Prepare-Environment.bat 准备 .venv-wgc")
        env = dict(os.environ, PYTHONPATH=str(Path(root) / "src"), PYTHONUTF8="1")
        logs = Path(root) / "logs"
        logs.mkdir(exist_ok=True)
        self.log = (logs / f"wgc-{self.generation}.log").open("wb")
        try:
            self.process = process_factory(
                [str(python), "-u", "-m", "umaocr.window_capture"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log,
                env=env, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            self._send({"op": "start", "generation": self.generation,
                        "geometry": asdict(geometry), "roi": self.roi,
                        "interval_ms": max(1, round(1000 / capture_hz))})
            self.reader = threading.Thread(target=self._read, daemon=True, name="WGC-pipe")
            self.reader.start()
        except BaseException:
            if hasattr(self, "process"):
                self.process.kill()
                self.process.wait()
            self.log.close()
            raise

    def _send(self, command):
        self.process.stdin.write((json.dumps(command) + "\n").encode("utf-8"))
        self.process.stdin.flush()

    def _read(self):
        try:
            while not self.closed:
                header, data = read_packet(self.process.stdout)
                with self.lock:
                    if self.closed:
                        return
                    self.last_reply = self.clock()
                    if header.get("generation") != self.generation:
                        raise ValueError("WGC 捕获代次不匹配")
                    status = header.get("status")
                    if status == "error":
                        raise RuntimeError(header.get("error", "窗口捕获失败"))
                    if status in ("frame", "idle"):
                        self.pending = False
                    if status != "frame":
                        continue
                    w, h = header["size"]
                    seq = header["sequence"]
                    if (header.get("identity") != list(self.geometry.identity)
                            or header.get("client_size") != [self.geometry.client[2] - self.geometry.client[0],
                                                             self.geometry.client[3] - self.geometry.client[1]]
                            or (w, h) != (self.roi[2] - self.roi[0], self.roi[3] - self.roi[1])
                            or len(data) != w * h * 3 or seq <= self.sequence
                            or not isinstance(header.get("captured_at"), (int, float))):
                        raise ValueError("WGC 帧身份、尺寸或序号不匹配")
                    self.latest = np.frombuffer(data, np.uint8).reshape(h, w, 3).copy()
                    self.captured_at = header["captured_at"]
                    self.received = True
                    self.sequence = seq
        except Exception as error:
            with self.lock:
                if not self.closed:
                    self.error = str(error)
                self.pending = False

    def grab(self):
        try:
            client, _ = self.validator(self.geometry.hwnd, self.geometry.pid)
            if (client[2] - client[0], client[3] - client[1]) != (
                    self.geometry.client[2] - self.geometry.client[0],
                    self.geometry.client[3] - self.geometry.client[1]):
                raise ValueError("游戏客户区尺寸已变化")
        except (ValueError, OSError) as error:
            with self.lock:
                self.latest = None
                self.error = f"捕获目标已失效，请重建会话：{error}"
            raise
        with self.lock:
            if self.closed:
                raise RuntimeError("WGC 捕获对象已关闭")
            if self.error or self.process.poll() is not None:
                raise RuntimeError(self.error or "WGC 捕获子进程异常退出")
            now = self.clock()
            if (not self.received and now - self.started > 15) or now - self.last_reply > 15:
                raise RuntimeError("WGC 等待首帧或捕获进程响应超过 15 秒，请刷新重试")
            # WGC only emits changed surfaces. Retain one validated image for
            # stability polls and manual refresh on otherwise static pages.
            frame = self.latest.copy() if self.latest is not None else None
            self.grabbed_at = self.captured_at
            self.grabbed_token = (self.generation, self.sequence) if frame is not None else None
            if not self.pending:
                self._send({"op": "grab"})
                self.pending = True
            return frame

    def update_target(self, region, geometry):
        # Engine rebuilds for identity, ROI, size or DPI changes. A move does
        # not alter client pixels and does not restart the capture session.
        if geometry.layout != self.geometry.layout or local_roi(region, geometry) != self.roi:
            raise ValueError("WGC 目标或布局变化需要重建捕获")
        with self.lock:
            self.region, self.geometry = region, geometry

    def close(self):
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.latest = None
        try:
            self._send({"op": "close"})
        except (OSError, ValueError):
            pass
        try:
            self.process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait(timeout=2)
        self.reader.join(timeout=.5)
        for stream in (self.process.stdin, self.process.stdout, self.log):
            try:
                stream.close()
            except OSError:
                pass  # Windows buffered stdin can be broken after child exit.


def worker():
    from windows_capture import WindowsCapture

    command = json.loads(sys.stdin.buffer.readline())
    generation = command["generation"]
    geometry, roi = command["geometry"], command["roi"]
    hwnd, pid = geometry["hwnd"], geometry["pid"]
    expected = (geometry["client"][2] - geometry["client"][0], geometry["client"][3] - geometry["client"][1])
    output_lock, lock = threading.Lock(), threading.Lock()
    latest, error, sequence = None, "", 0
    started = time.monotonic()
    closed = threading.Event()

    def send(header, data=b""):
        with output_lock:
            write_packet(sys.stdout.buffer, {"generation": generation, **header}, data)

    try:
        window_surface(hwnd, pid)
        capture = WindowsCapture(window_hwnd=hwnd, cursor_capture=False, draw_border=False,
                                 minimum_update_interval=command["interval_ms"])

        @capture.event
        def on_frame_arrived(frame, control):
            nonlocal latest, error, sequence
            try:
                client, surfaces = window_surface(hwnd, pid)
                if (client[2] - client[0], client[3] - client[1]) != expected:
                    raise ValueError("游戏客户区尺寸已变化")
                a, b, c, d = client_crop((frame.width, frame.height), client, surfaces)
                x, y, right, bottom = roi
                pixels = frame.frame_buffer[b + y:b + bottom, a + x:a + right, :3][:, :, ::-1].copy()
                after, _ = window_surface(hwnd, pid)
                if after != client:
                    return
                with lock:
                    sequence += 1
                    latest = ({"status": "frame", "identity": [pid, hwnd], "sequence": sequence,
                               "captured_at": time.monotonic(), "client_size": expected,
                               "size": [pixels.shape[1], pixels.shape[0]]}, pixels.tobytes())
            except Exception as exc:
                with lock:
                    error = str(exc)
                    latest = None

        @capture.event
        def on_closed():
            closed.set()

        controller = capture.start_free_threaded()
        try:
            send({"status": "ready"})
            for raw in sys.stdin.buffer:
                request = json.loads(raw)
                if request["op"] == "close":
                    break
                if request["op"] != "grab":
                    raise ValueError("未知 WGC 命令")
                window_surface(hwnd, pid)
                with lock:
                    packet, latest = latest, None
                    failure = error
                if failure or closed.is_set():
                    raise RuntimeError(failure or "游戏捕获会话已关闭")
                if packet:
                    send(*packet)
                elif sequence == 0 and time.monotonic() - started > 15:
                    raise RuntimeError("WGC 15 秒内没有收到首帧")
                else:
                    send({"status": "idle"})
        finally:
            controller.stop()
            controller.wait()
    except Exception as exc:
        send({"status": "error", "error": str(exc)})
        print(str(exc), file=sys.stderr, flush=True)


if __name__ == "__main__":
    worker()
