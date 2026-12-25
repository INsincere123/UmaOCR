"""Run only with .venv-wgc; capture one explicit test window, never all desktop windows."""

import argparse
import json
import threading
import time
from pathlib import Path

import numpy as np
from windows_capture import WindowsCapture


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--hwnd", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    ready = threading.Event()
    result = {}
    started = time.perf_counter()
    capture = WindowsCapture(
        window_hwnd=args.hwnd, cursor_capture=False, draw_border=False
    )

    @capture.event
    def on_frame_arrived(frame, control):
        # The probe's window is solid green; ignore frame border pixels.
        rgb = frame.frame_buffer[:, :, :3][:, :, ::-1]
        center = rgb[
            rgb.shape[0] // 4 : rgb.shape[0] * 3 // 4,
            rgb.shape[1] // 4 : rgb.shape[1] * 3 // 4,
        ]
        result.update(
            shape=list(rgb.shape),
            median_rgb=np.median(center, axis=(0, 1)).tolist(),
            first_frame_ms=round((time.perf_counter() - started) * 1000, 2),
        )
        control.stop()
        ready.set()

    @capture.event
    def on_closed():
        ready.set()

    controller = capture.start_free_threaded()
    if not ready.wait(15):
        controller.stop()
        raise RuntimeError("WGC frame timeout")
    controller.wait()
    if not result:
        raise RuntimeError("WGC closed without frame")
    red, green, blue = result["median_rgb"]
    result["passed"] = green > 180 and red < 80 and blue < 80
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    if not result["passed"]:
        raise RuntimeError(f"WGC test window color mismatch: {result}")


if __name__ == "__main__":
    main()
