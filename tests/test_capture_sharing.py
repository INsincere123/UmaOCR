import sys
from types import SimpleNamespace

import numpy as np
import pytest

from umaocr import capture
from umaocr.core import Region


def test_probe_and_worker_share_output_without_releasing_each_others_camera(
    monkeypatch,
):
    monitors = {"one": (0, 0, 800, 600)}
    monkeypatch.setattr(capture, "native_monitors", lambda: monitors)
    monkeypatch.setattr(capture.DxCapture, "_cameras", {})
    releases = []
    creations = []
    buffer = np.full((50, 100, 3), 123, np.uint8)
    camera = SimpleNamespace(
        grab=lambda **kwargs: buffer, release=lambda: releases.append(True)
    )

    def create(**kwargs):
        creations.append(kwargs)
        return camera

    monkeypatch.setitem(
        sys.modules,
        "dxcam",
        SimpleNamespace(
            __factory=SimpleNamespace(outputs=[[SimpleNamespace(devicename="one")]]),
            create=create,
        ),
    )
    region = Region("one", monitors["one"], (10, 10, 110, 60))
    worker = capture.DxCapture(region)
    probe = capture.DxCapture(region)
    assert len(creations) == 1
    copied = worker.grab()
    buffer[:] = 0
    assert np.all(copied == 123)
    probe.close()
    probe.close()
    assert not releases
    worker.update_region(Region("one", region.monitor, (20, 20, 120, 70)))
    assert worker.region.crop == (20, 20, 120, 70)
    worker.close()
    assert len(releases) == 1 and not capture.DxCapture._cameras
    with pytest.raises(RuntimeError, match="已关闭"):
        worker.grab()


def test_monitor_change_requires_capture_recreation(monkeypatch):
    monitors = {"one": (0, 0, 800, 600), "two": (800, 0, 1600, 600)}
    monkeypatch.setattr(capture, "native_monitors", lambda: monitors)
    monkeypatch.setattr(capture.DxCapture, "_cameras", {})
    camera = SimpleNamespace(grab=lambda **kwargs: None, release=lambda: None)
    monkeypatch.setitem(
        sys.modules,
        "dxcam",
        SimpleNamespace(
            __factory=SimpleNamespace(outputs=[[SimpleNamespace(devicename="one")]]),
            create=lambda **kwargs: camera,
        ),
    )
    worker = capture.DxCapture(Region("one", monitors["one"], (0, 0, 100, 100)))
    try:
        with pytest.raises(ValueError, match="重新建立"):
            worker.update_region(Region("two", monitors["two"], (0, 0, 100, 100)))
    finally:
        worker.close()
