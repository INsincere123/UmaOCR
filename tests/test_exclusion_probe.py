from types import SimpleNamespace

import numpy as np
import pytest

from umaocr import overlay
from umaocr.core import Region


@pytest.mark.parametrize(
    "captured,expected,passed",
    [
        ((215, 31, 107), (215, 31, 107), True),
        ((23, 89, 141), (23, 89, 141), True),
        ((215, 31, 107), (23, 89, 141), False),
        ((0, 0, 0), (23, 89, 141), False),
    ],
)
def test_real_pixel_probe_requires_visible_control_then_unobscured_backdrop(
    monkeypatch, captured, expected, passed
):
    closed = []
    capture = SimpleNamespace(
        grab=lambda: np.full((48, 48, 3), captured, np.uint8),
        close=lambda: closed.append(True),
    )
    probe = overlay.ExclusionProbe(capture_factory=lambda region: capture)
    probe.probe_region = Region("one", (0, 0, 100, 100), (0, 0, 48, 48))
    results = []
    monkeypatch.setattr(overlay.time, "sleep", lambda seconds: None)
    probe.sample(
        ("one", (0, 0, 100, 100), 96),
        expected,
        SimpleNamespace(emit=lambda *values: results.append(values)),
    )
    assert results[0][1] is passed and closed == [True]
    probe.close()
