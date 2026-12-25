"""Per-region OCR scheduling for the landscape game layout."""

import queue
import threading

import numpy as np

from .core import ChangeGate


class FrameSlots:
    """One replaceable snapshot per region, shared by one OCR worker."""

    def __init__(self):
        self.ready = threading.Condition()
        self.pending = {}

    def submit(self, request):
        with self.ready:
            self.pending[request.right] = request
            self.ready.notify()

    def get(self, timeout=None):
        with self.ready:
            if not self.ready.wait_for(lambda: bool(self.pending), timeout):
                raise queue.Empty
            return self.pending.pop(min(self.pending))  # False (gameplay) first

    def get_nowait(self):
        return self.get(0)

    def qsize(self):
        with self.ready:
            return len(self.pending)

    def empty(self):
        return not self.qsize()

    def clear(self):
        with self.ready:
            self.pending.clear()


def locate_divider(frame, client=None):
    """Find a sustained vertical edge followed by the pale menu gutter.

    The client is used only for scale and orientation. All positions are
    measured in captured pixels, including when the ROI omits the rail.
    """
    height, width = frame.shape[:2]
    scale = height
    if client:
        x, y, r, b = client
        if r - x <= b - y:
            return None
        scale = b - y
    elif width <= height:
        return None
    margin = max(48, round(scale * 0.10))
    if height < 120 or width < margin * 2:
        return None
    sample = frame[:: max(1, height // 96)].astype(np.int16)
    edges = np.abs(np.diff(sample, axis=1)).sum(axis=2)
    support = (edges > 48).mean(axis=0)
    gutter = max(4, round(scale * 0.028))
    candidates = []
    for edge in np.flatnonzero(support >= 0.76):
        col = int(edge + 1)
        if not margin <= col <= width - margin:
            continue
        strip = sample[:, col : col + gutter]
        if (strip.min(axis=2) > 207).mean() < 0.91 or strip.std() > 22:
            continue
        # Exclude uniform letterboxing, grid borders and plain white margins.
        before = sample[:, col - gutter : col]
        after = sample[:, col + gutter : col + 2 * margin]
        if before.std() < 18 or (after.min(axis=2) < 190).mean() < 0.01:
            continue
        candidates.append((support[edge] * edges[:, edge].mean(), col))
    return max(candidates)[1] if candidates else None


class PanelGate(ChangeGate):
    """Menu animation outside the text should not re-run OCR every frame."""

    menu = False

    def significant(self, first, second, minimum=8):
        if first is None or first.shape != second.shape:
            return True
        if not self.menu:
            return super().significant(first, second, minimum)
        # During full-panel surveys ignore the small animated badge area.
        # Check actual labels separately on every frame, including scrolls.
        threshold = max(12, minimum, first.size * 0.005)
        return np.count_nonzero(np.abs(first - second) > 36) >= threshold

    def measure(self, first, second, survey=False):
        if (
            not self.menu
            or not self.boxes
            or first is None
            or first.shape != second.shape
        ):
            return super().measure(first, second, survey)
        for x, y, r, b in self.boxes:
            # Exclude padding where notification badges overlap the detector box.
            inset = (b - y) // 12
            area = np.s_[
                y // 2 + inset : (b + 1) // 2 - inset,
                x // 2 + inset : (r + 1) // 2 - inset,
            ]
            if self.significant(first[area], second[area]):
                return True
        return False
