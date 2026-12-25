"""Pixel evidence for completed Uma Musume dialogue, independent of OCR scores."""

from dataclasses import dataclass

import cv2
import numpy as np

from .advance import DialoguePanel, advance_visible, green_mask
from .home_dialogue import home_changed, home_ink

# Comparison only. Never normalize the actual source, cache key or translation.
PUNCTUATION = str.maketrans("～〜！？、，。；：", "~~!?,,.;:")


def body_text(items):
    return "".join(item.text.replace("\n", "") for item in items).translate(PUNCTUATION)


def inside(box, area):
    x, y, r, b = box
    left, top, right, bottom = area
    return 2 * left <= x + r < 2 * right and 2 * top <= y + b < 2 * bottom


def crop(frame, box):
    left, top, right, bottom = box
    return frame[top:bottom, left:right]


def strokes(body):
    # Solid brown interiors must persist. A wider band absorbs changes to the
    # antialiased edges as pale scenery moves behind the lettering.
    strong = cv2.inRange(body, (104, 48, 6), (145, 86, 46))
    # Compression and translucency shift individual channels at stroke edges.
    # A brown core is unchanged if the other frame still has dark ink there.
    weak = cv2.inRange(cv2.cvtColor(body, cv2.COLOR_RGB2GRAY), 30, 178)
    return strong, weak


def speaker_changed(before, after):
    # The bounding rectangle includes moving scenery around the rounded badge
    # and sometimes a strip above it. Only compare the white lettering inside.
    h, w = before.shape
    dx = min(w // 6, h // 2)
    dy = h // 6
    a, b = (image[dy : h - dy, dx : w - dx] for image in (before, after))
    lost = (a >= 234) & (b < 192)
    gained = (b >= 234) & (a < 192)
    return np.count_nonzero(lost | gained) > max(6, round(h * h * 0.004))


@dataclass
class CompletedDialogue:
    panel: DialoguePanel
    items: tuple
    strong: np.ndarray
    weak: np.ndarray
    name: np.ndarray | None
    home_reference: np.ndarray | None = None
    review_due: float | None = None
    review_queued: bool = False

    def covers(self, box):
        return inside(box, self.panel.body) or (
            self.panel.header is not None and inside(box, self.panel.header)
        )

    @staticmethod
    def interior(mask):
        # Exclude the curved outer corners and marker shadow.
        h, w = mask.shape
        dx, dy = round(0.045 * w), round(0.08 * h)
        return mask[: h - dy, dx : w - dx]

    @classmethod
    def start(cls, panel, frame, items):
        if not panel.complete or (
            panel.header is not None and not advance_visible(frame, panel.body)
        ):
            return None
        body = crop(frame, panel.body)
        strong, weak = strokes(body)
        uncovered = strong.copy()
        left, top, _, _ = panel.body
        # Do not freeze an unrelated panel just because a marker was detected.
        for item in items:
            x, y, r, b = item.box
            patch = strong[max(0, y - top) : b - top, max(0, x - left) : r - left]
            if not patch.size or cv2.countNonZero(patch) < 8:
                return None
            uncovered[
                max(0, y - top - 4) : b - top + 4, max(0, x - left - 4) : r - left + 4
            ] = 0
        # Do not lock a partial first recognition with a missing line.
        if cv2.countNonZero(cls.interior(uncovered)) > max(
            12, 0.02 * cv2.countNonZero(strong)
        ):
            return None
        name = (
            cv2.cvtColor(crop(frame, panel.header), cv2.COLOR_RGB2GRAY)
            if panel.header is not None
            else None
        )
        reference = None
        if panel.header is None:
            reference = home_ink(frame, panel.body)
            if reference is None:
                return None
        return cls(panel, tuple(items), strong, weak, name, reference)

    def change(self, frame):
        """Return what to withdraw immediately, independent of marker blinking."""
        if self.home_reference is not None:
            ink = home_ink(frame, self.panel.body)
            return "ink" if home_changed(self.home_reference, ink) else None
        body = crop(frame, self.panel.body)
        if (
            body.shape[:2] != self.strong.shape
            or np.mean(body[::4, ::4].min(axis=2) >= 170) < 0.42
        ):
            return "panel"
        if self.name is not None:
            header = crop(frame, self.panel.header)
            if header.shape[:2] != self.name.shape:
                return "panel"
            if cv2.countNonZero(green_mask(header[::2, ::2])) < self.name.size * 0.08:
                return "panel"
            if speaker_changed(self.name, cv2.cvtColor(header, cv2.COLOR_RGB2GRAY)):
                return "panel"
        strong, weak = strokes(body)
        removed = cv2.subtract(self.strong, weak)
        added = cv2.subtract(strong, self.weak)
        h = strong.shape[0]
        changed = self.interior(cv2.bitwise_or(added, removed))
        if cv2.countNonZero(changed) >= max(4, round(h * h / 5000)):
            return "ink"
        return None

    def reconcile(self, items, now):
        """Keep original OCR members and positions during a single uncertain read."""
        self.review_queued = False
        current = [item for item in items if inside(item.box, self.panel.body)]
        # Home text is verified every capture, including punctuation and digits.
        # An OCR scan for an unrelated animated banner must not replace it.
        if self.home_reference is not None or body_text(current) == body_text(
            self.items
        ):
            self.review_due = None
        elif self.review_due is None:
            self.review_due = now + 0.25
        elif now >= self.review_due:
            return None
        others = [item for item in items if not inside(item.box, self.panel.body)]
        return sorted(
            [*others, *self.items], key=lambda item: (item.box[1], item.box[0])
        )
