"""Find the slanted translucent home-screen dialogue without a speaker badge."""

import cv2
import numpy as np


def _side(gray, top, bottom, expected, *, right=False):
    """Locate a narrow white rim sloping left, distinct from a flat white menu."""
    height = bottom - top
    ys = np.arange(top + height // 8, bottom - height // 8)
    radius = round(height * 0.16)
    offsets = np.arange(-radius, radius + 1)
    xs = expected + offsets - np.rint((ys[:, None] - top) * 0.14).astype(int)
    band = gray[ys[:, None], xs.clip(0, gray.shape[1] - 1)]
    scores = (band >= 241).mean(axis=0)
    gap = max(3, round(height * 0.055))
    peaks = scores[gap:-gap]
    # A pale sleeve can merge with the inner edge of the right rim.
    outside = (
        scores[2 * gap :]
        if right
        else np.maximum(scores[: -2 * gap], scores[2 * gap :])
    )
    contrast = peaks - outside
    valid = np.flatnonzero((peaks >= 0.52) & (contrast >= (0.20 if right else 0.33)))
    if not valid.size:
        return None
    best = valid[np.argmax(peaks[valid] + contrast[valid])]
    return int(expected + offsets[best + gap])


def _outline(gray, x, center, pitch):
    # The home panel has room for three lines, even when the last line is short.
    left, right = x, x + round(pitch * 11)
    if right >= gray.shape[1]:
        return None
    top = round(center - 1.16 * pitch)
    bottom = round(center + 3.16 * pitch)
    radius = max(2, round(pitch * 0.25))
    if top < 0 or bottom >= gray.shape[0]:
        return None
    edges = []
    for y in (top, bottom):
        start = max(0, y - radius)
        band = gray[start : y + radius + 1, left:right]
        score = np.mean(band >= 241, axis=1)
        if score.max() < 0.78:
            return None
        edges.append(start + int(score.argmax()))
    top, bottom = edges
    height = bottom - top
    if height < 36:
        return None
    a = _side(gray, top, bottom, x - round(height * 0.18))
    b = _side(gray, top, bottom, x + round(height * 3.0), right=True)
    if a is None or b is None or not 3.02 <= (b - a) / height <= 3.34:
        return None
    # Keep a rectangular interior clear of scenery beyond the sloping sides.
    body = (a, top, b - round(height * 0.1), bottom + 1)
    if np.mean(gray[top:bottom, left:right] > 170) < 0.65:
        return None
    return body


def home_ink(frame, body):
    left, top, right, bottom = body
    patch = frame[top:bottom, left:right]
    if patch.shape[:2] != (bottom - top, right - left):
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
    margin = max(2, round(len(gray) * 0.08))
    if np.mean(gray > 170) < 0.6:
        return None
    # Keep the bright rims as independent evidence that the bubble is present.
    for rim in (gray[:3], gray[-3:]):
        if (rim >= 236).mean(axis=1).max() < 0.6:
            return None
    ink = gray[margin:-margin, margin:-margin]
    return ink.copy() if np.count_nonzero(ink < 110) >= 30 else None


def home_changed(before, after):
    # Count only ink-to-paper transitions. Antialiased edges can vary even
    # when the actual strokes stay fixed over the moving character.
    if after is None or before.shape != after.shape:
        return True
    changed = ((before < 110) & (after > 180)) | ((after < 110) & (before > 180))
    return np.count_nonzero(changed) >= max(3, round(before.shape[0] ** 2 / 2400))


def home_body(frame):
    """Require aligned brown lines, a pale fill and four matching rim segments."""
    mask = cv2.inRange(frame, (80, 32, 0), (155, 105, 83))
    width = max(15, min(45, frame.shape[1] // 52)) | 1
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, width), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows = sorted(
        (y, x, h)
        for x, y, w, h in map(cv2.boundingRect, contours)
        if h >= 7 and w >= 4 * h
    )
    gray = None
    for i, (y, x, h) in enumerate(rows):
        for ny, nx, nh in rows[i + 1 :]:
            if ny - y > 2.2 * h:
                break
            if abs(x - nx) > h * 0.45 or abs(h - nh) > h * 0.3 or ny - y < 1.22 * h:
                continue
            if gray is None:
                gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
            pitch = ny - y
            # Either the first or the second line can start with punctuation.
            for offset in (0, 1):
                body = _outline(gray, x, y + h / 2 - offset * pitch, pitch)
                if body is not None:
                    return body
    return None
