"""Conservative recognition retries and per-line confirmation for live subtitles."""

import re
from collections import defaultdict

import cv2
import numpy as np

from .core import normalize

# Never settle a changed number or negation by comparing scores alone.
CRITICAL = re.compile(
    r"\d+(?:[.,]\d+)*|[+＋−%％-]|ない|ません|ぬ|ず|禁止|無効|不可|未|不"
)


def variants(frame, box, crop):
    """BGR recognition inputs. Preserve the detector's orientation for tilted text."""
    h, w = crop.shape[:2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    contrast = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    enlarged = cv2.resize(crop, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    x, y = np.floor(box.min(axis=0)).astype(int)
    right, bottom = np.ceil(box.max(axis=0)).astype(int)
    pad = max(1, min(4, round(h * 0.09)))
    if abs(bottom - y - h) <= max(2, h * 0.15) and w >= h:
        padded = frame[
            max(0, y - pad) : bottom + pad, max(0, x - pad) : right + pad
        ].copy()
    else:
        padded = cv2.copyMakeBorder(crop, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
    return [padded, enlarged, cv2.cvtColor(contrast, cv2.COLOR_GRAY2BGR)]


def choose_reading(original, alternatives, threshold):
    """Return the selected text/score and whether variants support a later vote."""
    text, score = original
    text = normalize(text)
    if len(text) < 2:
        return original, False
    votes = defaultdict(list)
    for candidate, value in alternatives:
        candidate = normalize(candidate)
        if candidate and value >= max(0.4, threshold - 0.2):
            votes[candidate].append(value)
    for candidate, scores in votes.items():
        if candidate == text or len(candidate) < 2:
            continue
        if (
            sum(score >= threshold for score in scores) >= 2
            and CRITICAL.findall(candidate) == CRITICAL.findall(text)
            and not any(
                max(other) >= threshold
                for key, other in votes.items()
                if key != candidate
            )
        ):
            return (candidate, max(scores)), True
    agrees = votes[text]
    conflict = any(
        max(other) >= threshold for key, other in votes.items() if key != text
    )
    if (
        agrees
        and not conflict
        and max(agrees) >= threshold
        and (score >= 0.45 or len(agrees) >= 2)
    ):
        return (text, max(agrees)), True
    return original, bool(agrees) and not conflict


def skip_symbol(pixels):
    """Two right-facing triangles followed by a solid bar, not a text blacklist."""
    ink = cv2.inRange(pixels[:, :, 1], 0, 163)
    left, top, w, h = cv2.boundingRect(ink)
    if h < 12 or not 1.0 <= w / h <= 1.35:
        return False
    y, x = np.indices((h, w))
    # Compare the silhouette in units of one triangle width.
    x = (x + 0.5) * 2.7 / w
    half_width = 1 - np.abs((y + 0.5) * 2 / h - 1)
    expected = (x >= 2) | (x % 1 <= half_width + 0.07)
    actual = ink[top : top + h, left : left + w] != 0
    return np.mean(actual != expected) < 0.12


def icon_noise(item, frame):
    if (
        frame is None
        or len(item.text) != 1
        or item.confidence >= 0.5
        or item.text.isdigit()
    ):
        return False
    x, y, right, bottom = item.box
    pixels = frame[max(y, 0) : bottom, max(x, 0) : right]
    if not pixels.size or pixels.size > 3 * 160 * 160:
        return False
    colors = pixels.reshape(-1, 3)
    spread = colors.std(axis=0)
    # Multicolored icons, single-channel highlights or tiny low-contrast fragments.
    return (
        skip_symbol(pixels)
        or (item.confidence < 0.35 and len(np.unique(colors // 48, axis=0)) >= 32)
        or (
            spread.min() < 6
            and spread.max() > 55
            and 0.7 <= (right - x) / (bottom - y) <= 1.4
        )
        or (item.confidence < 0.20 and bottom - y <= 11 and spread.max() < 30)
    )


def assess_lines(item, old, threshold):
    """Same-position, exact text only. Keep raw scores separate from acceptance."""
    same = old and old["text"] == item.text
    previous = old.get("members", ()) if same else ()
    counts = []
    blocked = pending = False
    for index, line in enumerate(item.members):
        prior = previous[index] if index < len(previous) else {}
        repeated = prior.get("text") == line.text
        eligible = (
            line.confidence >= max(0.45, threshold - 0.10)
            and len(line.text) >= 2
            and not CRITICAL.search(line.text)
            and line.retry_supported
        )
        count = (
            min(3, 1 + (prior.get("observations", 0) if repeated else 0))
            if eligible
            else 0
        )
        counts.append(count)
        if line.confidence >= threshold or count >= 3:
            continue
        # Hold an already accepted exact reading through moderate score jitter.
        if (
            repeated
            and not old["low_confidence"]
            and line.confidence >= max(0.45, threshold - 0.15)
        ):
            continue
        blocked = True
        pending |= eligible
    return blocked, pending, counts
