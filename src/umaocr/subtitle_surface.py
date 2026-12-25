"""Local RGB analysis for original-position subtitles. No capture or Qt calls."""

from dataclasses import dataclass, replace

import cv2
import numpy as np


@dataclass
class Surface:
    pixels: np.ndarray
    background: tuple
    foreground: tuple
    image: np.ndarray | None = None
    confirming_switch: bool = False


def analyze(pixels, lines, style):
    # Limit sampling cost on unusually large OCR regions.
    h, w = pixels.shape[:2]
    sample = pixels[:: max(1, h // 64), :: max(1, w // 128)]
    bg = np.median(sample.reshape(-1, 3), axis=0).astype(np.uint8)
    level = int(cv2.cvtColor(bg.reshape(1, 1, 3), cv2.COLOR_RGB2GRAY)[0, 0])
    light = level >= 150
    surface = Surface(
        pixels, tuple(map(int, bg)), (71, 44, 30) if light else (250, 251, 255)
    )
    if style == "simple" or h * w > 400_000 or min(h, w) < 5:
        return surface
    if style == "glass":
        surface.image = cv2.GaussianBlur(pixels, (0, 0), min(9, max(3, h / 6)))
        return surface

    gray = cv2.cvtColor(pixels, cv2.COLOR_RGB2GRAY)
    # A saturated green banner may have white lettering despite high luminance.
    dark = light and (
        level > 205
        or np.count_nonzero(gray < level - 55) > np.count_nonzero(gray > level + 45)
    )
    mask = np.zeros_like(gray)
    for x, y, right, bottom in lines:
        area = gray[y:bottom, x:right]
        ink = area < level - 48 if dark else area > level + 44
        if not area.size or not 0.012 <= ink.mean() <= 0.52:
            return surface
        mask[y:bottom, x:right] |= ink.astype(np.uint8)
    if not mask.any():
        return surface
    color = np.median(pixels[mask != 0], axis=0)
    if abs(float(color @ [0.299, 0.587, 0.114]) - level) < 68:
        return surface

    # Reject textured scenery and large solid objects. Only replace the ink
    # and its antialiased fringe, leaving all other pixels transparent.
    if cv2.distanceTransform(mask, cv2.DIST_L2, 3).max() > max(5, min(h, w) * 0.18):
        return surface
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    clean = gray[mask == 0]
    if clean.size < gray.size * 0.14:
        return surface
    spread = clean.std()
    if spread > 22:
        return surface
    if spread < 1.5:
        repaired = np.full_like(pixels, bg)
    else:
        repaired = cv2.inpaint(pixels, mask, 3, cv2.INPAINT_NS)
    surface.foreground = tuple(map(int, color))
    surface.image = np.dstack((repaired, mask * 255))
    return surface


def stable_surface(pixels, lines, style, cached, locked=False):
    if cached is None or cached.pixels.shape != pixels.shape:
        return analyze(pixels.copy(), lines, style)
    # Compare with the last rendered pixels, so gradual changes accumulate.
    delta = cv2.absdiff(cached.pixels, pixels)
    if delta.mean() <= 3 and np.count_nonzero(delta > 18) <= delta.size * 0.005:
        return (
            replace(cached, confirming_switch=False)
            if cached.confirming_switch
            else cached
        )
    if locked and style == "native" and cached.image is not None:
        # Keep the same alpha and foreground, but let the translucent scene move.
        alpha = cached.image[:, :, 3].copy()
        background = cv2.inpaint(pixels, alpha, 3, cv2.INPAINT_NS)
        return replace(cached, pixels=pixels.copy(), image=np.dstack((background, alpha)))
    current = analyze(pixels.copy(), lines, style)
    if style == "native":
        switching = (cached.image is None) != (current.image is None)
        if switching and current.image is None and not cached.confirming_switch:
            # Hold the last good surface for one check, not indefinitely.
            return replace(cached, confirming_switch=True)
        if (
            not switching
            and max(abs(a - b) for a, b in zip(current.foreground, cached.foreground))
            <= 24
        ):
            current.foreground = cached.foreground
    return current


def build_surfaces(frame, specs, style, previous):
    result = {}
    for key, (x, y, right, bottom), lines, locked in specs:
        pixels = frame[y:bottom, x:right]
        if pixels.size:
            result[key] = stable_surface(pixels, lines, style, previous.get(key), locked)
    return result
