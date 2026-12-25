"""Uma Musume story badges and stable slanted home-screen dialogue."""

from dataclasses import dataclass

import cv2
import numpy as np

from .home_dialogue import home_body, home_changed, home_ink


@dataclass(frozen=True)
class DialoguePanel:
    header: tuple[int, int, int, int] | None
    body: tuple[int, int, int, int]
    complete: bool


def green_mask(frame):
    red, green, blue = frame.astype(np.int16).transpose(2, 0, 1)
    return (
        (green > 135) & (green > red * 1.25) & (green > blue * 1.2) & (red < 190)
    ).astype(np.uint8) * 255


def advance_visible(frame, body, *, search_height=0.25):
    """Small green continuation triangle in the lower right, outside text ink."""
    left, top, right, bottom = map(int, body)
    width, height = right - left, bottom - top
    area = frame[
        max(top, bottom - round(height * search_height)) : bottom,
        max(left, right - round(width * 0.25)) : right,
    ]
    if not area.size:
        return False
    # The thin outline touches the advance marker. At enlarged window sizes a
    # fixed 3px opening leaves them connected, turning the marker into a wide
    # contour that fails the triangle test. Scale separation with the body.
    kernel = max(3, round(width / 640 * 3)) | 1
    mask = cv2.morphologyEx(
        green_mask(area), cv2.MORPH_OPEN, np.ones((kernel, kernel), np.uint8)
    )
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        polygon = cv2.approxPolyDP(contour, cv2.arcLength(contour, True) * 0.07, True)
        if (
            3 <= len(polygon) <= 4
            and max(5, width * 0.025) <= w <= width * 0.10
            and max(4, height * 0.035) <= h <= height * 0.22
            and 0.7 <= w / h <= 2.8
            and 0.28 <= cv2.contourArea(contour) / (w * h) <= 0.85
        ):
            return True
    return False


def dialogue_panels(frame):
    if frame is None or not frame.size:
        return ()
    height, width = frame.shape[:2]
    scale = min(1.0, 960 / max(height, width))
    image = (
        cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        if scale < 1
        else frame
    )
    mask = green_mask(image)
    if not cv2.countNonZero(mask):
        return ()
    # Erosion/opening removes the thin body outline but retains the solid badge.
    # Use native-pixel scale: a small badge inside a large desktop capture
    # becomes only a dozen pixels tall here. A fixed 5px kernel fragments its
    # green ground around the white name glyphs and loses the entire dialogue.
    badge_kernel = max(3, int(np.ceil(5 * scale))) | 1
    solid = cv2.morphologyEx(
        mask, cv2.MORPH_OPEN, np.ones((badge_kernel, badge_kernel), np.uint8)
    )
    contours, _ = cv2.findContours(solid, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    outlined = mask.copy()
    # A user ROI may cut through the rounded border. Join only green border
    # contacts on that ROI edge; do not close gaps across the panel interior.
    for edge in (outlined[:, 0], outlined[:, -1], outlined[0, :], outlined[-1, :]):
        points = np.flatnonzero(edge)
        if len(points) >= 2 and points[-1] - points[0] >= 20 * scale:
            edge[points[0] : points[-1] + 1] = 255
    outlines, _ = cv2.findContours(outlined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    sh, sw = mask.shape
    pale_mask = (image.min(axis=2) >= 170).astype(np.uint8)
    _, _, pale_stats, _ = cv2.connectedComponentsWithStats(pale_mask, connectivity=8)
    found = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (
            w >= max(40 * scale, sw * 0.06)
            and h >= max(9 * scale, sh * 0.008)
            and 2.5 <= w / h <= 18
        ):
            continue
        inside = image[y : y + h, x : x + w]
        white = np.mean(inside.min(axis=2) >= 215)
        if white < 0.025 or np.mean(mask[y : y + h, x : x + w] > 0) < 0.40:
            continue
        candidates = []
        for outline in outlines:
            a, b, bw, bh = cv2.boundingRect(outline)
            if not (
                a <= x + 3
                and b <= y + h
                and a + bw >= x + w - 3
                and bw >= w * 1.25
                and bw >= bh * 1.6
                and bh >= h * 2.3
                and b + bh > y + h * 2.3
                and bh <= h * 12
                and x - a <= bw * 0.25
            ):
                continue
            pale = image[y + h : b + bh, a : a + bw]
            if not pale.size or np.mean(pale.min(axis=2) >= 170) < 0.45:
                continue
            # Closed border or clipped dialogue reaching an ROI edge.
            clipped = a <= 1 or b <= 1 or a + bw >= sw - 1 or b + bh >= sh - 1
            if cv2.contourArea(outline) < bw * bh * 0.50 and not clipped:
                continue
            candidates.append((a, max(b, y + h), a + bw, b + bh))
        if not candidates:
            # The game/client edge may clip a border inside a larger capture.
            # Pair the badge with its pale body and require green border evidence
            # below the badge, rather than treating every pale surface as dialogue.
            for a, b, bw, bh, area in pale_stats[1:]:
                if not (
                    a <= x + 3
                    and a + bw >= x + w - 3
                    and x - a <= bw * 0.25
                    and bw >= w * 1.25
                    and bw >= bh * 1.6
                    and h * 2.3 <= bh <= h * 12
                    and b <= y + h * 1.3
                    and b + bh >= y + h * 2.3
                    and area >= bw * bh * 0.45
                ):
                    continue
                left, top = max(0, a - 4), max(y + h + 3, b)
                right, bottom = min(sw, a + bw + 4), min(sh, b + bh + 4)
                rim = mask[top:bottom, left:right].copy()
                if rim.shape[0] > 10 and rim.shape[1] > 10:
                    rim[:-5, 5:-5] = 0
                if np.count_nonzero(rim) >= bw * 0.12:
                    candidates.append(
                        (int(a), int(max(b, y + h)), int(a + bw), int(b + bh))
                    )
            if not candidates:
                continue
        body = min(candidates, key=lambda box: (box[2] - box[0]) * (box[3] - box[1]))
        header = tuple(round(v / scale) for v in (x, y, x + w, y + h))
        body = tuple(round(v / scale) for v in body)
        panel = DialoguePanel(header, body, advance_visible(frame, body))
        if not any(
            abs(old.body[0] - body[0]) < 4 and abs(old.body[1] - body[1]) < 4
            for old in found
        ):
            found.append(panel)
    return tuple(found)


class AdvanceDetector:
    """Confirm story dialogue by marker and home dialogue by stable ink."""

    def __init__(self):
        self.panel = None
        self.locked = None
        self.next_search = 0.0
        self.visible = False
        self.last_body = None
        self.home_since = None
        self.home_reference = None

    def _observe_home(self, frame, now):
        ink = home_ink(frame, self.panel.body)
        if ink is None:
            self.panel = self.home_reference = self.home_since = None
            self.next_search = now
            return None
        if self.home_reference is None or home_changed(self.home_reference, ink):
            self.home_since = now
            self.home_reference = ink
            self.panel = DialoguePanel(None, self.panel.body, False)
        elif not self.panel.complete and now - self.home_since >= .20:
            self.panel = DialoguePanel(None, self.panel.body, True)
            return self.panel.body
        return None

    def observe(self, frame, now, active):
        panel = self.panel
        if panel is not None and panel.header is None:
            return self._observe_home(frame, now)
        if panel is not None:
            left, top, right, bottom = panel.body
            visible = advance_visible(frame, panel.body)
            # On cropped captures the pale body may end above the marker.
            # Its lower edge becomes detectable only once the marker appears.
            edge = frame.shape[0]
            if not visible and bottom == edge:
                # A pale floor may join the clipped bubble when its rim is open.
                # Search higher for the returning marker, then revalidate the panel.
                visible = advance_visible(frame, panel.body, search_height=0.5)
            if not visible and bottom <= edge <= bottom + (bottom - top) * 0.55:
                width = frame.shape[1]
                if width - right <= (right - left) * 0.3:
                    right = width
                if (right, edge) != panel.body[2:]:
                    visible = advance_visible(frame, (left, top, right, edge))
            rising = visible and not self.visible
            if not visible:
                self.visible = False
            if not rising and (not active or now < self.next_search):
                return None
        elif not active or now < self.next_search:
            return None
        # Revalidate the badge and outline on a rising edge. A previous panel
        # may now contain a skill list or an unrelated green control.
        self.next_search = now + 0.35
        panels = dialogue_panels(frame)
        self.panel = next(
            (p for p in panels if p.complete), panels[0] if panels else None
        )
        if self.panel is None:
            body = home_body(frame)
            if body is not None:
                self.panel = DialoguePanel(None, body, False)
                self.visible = False
                return self._observe_home(frame, now)
        visible = bool(self.panel and self.panel.complete)
        rising = visible and not self.visible
        self.visible = visible
        if not rising:
            return None
        left, top, right, bottom = self.panel.body
        # A blinking marker alone must not retrigger full OCR.
        ink = frame[top:bottom:2, left:right:2].min(axis=2) < 155
        ink[3 * ink.shape[0] // 4 :, 3 * ink.shape[1] // 4 :] = False
        previous, self.last_body = self.last_body, ink
        if (
            previous is not None
            and previous.shape == ink.shape
            and np.count_nonzero(ink != previous) < 4
        ):
            return None
        return self.panel.body
