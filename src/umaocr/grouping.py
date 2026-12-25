"""Group OCR lines, attach ruby annotations and match text across frames."""

import re
from dataclasses import dataclass

from .core import TextLine
from .filtering import intersects
from .menu_ocr import is_main_menu
from .ocr_grouping import GroupingRules, group_ocr_lines, paragraph_text

GROUPING_VERSION = "generic-paragraph-v1"


def union(boxes):
    return (
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    )


def iou(a, b):
    area = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(
        0, min(a[3], b[3]) - max(a[1], b[1])
    )
    total = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - area
    return area / total if total > 0 else 0


@dataclass(frozen=True)
class TextItem:
    members: tuple[TextLine, ...]
    ruby_boxes: tuple[tuple[int, int, int, int], ...] = ()

    @property
    def text(self):
        return paragraph_text(self.members)

    @property
    def box(self):
        return union([line.box for line in self.members] + list(self.ruby_boxes))

    @property
    def confidence(self):
        return min(line.confidence for line in self.members)


def ruby_parent(note, bases, manual_boxes):
    """Match a small reading immediately above a kanji, never inline kana."""
    text = "".join(note.text.split())
    kana = re.fullmatch(r"[ぁ-ゖァ-ヺー]{1,12}", text)
    # At small scales OCR sometimes decodes a reading as low-score digits.
    if not kana and not (note.confidence < 0.5 and re.fullmatch(r"[0-9]{3,8}", text)):
        return None
    x, y, right, bottom = note.box
    h = bottom - y
    if h <= 0 or right <= x:
        return None
    matches = []
    for base in bases:
        a, top, b, end = base.box
        height = end - top
        if not (0.23 * height <= h <= 0.69 * height
                and -0.24 * height <= top - bottom <= 0.23 * height
                and top - y >= 0.32 * height
                and a - height * .2 <= x < right <= b + height * .2
                and right - x <= 4 * height):
            continue
        # Approximate full-width glyph positions, allowing OCR padding.
        pitch = (b - a) / len(base.text)
        center = (x + right) / 2
        if not any(abs(a + (i + .5) * pitch - center) <= pitch * 1.1
                   for i, ch in enumerate(base.text) if "一" <= ch <= "鿿"):
            continue
        if any(intersects((x, y, right, end), box) for box in manual_boxes):
            continue
        matches.append(base)
    return matches[0] if len(matches) == 1 else None


def group_lines(lines, *, manual_boxes=()):
    lines = tuple(lines)
    panel = [line for line in lines if line.menu_panel]
    if panel and len(panel) < len(lines):
        outside = [line for line in lines if not line.menu_panel]
        return sorted(group_lines(panel, manual_boxes=manual_boxes)
                      + group_lines(outside, manual_boxes=manual_boxes),
                      key=lambda item: (item.box[1], item.box[0]))
    bases = [line for line in lines if re.search(r"[一-鿿]", line.text)]
    body, readings = [], {}
    for line in lines:
        parent = ruby_parent(line, bases, manual_boxes)
        if parent is None:
            body.append(line)
        else:
            readings.setdefault(parent, []).append(line.box)
    rules = GroupingRules()
    if is_main_menu(body, partial=bool(panel)):
        # Button rows nearly touch. The next button starts after a larger gap.
        rules = GroupingRules(line_gap=.25)
        body = [line for line in body if line.text.rstrip(".") not in {"NE", "NEW"}]
    groups = group_ocr_lines(body, rules=rules, manual_boxes=manual_boxes)
    return [TextItem(parts, tuple(sorted(box for line in parts
                                         for box in readings.get(line, ()))))
            for parts in groups]


def extends_text(item, text, box):
    """Preserve identity across line wraps, never reuse a translation by prefix."""
    before = "".join(text.split())
    after = "".join(item.text.split())
    if not before or len(after) <= len(before) or not after.startswith(before):
        return False
    first = item.members[0].box
    tolerance = min(first[3] - first[1], box[3] - box[1]) / 2
    return abs(first[0] - box[0]) <= tolerance and abs(first[1] - box[1]) <= tolerance


def compatible(item, row):
    old = row.get("members", ())
    if old and extends_text(item, row.get("text", ""), old[0]["box"]):
        return True
    if len(item.members) != len(old):
        return False
    return all(
        iou(line.box, previous["box"]) >= 0.35
        for line, previous in zip(item.members, old)
    )
