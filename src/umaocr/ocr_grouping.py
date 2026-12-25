"""Fast OCR-box grouping. No image, OCR runtime, Qt or model dependencies.

Callers may veto joins using optional visual boundaries. Distances are measured
in local glyph heights, never fixed screen coordinates. Original OCR members
and their confidence are preserved; this module does not rewrite recognition.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class GroupingRules:
    fragment_gap: float = 0.8
    line_gap: float = 0.85
    indent: float = 2.5
    center_offset: float = 1.5
    reject_parallel: bool = False
    height_ratio: float = 1.55


def member(line):
    return bool(line.text) and (line.confidence >= 0.65
                               or line.box[2] - line.box[0] >= (line.box[3] - line.box[1]) * 1.5)


def extent(boxes):
    array = np.asarray(boxes)
    return np.r_[array[:, :2].min(axis=0), array[:, 2:].max(axis=0)]


def reading_rows(lines):
    """Order members by baseline then x, without concatenating their text.

    Match against a glyph anchor, not the expanding union: a chain of inflated
    boxes must not pull the next baseline into the same row. Replace an initial
    short punctuation anchor only when a full-height glyph establishes its row.
    """
    lines = tuple(lines)
    if not lines:
        return ()
    boxes = np.asarray([line.box for line in lines], dtype=np.float64)
    heights = boxes[:, 3] - boxes[:, 1]
    rows, anchors = [], []
    for i in np.lexsort((boxes[:, 0], boxes[:, 1])):
        if heights[i] <= 0:
            rows.append([i])
            anchors.append(i)
            continue
        previous = boxes[anchors]
        minimum = np.minimum(heights[anchors], heights[i])
        overlap = np.minimum(previous[:, 3], boxes[i, 3]) - np.maximum(previous[:, 1], boxes[i, 1])
        maximum = np.maximum(heights[anchors], heights[i])
        short_width = np.where(heights[anchors] < heights[i],
                               previous[:, 2] - previous[:, 0], boxes[i, 2] - boxes[i, 0])
        # A dash/ellipsis can have a tight, much shorter ink box than the
        # surrounding glyphs. It belongs to their baseline when fully inside
        # the central band, rather than becoming a spurious parallel row.
        inline_mark = ((minimum <= maximum * 0.6) & (short_width >= minimum * 2)
                       & (overlap >= minimum)
                       & (np.abs(previous[:, 1] + previous[:, 3] - boxes[i, 1] - boxes[i, 3])
                          <= maximum * 0.5))
        matches = np.flatnonzero((minimum > 0) & (overlap >= minimum * 0.6)
                                 & ((maximum <= minimum * 1.55) | inline_mark))
        if len(matches):
            row = int(matches[-1])
            rows[row].append(i)
            if inline_mark[row] and heights[i] > heights[anchors[row]]:
                anchors[row] = i
        else:
            rows.append([i])
            anchors.append(i)
    return tuple(tuple(lines[i] for i in sorted(row, key=lambda i: boxes[i, 0])) for row in rows)


def paragraph_text(lines):
    texts = []
    for row in reading_rows(lines):
        text = ""
        for line in row:
            # Preserve numeric fields and Latin word boundaries.
            if (text and line.text and text[-1].isascii() and text[-1].isalnum()
                    and line.text[0].isascii() and line.text[0].isalnum()):
                text += " "
            text += line.text
        texts.append(text)
    return "\n".join(texts)


def group_ocr_lines(lines, *, rules=GroupingRules(), manual_boxes=(), allow_merge=None):
    """Return tuples of original members, in reading order.

    `allow_merge(previous, following, same_row)` is an optional boundary veto;
    it cannot force a geometrically implausible join. Manual boxes are merge
    barriers including whitespace; the caller removes ignored OCR members.
    Uncertain tiny symbols remain separate instead of poisoning paragraphs.
    """
    lines = tuple(lines)
    if not lines:
        return []
    barriers = np.asarray(manual_boxes, dtype=np.float64).reshape(-1, 4)

    def permitted(first, second, same_row):
        box = extent([line.box for line in (*first, *second)])
        if len(barriers) and np.any((box[0] < barriers[:, 2]) & (barriers[:, 0] < box[2])
                                   & (box[1] < barriers[:, 3]) & (barriers[:, 1] < box[3])):
            return False
        return allow_merge is None or allow_merge(first, second, same_row)

    eligible, isolated = [], []
    for line in lines:
        (eligible if member(line) and line.box[2] > line.box[0]
         and line.box[3] > line.box[1] else isolated).append(line)
    rows = []
    for band in reading_rows(eligible):
        chunks = []
        for line in band:
            if chunks:
                previous = chunks[-1]
                last = previous[-1]
                h = min(line.box[3] - line.box[1], last.box[3] - last.box[1])
                gap = line.box[0] - last.box[2]
                intersection = max(0, -gap) * max(
                    0, min(line.box[3], last.box[3]) - max(line.box[1], last.box[1]))
                area = min((line.box[2] - line.box[0]) * (line.box[3] - line.box[1]),
                           (last.box[2] - last.box[0]) * (last.box[3] - last.box[1]))
                if (gap <= h * rules.fragment_gap and intersection < area * 0.45
                        and permitted(tuple(previous), (line,), True)):
                    previous.append(line)
                    continue
            chunks.append([line])
        rows.extend(tuple(chunk) for chunk in chunks)
    if not rows:
        return [(line,) for line in sorted(isolated, key=lambda p: (p.box[1], p.box[0]))]
    boxes = np.asarray([extent([line.box for line in row]) for row in rows])
    heights = np.asarray([np.median([line.box[3] - line.box[1] for line in row]) for row in rows])
    text_rows = np.asarray([any(character.isalnum() for line in row for character in line.text)
                            for row in rows])
    groups, tails = [], []
    for i in np.lexsort((boxes[:, 0], boxes[:, 1])):
        candidates = []
        if tails:
            previous = boxes[tails]
            h = np.minimum(heights[tails], heights[i])
            gap = boxes[i, 1] - previous[:, 3]
            vertical_overlap = np.minimum(boxes[i, 3], previous[:, 3]) - np.maximum(boxes[i, 1], previous[:, 1])
            horizontal = np.minimum(boxes[i, 2], previous[:, 2]) - np.maximum(boxes[i, 0], previous[:, 0])
            minimum_width = np.minimum(boxes[i, 2] - boxes[i, 0], previous[:, 2] - previous[:, 0])
            aligned = ((np.abs(boxes[i, 0] - previous[:, 0]) <= h * rules.indent)
                       | (np.abs(boxes[i, 0] + boxes[i, 2] - previous[:, 0] - previous[:, 2])
                          <= h * rules.center_offset * 2))
            plausible = ((h > 0) & (np.maximum(heights[tails], heights[i]) <= h * rules.height_ratio)
                         & (gap >= -h * 0.6) & (gap <= h * rules.line_gap)
                         & (vertical_overlap < h * 0.6) & (horizontal > 0)
                         & aligned & (horizontal >= minimum_width * 0.5))
            candidates = list(np.flatnonzero(plausible))
        # Pick the closest valid preceding row in this column. Never let
        # row-major ordering interleave a neighbouring column's paragraph.
        candidates.sort(key=lambda j: abs(boxes[i, 1] - boxes[tails[j], 3]))
        selected = None
        for j in candidates:
            last = tails[j]
            h = min(heights[i], heights[last])
            if rules.reject_parallel:
                parallel = ((np.abs(boxes[:, 1] - boxes[i, 1]) < h * 0.5)
                            | (np.abs(boxes[:, 1] - boxes[last, 1]) < h * 0.5))
                parallel[i] = parallel[last] = False
                # Standalone continuation arrows/punctuation are not evidence
                # of a second text column. Retain them, without vetoing a body.
                if np.any(parallel & text_rows):
                    continue
            if permitted(groups[j], rows[i], False):
                selected = j
                break
        if selected is None:
            groups.append(rows[i])
            tails.append(i)
        else:
            groups[selected] = (*groups[selected], *rows[i])
            tails[selected] = i
    return sorted([*groups, *((line,) for line in isolated)],
                  key=lambda parts: (min(p.box[1] for p in parts), min(p.box[0] for p in parts)))
