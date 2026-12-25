"""Recognition hints scoped to the game's scrollable main menu."""

from dataclasses import replace

from .core import TextLine, normalize
from .filtering import intersects

_ANCHORS = {"フレンド", "オプション", "フォト", "ウマ娘名鑑", "衣装変更", "データ連携"}
# Whole OCR lines only. The notification badge obscures the dakuten in グ.
_READINGS = {
    "トレーニンク0": "トレーニング",
    "トレーニンク": "トレーニング",
    "7スキルセット": "スキルセット",
    "ウマさんぼ": "ウマさんぽ",
    "コード入カ": "コード入力",
    "ジュエルノ": "ジュエル/",
    "プロフィール!": "プロフィール/",
    "持ち物/变換": "持ち物/変換",
    "プロフィール": "プロフィール/",
}


def is_main_menu(lines, *, partial=False):
    labels = {line.text for line in lines if line.confidence >= 0.8}
    return (partial or "メニュー" in labels) and len(labels & _ANCHORS) >= 3


def refine_menu(lines, bgr, recognize, *, partial=False):
    if not is_main_menu(lines, partial=partial):
        return lines
    result = [replace(line, text=_READINGS.get(line.text, line.text)) for line in lines]
    # Re-read clipped right edges and check for a missed upper row. Require
    # pixel evidence for every recovered row, even when the label is known.
    candidates = []
    for i, line in enumerate(lines):
        if line.text not in {"クレー", "アビリテ", "アビリティ", "ゲーム"}:
            continue
        x, y, r, bottom = line.box
        h = bottom - y
        if h < 5:
            continue
        right = min(bgr.shape[1], r + h)
        if line.text in {"クレー", "アビリテ"}:
            expected = "クレーン" if line.text == "クレー" else "アビリティ"
            candidates.append((i, expected, (x, y, right, bottom)))
        if line.text in {"アビリテ", "アビリティ", "ゲーム"} and y >= h:
            above = (
                max(0, x - h // 3),
                y - round(0.65 * h),
                min(r + (h // 2 if line.text == "ゲーム" else h), bgr.shape[1]),
                y + h // 8,
            )
            if not any(
                intersects(other.box, above) and other.box[1] < y - h // 3
                for other in lines
            ):
                candidates.append(
                    (None, "クレーン" if line.text == "ゲーム" else "トレーナー", above)
                )
    if candidates:
        crops = [bgr[t:b, left:r].copy() for _, _, (left, t, r, b) in candidates]
        for (index, expected, box), (text, score) in zip(
            candidates, recognize(crops), strict=True
        ):
            if normalize(text) == expected and score >= 0.85:
                recovered = TextLine(expected, float(score), box)
                if index is None:
                    result.append(recovered)
                else:
                    result[index] = recovered
    if len(result) > len(lines):
        result.sort(key=lambda line: (line.box[1], line.box[0]))
    # A scroll viewport can expose just the top of a two-line button.
    return [
        line
        for line in result
        if line.text not in {"アカウント", "フカウント", "ヘルプ"}
        or any(
            other.text in {"連携", "用語集"}
            and other.box[1] > line.box[1]
            and intersects(other.box, (*line.box[:3], bgr.shape[0]))
            for other in result
        )
        or bgr.shape[0] - line.box[3] >= line.box[3] - line.box[1]
    ]


def wide_menu_bounds(bgr):
    """Locate the landscape menu by its green title and narrower section bars."""
    height, width = bgr.shape[:2]
    if height < 300:
        return None
    import cv2

    mask = cv2.inRange(bgr, (0, 155, 60), (110, 255, 210))
    bars = [
        cv2.boundingRect(c)
        for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    ]
    for x, y, w, h in bars:
        if not (
            y < height * 0.1
            and 0.52 * height < w < 0.66 * height
            and 10 * h < w < 14 * h
        ):
            continue
        if not any(
            abs(sx - x) < w * 0.07
            and sy > y + h
            and 0.84 * w < sw < 0.95 * w
            and 0.02 * w < sh < 0.05 * w
            for sx, sy, sw, sh in bars
        ):
            continue
        margin = round(w / 16)
        if x >= margin and x + w + margin < width:
            return x - margin, x + w + margin
    return None


# Seven landscape navigation cells. Centers and half-widths in units of
# the rail width, measured from the top of each cell.
_NAV = (
    (0, 0.65, 0.30, "ジューク"),
    (0, 0.78, 0.30, "ボックス"),
    (1, 0.72, 0.18, "因子"),
    (2, 0.71, 0.18, "ログ"),
    (3, 0.72, 0.31, "編成情報"),
    (4, 0.74, 0.50, "ローテーション"),
    (5, 0.62, 0.30, "アイテム"),
    (5, 0.75, 0.36, "リクエスト"),
    (6, 0.76, 0.30, "メニュー"),
)


def read_navigation(bgr, recognize):
    height, width = bgr.shape[:2]
    rail = round(height / 6.72)
    center = width - (rail + 1) // 2
    boxes = []
    for cell, offset, radius, _ in _NAV:
        y = round(cell * height / 7 + offset * rail)
        dx, dy = round(radius * rail), round(0.076 * rail)
        boxes.append((center - dx, y - dy, min(width, center + dx), y + dy))
    readings = recognize([bgr[y:b, x:r].copy() for x, y, r, b in boxes])
    lines = []
    missing = []
    for box, (_, _, _, expected), (text, score) in zip(
        boxes, _NAV, readings, strict=True
    ):
        if normalize(text) == expected and score >= 0.65:
            lines.append(TextLine(expected, float(score), box, menu_panel=True))
        else:
            missing.append((box, expected))
    if len(missing) > 2:
        return None
    if missing:
        pad = max(1, round(0.012 * rail))
        retries = recognize(
            [bgr[y - pad : b + pad, x:r].copy() for (x, y, r, b), _ in missing]
        )
        for (box, expected), (text, score) in zip(missing, retries, strict=True):
            if normalize(text) == expected and score >= 0.65:
                lines.append(TextLine(expected, float(score), box, menu_panel=True))
    return lines


def read_panel(bgr, read, recognize):
    """Read only the confirmed right panel. Coordinates are local to that panel."""
    bounds = wide_menu_bounds(bgr)
    if not bounds:
        lines = read(bgr)
        if is_main_menu(lines, partial=True):
            return [
                replace(line, menu_panel=True)
                for line in lines
                if len(line.text) > 1 and line.text.rstrip(".") not in {"NE", "NEW"}
            ]
        return lines
    left, right = bounds
    menu = read(bgr[:, left:right].copy())
    if not is_main_menu(menu):
        return read(bgr)
    lines = []
    for line in menu:
        x, y, r, b = line.box
        # The main panel has no single-character buttons. Animated icons
        # frequently produce isolated CJK glyphs even at high confidence.
        if len(line.text) > 1 and line.text.rstrip(".") not in {"NE", "NEW"}:
            lines.append(replace(line, box=(x + left, y, r + left, b), menu_panel=True))
    remaining = bgr.shape[1] - right
    if remaining < bgr.shape[0] * 0.07:
        return lines
    nav = read_navigation(bgr, recognize) if remaining >= bgr.shape[0] * 0.14 else None
    if nav is None:
        nav = []
        for line in read(bgr[:, right:].copy()):
            x, y, r, b = line.box
            nav.append(replace(line, box=(x + right, y, r + right, b)))
    return sorted(lines + nav, key=lambda line: (line.box[1], line.box[0]))
