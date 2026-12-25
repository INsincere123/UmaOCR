"""Conservative Japanese UI filtering; never normalize the text used for translation."""

import re
import unicodedata

JAPANESE = re.compile(
    r"[\u3040-\u30ff\u31f0-\u31ff\uff66-\uff9f\u3400-\u4dbf\u4e00-\u9fff"
    r"\uf900-\ufaff\U00020000-\U000323af]"
)
CLOCK = r"\d{1,3}:\d{2}(?::\d{2})?"
CLOCK_ONLY = re.compile(CLOCK)
DURATION = r"(?:\d+時間?(?:\d+分)?(?:\d+秒)?|\d+分(?:\d+秒)?|\d+秒)"
TIMER = re.compile(
    rf"^(?:あと|残り(?:時間)?|(?:体力|スタミナ)?回復まで(?:あと)?|全回復まで|次(?:回|の)回復まで)"
    rf":?(?:{CLOCK}|{DURATION})(?:で(?:全)?回復|後(?:に回復)?|です)?$"
    rf"|^(?:{CLOCK}|{DURATION})(?:で(?:全)?回復|後に回復)$"
    rf"|^{CLOCK}$"
)
# Small HUD text is often detected as a single line with its TP/RP counter.
# Require the entire line to consist of known timer/counter widgets; a timer
# mentioned inside a skill description or sentence must remain translatable.
RESOURCE_COUNT = r"\d{1,4}/\d{1,4}"
RESOURCE_TIMER = re.compile(
    rf"(?:(?:[A-Z]{{2,4}})?(?:{RESOURCE_COUNT})?(?:あと|残り(?:時間)?):?"
    rf"{CLOCK}(?:{RESOURCE_COUNT})?\+?)+",
    re.IGNORECASE,
)


def intersects(first, second):
    return (
        first[0] < second[2]
        and second[0] < first[2]
        and first[1] < second[3]
        and second[1] < first[3]
    )


def ignore_reason(text, settings):
    # NFKC is used only for classification, not cache keys or displayed source text.
    if settings.get("ignore_timers", True):
        compact = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
        if TIMER.fullmatch(compact) or RESOURCE_TIMER.fullmatch(compact):
            return "倒计时"
    if settings.get("require_letters") and not any(
        c.isalpha() and c not in "ーｰゝゞヽヾﾞﾟ" for c in text
    ):
        return "无文字"
    letters = (
        character
        for character in JAPANESE.findall(text)
        if character.isalpha() and character not in "ーｰゝゞヽヾﾞﾟ"
    )
    if settings.get("japanese_only", True) and not any(letters):
        return "非日文"
    return None


def classify_lines(lines, settings, manual_boxes=(), *, defer_clocks=False):
    kept, ignored, manual = [], [], []
    for line in lines:
        reason = ignore_reason(line.text, settings)
        latin_skill = (getattr(line, "skill_panel", False) and reason == "非日文"
                       and re.search(r"[A-Za-z]{2,}", line.text)
                       and not re.fullmatch(r"Lv\.?\s*\d+", line.text, re.I))
        if any(intersects(line.box, box) for box in manual_boxes):
            manual.append(line)
        elif (defer_clocks and CLOCK_ONLY.fullmatch(
                re.sub(r"\s+", "", unicodedata.normalize("NFKC", line.text)))):
            # A bare time value can continue a Japanese sentence. Decide after
            # grouping; explicit recovery/countdown widgets are still removed.
            kept.append(line)
        elif ((reason and not latin_skill) or (
                settings.get("ignore_timers", True)
                and getattr(line, "members", ())
                and all(ignore_reason(part.text, {"japanese_only": False}) == "倒计时"
                        for part in line.members))):
            ignored.append(line)
        else:
            kept.append(line)
    return kept, ignored, manual
