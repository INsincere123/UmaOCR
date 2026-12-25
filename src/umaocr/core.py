from __future__ import annotations

import hashlib
import json
import queue
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
MIN_FONT_PX = 8
GAME_PROCESSES = ("UmamusumePrettyDerby_Jpn.exe", "UmamusumePrettyDerby.exe")


def normalize(text: str) -> str:
    # Do not fold digits, punctuation or kana: they can change meaning.
    return re.sub(r"\s+", " ", text).strip()


def fingerprint(value) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


@dataclass(frozen=True)
class Region:
    screen: str
    monitor: tuple[int, int, int, int]
    crop: tuple[int, int, int, int]

    def validate(self):
        x1, y1, x2, y2 = self.crop
        left, top, right, bottom = self.monitor
        if not (0 <= x1 < x2 <= right - left and 0 <= y1 < y2 <= bottom - top):
            raise ValueError("识别区域超出显示器范围，请重新框选")
        if x2 - x1 < 20 or y2 - y1 < 20:
            raise ValueError("识别区域太小，请至少选择 20×20 像素")


@dataclass(frozen=True)
class TextLine:
    text: str
    confidence: float
    box: tuple[int, int, int, int]
    retry_supported: bool = False
    menu_panel: bool = False


@dataclass(frozen=True)
class FrameRequest:
    session: int  # Includes region and filtering configuration changes.
    frame: np.ndarray
    detected_at: float
    retry_failed: bool = False
    reason: str = "manual"
    capture_version: int | None = None
    geometry: object = None
    sequence: int = 0
    sampled_at: float = 0.0
    complete_body: tuple | None = None
    dialogue_panel: object = None
    divider: int | None = None
    right: bool = False

    @property
    def pixels(self):
        if self.divider is None:
            return self.frame
        return self.frame[:, self.divider:] if self.right else self.frame[:, :self.divider]


def validate_ignored_regions(boxes, region):
    if not isinstance(boxes, (list, tuple)):
        raise ValueError("忽略区域须为矩形列表")
    if region is None:
        return []
    width, height = region.crop[2] - region.crop[0], region.crop[3] - region.crop[1]
    validated = []
    for box in boxes:
        if (
            not isinstance(box, (list, tuple))
            or len(box) != 4
            or not all(type(value) is int for value in box)
        ):
            raise ValueError("忽略区域坐标须为四个整数")
        left, top, right, bottom = box
        if not (0 <= left < right <= width and 0 <= top < bottom <= height):
            raise ValueError("忽略区域超出当前识别区域")
        validated.append(tuple(box))
    return validated


def mask_frame(frame, boxes):
    result = frame.copy()
    for left, top, right, bottom in boxes:
        result[top:bottom, left:right] = 127
    return result


def latest_put(target: queue.Queue, value):
    try:
        target.put_nowait(value)
    except queue.Full:
        try:
            target.get_nowait()
        except queue.Empty:
            pass
        try:
            target.put_nowait(value)
        except queue.Full:
            pass


def load_settings(root=ROOT):
    defaults = yaml.safe_load(
        (root / "config/development.yaml").read_text(encoding="utf-8")
    )
    from .model_config import DEFAULT_MODEL
    from .settings_schema import (
        AppSettings,
        BindingSettings,
        OCRSettings,
        TranslationSettings,
        UISettings,
    )

    defaults.pop("capture", None)
    for key in ("device", "enable_mkldnn", "detection_model", "recognition_model",
                "use_doc_orientation_classify", "use_doc_unwarping", "use_textline_orientation"):
        defaults["ocr"].pop(key, None)
    defaults.setdefault("translation", {}).setdefault("model", DEFAULT_MODEL)
    defaults["translation"].setdefault("model_profiles", {})
    defaults["translation"].setdefault("device", "auto")
    defaults["translation"].setdefault("gpu_uuid", "")
    defaults["translation"]["_model_selection_explicit"] = False
    defaults["translation"].setdefault("download_source", "modelscope")
    from .api_translation import DEFAULT_API

    defaults["translation"].setdefault("backend", "local")
    defaults["translation"].setdefault("api", dict(DEFAULT_API))
    from .api_limits import DEFAULT_ADVANCED, validate_advanced

    defaults["translation"].setdefault("api_advanced", dict(DEFAULT_ADVANCED))
    defaults["translation"].setdefault("api_notice_accepted", False)
    from .model_presets import read_presets

    defaults["translation"]["model_presets"] = read_presets(root)
    defaults["translation"]["registry_root"] = str(root)
    defaults["translation"].pop("base_url", None)
    defaults["translation"].pop("keep_alive", None)
    defaults.setdefault("app", {})
    defaults["translation"].setdefault("mode", "umamusume")
    defaults["app"] = {**AppSettings().model_dump(), **defaults["app"]}
    defaults["ui"] = {**UISettings().model_dump(), **defaults.get("ui", {})}
    defaults["window_binding"] = {
        **BindingSettings().model_dump(), **defaults.get("window_binding", {}),
    }
    defaults["region"] = None
    defaults["ignored_regions"] = []
    path = root / "data/user-settings.json"
    if path.exists():
        user = json.loads(path.read_text(encoding="utf-8"))
        defaults["ui"].update(user.get("ui", {}))
        defaults["window_binding"].update(user.get("window_binding", {}))
        defaults["region"] = user.get("region")
        defaults["ignored_regions"] = user.get("ignored_regions", [])
        defaults["translation"]["_model_selection_explicit"] = user.get("translation_model_selection_explicit", "translation_model" in user)
        defaults["translation"]["gpu_uuid"] = user.get("translation_gpu_uuid", "")
        for key in ("local_context_k", "local_concurrency"):
            if key in user:
                defaults["translation"][key] = user[key]
        defaults["translation"]["device"] = user.get("translation_device", defaults["translation"]["device"])
        defaults["translation"]["backend"] = user.get("translation_backend", defaults["translation"]["backend"])
        defaults["translation"]["api"] = user.get("translation_api", defaults["translation"]["api"])
        defaults["translation"]["api_advanced"] = user.get("translation_api_advanced", defaults["translation"]["api_advanced"])
        defaults["translation"]["api_notice_accepted"] = user.get("translation_api_notice_accepted", False)
        defaults["translation"]["download_source"] = user.get("translation_download_source", "modelscope")
        defaults["translation"]["model"] = user.get("translation_model", defaults["translation"]["model"])
        defaults["translation"]["model_profiles"] = user.get("translation_model_profiles", defaults["translation"]["model_profiles"])
        defaults["translation"]["mode"] = user.get(
            "translation_mode", defaults["translation"]["mode"]
        )
    if not path.exists():
        from .model_import import read_registry

        try:
            defaults["translation"]["_model_selection_explicit"] = bool(read_registry(root))
        except (OSError, ValueError):
            pass  # Registry diagnostics are owned by Engine.
    from .api_translation import validate_api

    defaults["translation"]["api"] = validate_api(defaults["translation"]["api"])
    defaults["translation"]["api_advanced"] = validate_advanced(defaults["translation"]["api_advanced"])
    defaults["translation"] = TranslationSettings.read(defaults["translation"])
    defaults["ocr"] = OCRSettings.read(defaults["ocr"])
    defaults["app"] = AppSettings.read(defaults["app"])
    defaults["ui"] = UISettings.read(defaults["ui"])
    defaults["window_binding"] = BindingSettings.read(defaults["window_binding"])
    # ROI bounds depend on the selected capture geometry, not just field types.
    saved = defaults["region"]
    saved_region = (
        Region(saved["screen"], tuple(saved["monitor"]), tuple(saved["crop"]))
        if saved else None
    )
    defaults["ignored_regions"] = validate_ignored_regions(defaults["ignored_regions"], saved_region)
    return defaults


def save_settings(config, root=ROOT):
    from .api_limits import DEFAULT_ADVANCED, validate_advanced
    from .api_translation import DEFAULT_API

    path = root / "data/user-settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    region = config.get("region")
    if isinstance(region, Region):
        region = asdict(region)
    temporary.write_text(
        json.dumps(
            {
                "ui": config["ui"],
                "window_binding": config.get(
                    "window_binding",
                    {
                        "enabled": False,
                        "process_name": GAME_PROCESSES[0],
                        "relative_roi": None,
                    },
                ),
                "region": region,
                "ignored_regions": config.get("ignored_regions", []),
                "translation_mode": config["translation"].get("mode", "umamusume"),
                "translation_backend": config["translation"].get("backend", "local"),
                "translation_api": {key: config["translation"].get("api", {}).get(key, DEFAULT_API[key])
                                    for key in ("base_url", "model")},
                "translation_api_notice_accepted": config["translation"].get("api_notice_accepted", False),
                "translation_api_advanced": validate_advanced(config["translation"].get("api_advanced", DEFAULT_ADVANCED)),
                "translation_gpu_uuid": config["translation"].get("gpu_uuid", ""),
                "local_context_k": config["translation"].get("local_context_k", 16),
                "local_concurrency": config["translation"].get("local_concurrency", 4),
                "translation_device": config["translation"].get("device", "auto"),
                "translation_download_source": config["translation"].get("download_source", "modelscope"),
                "translation_model": config["translation"]["model"],
                "translation_model_selection_explicit": config["translation"].get("_model_selection_explicit", True),
                "translation_model_profiles": config["translation"].get("model_profiles", {}),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    temporary.replace(path)


class ChangeGate:
    """Compare text boxes first, with a slow survey for new text outside old boxes."""

    def __init__(self, stable_ms=150, max_wait_ms=800, *, manual_boxes=()):
        self.stable = stable_ms / 1000
        self.maximum = max_wait_ms / 1000
        self.growth_wait = max(0.35, self.stable)
        self.last_patch = None
        self.growing = False
        self.candidates = ()
        self.verifying = False
        self.confidence_due = None
        self.confidence_checks = 0
        self.advance = None
        self.complete_body = None
        self.reference = None
        self.previous = None
        self.boxes = []
        self.pending = None
        self.changed_at = 0.0
        self.last_survey = 0.0
        self.ignored_boxes = []
        self.manual_boxes = list(manual_boxes)
        self.last_ignored_scan = float("-inf")
        self.last_reason = "change"

    @staticmethod
    def paint_mask(mask, boxes, value, padding=0):
        for left, top, right, bottom in boxes:
            left, top = max(0, (left - padding) // 2), max(0, (top - padding) // 2)
            right, bottom = (
                min(mask.shape[1], (right + padding + 1) // 2),
                min(mask.shape[0], (bottom + padding + 1) // 2),
            )
            mask[top:bottom, left:right] = value

    def comparison_image(self, image, *, automatic=True):
        if image is None:
            return None
        if not self.manual_boxes and (not automatic or not self.ignored_boxes):
            return image
        mask = np.zeros(image.shape, dtype=bool)
        if automatic:
            self.paint_mask(mask, self.ignored_boxes, True, padding=6)
            # Nearby valid Japanese text takes priority over an automatic mask.
            self.paint_mask(mask, self.boxes, False, padding=2)
        self.paint_mask(mask, self.manual_boxes, True)
        return np.where(mask, 0, image)

    def ignored_changed(self, image):
        first = self.comparison_image(self.reference, automatic=False)
        second = self.comparison_image(image, automatic=False)
        if first is None or first.shape != second.shape:
            return bool(self.ignored_boxes)
        for left, top, right, bottom in self.ignored_boxes:
            left, top = max(0, left // 2 - 3), max(0, top // 2 - 3)
            right, bottom = (
                min(first.shape[1], (right + 1) // 2 + 3),
                min(first.shape[0], (bottom + 1) // 2 + 3),
            )
            if self.significant(
                first[top:bottom, left:right], second[top:bottom, left:right], minimum=4
            ):
                return True
        return False

    @staticmethod
    def gray(frame):
        pixels = frame[::2, ::2]
        if pixels.dtype != np.uint8 or pixels.shape[2] != 3:
            return pixels.astype(np.int16).mean(axis=2)
        total = np.add(pixels[:, :, 0], pixels[:, :, 1], dtype=np.int16)
        np.add(total, pixels[:, :, 2], out=total)
        return total / 3.0

    @staticmethod
    def difference(first, second):
        if first is None or first.shape != second.shape:
            return 1.0
        return float(np.mean(np.abs(first - second) > 18))

    @staticmethod
    def significant(first, second, minimum=8):
        if first is None or second is None or first.shape != second.shape:
            return True
        return np.count_nonzero(np.abs(first - second) > 18) >= minimum

    def measure(self, first, second, survey=False):
        if first is None or second is None or first.shape != second.shape:
            return True
        if not self.boxes or survey:
            return self.significant(first, second)
        locked = self.advance.locked if self.advance else None
        for box in self.boxes:
            if locked and locked.covers(box):
                # Already verified at native resolution. Extending a speaker
                # label into the animated scene would trigger another scan.
                continue
            left, top, right, bottom = box
            # Watch the next characters and the beginning of a wrapped line.
            # Do not include the entire background around every menu item.
            height = bottom - top
            right += 4 * height
            bottom += round(1.5 * height)
            left, top = max(0, left // 2 - 2), max(0, top // 2 - 2)
            right, bottom = (
                min(first.shape[1], right // 2 + 3),
                min(first.shape[0], bottom // 2 + 3),
            )
            if right > left and bottom > top:
                if self.significant(first[top:bottom, left:right], second[top:bottom, left:right], minimum=4):
                    return True
        return False

    def track_growth(self, previous, current):
        """Two successive rightward patches or a line wrap suggest typing."""
        if previous is None or previous.shape != current.shape:
            self.last_patch = None
            return
        delta = np.abs(current - previous) > 18
        rows = np.flatnonzero(delta.any(axis=1))
        if not rows.size:
            return
        cols = np.flatnonzero(delta.any(axis=0))
        x, y, right, bottom = map(int, (cols[0], rows[0], cols[-1], rows[-1]))
        height = bottom - y + 1
        prior = self.last_patch
        self.last_patch = (x, y, right, height)
        if prior is None:
            return
        px, py, edge, ph = prior
        size = max(height, ph, 4)
        if min(height, ph) * 4 < size or max(right - x, edge - px) > size * 10:
            return
        same_line = abs(y - py) <= size and right > edge and edge - size <= x <= edge + 4 * size
        wrapped = size * 0.6 <= y - py <= size * 3 and x <= px
        self.growing |= same_line or wrapped

    def observe(self, frame, now, force=False):
        image = self.gray(frame)
        locked = self.advance.locked if self.advance else None
        review = (locked and not locked.review_queued and locked.review_due is not None
                  and now >= locked.review_due)
        if locked and self.reference is not None and self.reference.shape == image.shape:
            # Engine has already compared the glyphs at full resolution. Suppress
            # scenery inside the verified badge and body during periodic surveys too.
            for box in (locked.panel.header, locked.panel.body):
                if box is None:
                    continue
                x, y, r, b = box
                area = np.s_[(y+1)//2:(b+1)//2, (x+1)//2:(r+1)//2]
                image[area] = self.reference[area]
            x, y, r, b = locked.panel.body
            # The triangle tip can protrude below the outline.
            marker = np.s_[(b+1)//2:(b+round((b-y)*.12)+1)//2, (r-(r-x)//4)//2:(r+1)//2]
            if locked.panel.header is not None:
                image[marker] = self.reference[marker]
        comparison = self.comparison_image(image)
        reference = self.comparison_image(self.reference)
        previous = self.comparison_image(self.previous)
        survey = now - self.last_survey >= 2
        difference = self.measure(reference, comparison, survey=self.growing)
        major = self.difference(reference, comparison) > 0.30
        changed = difference or major
        if survey:
            self.last_survey = now
            changed |= self.significant(reference, comparison)
        moving = self.measure(previous, comparison, survey=major or self.growing)
        active = changed or self.pending is not None or self.verifying
        self.complete_body = (
            self.advance.observe(frame, now, active or force) if self.advance and not locked else None
        )
        if force or self.complete_body or (changed and self.pending is None):
            self.pending = now
            self.changed_at = now
        if moving:
            self.changed_at = now
            self.track_growth(previous, comparison)
        self.previous = image
        quiet = now - self.changed_at
        stable = quiet >= (self.growth_wait if self.growing or self.verifying else self.stable)
        verify = self.verifying and stable
        # If motion has stopped, finish the quiet interval instead of doing a
        # redundant timeout scan just before the final one.
        expired = moving and self.pending is not None and now - self.pending >= self.maximum
        ready = force or self.complete_body or verify or (
            self.pending is not None and (stable or expired)
        )
        ignored_review = now - self.last_ignored_scan >= 5 and self.ignored_changed(
            image
        )
        if review:
            # A regular scan can also verify a missing dialogue. Queue only once.
            locked.review_queued = True
            if not ready:
                self.last_reason = (
                    "probe" if self.pending is not None or self.verifying else "dialogue_review"
                )
                return now
        # A bounded second look must not bypass typewriter or page-change checks.
        if not ready and self.pending is None and not self.verifying:
            if self.confidence_due is not None and now >= self.confidence_due:
                self.confidence_due = None
                self.confidence_checks += 1
                self.last_reason = "confidence"
                return now
        if ignored_review and not ready and self.pending is None and not self.verifying:
            self.reference = image
            self.last_ignored_scan = now
            self.last_reason = "ignored_review"
            return now
        if ready:
            self.confidence_due = None
            self.confidence_checks = 0
            detected_at = self.pending if self.pending is not None else now
            self.reference = image
            self.pending = None
            self.verifying = False
            self.last_ignored_scan = now
            if force or self.complete_body or stable:
                self.growing = False
                self.last_patch = None
            if force:
                self.last_reason = "manual"
            elif self.complete_body:
                self.last_reason = "advance"
            else:
                self.last_reason = "change" if stable else "probe"
            return detected_at
        return None
