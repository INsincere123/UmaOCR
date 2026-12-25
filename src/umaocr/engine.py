from __future__ import annotations

import json
import logging
import queue
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

from .api_limits import (
    DEFAULT_ADVANCED,
    ApiDeferred,
    ApiError,
    ApiLimiter,
    validate_advanced,
)
from .batch_translation import BatchTranslation
from .builtin_models import BUILTINS
from .cache import TranslationCache
from .core import (
    ROOT,
    ChangeGate,
    FrameRequest,
    fingerprint,
    mask_frame,
    normalize,
    save_settings,
    validate_ignored_regions,
)
from .dependencies import collect_dependencies
from .dialogue_lock import CompletedDialogue, inside
from .dictionary import DictionaryStore, atomic_write
from .filtering import classify_lines
from .glossary import MODES, TranslationContext, TranslationPolicy, load_policy
from .grouping import GROUPING_VERSION, compatible, extends_text, group_lines, iou
from .landscape import FrameSlots, PanelGate
from .model_config import (
    BACKEND_VERSION,
    DEFAULT_MODEL,
    LEGACY_MODEL,
    effective_settings,
    options,
    profile_for,
)
from .model_presets import apply_preset
from .ocr_confidence import assess_lines, icon_noise
from .performance import Performance, PerformanceIntegration
from .term_index import DependencyIndex
from .translation_output import validate_translation

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class TranslationJob:
    text: str
    session: int
    version: int
    context: TranslationContext
    policy_generation: int
    page_generation: int
    priority: int = 1
    tokens: frozenset = frozenset()
    request_id: int = 0
    rate_limit_retries: int = 0
    purpose: str = "automatic"
    write_generation: int = 0
    batch_attempted: bool = False
    batch_member: bool = False
    queued_at: float | None = None


class Engine(PerformanceIntegration, BatchTranslation):
    def __init__(
        self,
        config,
        emit,
        *,
        root=ROOT,
        ocr_factory=None,
        translator_factory=None,
        capture_factory=None,
        clock=time.monotonic,
    ):
        self.config, self.emit, self.root = config, emit, root
        self.clock = clock
        # The UI can save a backend for the next launch without changing an active worker.
        self.ocr_settings = dict(config["ocr"], confidence=config["app"]["confidence"])
        self.ocr_factory, self.translator_factory, self.capture_factory = (
            ocr_factory,
            translator_factory,
            capture_factory,
        )
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.reconnect = threading.Event()
        self.model_commands = queue.Queue()
        self.api_limiter = ApiLimiter()
        from .api_translation import api_identity

        self.api_limiter.configure(api_identity(config["translation"]), config["translation"].get("api_advanced", DEFAULT_ADVANCED))
        self.api_wait_marker = None
        self.model_state = "unloaded"
        self.model_importer = None
        self.import_source = ""
        self.service_used = False
        self.model_digests = {}
        self.frames = FrameSlots()
        self.divider = None
        self.panel_gate = None
        self.panel_sequence = 0
        self.layout_ready = False
        self.jobs = OrderedDict()
        self.manual_jobs = OrderedDict()
        self.retranslations = {}
        self.cache_write_generations = {}
        self.inflight = set()
        self.inflight_requests = {}
        self.active_requests = {}
        self.next_request_id = 0
        self.text_revisions = {}
        self.translation_revision = 0
        self.subscribers = {}
        self.page_generation = 0
        self.next_item_id = 0
        self.region = None
        self.geometry = None
        self.capture_version = 0
        self.ocr_sequence = 0
        self.suspended = False
        self.display_ready = True
        self.ocr_busy = False
        self.window_sampler = None
        self.session = 0
        self.overlay_snapshot = None
        self.version = 0
        self.running = False
        self.force = False
        self.lines = []
        self.raw_lines = []
        self.ignored_lines = []
        self.manual_boxes = []
        self.refresh_pending = set()
        self.published_boxes = {}
        self.metrics = {
            "ocr_calls": 0,
            "model_requests": 0,
            "api_http_requests": 0,
            "api_batches": 0,
            "batch_fallbacks": 0,
            "rows_updates": 0,
            "ignored_reviews": 0,
            "full_detections": 0,
            "recognition_calls": 0,
            "final_requests": 0,
        }
        self.performance = Performance(clock=self.clock)
        self.filter_counts = {"effective": 0, "filtered": 0, "manual_regions": 0}
        self.rows = []
        self.started_at = 0.0
        self.first_ms = None
        self.timing_tokens = set()
        self.all_reported = False
        self.ocr_ready = False
        self.online = False
        self.connecting = False
        self.threads = []
        self.translator = None
        self.shutdown_lock = threading.Lock()
        self.digest = "unavailable"
        self.policy_generation = 0
        self.policy_error = None
        self.builtin_glossary = root / "config/glossary_ja_zh.json"
        if not self.builtin_glossary.is_file():
            self.builtin_glossary = ROOT / "config/glossary_ja_zh.json"
        self.override_glossary = root / "data/term-overrides.json"
        self.dictionaries = DictionaryStore(root, self.builtin_glossary)
        initial_revision = self.dictionaries.revision()
        from .model_import import read_registry

        self.model_sources = {}
        try:
            for name, record in read_registry(Path(config["translation"].get("registry_root", root))).items():
                config["translation"].setdefault("model_profiles", {})[name] = record["profile"]
                self.model_sources[name] = record["source"]
        except (OSError, ValueError):
            self.warning("本地模型记录无法读取，请检查 data/models.json")
        mode = config["translation"].get("mode", "umamusume")
        try:
            self.policy = load_policy(
                mode, builtin=self.builtin_glossary, overrides=self.override_glossary,
                model=self.config["translation"]["model"], profile=profile_for(self.config["translation"])
            )
        except Exception as error:
            self.policy = TranslationPolicy(mode, model=config["translation"]["model"], profile=profile_for(config["translation"]))
            self.policy_error = str(error)
            self.warning(f"术语表不可用：{error}；请修复后重载，或切换通用模式")
        self.policy = apply_preset(self.policy, config["translation"])
        self._apply_api_policy()
        self.glossary = self.dictionaries.menu()
        try:
            self.dictionary_snapshot = self.dictionaries.snapshot()
        except (OSError, ValueError):
            self.dictionary_snapshot = {"menu": self.glossary, "terms": None}
        self.dictionary_snapshot["menu"] = dict(self.glossary)
        self.dependency_index = DependencyIndex(self.dictionary_snapshot)
        if initial_revision != self.dictionaries.revision():
            self.policy_error = "启动期间词典已被外部修改，请重载词典"
            self.warning(self.policy_error)
        self.base_policy_id = self._base_translation_id()
        self.gate = self._new_gate()
        try:
            info = json.loads((root / "data/model-info.json").read_text(encoding="utf-8"))
            self.model_digests = info.get("models", {})
            if "digest" in info:
                self.model_digests.setdefault(LEGACY_MODEL, info["digest"])
            self.digest = self.model_digests.get(config["translation"]["model"], "unavailable")
        except (OSError, ValueError, KeyError):
            pass
        if config["translation"].get("backend") == "api":
            from .api_translation import api_identity

            self.digest = api_identity(config["translation"])
        try:
            self.cache = TranslationCache(
                root / "data/translations.sqlite3", root / "config/menu_ja_zh.json"
            )
        except Exception as error:
            LOG.exception("Cache unavailable")
            self.cache = None
            self.status(f"缓存不可用：{error}。仍可识别和翻译，人工修正无法保存")
        if self.cache:
            self.cache.set_menu(self.glossary)
            try:
                try:
                    snapshot = self.dictionary_snapshot
                except (OSError, ValueError):
                    snapshot = {"menu": self.glossary, "terms": None}
                self.cache.synchronize_dictionary(snapshot)
            except Exception as error:
                self.warning(f"词典复核状态同步失败：{error}；请修复后重载词典")

    def status(self, text):
        if not self.stop.is_set():
            self.emit({"type": "status", "text": text})

    def warning(self, text):
        if not self.stop.is_set():
            self.emit({"type": "warning", "text": text})

    def update_translation(self, mode=None):
        with self.lock:
            return self._update_translation(mode)

    def _apply_api_policy(self):
        if self.config["translation"].get("backend") == "api":
            settings = effective_settings(self.config["translation"])
            self.policy = replace(self.policy, model=settings["model"], profile=profile_for(settings),
                                  prompt_prefix=None, game_style=None)

    def _update_translation(self, mode=None):
        mode = mode or self.policy.mode
        if mode not in MODES:
            raise ValueError("翻译模式无效")
        dictionary_revision = self.dictionaries.revision()
        # Validate before replacing the effective snapshot; serialize against UI saves.
        updated = load_policy(
            mode, builtin=self.builtin_glossary, overrides=self.override_glossary,
                model=self.config["translation"]["model"], profile=profile_for(self.config["translation"])
        )
        settings = effective_settings(self.config["translation"])
        updated = replace(updated, model=settings["model"], profile=profile_for(settings))
        updated = apply_preset(updated, settings)
        menu = self.dictionaries.menu()
        try:
            snapshot = self.dictionaries.snapshot()
        except (OSError, ValueError):
            if mode != "general":
                raise
            snapshot = {"menu": menu, "terms": None}  # General mode can escape a broken game glossary.
        dependency_index = DependencyIndex(snapshot)
        if dictionary_revision != self.dictionaries.revision():
            raise ValueError("读取期间词典已被外部修改，请重新重载")
        with self.lock:
            before = self.dictionary_snapshot
            old_epoch = self.cache.epoch if self.cache else 0
            invalidation = {"keys": (), "fallback": False}
            if self.cache:
                invalidation = self.cache.synchronize_dictionary(snapshot)
            base_policy_id = self._base_translation_id(updated)
            changed = base_policy_id != self.base_policy_id or bool(self.policy_error)
            self.glossary = menu
            if self.cache:
                self.cache.set_menu(menu)
            if self.policy.mode != updated.mode:
                self.layout_ready = False
                self.gate.advance = self._advance_detector(updated.mode)
            self.policy = updated
            self.base_policy_id = base_policy_id
            self.dictionary_snapshot = snapshot
            self.dependency_index = dependency_index
            self.policy_error = None
            self.config["translation"]["mode"] = mode
            if changed:
                self.policy_generation += 1
                self._clear_inflight()
                self._rescan_policy()
            else:
                self._refresh_dictionary_rows(before, old_epoch != (self.cache.epoch if self.cache else 0))
            if invalidation["fallback"] and invalidation["keys"]:
                self.warning("部分自动缓存缺少可靠依赖，已扩大失效范围；人工译文和历史保留")
            self.status(
                f"词典与翻译设置已生效 · 自动缓存失效 {len(invalidation['keys'])} 条 · {len(updated.entries)} 条术语"
            )

    def _refresh_dictionary_rows(self, before, fallback):
        tracked = {row["text"] for row in self.rows} | {job.text for job in self.jobs.values()} | {job.text for job in self.active_requests.values()}
        affected = {text for text in tracked if fallback or
                    collect_dependencies(before, self.policy.mode, text).signature != self._dependencies(text).signature}
        for text in affected:
            self.text_revisions[text] = self.text_revisions.get(text, 0) + 1
        for key, job in list(self.jobs.items()):
            if job.text in affected or not self._context_current(job.text, job.context):
                del self.jobs[key]
        for request_id, job in self.active_requests.items():
            if job.text in affected or not self._context_current(job.text, job.context):
                for key, identity in list(self.inflight_requests.items()):
                    if identity == request_id:
                        self._discard_inflight(key, request_id)
        for row in self.rows:
            if row["text"] not in affected:
                continue
            self._discard_inflight(row["key"], self.inflight_requests.get(row["key"]))
            row["key"] = self._row_key(row)
            cached = self._lookup(row["text"], row["key"])
            if row["low_confidence"] and not (cached and cached[1].startswith("人工修正")):
                continue
            row.update(translated=cached[0] if cached else "", source=cached[1] if cached else "待翻译",
                       error="", final_failed=False)
            row["phase"] = "最终译文" if cached else "待翻译" if self.online else self._waiting_translation()
        if affected:
            self.translation_revision += 1
            self.started_at, self.first_ms, self.all_reported = self.clock(), None, False
            self.timing_tokens = {(row["id"], row["text_version"]) for row in self.rows
                                  if row["text"] in affected}
        self._sync_jobs()
        self._publish()
        if affected:
            self._timings()

    def _clear_inflight(self):
        self.inflight.clear()
        self.inflight_requests.clear()
        self.manual_jobs.clear()
        self.retranslations.clear()

    def _discard_inflight(self, key, request_id=None):
        # Legacy callers without an identity may only release unregistered test/legacy entries.
        if (request_id is None and key not in self.inflight_requests) or self.inflight_requests.get(key) == request_id:
            self.inflight.discard(key)
            self.inflight_requests.pop(key, None)

    def _context_current(self, text, context):
        return (context.text == text and context.dependencies is not None
                and context.request_revision == self.text_revisions.get(text, 0)
                and context.cache_epoch == (self.cache.epoch if self.cache else 0)
                and context.base_policy_id == self._base_translation_id()
                and context.dependencies.signature == self._dependencies(text).signature)

    def edit_dictionary(self, kind, action, key, entry, expected_revision):
        with self.lock:
            if self.stop.is_set():
                raise RuntimeError("应用正在退出")
            if self.cache is None:
                raise RuntimeError("缓存不可写，无法保存词典与复核状态")
            content = self.dictionaries.candidate(kind, action, key, entry, expected_revision)
            if content is None:
                return False
            path = self.dictionaries.personal[kind]
            previous = path.read_bytes() if path.exists() else None
            if self.dictionaries.revision() != expected_revision:
                raise ValueError("词典已被其他操作修改，请刷新后重新编辑")
            atomic_write(path, content)
            try:
                # All validation occurs before the DB transaction and snapshot swap.
                self.dictionaries.snapshot()
                self.update_translation()
            except Exception:
                if not path.exists() or path.read_bytes() != content:
                    raise RuntimeError("保存失败且词典已被外部修改；保留外部文件，请检查后重载") from None
                if previous is None:
                    path.unlink(missing_ok=True)
                else:
                    atomic_write(path, previous)
                raise
            return True

    def model_event(self, error="", models=None):
        event = {"type": "model_state", "state": self.model_state,
                 "model": self.config["translation"]["model"], "error": error,
                 "info": getattr(self.translator, "info", {})}
        if models is not None:
            event["models"] = models
        event["available"] = self.model_available()
        if not self.stop.is_set():
            self.emit(event)

    def select_model(self, model):
        if not isinstance(model, str) or not model.strip():
            raise ValueError("请选择模型")
        with self.lock:
            if self.config["translation"].get("backend") == "api":
                raise ValueError("请先关闭 API 翻译，再选择本地模型")
            if self.model_state not in ("unloaded", "failed"):
                raise ValueError("请先卸载当前模型")
            self.config["translation"]["model"] = model
            self.config["translation"]["_model_selection_explicit"] = True
            self.policy = replace(self.policy, model=model, profile=profile_for(self.config["translation"], model))
            self.policy = apply_preset(self.policy, self.config["translation"])
            self.base_policy_id = self._base_translation_id()
            self.digest = self.model_digests.get(model, "unavailable")
            self.policy_generation += 1
            self.model_state = "unloaded"
            self._refresh_model_rows()
            self.model_event()

    def model_available(self, model=None):
        if model is None and self.config["translation"].get("backend") == "api":
            return True  # API readiness is checked at connect, never through GGUF.
        from .model_import import model_path

        try:
            model_path(model or self.config["translation"]["model"], Path(self.config["translation"].get("registry_root", self.root)))
            return True
        except (OSError, ValueError):
            return False

    def import_model_preset(self, model, source):
        from .model_presets import validate_preset, write_presets

        path = Path(source)
        if path.stat().st_size > 128 * 1024:
            raise ValueError("预设文件超过 128 KiB")
        preset = validate_preset(json.loads(path.read_text(encoding="utf-8-sig")))
        with self.lock:
            if self.stop.is_set() or self.model_state not in ("unloaded", "failed"):
                raise ValueError("请先释放当前模型，再导入预设")
            if model not in BUILTINS and model not in self.model_sources:
                raise ValueError("模型记录不存在")
            presets = {**self.config["translation"].get("model_presets", {}), model: preset}
            write_presets(self.root, presets)
            self.config["translation"]["model_presets"] = presets
            if model == self.config["translation"]["model"]:
                self.select_model(model)
            self.model_event()
            self.status(f"已覆盖此模型预设：{preset['name']}")

    def request_model_import(self, source, *, builtin=False, download_source=None, detect=False, builtin_model=DEFAULT_MODEL):
        if self.config["translation"].get("backend") == "api":
            raise ValueError("请先关闭 API 翻译，再管理本地模型")
        from .model_download import SOURCES, ModelDownloader
        from .model_import import BuiltinModelDetector, LocalModelImporter

        with self.lock:
            if self.stop.is_set() or self.model_state != "unloaded":
                raise ValueError("请先成功卸载当前模型，再导入本地模型")
            self.import_source = str(source)
            if download_source is not None and download_source not in SOURCES:
                raise ValueError("未知模型下载源")
            if detect and download_source is not None:
                raise ValueError("不能同时检测和下载模型")
            self.model_importer = (BuiltinModelDetector if detect else ModelDownloader if download_source else LocalModelImporter)(
                root=Path(self.config["translation"].get("registry_root", self.root)),
                stop=self.stop, progress=self.import_progress, builtin=builtin or bool(download_source) or detect,
                builtin_model=builtin_model)
            self.model_state = "detecting" if detect else "downloading" if download_source else "importing"
            self.model_commands.put(("import", (str(source), download_source) if download_source else str(source)))
            self.model_event()

    def request_model_remove(self, model):
        if self.config["translation"].get("backend") == "api":
            raise ValueError("请先关闭 API 翻译，再管理本地模型")
        with self.lock:
            allowed = self.model_state in ("unloaded", "failed") or (self.model_state == "loaded" and model == self.config["translation"]["model"])
            if self.stop.is_set() or not allowed:
                raise ValueError("请先释放（卸载）当前模型，再移除其他记录")
            if model not in BUILTINS and model not in self.model_sources:
                raise ValueError("模型记录不存在，请刷新列表")
            self.online = False
            self.policy_generation += 1
            self.jobs.clear()
            self._clear_inflight()
            self.model_state = "removing"
            self.model_commands.put(("remove", model))
            self.model_event()

    def _remove_local_model(self, model):
        from .model_import import read_registry, write_registry

        with self.lock:
            registry_root = Path(self.config["translation"].get("registry_root", self.root))
            records = read_registry(registry_root)
            if model not in BUILTINS and model not in records:
                raise ValueError("模型记录不存在或不能移除")
            remaining = {name: record for name, record in records.items() if name != model}
            if model in BUILTINS:
                # A tombstone prevents the preserved default weight from being rediscovered.
                remaining[model] = {"source": "", "profile": "hy", "disabled": True}
            translation = {**self.config["translation"],
                           "model": DEFAULT_MODEL if self.config["translation"]["model"] == model else self.config["translation"]["model"],
                           "model_profiles": {name: profile for name, profile in self.config["translation"].get("model_profiles", {}).items() if name != model}}
            write_registry(remaining, registry_root)
            try:
                save_settings({**self.config, "translation": translation}, self.root)
            except Exception:
                write_registry(records, registry_root)
                raise
            self.config["translation"] = translation
            self.model_sources.pop(model, None)
            self.model_state = "unloaded"
            self.select_model(translation["model"])
            self.model_commands.put("list")
            self.status("已移除模型记录，原始 GGUF、缓存和人工修正均保留")

    def cancel_model_import(self):
        with self.lock:
            if self.model_importer is not None:
                self.model_importer.cancel()

    def import_progress(self, text):
        if not self.stop.is_set():
            self.emit({"type": "model_import", "source": self.import_source, "tag": getattr(self.model_importer, "tag", ""), "text": text})

    def _import_local_model(self, translator, source):
        from .model_import import read_registry, write_registry

        importer = self.model_importer
        importer.check()
        name, record = importer.run(source, persist=False)
        with self.lock:
            importer.check()
            translation = {**self.config["translation"], "model": name, "_model_selection_explicit": True,
                           "model_profiles": {**self.config["translation"].get("model_profiles", {}), name: record["profile"]}}
            previous = read_registry(importer.root)
            write_registry({**previous, name: record}, importer.root)
            try:
                save_settings({**self.config, "translation": translation}, self.root)
            except Exception:
                write_registry(previous, importer.root)
                raise
            self.config["translation"] = translation
            self.model_digests[name] = record["digest"]
            self.model_sources[name] = record["source"]
            self.model_commands.put("list")
            self.model_state = "unloaded"
            self.select_model(name)
            self.import_progress("本地模型导入完成，可点击加载")

    def request_backend(self, backend, api=None, *, key=None, notice_accepted=False, advanced=None):
        from .api_translation import DEFAULT_API, read_key, validate_api

        if backend not in ("local", "api"):
            raise ValueError("翻译后端无效")
        api = validate_api(api or self.config["translation"].get("api", DEFAULT_API))
        advanced = validate_advanced(advanced if advanced is not None else self.config["translation"].get("api_advanced", DEFAULT_ADVANCED))
        if key is not None and (not key.isascii() or any(char.isspace() for char in key)):
            raise ValueError("API 密钥格式无效")
        if backend == "api" and not (key if key is not None else read_key(self.root)):
            raise ValueError("请先配置 API 密钥")
        with self.lock:
            if self.stop.is_set():
                return
            if self.model_state not in ("loaded", "unloaded", "failed"):
                raise ValueError("请等待当前模型操作完成，释放失败时请先重试释放")
            old = self.config["translation"]
            if (backend == old.get("backend", "local") and api == old.get("api", DEFAULT_API)
                    and (key is None or key == read_key(self.root))):
                if advanced != validate_advanced(old.get("api_advanced", DEFAULT_ADVANCED)):
                    self._set_api_advanced(advanced)
                return
            resume = self.running or self.online
            self.online = self.connecting = False
            self.model_state = "switching"
            self.policy_generation += 1
            self.jobs.clear()
            self._clear_inflight()
            self.model_commands.put(("backend", (backend, api, key, notice_accepted, resume, advanced)))
            self.model_event()

    def _set_api_advanced(self, advanced):
        """Update scheduling without unloading or erasing already displayed text."""
        from .api_translation import api_identity

        old = self.config["translation"]
        new = {**old, "api_advanced": advanced}
        save_settings({**self.config, "translation": new}, self.root)
        changed = advanced["batch_enabled"] != old.get("api_advanced", {}).get("batch_enabled", True)
        self.config["translation"] = new
        self.api_limiter.configure(api_identity(new), advanced)
        if changed and new.get("backend") == "api":
            self.policy_generation += 1
            self.jobs.clear()
            self._clear_inflight()
            self.base_policy_id = self._base_translation_id()
            for row in self.rows:
                row["key"] = self._row_key(row)
            self._prune_retranslations()
            self._sync_jobs()
            self._publish()

    def _commit_backend(self, payload):
        from .api_translation import CREDENTIAL_FILE, api_identity, write_key

        backend, api, key, accepted, resume, *advanced = payload
        with self.lock:
            if self.stop.is_set():
                return
            old = self.config["translation"]
            new = {**old, "backend": backend, "api": api,
                   "api_advanced": validate_advanced(advanced[0] if advanced else old.get("api_advanced", DEFAULT_ADVANCED)),
                   "api_notice_accepted": bool(accepted or old.get("api_notice_accepted"))}
            path = self.root / "data" / CREDENTIAL_FILE
            previous = path.read_bytes() if path.exists() else None
            try:
                if key is not None:
                    write_key(key, self.root)
                save_settings({**self.config, "translation": new}, self.root)
            except Exception:
                if key is not None:
                    if previous is None:
                        path.unlink(missing_ok=True)
                    else:
                        atomic_write(path, previous)
                raise
            self.config["translation"] = new
            self.api_limiter.configure(api_identity(new), new["api_advanced"])
            settings = effective_settings(new)
            self.policy = apply_preset(replace(self.policy, model=settings["model"], profile=profile_for(settings)), settings)
            self.base_policy_id = self._base_translation_id()
            self.digest = api_identity(new) if backend == "api" else self.model_digests.get(new["model"], "unavailable")
            self.model_state = "unloaded"
            self._refresh_model_rows()
            self.model_event()
            if resume and self.running:
                self.request_model("load")

    def request_model(self, action):
        with self.lock:
            if self.stop.is_set():
                return
            if action == "list":
                self.model_commands.put(action)
                return
            if action == "load" and self.model_state not in ("unloaded", "failed"):
                return
            if action == "load" and self.translator_factory is None and not self.model_available():
                self.model_event("模型文件缺失，请前往 设置 → 翻译 选择文件或下载模型")
                return
            if action == "unload" and self.model_state not in ("loaded", "failed", "unload_failed"):
                return
            if action not in ("load", "unload"):
                raise ValueError("无效模型操作")
            self.online = False
            self.connecting = action == "load"
            self.model_state = "loading" if action == "load" else "unloading"
            self.policy_generation += 1
            self.jobs.clear()
            self._clear_inflight()
            self.model_commands.put(action)
            self.model_event()

    def _waiting_translation(self):
        return "等待连接 API" if self.config["translation"].get("backend") == "api" else "等待加载模型"

    def _api_wait(self):
        """Keep the command loop responsive while the entire remote queue waits."""
        import math

        from .api_translation import api_identity

        if self.config["translation"].get("backend") != "api":
            self.api_wait_marker = None
            return False
        scope = api_identity(self.config["translation"])
        seconds, reason = self.api_limiter.cooldown(scope)
        seconds = math.ceil(seconds) if self.online else 0
        marker = (scope, seconds)
        if marker != self.api_wait_marker and (seconds or self.api_wait_marker is not None):
            self.emit({"type": "api_wait", "scope": scope, "seconds": seconds,
                       "text": f"{reason}；API 队列冷却，约 {seconds} 秒后继续" if seconds else ""})
        self.api_wait_marker = marker
        return self.api_limiter.remaining(scope) > 0

    def _defer_api_job(self, key, pending, error):
        """Retain a current request, without turning waiting into a failed translation."""
        with self.lock:
            if pending.purpose == "manual":
                if not self._manual_current(pending):
                    return True
                if error.rate_limited and pending.rate_limit_retries >= 2:
                    return False
                self.manual_jobs[pending.request_id] = (key, replace(
                    pending, rate_limit_retries=pending.rate_limit_retries + int(error.rate_limited)))
                self.retranslations[next(iter(pending.tokens))]["status"] = (
                    "等待 API 冷却" if error.rate_limited else "等待 API 请求间隔或并发槽位")
                self._publish()
                return True
            if (self.stop.is_set() or pending.policy_generation != self.policy_generation
                    or pending.session != self.session or pending.page_generation != self.page_generation
                    or not self._context_current(pending.text, pending.context) or key not in self.subscribers):
                return True  # The stale job must neither retry nor publish an error.
            if error.rate_limited and pending.rate_limit_retries >= 2:
                return False
            retries = pending.rate_limit_retries + int(error.rate_limited)
            self._discard_inflight(key, pending.request_id)
            if key not in self.jobs:
                self.jobs[key] = replace(pending, rate_limit_retries=retries)
                self.jobs.move_to_end(key, last=False)
            for row in self.rows:
                if row["key"] == key and (row["id"], row["text_version"]) in pending.tokens:
                    row["phase"] = "等待 API 冷却" if error.rate_limited else "等待 API 请求间隔"
            self._publish()
            return True

    def _refresh_model_rows(self):
        self.jobs.clear()
        self._clear_inflight()
        for row in self.rows:
            previous_key = row["key"]
            row["key"] = self._row_key(row)
            if row["key"] == previous_key and row["translated"]:
                continue
            if row["low_confidence"]:
                continue
            cached = self._lookup(row["text"], row["key"])
            row.update(translated=cached[0] if cached else "", source=cached[1] if cached else "待翻译",
                       error="", final_failed=False)
            row["phase"] = "最终译文" if cached else "待翻译" if self.online else self._waiting_translation()
        self._sync_jobs()
        self._publish()

    def _base_translation_id(self, policy=None):
        policy = policy or self.policy
        settings = self.config["translation"]
        source = "auto" if policy.mode == "general" else settings.get("source_language", "ja")
        if settings.get("backend") == "api":
            from .api_batch import VERSION
            from .api_translation import api_identity

            return fingerprint([api_identity(settings), policy.base_identity,
                                VERSION, settings.get("api_advanced", {}).get("batch_enabled", True),
                                settings.get("num_predict", 512), settings.get("temperature", 0),
                                source, settings.get("target_language", "zh-Hans")])
        return fingerprint([BACKEND_VERSION, policy.base_identity, settings["model"], options(settings),
                            source, settings.get("target_language", "zh-Hans")])

    def _dependencies(self, text):
        with self.performance.measure("dependencies_ms"):
            return collect_dependencies(self.dictionary_snapshot, self.policy.mode, text,
                                        index=self.dependency_index)

    def _row_context(self, row):
        return self._translation_context(row["text"])

    def _row_key(self, row):
        return self._translation_key(row["text"], multiline=len(row.get("members", [])) > 1,
                                     context=self._row_context(row))

    def _store_translation_result(self, key, text, result, context, *, only_if_absent=False):
        if self.cache:
            try:
                self.cache.store(key, text, result, context=context, only_if_absent=only_if_absent)
            except Exception as error:
                if only_if_absent:
                    LOG.exception("Cannot safely cache late translation")
                    return
                self.cache.remember_transient(key, text, result, context)
                LOG.exception("Translation cache write failed")
                self.warning(f"缓存持久化失败，本次译文保留在内存：{error}")

    def _translation_context(self, text):
        with self.performance.preprocessing() as timings:
            with self.performance.measure("prompt_prepare_ms"):
                context = self.policy.prepare(text)
            dependencies = self._dependencies(text)
        timings["prompt_build_ms"] = max(0, timings["prompt_prepare_ms"] - timings.get("term_match_ms", 0))
        self.performance.sample("prompt_build_ms", timings["prompt_build_ms"])
        return replace(context, dependencies=dependencies, diagnostic_timings=tuple(timings.items()),
                       base_policy_id=self._base_translation_id(), request_revision=self.text_revisions.get(text, 0),
                       cache_epoch=self.cache.epoch if self.cache else 0)

    def _translation_key(self, text, *, multiline=False, context=None):
        identity = self._base_translation_id()
        dependencies = context.dependencies if context is not None else self._dependencies(text)
        identity = fingerprint([identity, GROUPING_VERSION if multiline else "single-v1"])
        if self.cache:
            return self.cache.key(text, self.digest, self.config["translation"].get("target_language", "zh-Hans"),
                                  policy_version=identity, dependencies=dependencies)
        else:
            return "v3:" + fingerprint([text, self.digest, identity, dependencies.signature])

    def _queue_translation(self, key, text, *, priority=1, context=None):
        self.next_request_id += 1
        self.jobs[key] = TranslationJob(
            text,
            self.session,
            self.version,
            context or self._translation_context(text),
            self.policy_generation,
            self.page_generation,
            priority,
            request_id=self.next_request_id,
            write_generation=self.cache_write_generations.get(key, 0),
            queued_at=self.clock(),
        )

    def _retranslation_current(self, record):
        return (
            not self.stop.is_set()
            and record["session"] == self.session
            and record["page_generation"] == self.page_generation
            and record["policy_generation"] == self.policy_generation
            and self._context_current(record["text"], record["context"])
            and any((row["id"], row["text_version"]) == record["token"]
                    and row["text"] == record["text"] and row["key"] == record["key"]
                    for row in self.rows)
        )

    def _prune_retranslations(self):
        stale = [token for token, record in self.retranslations.items()
                 if not self._retranslation_current(record)]
        for token in stale:
            record = self.retranslations.pop(token)
            self.manual_jobs.pop(record["request_id"], None)
        return bool(stale)

    def _manual_current(self, pending):
        record = next((self.retranslations.get(token) for token in pending.tokens), None)
        return bool(record and record["busy"] and record["request_id"] == pending.request_id
                    and self._retranslation_current(record))

    def retranslation_reason(self, row):
        """Read-only eligibility, also used for UI button hints."""
        if self.stop.is_set():
            return "应用正在退出"
        if not self.online:
            return self._waiting_translation()
        if self.policy_error:
            return "请先修复或重载术语表"
        if self.suspended or not self.display_ready:
            return "目标暂挂或画面尚未确认"
        if row.get("low_confidence") or row.get("source") == "待确认":
            return "识别结果待确认"
        token = (row["id"], row["text_version"])
        record = self.retranslations.get(token)
        if record and record["busy"] and self._retranslation_current(record):
            return "本句正在重译"
        # An explicit retry translates the selected OCR text snapshot. Pixel motion
        # must not block it; later text/page changes still invalidate its identity.
        return ""

    def request_retranslation(self, item_id, text_version):
        with self.lock:
            self._prune_retranslations()
            row = next((row for row in self.rows if (row["id"], row["text_version"])
                        == (item_id, text_version)), None)
            if row is None:
                raise RuntimeError("条目已变化，请重新选择")
            reason = self.retranslation_reason(row)
            if reason:
                raise RuntimeError(reason)
            token, key = (item_id, text_version), row["key"]
            self.next_request_id += 1
            generation = self.cache_write_generations.get(key, 0) + 1
            self.cache_write_generations[key] = generation
            pending = TranslationJob(
                row["text"], self.session, self.version, self._row_context(row),
                self.policy_generation, self.page_generation, priority=-1,
                tokens=frozenset({token}), request_id=self.next_request_id,
                purpose="manual", write_generation=generation,
                queued_at=self.clock(),
            )
            self.retranslations[token] = {
                "token": token, "key": key, "text": row["text"],
                "old_translation": row["translated"], "old_source": row["source"],
                "new_translation": "", "status": "等待重译", "busy": True,
                "request_id": pending.request_id, "session": self.session,
                "page_generation": self.page_generation, "policy_generation": self.policy_generation,
                "context": pending.context,
            }
            self.manual_jobs[pending.request_id] = (key, pending)
            self._publish()
            return pending.request_id

    def _complete_retranslation(self, key, pending, result=None, error=None):
        self.performance.mark_bound("validation_start")
        with self.lock:
            if not self._manual_current(pending):
                return
            token = next(iter(pending.tokens))
            record = self.retranslations[token]
            row = next(row for row in self.rows if (row["id"], row["text_version"]) == token)
            result = result.strip() if isinstance(result, str) else ""
            if result:
                try:
                    validate_translation(result, pending.context)
                except ValueError as rejected:
                    result, error = "", str(rejected)
            missing = pending.context.missing_terms(result) if result else ()
            if error or not result or missing:
                self.performance.outcome("failed")
            else:
                self._performance_result(row, manual=True)
            record.update(busy=False, new_translation=result)
            if error or not result:
                record["status"] = f"重译失败：{error or '返回了空译文'}；保留原译文"
            elif missing:
                record["status"] = "术语待核对，保留原译文：" + "、".join(term.ja for term in missing)
            else:
                # Corrections may have changed while the model was working.
                try:
                    correction = self.cache.correction(row["text"]) if self.cache else None
                except Exception:
                    LOG.exception("Cannot verify correction before adopting retranslation")
                    correction = True  # Fail closed; keep the displayed translation.
                    self.warning("无法确认人工修正状态，重译结果仅作为候选")
                protected = correction or normalize(row["text"]) in self.glossary or self.policy.exact(row["text"]) is not None
                if protected:
                    record["status"] = "已生成候选；保留人工修正或词典译文"
                else:
                    if pending.write_generation == self.cache_write_generations.get(key, 0):
                        # Fence ordinary jobs queued while this manual request was running too.
                        self.cache_write_generations[key] += 1
                        self._store_translation_result(key, row["text"], result, pending.context)
                    row.update(translated=result, source="模型翻译", error="",
                               final_failed=False, phase="最终译文")
                    record["status"] = "译文未变化" if result == record["old_translation"] else "重译完成，已替换译文"
            self._publish()
            self.status(record["status"])

    @staticmethod
    def _ready(row):
        return not (row["low_confidence"] or row["error"] or row["translated"])

    def _sync_jobs(self):
        """Only current eligible subscribers determine a shared request's priority."""
        self._prune_retranslations()
        eligible = {}
        self.subscribers = {}
        for row in self.rows:
            if bool(row.get("right_panel")) in self.refresh_pending:
                continue
            record = self.retranslations.get((row["id"], row["text_version"]))
            if record and (record["busy"] or not row["translated"]):
                continue
            if row["translated"] or row["source"] == "待确认":
                continue
            token = (row["id"], row["text_version"])
            self.subscribers.setdefault(row["key"], set()).add(token)
            if not self.online:
                row["phase"] = self._waiting_translation()
                continue
            if self._ready(row):
                eligible.setdefault(row["key"], []).append((row, token))
        for key in list(self.jobs):
            if key not in eligible or key in self.inflight:
                del self.jobs[key]
        if not self.online or self.policy_error:
            return
        for key, values in eligible.items():
            if key in self.inflight:
                continue
            row = values[0][0]
            if key not in self.jobs:
                self._queue_translation(key, row["text"], context=self._row_context(row))
            priority = 1
            if self.divider is not None:
                if all(row.get("right_panel") for row, _ in values):
                    priority = 2
                elif any(row.get("dialogue_locked") for row, _ in values):
                    priority = 0
            self.jobs[key] = replace(self.jobs[key], priority=priority,
                                     tokens=frozenset(token for _, token in values))

    def _refresh_jobs(self):
        with self.lock:
            if self.suspended or not self.display_ready or self.stop.is_set():
                return
            phases = [row.get("phase") for row in self.rows]
            self._sync_jobs()
            if phases != [row.get("phase") for row in self.rows]:
                self._publish()

    def start_workers(self):
        if self.stop.is_set():
            return
        for target in (self._ocr_loop, self._translation_loop, self._capture_loop):
            thread = threading.Thread(target=target, daemon=True)
            self.threads.append(thread)
            thread.start()

    @staticmethod
    def _advance_detector(mode):
        if mode == "umamusume":
            from .advance import AdvanceDetector

            return AdvanceDetector()
        return None

    def _new_gate(self):
        gate = ChangeGate(
            self.config["app"]["stable_ms"],
            self.config["app"]["max_wait_ms"],
            manual_boxes=self.manual_boxes,
        )
        gate.advance = self._advance_detector(self.policy.mode)
        return gate

    def set_region(self, region, *, ignored_regions=()):
        region.validate()
        boxes = validate_ignored_regions(ignored_regions, region)
        with self.lock:
            self.region = region
            self.manual_boxes = boxes
            self.config["ignored_regions"] = boxes
            self._invalidate()
            self.gate = self._new_gate()
            self.force = self.running

    def clear_region(self):
        with self.lock:
            self.region = None
            self.running = self.force = False
            self.manual_boxes = []
            self.config["ignored_regions"] = []
            self._invalidate()
            self.gate = self._new_gate()

    def follow_window(
        self,
        region,
        geometry,
        *,
        suspended=False,
        layout_changed=False,
        ignored_regions=(),
    ):
        """Move capture without changing text identity; rebuild on layout changes."""
        with self.lock:
            changed = (self.region != region or
                       (self.geometry.layout if self.geometry else None) !=
                       (geometry.layout if geometry else None))
            was_suspended = self.suspended
            if changed or was_suspended != suspended:
                self.capture_version += 1
            self.geometry, self.suspended = geometry, suspended
            if region is None:
                if self.region is not None:
                    self.region = None
                    self._invalidate()
                self.force = False
            elif layout_changed or self.region is None:
                self.set_region(region, ignored_regions=ignored_regions)
            else:
                self.region = region
                if (
                    changed
                    and self.running
                    and (
                        self.ocr_busy
                        or not self.frames.empty()
                        or not self.display_ready
                    )
                ):
                    self.force = True
            if suspended:
                if not was_suspended:
                    self.page_generation += 1
                    self.jobs.clear()
                    self._clear_inflight()
                    self.subscribers.clear()
                self.display_ready = False
            elif was_suspended:
                # Revalidate the page before showing anything after Alt-Tab.
                if self.divider is not None:
                    self._invalidate()
                self.display_ready = False
                self.gate = self._new_gate()
                self.force |= self.running
            if layout_changed:
                self.display_ready = False

    def suspend_capture(self, suspended):
        with self.lock:
            self.follow_window(self.region, self.geometry, suspended=suspended)

    def set_ignored_regions(self, boxes):
        with self.lock:
            if self.region is None:
                raise ValueError("请先框选识别区域")
            boxes = validate_ignored_regions(boxes, self.region)
            if boxes == self.manual_boxes:
                return
            self.manual_boxes = boxes
            self.config["ignored_regions"] = boxes
            self._rescan_policy()

    def _rescan_policy(self):
        self._invalidate()
        self.gate = self._new_gate()
        self.force = self.region is not None
        self.status(
            "过滤设置已生效，正在重新识别"
            if self.force
            else "过滤设置已保存，请先框选区域"
        )

    def _invalidate(self):
        self.frames.clear()
        self.divider = self.panel_gate = None
        self.layout_ready = False
        if self.gate.advance:
            self.gate.advance.locked = None
        self.session += 1
        self.overlay_snapshot = None
        self.version += 1
        self.jobs.clear()
        self._clear_inflight()
        self.subscribers.clear()
        self.page_generation += 1
        self.lines, self.rows = [], []
        self.raw_lines, self.ignored_lines = [], []
        self.refresh_pending.clear()
        self._publish()
        self._filter_stats(0, 0)

    def set_running(self, running):
        with self.lock:
            if running and self.region is None:
                self.status("请先框选游戏文字区域")
                return False
            self.running = running
            self._invalidate()
            self.gate = self._new_gate()
            self.force = running
        self.status("正在等待文字变化" if running else "已暂停")
        return True

    def refresh(self):
        with self.lock:
            if self.region is None:
                self.status("请先框选区域")
                return
            # Keep visible translations, but invalidate outstanding OCR snapshots.
            self.session += 1
            self.jobs.clear()
            self.manual_jobs.clear()
            self.retranslations.clear()
            self.subscribers.clear()
            # A running single translation can still fill an empty cache entry.
            # Batch members are session-bound and cannot be reused after refresh.
            for key, identity in list(self.inflight_requests.items()):
                job = self.active_requests.get(identity)
                if job is None or job.batch_member:
                    self._discard_inflight(key, identity)
            self.force = True
            self.refresh_pending = {False, True} if self.divider is not None else {False}
        self.status("正在刷新识别")

    def snapshot(self):
        return {
            "type": "rows",
            "session": self.session,
            "version": self.version,
            "translation_revision": self.translation_revision,
            "rows": [dict(row,
                          retranslate_reason=self.retranslation_reason(row),
                          retranslation={key: value for key, value in self.retranslations.get(
                              (row["id"], row["text_version"]), {}).items()
                                         if key not in ("context", "key")}) for row in self.rows],
            "metrics": dict(self.metrics),
        }

    def _publish(self):
        if not self.stop.is_set():
            self._prune_retranslations()
            if self.cache and self.rows:
                try:
                    corrections = self.cache.corrections_for(row["text"] for row in self.rows)
                except Exception:
                    LOG.exception("Cannot read correction metadata")
                else:
                    for row in self.rows:
                        correction = corrections.get(normalize(row["text"]))
                        row["correction_revision"] = correction["revision"] if correction else 0
                        row["review_reason"] = correction["reason"] if correction else ""
                        if correction:
                            row["translated"] = correction["translated"]
                            row["source"] = "人工修正·待复核" if correction["needs_review"] else "人工修正"
            self.metrics["rows_updates"] += 1
            self.published_boxes = {row["id"]: row["box"] for row in self.rows}
            self.prune_performance()
            self.emit(self.snapshot())

    def _filter_stats(self, effective, filtered):
        self.filter_counts = {
            "effective": effective,
            "filtered": filtered,
            "manual_regions": len(self.manual_boxes),
        }
        if not self.stop.is_set():
            self.emit(
                {
                    "type": "filter_stats",
                    "session": self.session,
                    "version": self.version,
                    **self.filter_counts,
                }
            )

    def current(self, event):
        with self.lock:
            return (event["session"] == self.session and event["version"] == self.version
                    and event.get("translation_revision", self.translation_revision) == self.translation_revision)

    def _lookup(self, text, key):
        exact = self.policy.exact(text)
        if self.cache is None:
            return (
                (self.glossary[text], "菜单词典")
                if text in self.glossary
                else (exact, "赛马娘术语")
                if exact is not None
                else None
            )
        try:
            return self.cache.lookup(text, key, exact_term=exact, dependency_signature=self._dependencies(text).signature)
        except Exception as error:
            LOG.exception("Cache lookup failed")
            self.warning(f"缓存读取失败：{error}")
            return (
                (self.glossary[text], "菜单词典")
                if text in self.glossary
                else (exact, "赛马娘术语")
                if exact is not None
                else None
            )

    def _check_dialogue(self, frame, now):
        tracker = self.gate.advance
        if not tracker or not tracker.locked:
            return
        lock = tracker.locked
        change = lock.change(frame)
        if not change:
            return
        # An old OCR result can otherwise restore the page during the settle wait.
        self.ocr_sequence += 1
        self.gate.advance = self._advance_detector(self.policy.mode)
        self.gate.pending = self.gate.changed_at = now
        self.gate.candidates = ()
        self.gate.verifying = False
        self.gate.confidence_due = None
        areas = [lock.panel.body]
        if change == "panel" and lock.panel.header is not None:
            areas.append(lock.panel.header)
        self.rows = [row for row in self.rows
                     if not any(inside(row["box"], area) for area in areas)]
        self.version += 1
        self._sync_jobs()
        self._publish()

    def _dialogue_items(self, items, request, page_changed):
        tracker = self.gate.advance
        if not tracker:
            return items
        if page_changed or request is None or request.retry_failed:
            tracker.locked = None
        if tracker.locked:
            kept = tracker.locked.reconcile(items, request.sampled_at)
            if kept is not None:
                return kept
            tracker.locked = None
        return items

    def _confirmed_items(self, items, request, *, gate=None):
        """Keep unconfirmed text outside rows, caches and all translation queues."""
        gate = gate or self.gate
        prior, gate.candidates = gate.candidates, ()
        if request is None or request.reason not in ("probe", "advance"):
            return items
        body = request.complete_body if self.policy.mode == "umamusume" else None
        confirmed, waiting = [], []
        for item in items:
            left, top, right, bottom = item.box
            in_body = body and (
                body[0] <= (left + right) / 2 <= body[2]
                and body[1] <= (top + bottom) / 2 <= body[3]
            )
            known = any(row["text"] == item.text and compatible(item, row) for row in self.rows)
            # While the screen is moving, lower-confidence labels can vary
            # by a single kana even with identical pixels. Wait one extra probe
            # for those labels, without pinning an early OCR spelling.
            first_seen = request.sampled_at
            repeated = False
            for prev, sampled in prior:
                if prev.text != item.text or iou(prev.box, item.box) < 0.5:
                    continue
                first_seen = sampled
                wait = gate.growth_wait
                if min(prev.confidence, item.confidence) < 0.90:
                    wait = max(wait, 2 * gate.maximum)
                repeated = request.sampled_at - sampled >= wait
                break
            # Animated home scenes keep the whole frame in probe mode even
            # when the independently located menu is fully readable.
            menu_match = (all(line.menu_panel for line in item.members)
                          and item.confidence >= max(.8, self.config["app"]["confidence"])
                          and normalize(item.text) in self.glossary)
            if in_body or known or repeated or menu_match:
                confirmed.append(item)
                continue
            if any(extends_text(item, prev.text, prev.members[0].box) for prev, _ in prior):
                gate.growing = True
            waiting.append((item, first_seen))
        if waiting:
            gate.candidates = tuple(waiting)
            gate.verifying = True
        return confirmed

    def accept_ocr(
        self,
        session,
        lines,
        detected_at,
        duration,
        *,
        retry_failed=False,
        page_changed=False,
        ocr_info=None,
        capture_version=None,
        sequence=None,
        request=None,
    ):
        right = bool(request and request.right)
        offset = request.divider if right else 0
        with self.lock:
            if (
                session != self.session
                or self.stop.is_set()
                or (sequence is not None and sequence != (self.panel_sequence if right else self.ocr_sequence))
                or (
                    capture_version is not None
                    and (capture_version != self.capture_version or self.suspended)
                )
            ):
                return False
            manual_boxes = tuple(self.manual_boxes)
        if right:
            # Keep grouping, manual exclusions and overlay in full ROI coordinates.
            lines = [replace(line, box=(line.box[0] + offset, line.box[1],
                                        line.box[2] + offset, line.box[3])) for line in lines]
        # Explicit countdown widgets are removed before grouping. Bare clock
        # values, numeric and English continuations need paragraph context.
        remaining, timer_lines, manual = classify_lines(
            lines,
            {"ignore_timers": True, "japanese_only": False},
            manual_boxes,
            defer_clocks=True,
        )
        items = group_lines(remaining, manual_boxes=manual_boxes)
        items, ignored, _ = classify_lines(items, {
            "ignore_timers": True,
            "japanese_only": self.policy.mode == "umamusume",
            "require_letters": True,
        })
        noise = [item for item in items if icon_noise(item, request.frame)] if request else []
        now = self.clock()
        with self.lock:
            if (
                session != self.session
                or self.stop.is_set()
                or (sequence is not None and sequence != (self.panel_sequence if right else self.ocr_sequence))
                or (
                    capture_version is not None
                    and (capture_version != self.capture_version or self.suspended)
                )
            ):
                return False
            retry_failed = retry_failed or right in self.refresh_pending
            self.refresh_pending.discard(right)
            became_visible = not self.display_ready
            self.display_ready = True
            gate = self.panel_gate if right else self.gate
            split = request.divider if request else None

            def merge_lines(old, new):
                if split is None:
                    return list(new)
                kept = [line for line in old if (line.box[0] >= split) != right]
                return kept + list(new) if right else list(new) + kept

            self.raw_lines = merge_lines(self.raw_lines, lines)
            if noise:
                try:
                    corrections = self.cache.corrections_for(i.text for i in noise) if self.cache else {}
                except Exception:
                    LOG.exception("Cannot verify corrections for possible icons")
                    noise = []
                for candidate in noise:
                    if (candidate.text not in corrections and candidate.text not in self.glossary
                            and self.policy.exact(candidate.text) is None):
                        items.remove(candidate)
                        ignored.append(candidate)
            if not right:
                items = self._dialogue_items(items, request, page_changed)
            active = [line for item in items for line in item.members]
            filtered = timer_lines + [line for item in ignored for line in item.members]
            self.lines = merge_lines(self.lines, active)
            self.ignored_lines = merge_lines(self.ignored_lines, filtered)

            def local_boxes(members):
                return [(x - offset, y, r - offset, b)
                        for x, y, r, b in (line.box for line in members)]

            if right:
                gate.menu = sum(line.menu_panel for line in active) >= 3
            gate.boxes = local_boxes(active)
            gate.ignored_boxes = local_boxes(filtered)
            items = self._confirmed_items(items, request, gate=gate)
            tracker = gate.advance
            panel = getattr(request, "dialogue_panel", None)
            if tracker and not tracker.locked and panel and panel.complete:
                body_items = [item for item in items if inside(item.box, panel.body)]
                if body_items and all(item.confidence >= self.config["app"]["confidence"]
                                      for item in body_items):
                    tracker.locked = CompletedDialogue.start(panel, request.pixels, body_items)
            locked = tracker.locked if tracker else None
            if page_changed:
                self.page_generation += 1
                self.jobs.clear()
                self._clear_inflight()
            other = [row for row in self.rows
                     if split is not None and bool(row.get("right_panel")) != right]
            previous = [] if page_changed else [
                row for row in self.rows if split is None or bool(row.get("right_panel")) == right
            ]
            old_phases = [(row["id"], row.get("phase")) for row in self.rows]
            previous_tokens = {(row["id"], row["text_version"]) for row in previous}
            old_signature = [
                (row["id"], row["text_version"], row["text"], row["low_confidence"])
                for row in self.rows
            ]
            gate.confidence_due = None
            layout_changed = False
            rows, used = [], set()
            for item in items:
                candidates = [
                    (iou(item.box, row["box"]), index, row)
                    for index, row in enumerate(previous)
                    if index not in used
                    and compatible(item, row)
                ]
                matched = (
                    max(candidates, key=lambda value: (value[0], -value[1]))
                    if candidates
                    else None
                )
                if matched:
                    _, index, old = matched
                    used.add(index)
                else:
                    old = None
                low, pending, counts = assess_lines(item, old, self.config["app"]["confidence"])
                verifying = pending and request is not None and gate.confidence_checks < 2
                if verifying:
                    gate.confidence_due = request.sampled_at + gate.growth_wait
                same = old and old["text"] == item.text and old["low_confidence"] == low
                if same:
                    row = old
                else:
                    if old is None:
                        self.next_item_id += 1
                    perf_id = self.performance.begin(detected=detected_at, ocr=now,
                                                     backend=self.config["translation"].get("backend", "local"))
                    self.performance.duration(perf_id, "ocr_execution_ms", duration)
                    row = {
                        "_perf_id": perf_id,
                        "_perf_detected": detected_at,
                        "_perf_ocr": now,
                        "id": old["id"] if old else self.next_item_id,
                        "text_version": old["text_version"] + 1 if old else 1,
                        "text": item.text,
                        "key": self._translation_key(
                            item.text, multiline=len(item.members) > 1
                        ),
                        "translated": "",
                        "source": "待翻译",
                        "error": "",
                        "low_confidence": low,
                        "phase": "待翻译",
                    }
                    if low:
                        row["source"] = "待确认"
                    else:
                        cached = self._lookup(item.text, row["key"])
                        if cached:
                            row["translated"], row["source"] = cached
                            row.update(phase="最终译文", final_failed=False)
                            self._performance_result(row, cached=True)
                        elif self.policy_error:
                            row["error"] = (
                                f"术语表不可用：{self.policy_error}；请重载或切换通用模式"
                            )
                        elif not self.online:
                            row["source"] = (
                                "模型预热中" if self.connecting else "待翻译"
                            )
                            if not self.connecting:
                                row["phase"] = self._waiting_translation()
                if low and row["source"] == "待确认":
                    row["phase"] = "正在复核识别" if verifying else ""
                    row["error"] = "" if verifying else "识别置信度低，请刷新或缩小区域"
                frozen = bool(locked and inside(item.box, locked.panel.body))
                # Compare to the last UI event so small scrolling steps accumulate.
                published = self.published_boxes.get(row["id"])
                if published and any(abs(a - b) > 2 for a, b in zip(published, item.box)):
                    layout_changed = True
                layout_changed |= (row.get("ruby_boxes", ()) != item.ruby_boxes
                                   or row.get("dialogue_locked", False) != frozen)
                row.update(
                    right_panel=right,
                    dialogue_locked=frozen,
                    ruby_boxes=item.ruby_boxes,
                    confidence=item.confidence,
                    box=item.box,
                    members=[
                        {
                            "text": line.text,
                            "confidence": line.confidence,
                            "observations": count,
                            "box": line.box,
                        }
                        for line, count in zip(item.members, counts)
                    ],
                )
                if row["translated"]:
                    row.update(phase="最终译文", final_failed=False)
                rows.append(row)
            if retry_failed and self.online and not self.policy_error:
                for row in rows:
                    if not row["translated"] and row["source"] != "待确认" and row["error"]:
                        row.update(error="", source="待翻译", phase="待翻译", final_failed=False)
            rows = other + rows if right else rows + other
            signature = [
                (row["id"], row["text_version"], row["text"], row["low_confidence"])
                for row in rows
            ]
            changed = old_signature != signature
            if changed:
                self.rows = rows
            if changed:
                self.version += 1
                self.timing_tokens = {
                    (row["id"], row["text_version"]) for row in rows
                } - previous_tokens
                if not self.timing_tokens:
                    self.timing_tokens = {
                        (row["id"], row["text_version"]) for row in rows
                    }
                self.started_at, self.first_ms, self.all_reported = (
                    detected_at,
                    None,
                    False,
                )
            self._sync_jobs()
            if changed or retry_failed or layout_changed or became_visible or old_phases != [
                (row["id"], row.get("phase")) for row in self.rows
            ]:
                self._publish()
            effective = len(self.rows) if split else len(items)
            self._filter_stats(effective, len(self.ignored_lines) + len(manual))
            if ocr_info:
                self.emit(
                    {
                        "type": "ocr_info",
                        "session": self.session,
                        "version": self.version,
                        "metrics": dict(self.metrics),
                        **ocr_info,
                    }
                )
            if changed:
                self.status(
                    f"OCR {duration:.0f} ms · 有效条目 {effective} · 原始 {len(self.raw_lines)} 行 · 过滤 {len(self.ignored_lines) + len(manual)} 行"
                    if effective
                    else "区域内没有需要翻译的文字"
                )
                self._timings()
            return True

    def _timings(self):
        translated = [
            row
            for row in self.rows
            if row["translated"]
            and row["source"] != "术语待核对"
        ]
        if (
            any(
                (row["id"], row["text_version"]) in self.timing_tokens
                for row in translated
            )
            and self.first_ms is None
        ):
            self.first_ms = (time.monotonic() - self.started_at) * 1000
        if self.rows and len(translated) == len(self.rows) and not self.all_reported:
            self.all_reported = True
            self.emit(
                {
                    "type": "timing",
                    "session": self.session,
                    "version": self.version,
                    "translation_revision": self.translation_revision,
                    "first_ms": self.first_ms,
                    "all_ms": (time.monotonic() - self.started_at) * 1000,
                }
            )

    def complete_translation(
        self,
        key,
        text,
        result=None,
        error=None,
        duration=0,
        *,
        context=None,
        policy_generation=None,
        request_session=None,
        page_generation=None,
        request_tokens=None,
        request_id=None,
        store_result=True,
        write_generation=None,
        strict_current=False,
    ):
        with self.lock:
            if (
                policy_generation is not None
                and policy_generation != self.policy_generation
            ):
                return
            if strict_current and self.inflight_requests.get(key) != request_id:
                return
            context = context or self._translation_context(text)
            if not self._context_current(text, context):
                self._discard_inflight(key, request_id)
                return
            if key not in (self._translation_key(text, context=context), self._translation_key(text, multiline=True, context=context)):
                self._discard_inflight(key, request_id)
                return
            self._discard_inflight(key, request_id)
            if self.stop.is_set():
                return
            if strict_current and (
                request_session != self.session or page_generation != self.page_generation
                or not self.online or self.suspended or not self.display_ready
                or write_generation != self.cache_write_generations.get(key, 0)
                or not any(row["key"] == key and row["text"] == text
                           and (row["id"], row["text_version"]) in (request_tokens or ())
                           and (not row["translated"]) for row in self.rows)
            ):
                return
            if result and store_result:
                self.performance.mark_bound("validation_start")
                try:
                    validate_translation(result, context)
                except ValueError as rejected:
                    result, error = None, str(rejected)
            missing = context.missing_terms(result) if result else ()
            can_store = write_generation is None or write_generation == self.cache_write_generations.get(key, 0)
            stale = (request_session is not None and request_session != self.session) or (
                page_generation is not None and page_generation != self.page_generation
            )
            if result and not missing and store_result and can_store:
                # Old pages may populate a miss, never replace a newer translation.
                self._store_translation_result(key, text, result, context, only_if_absent=stale)
            if stale:
                return
            # Associate by the current key, never by an obsolete row number or old coordinates.
            affected = False
            for row in self.rows:
                record = self.retranslations.get((row["id"], row["text_version"]))
                if record and record["busy"]:
                    continue
                if (
                    row["key"] == key
                    and (not row["translated"])
                    and row["source"] != "待确认"
                    and (row["id"], row["text_version"])
                    in self.subscribers.get(key, set())
                    and (
                        request_tokens is None
                        or (row["id"], row["text_version"]) in request_tokens
                    )
                ):
                    affected = True
                    cached = self._lookup(row["text"], key)
                    if cached:
                        row["translated"], row["source"] = cached
                    elif result:
                        row["translated"] = result
                        row["source"] = "术语待核对" if missing else "模型翻译"
                        row["error"] = (
                            "未按术语表输出："
                            + "、".join(f"{term.ja} → {term.zh}" for term in missing)
                            if missing
                            else ""
                        )
                        row.update(phase="最终译文", final_failed=False)
                    else:
                        row["error"], row["source"] = str(error), "失败"
                        row.update(phase="翻译失败", final_failed=True)
                    if cached:
                        row.update(phase="最终译文")
                    if result and row["source"] == "内存缓存":
                        row["source"] = "模型翻译"
                    if row["translated"] and not missing:
                        self._performance_result(row, cached=not store_result)
            if error or missing:
                self.performance.outcome("failed")
            if affected:
                self._publish()
                self._timings()
            if result and affected:
                self.status(
                    f"翻译 {duration:.0f} ms · 术语待核对，候选译文未写入缓存"
                    if missing
                    else f"翻译 {duration:.0f} ms · 重复文字将复用缓存"
                )
            elif error and affected:
                self.status(f"翻译失败：{error}；请刷新或重连")

    def correct(self, text, translated, *, item_id=None, text_version=None, expected_revision=None):
        if self.cache is None:
            raise RuntimeError("缓存不可写，无法保存人工修正")
        with self.lock:
            if item_id is not None and not any(
                row["id"] == item_id
                and row["text_version"] == text_version
                and row["text"] == text
                for row in self.rows
            ):
                raise RuntimeError("条目已变化，请重新选择后保存人工修正")
            self.cache.correct(text, translated, expected_revision=expected_revision)
            for row in self.rows:
                if row["text"] == text:
                    row.update(
                        translated=translated.strip(),
                        source="人工修正",
                        error="",
                        final_failed=False,
                        phase="最终译文",
                    )
                    self.jobs.pop(row["key"], None)
            self._publish()
            self._timings()

    def review_correction(self, text, expected_revision, history_id=None):
        with self.lock:
            if self.stop.is_set() or self.cache is None:
                raise RuntimeError("人工修正存储不可用")
            if history_id is None:
                self.cache.confirm(text, expected_revision)
            else:
                self.cache.restore(text, history_id, expected_revision)
            # _publish refreshes current rows from the authoritative correction.
            for row in self.rows:
                if row["text"] == text:
                    row.update(error="", phase="最终译文")
                    self.jobs.pop(row["key"], None)
            self._publish()

    def _capture_loop(self):
        from .capture import DxCapture
        from .window_capture import WgcCapture, local_roi

        capture = None
        active_region = None
        active_key = None
        try:
            while not self.stop.wait(1 / self.config["app"]["capture_hz"]):
                with self.lock:
                    region, session = self.region, self.session
                    capture_version = self.capture_version
                    geometry = self.geometry
                    active = (
                        (self.running or self.force)
                        and self.ocr_ready
                        and not self.suspended
                    )
                if not active or region is None:
                    if capture:
                        capture.close()
                        capture, active_region = None, None
                        active_key = None
                    continue
                try:
                    if not self.window_matches(geometry):
                        continue
                    key = (("window", geometry.layout, local_roi(region, geometry))
                           if geometry else ("screen", region.screen, region.monitor))
                    if key != active_key or region != active_region:
                        if (
                            capture
                            and active_key == key
                        ):
                            if geometry and hasattr(capture, "update_target"):
                                capture.update_target(region, geometry)
                            elif hasattr(capture, "update_region"):
                                capture.update_region(region)
                            else:
                                capture.close()
                                capture = None
                        else:
                            if capture:
                                capture.close()
                            capture = None
                        if capture is None:
                            capture = (self.capture_factory(region) if self.capture_factory else
                                       WgcCapture(region, geometry, capture_hz=self.config["app"]["capture_hz"])
                                       if geometry else DxCapture(region))
                        active_region = region
                        active_key = key
                    frame = capture.grab()
                    if frame is None:
                        continue
                    if not self.window_matches(geometry):
                        continue
                    with self.lock:
                        if (
                            session != self.session
                            or capture_version != self.capture_version
                            or self.suspended
                        ):
                            continue
                        self.offer_frame(session, frame, time.monotonic())
                except Exception as error:
                    if geometry is not None and not self.window_matches(geometry):
                        if capture:
                            capture.close()
                        capture, active_region, active_key = None, None, None
                        continue
                    LOG.exception("Capture failed")
                    with self.lock:
                        if (
                            session != self.session
                            or capture_version != self.capture_version
                        ):
                            continue
                        self.running = self.force = False
                        self._invalidate()
                    self.status(f"捕获失败，已暂停：{error}")
                    self.emit({"type": "capture_fault", "text": str(error)})
                    if capture:
                        capture.close()
                    capture, active_region = None, None
        finally:
            if capture:
                capture.close()

    def window_matches(self, geometry):
        if geometry is None or self.window_sampler is None:
            return True
        actual = self.window_sampler(geometry.hwnd, geometry.pid)
        return bool(
            actual
            and actual.visible
            and not actual.minimized
            and actual.client == geometry.client
            and actual.layout == geometry.layout
        )

    def _restore_layout(self, width):
        """Map the confirmed ROI fraction once. Never search gameplay frames."""
        binding = self.config.get("window_binding", {})
        key = "divider_ratio" if self.geometry else "screen_divider_ratio"
        ratio = binding.get(key)
        divider = None
        if ratio and self.policy.mode == "umamusume":
            x = round(width * ratio)
            client = self.geometry.client if self.geometry else None
            landscape = not client or client[2] - client[0] > client[3] - client[1]
            if landscape and 20 <= x <= width - 20:
                divider = x
        if divider != self.divider:
            if self.rows or self.divider is not None:
                self._invalidate()
            self.frames.clear()
            self.ocr_sequence += 1
            self.panel_sequence += 1
            self.divider = divider
            self.gate = self._new_gate()
            if divider is not None:
                app = self.config["app"]
                self.panel_gate = PanelGate(app["stable_ms"], app["max_wait_ms"])
                # Ignore tiny animated badges until the first panel OCR returns.
                self.panel_gate.menu = True
            self.force = True
        self.layout_ready = True

    def offer_frame(self, session, frame, now):
        """Capture snapshots are bound to the active region/filter configuration."""
        with self.lock:
            if session != self.session or self.stop.is_set():
                return
            if self.suspended:
                return
            if not self.layout_ready:
                self._restore_layout(frame.shape[1])
            frame = mask_frame(frame, self.manual_boxes)
            self.overlay_snapshot = (self.session, self.capture_version, self.region, frame)
            self._check_dialogue(frame[:, :self.divider], now)
            self._offer_region(frame, now, self.gate, right=False)
            if self.panel_gate is not None:
                self._offer_region(frame, now, self.panel_gate, right=True)
            self.force = False

    def _offer_region(self, frame, now, gate, *, right):
        pixels = frame[:, self.divider:] if right else frame[:, :self.divider]
        detected = gate.observe(pixels, now, force=self.force)
        if detected is None:
            return
        if gate.last_reason == "ignored_review":
            self.metrics["ignored_reviews"] += 1
        if right:
            self.panel_sequence += 1
        else:
            self.ocr_sequence += 1
        reason = gate.last_reason
        retry_failed = right in self.refresh_pending
        if self.force and self.running and not retry_failed:
            reason = "advance" if gate.complete_body else "probe"
        self.frames.submit(FrameRequest(
            self.session, frame, detected, retry_failed, reason,
            sampled_at=now, complete_body=gate.complete_body,
            dialogue_panel=gate.advance.panel if gate.advance else None,
            capture_version=self.capture_version, geometry=self.geometry,
            sequence=self.panel_sequence if right else self.ocr_sequence,
            divider=self.divider, right=right,
        ))

    def _ocr_loop(self):
        if self.stop.is_set():
            return
        try:
            from .ocr import create_ocr

            self.status("正在加载 OCR 模型…")
            ocr = (self.ocr_factory or create_ocr)(self.ocr_settings)
            self.ocr_ready = True
            device = getattr(ocr, "device", "CPU")
            self.status(
                f"OCR 已就绪（PP-OCRv6 Small · ONNX Runtime {device}），请框选区域并开始"
            )
            fallback = getattr(ocr, "fallback_reason", "")
            if fallback:
                self.status(fallback)
            while not self.stop.is_set():
                try:
                    request = self.frames.get(timeout=0.2)
                except queue.Empty:
                    continue
                if (
                    request.session != self.session
                    or request.sequence != (self.panel_sequence if request.right else self.ocr_sequence)
                    or (
                        request.capture_version is not None
                        and (
                            request.capture_version != self.capture_version
                            or self.suspended
                        )
                    )
                ):
                    continue
                try:
                    started = time.monotonic()
                    with self.lock:
                        self.ocr_busy = True
                        self.metrics["ocr_calls"] += 1
                    previous_fallback = getattr(ocr, "fallback_reason", "")
                    before_detection = getattr(ocr, "detection_calls", None)
                    before_recognition = getattr(ocr, "recognition_calls", None)
                    recognize = (getattr(ocr, "recognize_panel", ocr.recognize)
                                 if request.right else ocr.recognize)
                    lines = recognize(request.pixels)
                    if getattr(ocr, "fallback_reason", "") != previous_fallback:
                        self.status(ocr.fallback_reason)
                    with self.lock:
                        self.metrics["full_detections"] += (
                            ocr.detection_calls - before_detection
                            if before_detection is not None else 1
                        )
                        self.metrics["recognition_calls"] += (
                            ocr.recognition_calls - before_recognition
                            if before_recognition is not None else 1
                        )
                    self.accept_ocr(
                        request.session,
                        lines,
                        request.detected_at,
                        (time.monotonic() - started) * 1000,
                        retry_failed=request.retry_failed,
                        capture_version=request.capture_version,
                        sequence=request.sequence,
                        request=request,
                        ocr_info={
                            "device": getattr(ocr, "device", "CPU"),
                            "fallback_reason": getattr(ocr, "fallback_reason", ""),
                            "elapsed_ms": (time.monotonic() - started) * 1000,
                        },
                    )
                except Exception as error:
                    LOG.exception("OCR failed")
                    with self.lock:
                        tracker = self.gate.advance
                        if (not request.right and tracker and tracker.locked and request.session == self.session
                                and request.sequence == self.ocr_sequence):
                            # Do not leave a failed review permanently marked in flight.
                            tracker.locked.review_queued = False
                            tracker.locked.review_due = None
                    self.status(f"OCR 失败：{error}；可手动刷新重试")
                finally:
                    with self.lock:
                        self.ocr_busy = False
        except Exception as error:
            LOG.exception("OCR initialization failed")
            self.status(f"OCR 初始化失败：{error}")
        finally:
            if "ocr" in locals() and hasattr(ocr, "close"):
                ocr.close()

    def _perform_translation_impl(self, translator, key, pending):
        text = pending.text
        manual = pending.purpose == "manual"
        started = getattr(translator, "request_started", time.monotonic())
        try:
            with self.lock:
                if pending.batch_member and not self._automatic_current(key, pending):
                    return
                cached = None if manual else self._lookup(text, key)
            if cached:
                self.complete_translation(
                    key,
                    text,
                    result=cached[0],
                    context=pending.context,
                    policy_generation=pending.policy_generation,
                    request_session=pending.session,
                    page_generation=pending.page_generation,
                    request_tokens=pending.tokens,
                    request_id=pending.request_id,
                    store_result=False,
                )
                return
            with self.lock:
                # Capture may have changed while checking the cache.
                valid = self._manual_current(pending) if manual else (
                    pending.session == self.session
                    and pending.page_generation == self.page_generation
                    and pending.policy_generation == self.policy_generation
                    and self._context_current(text, pending.context)
                    and self.online
                    and not self.suspended
                    and self.display_ready
                    and any(
                        (row["id"], row["text_version"]) in pending.tokens
                        and self._ready(row)
                        for row in self.rows
                    )
                )
                if not valid:
                    self._discard_inflight(key, pending.request_id)
                    return
                if manual:
                    self.retranslations[next(iter(pending.tokens))]["status"] = "正在重译…"
                    self._publish()
                self.metrics["model_requests"] += 1
                self.metrics["final_requests"] += 1
            translated = (
                translator.translate(text, context=pending.context)
                if getattr(translator, "supports_context", False)
                else translator.translate(text)
            )
            if manual:
                self._complete_retranslation(key, pending, result=translated)
                return
            self.complete_translation(
                key,
                text,
                result=translated,
                duration=(time.monotonic() - started) * 1000,
                context=pending.context,
                policy_generation=pending.policy_generation,
                request_session=pending.session,
                page_generation=pending.page_generation,
                request_tokens=pending.tokens,
                request_id=pending.request_id,
                write_generation=pending.write_generation,
                strict_current=pending.batch_member,
            )
        except Exception as error:
            self.performance.outcome("deferred" if isinstance(error, ApiDeferred) else "failed")
            if manual:
                with self.lock:
                    if not self._manual_current(pending):
                        return
            if isinstance(error, ApiDeferred):
                if not error.rate_limited:
                    with self.lock:
                        self.metrics["model_requests"] -= 1
                        self.metrics["final_requests"] -= 1
                if self._defer_api_job(key, pending, error):
                    if error.rate_limited:
                        LOG.warning("%s", error)
                    return
                error = ApiError(str(error) + "；本条已重试两次，请稍后手动刷新")
            LOG.exception("Translation failed")
            if manual:
                self._complete_retranslation(key, pending, error=error)
            else:
                self.complete_translation(
                    key,
                    text,
                    error=error,
                    context=pending.context,
                    policy_generation=pending.policy_generation,
                    request_session=pending.session,
                    page_generation=pending.page_generation,
                    request_tokens=pending.tokens,
                    request_id=pending.request_id,
                    write_generation=pending.write_generation,
                    strict_current=pending.batch_member,
                )
            import httpx

            if isinstance(error, ApiError) and error.kind in ("quota", "auth", "model", "request"):
                with self.lock:
                    if pending.policy_generation != self.policy_generation or not self._context_current(text, pending.context):
                        return
                    self.online = False
                    self.model_state = "failed"
                    self.jobs.clear()
                    for manual_key, manual_job in list(self.manual_jobs.values()):
                        self._complete_retranslation(manual_key, manual_job, error=error)
                    self.manual_jobs.clear()
                    self.model_event(str(error))
                return
            if isinstance(error, httpx.ConnectError):
                with self.lock:
                    if pending.policy_generation != self.policy_generation or not self._context_current(text, pending.context):
                        return
                    self.jobs.clear()
                    for row in self.rows:
                        if (
                            not row["translated"]
                            and row["source"] != "待确认"
                        ):
                            row.update(
                                error="服务已断开，请重新加载", source="失败"
                            )
                    self.model_state = "failed"
                    self.online = False
                    self.model_event("服务已断开，请重新加载")
                    self._publish()
        finally:
            with self.lock:
                self.active_requests.pop(pending.request_id, None)
                self._discard_inflight(key, pending.request_id)

    def _translation_slot_available(self, busy, limit):
        if busy >= limit:
            return False
        # Leave the last parallel slot available for gameplay or manual work.
        if self.divider is None or limit == 1 or busy < limit - 1 or self.manual_jobs:
            return True
        return any(job.priority < 2 for job in self.jobs.values())

    def _translation_loop(self):
        if self.stop.is_set():
            return
        from .api_translation import ApiAdapter, api_identity
        from .translation import LlamaAdapter

        translator = None
        executor = None
        futures = set()
        try:
            while not self.stop.is_set():
                for future in tuple(futures):
                    if future.done():
                        futures.remove(future)
                        try:
                            future.result()
                        except Exception:
                            LOG.exception("Translation worker failed")
                if self.reconnect.is_set():
                    self.reconnect.clear()
                    self.request_model("load")
                action = None
                # Resource operations run only after all requests using this adapter finish.
                if not futures:
                    try:
                        command = self.model_commands.get_nowait()
                        action, source = command if isinstance(command, tuple) else (command, None)
                    except queue.Empty:
                        pass
                if action:
                    active_importer = self.model_importer if action == "import" else None
                    remove_released = False
                    try:
                        if action == "backend":
                            if translator is not None:
                                translator.unload()
                                translator.close()
                            remove_released = True
                            translator = None
                            self.translator = None
                            self._commit_backend(source)
                            source = command = None  # Do not retain a credential in an idle worker.
                            continue
                        api_mode = self.config["translation"].get("backend") == "api"
                        if action == "list" and api_mode:
                            from .model_import import read_registry

                            records = read_registry(Path(self.config["translation"].get("registry_root", self.root)))
                            self.model_sources = {name: record.get("source", "") for name, record in records.items()}
                            self.model_event(models=list(dict.fromkeys((*BUILTINS, *records))))
                            continue
                        runtime_identity = (api_identity(self.config["translation"]) if api_mode else
                                            (self.config["translation"]["model"], self.config["translation"].get("device", "auto"),
                                             self.config["translation"].get("gpu_uuid", ""), options(self.config["translation"]),
                                             self.config["translation"].get("local_context_k", 16),
                                             self.config["translation"].get("local_concurrency", 4)))
                        if translator is None or translator.settings_model != runtime_identity:
                            if translator is not None:
                                translator.close()
                            translator = (self.translator_factory or (ApiAdapter if api_mode else LlamaAdapter))(
                                {**self.config["translation"], "root": self.root}, timeout=self.config["app"]["request_timeout_seconds"])
                            translator.settings_model = runtime_identity
                            with self.lock:
                                self.translator = translator
                                if isinstance(translator, (LlamaAdapter, ApiAdapter)):
                                    translator.stop_event = self.stop
                                if isinstance(translator, ApiAdapter):
                                    translator.limiter = self.api_limiter
                                    translator.on_request = self._api_request_started
                        if action == "import":
                            self._import_local_model(translator, source)
                        elif action == "remove":
                            translator.unload()
                            remove_released = True
                            self._remove_local_model(source)
                        elif action == "list":
                            models = translator.list_models()
                            self.model_sources = {item["name"]: item.get("source", "") for item in models}
                            self.model_event(models=[item["name"] for item in models])
                            self.emit({"type": "model_paths", "paths": {item["name"]: item.get("source", "") for item in models}})
                        elif action == "load":
                            self.service_used = self.service_used or not api_mode
                            digest = translator.connect()
                            with self.lock:
                                if self.stop.is_set():
                                    continue
                                self.online, self.digest = True, digest
                                if not api_mode:
                                    self.model_digests[self.config["translation"]["model"]] = digest
                                try:
                                    self.root.joinpath("data").mkdir(exist_ok=True)
                                    metadata = self.root.joinpath("data/model-info.json")
                                    temporary = metadata.with_suffix(".tmp")
                                    temporary.write_text(json.dumps({"models": self.model_digests}), encoding="utf-8")
                                    temporary.replace(metadata)
                                except OSError:
                                    LOG.exception("Cannot persist model digests")
                                self.model_state = "loaded"
                                self.connecting = False
                                self._refresh_model_rows()
                                self.model_event()
                        elif action == "unload":
                            translator.unload()
                            with self.lock:
                                self.model_state = "unloaded"
                                self.connecting = False
                                self.model_event()
                    except Exception as error:
                        LOG.exception("Model operation failed")
                        with self.lock:
                            if action != "list":
                                self.online = False
                                self.connecting = False
                                self.model_state = ("unload_failed" if action in ("remove", "backend") and not remove_released else "unloaded" if action in ("import", "remove", "backend") else
                                                    "unload_failed" if action == "unload" or getattr(translator, "resident_uncertain", False) else "failed")
                            self.model_event(str(error))
                    finally:
                        if action == "backend":
                            source = command = None
                        if action == "import":
                            with self.lock:
                                if self.model_importer is active_importer:
                                    self.model_importer = None
                job = None
                with self.lock:
                    self._refresh_jobs()
                    api_waiting = self._api_wait()
                    settings = self.config["translation"]
                    limit = (settings.get("api_advanced", DEFAULT_ADVANCED)["concurrency"]
                             if settings.get("backend") == "api" else settings.get("local_concurrency", 4))
                    if (
                        self.online
                        and (self.jobs or self.manual_jobs)
                        and not api_waiting
                        and self.model_commands.empty()
                        and self._translation_slot_available(len(futures), limit)
                        and not self.suspended
                        and self.display_ready
                    ):
                        manual = bool(self.manual_jobs)
                        if manual:
                            _, (key, pending) = self.manual_jobs.popitem(last=False)
                        else:
                            key = min(self.jobs, key=lambda key: self.jobs[key].priority)
                            pending = self.jobs.pop(key)
                        valid = self._manual_current(pending) if manual else (
                            pending.session == self.session
                            and pending.policy_generation == self.policy_generation
                            and self._context_current(pending.text, pending.context)
                            and pending.page_generation == self.page_generation
                            and key in self.subscribers
                        )
                        if valid:
                            if not manual:
                                self.inflight.add(key)
                                self.inflight_requests[key] = pending.request_id
                            self.active_requests[pending.request_id] = pending
                            job = self._take_batch(key, pending, translator)
                if job:
                    key, pending = job[0]
                    if executor is None:
                        executor = ThreadPoolExecutor(max_workers=16, thread_name_prefix="translation")
                    if len(job) > 1:
                        futures.add(executor.submit(self._perform_batch, translator, job))
                    else:
                        futures.add(executor.submit(self._perform_translation, translator, key, pending))
                else:
                    self.stop.wait(0.05)
        finally:
            if executor is not None:
                # Let selected jobs enter their finally block even if shutdown invalidated them.
                executor.shutdown(wait=True, cancel_futures=False)
            if translator is not None:
                translator.close()

    def shutdown(self, *, stop_service=False):
        with self.shutdown_lock:
            return self._shutdown(stop_service=stop_service)

    def _shutdown(self, *, stop_service):
        self.stop.set()
        self.performance.close()
        self.cancel_model_import()
        with self.lock:
            self.running = False
            self.jobs.clear()
            self._clear_inflight()
            self.session += 1
        report = {"stop_service": stop_service, "errors": []}
        if self.translator and hasattr(self.translator, "cancel_startup"):
            try:
                self.translator.cancel_startup()
            except Exception as error:
                LOG.exception("Cannot stop owned translation process")
                report["errors"].append(str(error))
        # Includes bounded WGC child termination and pipe-reader cleanup.
        deadline = time.monotonic() + 5
        for thread in self.threads:
            thread.join(max(0, deadline - time.monotonic()))
        report["worker_threads_stopped"] = all(
            not thread.is_alive() for thread in self.threads
        )
        if report["worker_threads_stopped"]:
            if self.cache:
                self.cache.close()
        else:
            report["errors"].append("工作线程尚未停止，数据库保持打开；未执行重置")
        if stop_service:
            try:
                (self.root / "logs").mkdir(exist_ok=True)
                (self.root / "logs/shutdown-latest.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
            except OSError:
                LOG.exception("Cannot save shutdown report")
        return report
