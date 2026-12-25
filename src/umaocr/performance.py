"""Bounded, text-free diagnostics. Durations overlap and must not be summed."""

import json
import math
import threading
import time
from collections import Counter, OrderedDict, deque
from contextlib import contextmanager
from contextvars import ContextVar

_network = ContextVar("performance_network", default=None)
_preprocessing = ContextVar("performance_preprocessing", default=None)


@contextmanager
def measure_stage(name):
    binding = _preprocessing.get()
    if binding is None:
        yield
    else:
        with binding[0].measure(name):
            yield


@contextmanager
def network_request():
    """Adapters enter this only after acquiring their actual request slot."""
    binding = _network.get()
    if binding is None:
        yield
    else:
        collector, ids = binding
        started = collector.clock()
        for identity in ids:
            collector.mark(identity, "request_start", started)
        try:
            yield
        finally:
            ended = collector.clock()
            collector.sample("request_ms", (ended - started) * 1000)
            for identity in ids:
                collector.duration(identity, "request_ms", (ended - started) * 1000)
                collector.mark(identity, "request_end", ended)


def percentiles(values):
    values = sorted(values)
    if not values:
        return {"count": 0, "p50_ms": None, "p95_ms": None}

    def percentile(fraction):
        position = (len(values) - 1) * fraction
        lower = math.floor(position)
        return round(values[lower] + (values[math.ceil(position)] - values[lower]) * (position - lower), 3)

    return {"count": len(values), "p50_ms": percentile(.5), "p95_ms": percentile(.95)}


class Performance:
    def __init__(self, clock=time.monotonic, capacity=1000):
        self.clock, self.capacity = clock, capacity
        self.lock = threading.RLock()
        self.sequence = 0
        self.summary_revision = 0
        self.clear()

    def clear(self):
        with self.lock:
            self.records = deque(maxlen=self.capacity)
            self.active = OrderedDict()
            self.samples = {}
            self.outcomes = Counter()
            self.changes = OrderedDict()
            self.summary_revision += 1

    def sample(self, name, milliseconds):
        with self.lock:
            self.samples.setdefault(name, deque(maxlen=self.capacity)).append(max(0, milliseconds))
            self.summary_revision += 1

    @contextmanager
    def measure(self, name):
        started = self.clock()
        try:
            yield
        finally:
            elapsed = (self.clock() - started) * 1000
            self.sample(name, elapsed)
            binding = _preprocessing.get()
            if binding is not None and binding[0] is self:
                binding[1][name] = binding[1].get(name, 0) + elapsed

    def begin(self, *, detected=None, ocr=None, kind="automatic", backend="local"):
        with self.lock:
            self.sequence += 1
            self.summary_revision += 1
            self.active[self.sequence] = {"id": self.sequence, "kind": kind, "backend": backend,
                                          "marks": {"detected": self.clock() if detected is None else detected},
                                          "durations": {}}
            change_key = self.active[self.sequence]["marks"]["detected"]
            self.changes.setdefault(change_key, self.sequence)
            self.active[self.sequence]["change_id"] = self.changes[change_key]
            if len(self.changes) > self.capacity:
                self.changes.popitem(last=False)
            if ocr is not None:
                self.mark(self.sequence, "ocr", ocr)
            while len(self.active) > self.capacity:
                self.finish(next(iter(self.active)), "evicted")
            return self.sequence

    def exists(self, identity):
        with self.lock:
            return identity in self.active

    def mark(self, identity, name, stamp=None):
        with self.lock:
            if record := self.active.get(identity):
                record["marks"].setdefault(name, self.clock() if stamp is None else stamp)

    def duration(self, identity, name, value):
        with self.lock:
            if record := self.active.get(identity):
                record["durations"][name] = max(0, value)

    def kind(self, identity, kind):
        with self.lock:
            if record := self.active.get(identity):
                record["kind"] = kind

    @contextmanager
    def bind(self, ids):
        token = _network.set((self, tuple(ids)))
        try:
            yield
        finally:
            _network.reset(token)

    def finish(self, identity, outcome):
        with self.lock:
            record = self.active.pop(identity, None)
            if record is None:
                return
            marks, durations = record.pop("marks"), record["durations"]
            pairs = {"detect_to_ocr_ms": ("detected", "ocr"),
                     "stable_wait_ms": ("ocr", "ready"), "queue_ms": ("ready", "request_start"),
                     "validation_ms": ("validation_start", "result"),
                     "ui_apply_ms": ("result", "ui"), "end_to_end_ms": ("detected", "ui"),
                     "result_ready_ms": ("detected", "result")}
            for name, (start, end) in pairs.items():
                if start in marks and end in marks:
                    durations[name] = max(0, (marks[end] - marks[start]) * 1000)
            record["outcome"] = outcome
            self.records.append(record)
            self.outcomes[outcome] += 1
            self.summary_revision += 1

    def ui_applied(self, ids):
        for identity in ids:
            with self.lock:
                record = self.active.get(identity)
                if record is not None and "result" in record["marks"]:
                    self.mark(identity, "ui")
                    self.finish(identity, "success")

    @contextmanager
    def preprocessing(self):
        timings = {}
        token = _preprocessing.set((self, timings))
        try:
            yield timings
        finally:
            _preprocessing.reset(token)

    def outcome(self, outcome):
        binding = _network.get()
        if binding is not None:
            for identity in binding[1]:
                self.finish(identity, outcome)

    def mark_bound(self, name):
        binding = _network.get()
        if binding is not None:
            for identity in binding[1]:
                self.mark(identity, name)

    def close(self):
        with self.lock:
            for identity in tuple(self.active):
                self.finish(identity, "cancelled")

    def _snapshot_data(self):
        # Records are finalized before publication. Copy only the containers
        # under the lock, then do aggregation without blocking workers.
        return (list(self.records), {key: list(values) for key, values in self.samples.items()},
                len(self.active), dict(self.outcomes))

    def summary(self, since=None):
        with self.lock:
            revision = self.summary_revision
            if since == revision:
                return revision, None
            data = self._snapshot_data()
        return revision, self._summarize(*data)

    def snapshot(self):
        with self.lock:
            data = self._snapshot_data()
        records = [dict(record, durations=dict(record["durations"])) for record in data[0]]
        return dict(self._summarize(*data), records=records)

    def _summarize(self, records, samples, active, outcomes):
        stages = {key: percentiles(values) for key, values in samples.items()}
        groups = {}
        first = {}
        for record in records:
            kind = record["kind"]
            group = groups.setdefault(kind, {})
            if record["outcome"] != "success":
                continue
            durations = record["durations"]
            for name, value in durations.items():
                group.setdefault(name, []).append(value)
            if kind in ("automatic", "cache") and "end_to_end_ms" in durations:
                change = record["change_id"]
                first[change] = min(first.get(change, float("inf")), durations["end_to_end_ms"])
        groups = {kind: {name: percentiles(values) for name, values in group.items()}
                  for kind, group in groups.items()}
        return {"version": 1, "capacity": self.capacity, "completed": len(records),
                "active": active, "outcomes_since_clear": outcomes,
                "stages": stages, "groups": groups,
                "first_ui_per_change": percentiles(list(first.values())),
                "first_fragment_ms": None,
                "clock": "monotonic", "endpoint": "UI applied, not screen presentation",
                "note": "Independent overlapping stages; do not sum. No streaming."}

    def export(self, path, config):
        from .dictionary import atomic_write

        report = self.snapshot()
        # Strict allowlist: no URLs, model paths, text, prompts or credentials.
        report["configuration"] = {
            "ocr": {"backend": "onnxruntime", "model_preset": "v6_small"},
            "translation": {key: config.get("translation", {}).get(key) for key in
                            ("backend", "device", "num_ctx", "num_predict", "temperature")},
            "api_advanced": {key: config.get("translation", {}).get("api_advanced", {}).get(key)
                             for key in ("concurrency", "request_interval_seconds", "batch_enabled")},
            "app": {key: config.get("app", {}).get(key) for key in
                    ("capture_hz", "stable_ms", "max_wait_ms")}}
        atomic_write(path, json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))


class PerformanceIntegration:
    def _perform_batch(self, translator, selected):
        with self.lock:
            ids = [identity for _, pending in selected for identity in self._performance_ids(pending)]
        with self.performance.bind(ids):
            try:
                super()._perform_batch(translator, selected)
            finally:
                with self.performance.lock:
                    for identity in ids:
                        record = self.performance.active.get(identity)
                        if record is not None and "result" not in record["marks"]:
                            self.performance.finish(identity, "cancelled" if self.stop.is_set() else "expired")

    def _performance_ids(self, pending):
        ids = []
        for row in self.rows:
            if (row["id"], row["text_version"]) not in pending.tokens:
                continue
            target = self.retranslations.get((row["id"], row["text_version"]), {}) if pending.purpose == "manual" else row
            identity = target.get("_perf_id")
            if not self.performance.exists(identity):
                identity = self.performance.begin(detected=self.clock() if pending.purpose == "manual" else row.get("_perf_detected"),
                                                  kind="manual" if pending.purpose == "manual" else
                                                  "automatic",
                                                  backend=self.config["translation"].get("backend", "local"))
                target["_perf_id"] = identity
                if pending.purpose != "manual" and "_perf_ocr" in row:
                    self.performance.mark(identity, "ocr", row["_perf_ocr"])
            self.performance.mark(identity, "ready", self.clock() if pending.queued_at is None else pending.queued_at)
            for name, value in pending.context.diagnostic_timings:
                self.performance.duration(identity, name, value)
            ids.append(identity)
        if not ids:
            ids.append(self.performance.begin(kind="obsolete", backend=self.config["translation"].get("backend", "local")))
        return ids

    def _perform_translation(self, translator, key, pending):
        with self.lock:
            ids = self._performance_ids(pending)
        with self.performance.bind(ids):
            try:
                self._perform_translation_impl(translator, key, pending)
            finally:
                # Applied results stay active until the UI acknowledges their event.
                with self.performance.lock:
                    for identity in ids:
                        record = self.performance.active.get(identity)
                        if record is not None and "result" not in record["marks"]:
                            self.performance.finish(identity, "cancelled" if self.stop.is_set() else "expired")

    def _performance_result(self, row, *, cached=False, manual=False):
        target = self.retranslations.get((row["id"], row["text_version"]), {}) if manual else row
        identity = target.get("_perf_id")
        if cached:
            self.performance.kind(identity, "cache")
        self.performance.mark(identity, "result")

    def acknowledge_performance(self, rows):
        ids = []
        for row in rows:
            if row.get("translated") and row.get("source") not in ("失败", "术语待核对"):
                ids.append(row.get("_perf_id"))
            manual = row.get("retranslation", {})
            if manual.get("new_translation") and not manual.get("busy"):
                ids.append(manual.get("_perf_id"))
        self.performance.ui_applied(ids)

    def prune_performance(self):
        live = {row.get("_perf_id") for row in self.rows}
        live.update(record.get("_perf_id") for record in self.retranslations.values())
        with self.performance.lock:
            for identity in tuple(self.performance.active):
                if identity not in live:
                    self.performance.finish(identity, "expired")
