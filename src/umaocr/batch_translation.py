"""API-only batching over the existing independent translation jobs."""

import time
from dataclasses import replace

from .api_batch import batch_prompt


class _BatchOutcome:
    supports_context = True

    def __init__(self, result=None, error=None, *, started=None):
        self.result, self.error = result, error
        self.request_started = time.monotonic() if started is None else started

    def translate(self, text, context=None):
        if self.error is not None:
            raise self.error
        return self.result


class BatchTranslation:
    def _automatic_current(self, key, pending):
        return (
            not self.stop.is_set() and self.online and not self.suspended and self.display_ready
            and pending.session == self.session and pending.page_generation == self.page_generation
            and pending.policy_generation == self.policy_generation
            and self._context_current(pending.text, pending.context)
            and pending.write_generation == self.cache_write_generations.get(key, 0)
            and any(row["key"] == key and row["text"] == pending.text
                    and (row["id"], row["text_version"]) in pending.tokens
                    and (not row["translated"])
                    and self._ready(row) for row in self.rows)
        )

    def _batch_eligible(self, key, pending):
        return (pending.purpose == "automatic"
                and not pending.batch_attempted and len(pending.text) <= 400
                and self._automatic_current(key, pending))

    def _take_batch(self, key, pending, translator):
        """Called under Engine.lock, after selecting the ordinary first job."""
        selected = [(key, pending)]
        if (self.config["translation"].get("backend") != "api"
                or not self.config["translation"].get("api_advanced", {}).get("batch_enabled", True)
                or not hasattr(translator, "translate_batch") or not self._batch_eligible(key, pending)):
            return selected
        for other_key, other in sorted(self.jobs.items(), key=lambda item: item[1].priority):
            if len(selected) == 4:
                break
            if other.priority != pending.priority:
                continue
            candidate = [*selected, (other_key, other)]
            if (not self._batch_eligible(other_key, other)
                    or sum(len(job.text) for _, job in candidate) > 1200
                    or len(batch_prompt([(str(job.request_id), job.context) for _, job in candidate])) > 12000):
                continue
            selected.append((other_key, other))
        if len(selected) > 1:
            selected = [(item_key, replace(job, batch_member=True)) for item_key, job in selected]
            for item_key, job in selected:
                self.jobs.pop(item_key, None)
                self.inflight.add(item_key)
                self.inflight_requests[item_key] = job.request_id
                self.active_requests[job.request_id] = job
        return selected

    def _batch_fallback(self, key, pending):
        with self.lock:
            if not self._automatic_current(key, pending):
                return
            self._discard_inflight(key, pending.request_id)
            if key in self.jobs:
                return
            self.next_request_id += 1
            self.jobs[key] = replace(pending, request_id=self.next_request_id, batch_attempted=True)
            self.metrics["batch_fallbacks"] += 1

    def _perform_batch(self, translator, selected):
        started = time.monotonic()
        live = []
        try:
            with self.lock:
                for key, pending in selected:
                    if not self._automatic_current(key, pending):
                        continue
                    cached = self._lookup(pending.text, key)
                    if cached:
                        self._perform_translation(_BatchOutcome(cached[0]), key, pending)
                    else:
                        live.append((key, pending))
            if len(live) == 1:
                self._perform_translation(translator, *live[0])
                return
            if not live:
                return
            try:
                results = translator.translate_batch([(str(job.request_id), job.context) for _, job in live])
            except Exception as error:
                # Existing single-job error handling owns cooldown, retry counts,
                # fatal backend errors and independent invalidation.
                for key, pending in live:
                    self._perform_translation(_BatchOutcome(error=error, started=started), key, pending)
                return
            for key, pending in live:
                identity = str(pending.request_id)
                if identity in results:
                    self._perform_translation(_BatchOutcome(results[identity], started=started), key, pending)
                else:
                    self._batch_fallback(key, pending)
            with self.lock:
                self.metrics["batch_last_ms"] = (time.monotonic() - started) * 1000
        finally:
            with self.lock:
                for key, pending in selected:
                    self.active_requests.pop(pending.request_id, None)
                    self._discard_inflight(key, pending.request_id)

    def _api_request_started(self, count):
        with self.lock:
            self.metrics["api_http_requests"] += 1
            if count > 1:
                self.metrics["api_batches"] += 1
