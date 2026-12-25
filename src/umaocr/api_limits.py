"""Nonblocking API pacing, shared cooldowns and safe HTTP error classification."""

import math
import threading
import time
from email.utils import parsedate_to_datetime

from .settings_schema import ApiAdvanced

DEFAULT_ADVANCED = ApiAdvanced().model_dump()


def validate_advanced(value):
    return ApiAdvanced.read(value)


class ApiError(RuntimeError):
    """Only application-owned messages cross the adapter boundary."""

    def __init__(self, message, *, kind=""):
        super().__init__(message)
        self.kind = kind


class ApiDeferred(ApiError):
    def __init__(self, message, *, rate_limited=False):
        super().__init__(message)
        self.rate_limited = rate_limited


def retry_after(response, now=None):
    """Accept seconds and HTTP dates without retaining untrusted header text."""
    value = response.headers.get("retry-after", "")[:128]
    try:
        seconds = float(value)
    except ValueError:
        try:
            seconds = parsedate_to_datetime(value).timestamp() - (time.time() if now is None else now)
        except (ValueError, TypeError, OverflowError):
            return 0
    return max(0, seconds) if math.isfinite(seconds) else 0


def error_details(response):
    """Classify provider details; never echo messages, codes or response bodies."""
    try:
        data = response.json()
        error = data.get("error")
        if not isinstance(error, dict):
            legacy = data.get("Response")
            error = legacy.get("Error", {}) if isinstance(legacy, dict) else {}
        if not isinstance(error, dict):
            error = {}
        detail = " ".join(str(error.get(key, ""))[:2048] for key in
                          ("code", "type", "message", "Code", "Message")).lower()
    except (ValueError, AttributeError, TypeError):
        detail = ""
    if any(word in detail for word in ("insufficient_quota", "insufficient_balance", "billing",
                                      "quota_exhausted", "credit balance", "余额不足", "欠费", "额度已用尽", "额度耗尽")):
        return "quota", "API 账户余额或可用额度不足，请检查账户与资源包后重新连接"
    if response.status_code == 401 or any(word in detail for word in ("invalid_api_key", "invalidapikey")):
        return "auth", "API 密钥无效，请重新配置密钥"
    if response.status_code == 404 or any(word in detail for word in ("model_not_found", "modelnotfound")):
        return "model", "API 模型或地址不存在，请检查模型名与接口地址"
    if response.status_code == 429:
        for words, message in (
            (("tpm", "tokens per minute", "token_per_minute", "token rate", "tokenlimit", "token 速率"), "API Token 吞吐受限（TPM）"),
            (("rpm", "qpm", "requests per minute", "request_per_minute", "request rate", "请求频率"), "API 请求频率受限（RPM）"),
            (("concurrent", "concurrency", "并发"), "API 并发数受限"),
            (("overload", "busy", "capacity", "繁忙", "资源不足", "resource exhausted"), "API 服务繁忙或共享资源不足"),
        ):
            if any(word in detail for word in words):
                return "rate", message
        return "rate", "API 临时限流（服务未提供具体原因）"
    return {
        400: ("request", "API 请求参数不受支持，请检查模型配置"),
        403: ("auth", "API 访问被拒绝，请检查密钥权限或账户状态"),
    }.get(response.status_code, ("service", "API 服务错误，请稍后重试"))


class ApiLimiter:
    """One limiter per Engine, also used by its explicit connection test."""

    def __init__(self, *, clock=time.monotonic, interval=0, concurrency=1):
        self.clock, self.interval = clock, interval
        self.concurrency = concurrency
        self.lock = threading.RLock()
        self.states = {}

    def _state(self, scope):
        # No secret material is used as a scope or stored in this table.
        return self.states.setdefault(scope, {"next": 0.0, "until": 0.0, "strikes": 0, "reason": "",
                                             "active": 0, "last_start": None,
                                             "interval": self.interval, "concurrency": self.concurrency})

    def configure(self, scope, advanced):
        settings = validate_advanced(advanced)
        with self.lock:
            state = self._state(scope)
            state["interval"] = settings["request_interval_seconds"]
            state["concurrency"] = settings["concurrency"]
            if state["last_start"] is not None:
                state["next"] = state["last_start"] + state["interval"]

    def remaining(self, scope):
        with self.lock:
            state = self._state(scope)
            return max(0.05 if state["active"] >= state["concurrency"] else 0,
                       max(state["next"], state["until"]) - self.clock())

    def cooldown(self, scope):
        with self.lock:
            state = self._state(scope)
            return max(0, state["until"] - self.clock()), state["reason"]

    def acquire(self, scope):
        with self.lock:
            remaining = self.remaining(scope)
            if remaining > 0:
                cooling, reason = self.cooldown(scope)
                message = (f"{reason}；API 队列冷却，约 {math.ceil(remaining)} 秒后继续" if cooling else
                           "API 并发数已满，请等待正在进行的请求" if self._state(scope)["active"] >= self._state(scope)["concurrency"] else
                           f"API 请求间隔，约 {math.ceil(remaining)} 秒后可请求")
                raise ApiDeferred(message)
            state = self._state(scope)
            state["last_start"] = self.clock()
            state["next"] = state["last_start"] + state["interval"]
            state["active"] += 1

    def release(self, scope):
        with self.lock:
            state = self._state(scope)
            state["active"] = max(0, state["active"] - 1)

    def limited(self, scope, reason, server_wait=0):
        with self.lock:
            state = self._state(scope)
            state["strikes"] = min(state["strikes"] + 1, 5)
            delay = max(server_wait, min(300, 30 * 2 ** (state["strikes"] - 1)))
            state["until"] = max(state["until"], self.clock() + delay)
            state["reason"] = reason
            return math.ceil(state["until"] - self.clock())

    def succeeded(self, scope):
        with self.lock:
            state = self._state(scope)
            if state["until"] <= self.clock():
                state["strikes"] = 0
