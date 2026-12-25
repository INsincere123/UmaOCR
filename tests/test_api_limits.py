from datetime import datetime, timezone
from email.utils import format_datetime

import httpx
import pytest

from umaocr.api_limits import (
    ApiDeferred,
    ApiLimiter,
    error_details,
    retry_after,
    validate_advanced,
)


@pytest.mark.parametrize("value", [{"concurrency": 0}, {"concurrency": 17}, {"concurrency": True},
                                  {"concurrency": 2.5}, {"request_interval_seconds": -1},
                                  {"request_interval_seconds": float("nan")},
                                  {"request_interval_seconds": float("inf")},
                                  {"request_interval_seconds": 61}])
def test_invalid_advanced_options_rejected(value):
    with pytest.raises(ValueError):
        validate_advanced(value)


def test_concurrency_limit_counts_inflight_requests_and_preserves_cooldown_on_edit():
    now = [0.0]
    gate = ApiLimiter(clock=lambda: now[0])
    gate.configure("service", {"concurrency": 2, "request_interval_seconds": 1.5})
    gate.acquire("service")
    now[0] = 1.5
    gate.acquire("service")
    now[0] = 3
    with pytest.raises(ApiDeferred, match="并发数已满"):
        gate.acquire("service")
    gate.release("service")
    gate.acquire("service")
    gate.limited("service", "RPM")
    gate.configure("service", {"concurrency": 1, "request_interval_seconds": 0})
    assert gate.cooldown("service")[0] == 30
    gate.release("service")
    gate.release("service")
    now[0] = 33
    gate.acquire("service")
    with pytest.raises(ApiDeferred, match="并发数已满"):
        gate.acquire("service")


def test_pacing_and_cooldown_are_shared_but_scoped_to_service():
    now = [100.0]
    gate = ApiLimiter(clock=lambda: now[0], interval=2)
    gate.acquire("service")
    gate.release("service")
    with pytest.raises(ApiDeferred, match="请求间隔"):
        gate.acquire("service")
    now[0] += 1.9
    assert gate.remaining("service") == pytest.approx(.1)
    now[0] += .1
    gate.acquire("service")
    gate.release("service")
    assert gate.limited("service", "RPM", 80) == 80
    assert gate.remaining("service") == 80
    gate.acquire("other")
    # An older overlapping success must not cancel a newer cooldown.
    gate.succeeded("service")
    assert gate.cooldown("service") == (80, "RPM")
    now[0] += 80
    gate.acquire("service")


def test_progressive_backoff_honors_server_minimum_and_resets_on_success():
    now = [0.0]
    gate = ApiLimiter(clock=lambda: now[0])
    for expected in (30, 60, 120, 240, 300, 300):
        assert gate.limited("service", "限流") == expected
        now[0] += expected
    gate.succeeded("service")
    assert gate.limited("service", "限流", 600) == 600
    now[0] += 600
    gate.succeeded("service")
    assert gate.limited("service", "限流") == 30


@pytest.mark.parametrize("value,expected", [("45", 45), ("1.5", 1.5), ("0", 0), ("-1", 0),
                                          ("bad", 0), ("nan", 0), ("inf", 0)])
def test_retry_after_seconds(value, expected):
    assert retry_after(httpx.Response(429, headers={"Retry-After": value})) == expected


def test_retry_after_date_and_invalid_date():
    date = format_datetime(datetime.fromtimestamp(180, timezone.utc), usegmt=True)
    assert retry_after(httpx.Response(429, headers={"Retry-After": date}), now=100) == 80
    assert retry_after(httpx.Response(429, headers={"Retry-After": date}), now=200) == 0
    assert retry_after(httpx.Response(429, headers={"Retry-After": "Mon, 99 Foo xxxx"})) == 0


@pytest.mark.parametrize("detail,expected", [
    ({"code": "rate_limit_exceeded", "message": "tokens per minute reached"}, "Token 吞吐"),
    ({"code": "LimitExceeded.TPM"}, "Token 吞吐"),
    ({"message": "requests per minute exceeded"}, "请求频率"),
    ({"message": "concurrency limit exceeded"}, "并发数"),
    ({"code": "server_busy"}, "服务繁忙"),
    ({"code": "insufficient_quota"}, "余额或可用额度不足"),
    ({"message": "unknown provider detail: test-secret"}, "未提供具体原因"),
])
def test_error_classification_never_echoes_provider_details(detail, expected):
    _, message = error_details(httpx.Response(429, json={"error": detail}))
    assert expected in message
    assert "test-secret" not in message


def test_error_classification_accepts_tencent_shape_and_non_json():
    kind, message = error_details(httpx.Response(429, json={"Response": {"Error": {"Code": "LimitExceeded.RPM"}}}))
    assert kind == "rate" and "RPM" in message
    assert "未提供具体原因" in error_details(httpx.Response(429, text="<html>secret</html>"))[1]
    assert error_details(httpx.Response(400, json={"error": {"code": "model_not_found"}}))[0] == "model"
