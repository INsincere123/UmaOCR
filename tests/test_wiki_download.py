import datetime as dt
import json
import os
import subprocess
import sys
import time
from email.utils import format_datetime

import httpx
import pytest

from umaocr.core import ROOT
from umaocr.wiki_download import HEADERS, WikiApi, create_client, update_lock


@pytest.fixture
def api_factory(monkeypatch):
    now, sleeps, requests, clients = [100.0], [], [], []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    monkeypatch.setattr(time, "sleep", sleep)
    monkeypatch.setattr(time, "monotonic", lambda: now[0])
    monkeypatch.setattr(time, "time", lambda: now[0])
    monkeypatch.setattr("umaocr.wiki_download.random.uniform", lambda low, high: 0)

    def factory(responses, interval=2, **options):
        def response(request):
            requests.append((now[0], request))
            return responses.pop(0)

        client = httpx.Client(transport=httpx.MockTransport(response))
        clients.append(client)
        return WikiApi(client, interval, **options), sleeps, requests, now

    yield factory
    for client in clients:
        client.close()


def test_distinct_requests_are_serial_and_short_spaced(api_factory):
    api, sleeps, requests, _ = api_factory(
        [httpx.Response(200, json={}) for _ in range(2)]
    )
    api.get({"page": "one"})
    api.get({"page": "two"})
    assert [stamp for stamp, _ in requests] == [100, 102] and sleeps == [2]


def test_bwiki_567_stops_immediately_and_cooldown_survives_restart(
    api_factory, tmp_path
):
    state = tmp_path / "state.json"
    api, sleeps, requests, _ = api_factory(
        [httpx.Response(567, text="频率超限")], state_path=state
    )
    with pytest.raises(RuntimeError, match="不能单独证明 IP 被封禁"):
        api.get({})
    resumed, _, _, _ = api_factory([], state_path=state, refresh=True)
    with pytest.raises(RuntimeError, match="本次没有发送请求"):
        resumed.get({})
    assert sleeps == [] and len(requests) == 1
    assert json.loads(state.read_text(encoding="utf-8"))["cooldown_until"] == 1000


def test_429_retries_once_and_respects_retry_after(api_factory):
    api, sleeps, requests, _ = api_factory(
        [
            httpx.Response(429, headers={"Retry-After": "45"}),
            httpx.Response(200, json={"query": {}}),
        ]
    )
    assert api.get({}) == {"query": {}}
    assert sleeps == [30, 15] and [stamp for stamp, _ in requests] == [100, 145]


def test_persistent_429_breaks_circuit_after_only_one_retry(api_factory):
    api, sleeps, requests, _ = api_factory([httpx.Response(429) for _ in range(2)])
    with pytest.raises(RuntimeError, match="冷却"):
        api.get({})
    assert len(requests) == 2 and sum(sleeps) == 30


def test_api_rate_limit_can_recover_without_repeating_successful_requests(api_factory):
    api, sleeps, requests, _ = api_factory(
        [
            httpx.Response(200, json={"error": {"code": "ratelimited"}}),
            httpx.Response(200, json={"query": {}}),
        ]
    )
    assert api.get({}) == {"query": {}}
    assert len(requests) == 2 and sleeps == [30]


def test_long_server_cooldown_stops_without_sleeping_or_retrying(api_factory):
    api, sleeps, requests, _ = api_factory(
        [httpx.Response(429, headers={"Retry-After": "3600"})]
    )
    with pytest.raises(RuntimeError, match="冷却"):
        api.get({})
    assert api.state["cooldown_until"] == 3700 and sleeps == [] and len(requests) == 1


@pytest.mark.parametrize(
    "status, body",
    [(403, "Forbidden"), (200, "<html>验证码 CAPTCHA</html>"), (302, "redirect")],
)
def test_block_pages_and_redirects_do_not_trigger_repeated_probes(
    api_factory, status, body
):
    api, sleeps, requests, _ = api_factory([httpx.Response(status, text=body)])
    with pytest.raises(RuntimeError, match="冷却"):
        api.get({})
    assert len(requests) == 1 and sleeps == []


def test_completed_batches_resume_without_network_even_during_cooldown(
    api_factory, tmp_path
):
    state = tmp_path / "state.json"
    content = "|角色ID=1001\n|日文名=スペシャルウィーク\n|中文名=特别周\nARTICLE BODY NOT TO STORE"
    page = {
        "query": {
            "pages": [
                {
                    "title": "特别周",
                    "revisions": [
                        {"revid": 1, "slots": {"main": {"content": content}}}
                    ],
                }
            ]
        }
    }
    api, _, requests, _ = api_factory(
        [httpx.Response(200, json=page), httpx.Response(567)], state_path=state
    )
    first = api.get({"page": "one"})
    with pytest.raises(RuntimeError):
        api.get({"page": "two"})
    resumed, _, _, _ = api_factory([], state_path=state)
    assert resumed.get({"page": "one"}) == first
    assert "ARTICLE BODY" not in state.read_text(encoding="utf-8")
    with pytest.raises(RuntimeError, match="冷却"):
        resumed.get({"page": "two"})
    assert len(requests) == 2 and resumed.metrics["cache_hits"] == 1


def test_stale_snapshot_uses_etag_and_304_reuses_names(api_factory, tmp_path):
    api, _, requests, now = api_factory(
        [
            httpx.Response(
                200, json={"parse": {"links": []}}, headers={"ETag": '"revision1"'}
            ),
            httpx.Response(304),
        ],
        state_path=tmp_path / "state.json",
    )
    assert api.get({}) == {"parse": {"links": []}}
    now[0] += 86401
    assert api.get({}) == {"parse": {"links": []}}
    assert requests[-1][1].headers["If-None-Match"] == '"revision1"'
    assert api.metrics["not_modified"] == 1


def test_offline_mode_accepts_stale_snapshots_but_never_fetches_missing_batches(
    api_factory, tmp_path
):
    state = tmp_path / "state.json"
    api, _, requests, now = api_factory(
        [httpx.Response(200, json={})], state_path=state
    )
    api.get({"page": "one"})
    now[0] += 86401
    offline, _, _, _ = api_factory([], state_path=state, offline=True)
    assert offline.get({"page": "one"}) == {}
    with pytest.raises(RuntimeError, match="离线快照缺少"):
        offline.get({"page": "two"})
    assert len(requests) == 1


def test_corrupt_state_is_not_silently_ignored(api_factory, tmp_path):
    state = tmp_path / "state.json"
    state.write_text("invalid json", encoding="utf-8")
    with pytest.raises(RuntimeError, match="已停止联网"):
        api_factory([], state_path=state)


def test_unrelated_http_errors_are_not_retried(api_factory):
    api, sleeps, requests, _ = api_factory([httpx.Response(400)])
    with pytest.raises(httpx.HTTPStatusError):
        api.get({})
    assert sleeps == [] and len(requests) == 1


@pytest.mark.parametrize("interval", [0.2, 0, -1, float("nan"), float("inf")])
def test_unsafe_request_intervals_are_rejected(api_factory, interval):
    with pytest.raises(ValueError, match="至少 1 秒"):
        api_factory([], interval)


def test_os_lock_prevents_overlapping_updaters_and_releases_on_failure(tmp_path):
    lock = tmp_path / "update.lock"
    with pytest.raises(ValueError):
        with update_lock(lock):
            with pytest.raises(RuntimeError, match="已有词典更新进程"):
                with update_lock(lock):
                    pytest.fail("second updater acquired the lock")
            raise ValueError("simulated crash")
    with update_lock(lock):
        pass


def test_second_python_process_cannot_update_while_first_holds_lock(tmp_path):
    lock = tmp_path / "update.lock"
    command = [
        sys.executable,
        "-c",
        "import sys\nfrom umaocr.wiki_download import update_lock\nwith update_lock(sys.argv[1]):\n print('acquired')",
        str(lock),
    ]
    options = {
        "capture_output": True,
        "text": True,
        "encoding": "utf-8",
        "timeout": 10,
        "env": {**os.environ, "PYTHONPATH": str(ROOT / "src"), "PYTHONUTF8": "1"},
    }
    with update_lock(lock):
        blocked = subprocess.run(command, **options)
        assert blocked.returncode != 0 and "已有词典更新进程" in blocked.stderr
    released = subprocess.run(command, **options)
    assert released.returncode == 0 and "acquired" in released.stdout


def test_compatible_headers_keep_honest_identity_and_same_origin_context():
    with create_client() as client:
        for key, value in HEADERS.items():
            assert client.headers[key] == value
        assert "UmaOCR" in client.headers["User-Agent"]
        assert "gzip" in client.headers["Accept-Encoding"]
        assert "sec-ch-ua" not in client.headers


def test_http_date_retry_after_is_respected():
    future = dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=60)
    response = httpx.Response(
        429, headers={"Retry-After": format_datetime(future, usegmt=True)}
    )
    assert 58 <= WikiApi.retry_after(response) <= 60
