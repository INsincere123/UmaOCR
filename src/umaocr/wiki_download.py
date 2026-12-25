"""Single-session public Wiki API downloader with resumable name-only snapshots."""

import datetime as dt
import hashlib
import json
import math
import os
import random
import re
import time
from contextlib import contextmanager
from email.utils import parsedate_to_datetime
from pathlib import Path
from urllib.parse import quote

import httpx

from .wiki_terms import ALL_CATALOGUES, compact_catalogue

API = "https://wiki.biligame.com/umamusume/api.php"
INDEX_URL = "https://wiki.biligame.com/umamusume/" + quote("赛马娘一览", safe="")
HEADERS = {
    "User-Agent": "UmaOCR/0.1 (Windows; public BWIKI glossary importer)",
    "Accept": "application/json, text/javascript;q=0.9, */*;q=0.1",
    "Accept-Language": "zh-CN,zh;q=0.9,ja;q=0.7,en;q=0.5",
    "Accept-Encoding": "gzip, deflate",
    "Referer": INDEX_URL,
    "Origin": "https://wiki.biligame.com",
    "Connection": "keep-alive",
}


def field(content, name):
    match = re.search(r"^\s*\|\s*" + re.escape(name) + r"\s*=([^\n\r]*)", content, re.M)
    if not match:
        return None
    value = re.sub(r"<!--.*?-->", "", match[1]).strip()
    if not value or any(character in value for character in "{}<>[]"):
        return None
    return value


def compact(data):
    """Discard article bodies before either caching or handing data to the importer."""
    data = json.loads(json.dumps(data))
    parsed = data.get("parse", {})
    if parsed.get("title") in ALL_CATALOGUES and "text" in parsed:
        compact_catalogue(parsed)
        data.setdefault("captured_at", dt.datetime.now(dt.timezone.utc).isoformat())
    for page in data.get("query", {}).get("pages", []):
        for revision in page.get("revisions", []):
            main = revision.get("slots", {}).get("main", {})
            if "content" in main:
                main["content"] = "\n".join(
                    f"|{name}={field(main['content'], name) or ''}"
                    for name in ("角色ID", "日文名", "中文名")
                )
    results = data.get("query", {}).get("results", {})
    for key, result in list(results.items()):
        results[key] = {
            "printouts": {
                name: result["printouts"].get(name, []) for name in ("技能名", "中文名", "繁译名")
            }
        }
    return data


def create_client():
    # One actual connection, pooled across requests; cookies stay in this session only.
    # Do not claim Chrome/TLS/Client-Hints capabilities that httpx does not implement.
    return httpx.Client(
        timeout=40,
        follow_redirects=False,
        limits=httpx.Limits(
            max_connections=1, max_keepalive_connections=1, keepalive_expiry=30
        ),
        headers=HEADERS,
    )


@contextmanager
def update_lock(path):
    """An OS lock survives crashes correctly and covers every CLI/output directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        if handle.tell() == 0:
            handle.write(b"0")
            handle.flush()
        handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError("已有词典更新进程正在运行，请勿重复启动。") from error
        try:
            yield
        finally:
            handle.seek(0)
            if os.name == "nt":
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


class WikiApi:
    def __init__(
        self, client, interval=2, *, state_path=None, refresh=False, offline=False
    ):
        if not math.isfinite(interval) or interval < 1:
            raise ValueError("请求间隔须为至少 1 秒的有限数值")
        self.client, self.interval, self.next_request = client, interval, 0
        self.refresh, self.offline = refresh, offline
        self.state_path = Path(state_path) if state_path else None
        self.state = {
            "version": 1,
            "responses": {},
            "cooldown_until": 0,
            "next_request": 0,
        }
        self.metrics = {"network_requests": 0, "cache_hits": 0, "not_modified": 0}
        if self.state_path and self.state_path.exists():
            try:
                self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
                if self.state["version"] != 1 or not isinstance(
                    self.state["responses"], dict
                ):
                    raise ValueError("invalid state schema")
                for key in ("cooldown_until", "next_request"):
                    if not math.isfinite(self.state[key]) or self.state[key] < 0:
                        raise ValueError("invalid time")
                for cached in self.state["responses"].values():
                    if not isinstance(cached["data"], dict) or not math.isfinite(
                        cached["saved_at"]
                    ):
                        raise ValueError("invalid cached response")
                    if any(
                        cached.get(key) is not None and not isinstance(cached[key], str)
                        for key in ("etag", "last_modified")
                    ):
                        raise ValueError("invalid validator")
            except (ValueError, KeyError, TypeError) as error:
                raise RuntimeError(
                    f"更新状态损坏，已停止联网；请检查 {self.state_path}"
                ) from error

    def save(self):
        if self.state_path:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temporary = self.state_path.with_suffix(".tmp")
            temporary.write_text(
                json.dumps(self.state, ensure_ascii=False), encoding="utf-8"
            )
            temporary.replace(self.state_path)

    @staticmethod
    def wait(seconds):
        while seconds > 0:
            step = min(seconds, 30)
            time.sleep(step)
            seconds -= step

    @staticmethod
    def retry_after(response):
        value = response.headers.get("Retry-After", "0")
        try:
            seconds = float(value)
        except ValueError:
            try:
                seconds = (
                    parsedate_to_datetime(value) - dt.datetime.now(dt.timezone.utc)
                ).total_seconds()
            except (ValueError, TypeError, OverflowError):
                return 0
        return max(0, seconds) if math.isfinite(seconds) else 0

    def blocked(self, response, seconds, reason):
        self.state["cooldown_until"] = time.time() + seconds
        self.state["last_failure"] = {
            "time": time.time(),
            "status": response.status_code,
            "reason": reason,
            "headers": {
                key: response.headers[key]
                for key in ("Date", "Server", "Content-Type", "Retry-After")
                if key in response.headers
            },
        }
        self.save()
        until = (
            dt.datetime.fromtimestamp(self.state["cooldown_until"], dt.timezone.utc)
            .astimezone()
            .strftime("%Y-%m-%d %H:%M:%S %z")
        )
        raise RuntimeError(
            f"{reason}（HTTP {response.status_code}）；停止请求，冷却至 {until}。已完成批次与原词典保留；此响应不能单独证明 IP 被封禁。"
        )

    def get(self, params):
        key = hashlib.sha256(
            json.dumps(params, sort_keys=True, ensure_ascii=False).encode()
        ).hexdigest()
        cached = self.state["responses"].get(key)
        if cached and (
            self.offline
            or (not self.refresh and time.time() - cached["saved_at"] < 86400)
        ):
            self.metrics["cache_hits"] += 1
            return cached["data"]
        if self.offline:
            raise RuntimeError("离线快照缺少该批次，保留现有词典；联网恢复后可继续。")
        if self.state["cooldown_until"] > time.time():
            until = (
                dt.datetime.fromtimestamp(self.state["cooldown_until"], dt.timezone.utc)
                .astimezone()
                .strftime("%Y-%m-%d %H:%M:%S %z")
            )
            raise RuntimeError(
                f"Wiki 更新处于冷却期，直到 {until}，本次没有发送请求；保留原词典。"
            )
        headers = {}
        if cached:
            for saved, outgoing in (
                ("etag", "If-None-Match"),
                ("last_modified", "If-Modified-Since"),
            ):
                if cached.get(saved):
                    headers[outgoing] = cached[saved]
        for attempt in range(2):
            self.wait(
                max(
                    0,
                    self.next_request - time.monotonic(),
                    self.state["next_request"] - time.time(),
                )
            )
            # Persist the request start before I/O so interruption cannot reset pacing.
            self.next_request = (
                time.monotonic() + self.interval + random.uniform(0, 0.4)
            )
            self.state["next_request"] = time.time() + self.interval
            self.save()
            self.metrics["network_requests"] += 1
            response = self.client.get(API, params=params, headers=headers)
            if response.status_code == 304 and cached:
                cached["saved_at"] = time.time()
                self.metrics["not_modified"] += 1
                self.save()
                return cached["data"]
            try:
                data = response.json()
            except ValueError:
                data = None
            error = data.get("error", {}) if isinstance(data, dict) else {}
            body = response.text[:4000].lower()
            challenge = not isinstance(data, dict) and any(
                marker in body
                for marker in (
                    "captcha",
                    "验证码",
                    "人机验证",
                    "verify you are human",
                    "cf-chl-",
                )
            )
            rate_hint = any(marker in body for marker in ("频率超限", "请求过于频繁"))
            if (
                response.status_code in (401, 403, 567)
                or challenge
                or (rate_hint and response.status_code != 429)
            ):
                self.blocked(
                    response,
                    max(900, self.retry_after(response)),
                    "网站拒绝访问或疑似风控验证",
                )
            if response.is_redirect:
                self.blocked(
                    response,
                    max(900, self.retry_after(response)),
                    "API 返回重定向，请用浏览器人工检查站点状态",
                )
            limited = response.status_code == 429 or (
                isinstance(error, dict)
                and error.get("code") in ("ratelimited", "maxlag")
            )
            if limited:
                delay = max(30, self.retry_after(response))
                if attempt or delay > 120:
                    self.blocked(response, max(120, delay), "网站持续限制请求频率")
                print(f"请求限流，等待 {delay:g} 秒后仅重试当前批次一次。", flush=True)
                self.wait(delay)
                continue
            response.raise_for_status()
            if not isinstance(data, dict):
                raise RuntimeError("BWIKI 未返回 JSON 数据，已停止更新并保留原词典。")
            if error:
                raise RuntimeError(error)
            data = compact(data)
            self.state["responses"][key] = {
                "saved_at": time.time(),
                "data": data,
                "etag": response.headers.get("ETag"),
                "last_modified": response.headers.get("Last-Modified"),
            }
            self.save()
            return data
