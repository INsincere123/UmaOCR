"""OpenAI-compatible translation and Windows user-bound credential storage."""

import re
import threading
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import httpx
import pywintypes
import win32crypt
import win32cryptcon

from .api_limits import ApiDeferred, ApiError, ApiLimiter, error_details, retry_after
from .core import ROOT, fingerprint

DEFAULT_API = {"base_url": "https://tokenhub.tencentmaas.com/v1", "model": "hy-mt2-lite"}
CREDENTIAL_FILE = "api-credentials.bin"


def validate_api(value):
    if not isinstance(value, dict):
        raise ValueError("API 配置须包含地址和模型名")
    url = str(value.get("base_url", "")).strip().rstrip("/")
    try:
        parts = urlsplit(url)
        port = parts.port
    except ValueError:
        raise ValueError("API 地址无效") from None
    if (parts.scheme not in ("https", "http") or not parts.hostname or parts.username
            or parts.password or parts.query or parts.fragment):
        raise ValueError("API 地址须为不含账号、查询参数或片段的 HTTP(S) 地址")
    host = parts.hostname.lower()
    authority = f"[{host}]" if ":" in host else host
    if port and (parts.scheme, port) not in (("https", 443), ("http", 80)):
        authority += f":{port}"
    model = str(value.get("model", "")).strip()
    if not model or any(ord(char) < 32 for char in model):
        raise ValueError("请填写 API 模型名")
    return {"base_url": urlunsplit((parts.scheme, authority, parts.path, "", "")), "model": model}


def api_identity(settings):
    return fingerprint(["openai-api-v1", validate_api(settings.get("api", DEFAULT_API))])


def protect(data, *, decrypt=False):
    """DPAPI uses the current Windows user; never include input in errors."""
    try:
        if decrypt:
            return win32crypt.CryptUnprotectData(
                data, None, None, None, win32cryptcon.CRYPTPROTECT_UI_FORBIDDEN,
            )[1]
        return win32crypt.CryptProtectData(
            data, None, None, None, None, win32cryptcon.CRYPTPROTECT_UI_FORBIDDEN,
        )
    except pywintypes.error:
        raise ValueError("API 密钥无法解密，请重新填写" if decrypt else "API 密钥加密失败，未保存") from None


def read_key(root=ROOT):
    path = Path(root) / "data" / CREDENTIAL_FILE
    try:
        encrypted = path.read_bytes()
    except FileNotFoundError:
        return ""
    try:
        return protect(encrypted, decrypt=True).decode("utf-8")
    except (ValueError, UnicodeError):
        raise ValueError("API 密钥无法解密，请重新填写") from None


def write_key(key, root=ROOT):
    encrypted = protect(key.encode("utf-8")) if key else None
    path = Path(root) / "data" / CREDENTIAL_FILE
    if encrypted is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    try:
        temporary.write_bytes(encrypted)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ApiAdapter:
    supports_context = True

    def __init__(self, settings, timeout=15, transport=None, *, key=None, limiter=None):
        self.settings = {**settings, "backend": "api"}
        self.api = validate_api(settings.get("api", DEFAULT_API))
        self.key = key
        self.root = Path(settings.get("root", ROOT))
        self.stop_event = threading.Event()
        self.info = {"backend": "api", "model": self.api["model"]}
        self.timeout, self.transport = timeout, transport
        self.client = None
        self.limiter = limiter if limiter is not None else ApiLimiter()
        self.scope = api_identity(self.settings)
        self.on_request = None

    def connect(self):
        if self.stop_event.is_set():
            raise ApiError("API 请求已取消")
        key = self.key if self.key is not None else read_key(self.root)
        if not key or not key.isascii() or any(char.isspace() for char in key):
            raise ApiError("请先配置 API 密钥")
        self.unload()
        self.client = httpx.Client(base_url=self.api["base_url"] + "/",
                                  headers={"Authorization": "Bearer " + key},
                                  timeout=self.timeout, transport=self.transport,
                                  follow_redirects=False, trust_env=False)
        return api_identity(self.settings)

    def translate_response(self, text, context=None):
        if self.stop_event.is_set():
            raise ApiError("API 请求已取消")
        if self.client is None:
            raise ApiError("API 尚未连接")
        if context is None:
            from .glossary import TranslationPolicy
            from .model_config import effective_settings, profile_for

            settings = effective_settings(self.settings)
            context = TranslationPolicy("general", model=settings["model"], profile=profile_for(settings)).prepare(text)
        if context.text != text:
            raise ApiError("翻译上下文与原文不一致")
        return self._request(context.prompt)

    def translate_batch(self, items):
        from .api_batch import batch_prompt, parse_batch

        identities = [identity for identity, _ in items]
        if len(set(identities)) != len(items) or not 2 <= len(items) <= 4:
            raise ApiError("批量请求身份无效")
        try:
            response = self._request(batch_prompt(items), count=len(items))
        except ApiError as error:
            if error.kind == "output":
                return {}
            raise
        return parse_batch(response["message"]["content"], set(identities))

    def _request(self, prompt, *, count=1):
        if self.stop_event.is_set():
            raise ApiError("API 请求已取消")
        if self.client is None:
            raise ApiError("API 尚未连接")
        self.limiter.acquire(self.scope)
        try:
            if self.on_request:
                self.on_request(count)
            from .performance import network_request

            with network_request():
                response = self.client.post("chat/completions", json={
                    "model": self.api["model"], "stream": False,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": self.settings.get("num_predict", 512) * count,
                    "temperature": self.settings.get("temperature", 0),
                })
            if response.status_code != 200:
                kind, message = error_details(response)
                message += f"（HTTP {response.status_code}）"
                if response.status_code == 429:
                    delay = self.limiter.limited(self.scope, message, retry_after(response))
                    if kind != "quota":
                        raise ApiDeferred(f"{message}；API 队列冷却 {delay} 秒后继续", rate_limited=True)
                raise ApiError(message, kind=kind)
            data = response.json()
            choice = data["choices"][0]
            content = choice["message"]["content"]
            if choice.get("finish_reason") != "stop":
                raise ApiError("API 输出被截断或未正常结束，未保存译文", kind="output")
            if not isinstance(content, str) or not content.strip() or re.search(r"</?(think|analysis)>", content, re.I):
                raise ApiError("API 返回空译文或异常内容，未保存译文", kind="output")
            if self.stop_event.is_set():
                raise ApiError("API 请求已取消")
            self.limiter.succeeded(self.scope)
            return {"message": {"content": content.strip()}, "done": True, "done_reason": "stop"}
        except httpx.TimeoutException:
            raise ApiError("API 请求超时，请稍后手动刷新") from None
        except httpx.HTTPError:
            raise ApiError("API 网络连接失败，请检查地址和网络") from None
        except (ValueError, KeyError, IndexError, TypeError):
            raise ApiError("API 响应格式无效，未保存译文", kind="output") from None
        finally:
            self.limiter.release(self.scope)

    def translate(self, text, context=None):
        return self.translate_response(text, context)["message"]["content"]

    def unload(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def cancel_startup(self):
        self.stop_event.set()
        self.unload()

    def close(self):
        self.unload()
