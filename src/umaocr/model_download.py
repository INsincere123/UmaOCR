"""Explicit pinned GGUF downloads; no network access during inference."""

import time
from pathlib import Path

import httpx

from .builtin_models import BUILTINS
from .model_config import DEFAULT_MODEL
from .model_import import (
    BUILTIN_PATH,
    BUILTIN_SHA256,
    ImportCancelled,
    LocalModelImporter,
    inspect_gguf,
)

REVISION = BUILTINS[DEFAULT_MODEL].revision
MS_REVISION = BUILTINS[DEFAULT_MODEL].ms_revision
NAME = Path(BUILTIN_PATH).name
SIZE = BUILTINS[DEFAULT_MODEL].size
SOURCES = {key: (label, BUILTINS[DEFAULT_MODEL].url(key)) for key, label in (
    ("modelscope", "阿里 ModelScope"), ("hf-mirror", "HF-Mirror 国内镜像"),
    ("hf-mirror-net", "hf-mirror.net 独立镜像"), ("huggingface", "Hugging Face 官方"))}


def download_progress(received, total, speed):
    # Decimal MB/kB; speed covers only bytes received in the latest interval.
    rate = f"{speed / 1_000_000:.2f} MB/s" if speed >= 1_000_000 else f"{speed / 1000:.1f} kB/s"
    return f"下载模型 {received / total:.1%} · {received / 1_000_000:.1f} / {total / 1_000_000:.1f} MB · {rate}"


def download(path, source="modelscope", *, check=lambda: None, progress=lambda text: None, client=None, model=DEFAULT_MODEL):
    if source not in SOURCES:
        raise ValueError("未知模型下载源")
    if model not in BUILTINS:
        raise ValueError("未知内置模型档位")
    spec = BUILTINS[model]
    size = SIZE if model == DEFAULT_MODEL else spec.size
    digest = BUILTIN_SHA256 if model == DEFAULT_MODEL else spec.sha256
    url = SOURCES[source][1] if model == DEFAULT_MODEL else spec.url(source)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".gguf.part")
    check()
    if path.exists():
        candidate = path  # Never overwrite an existing file, even when invalid.
    else:
        offset = temporary.stat().st_size if temporary.exists() else 0
        if offset > size:
            raise ValueError("临时模型超过预期大小，请改选下载目录；文件已保留")
        owned = client is None
        client = client or httpx.Client(follow_redirects=True, timeout=httpx.Timeout(30, read=2))
        try:
            if offset < size:
                with client.stream("GET", url, headers={"Range": f"bytes={offset}-", "Accept-Encoding": "identity"}) as response:
                    response.raise_for_status()
                    if offset and response.status_code != 206:
                        raise ValueError("下载源不支持此次续传，请改选目录重新下载")
                    if response.status_code == 206:
                        expected = f"bytes {offset}-{size - 1}/{size}"
                        if response.headers.get("content-range") != expected:
                            raise ValueError("下载响应范围与固定模型不符")
                    length = response.headers.get("content-length")
                    if length is not None and int(length) != size - offset:
                        raise ValueError("下载响应大小与固定模型不符")
                    with temporary.open("ab" if offset else "wb") as output:
                        checkpoint = offset
                        checkpoint_time = time.monotonic()
                        progress(download_progress(offset, size, 0))
                        for chunk in response.iter_bytes():
                            check()
                            offset += len(chunk)
                            if offset > size:
                                raise ValueError("模型超过预期大小，未登记")
                            output.write(chunk)
                            now = time.monotonic()
                            elapsed = now - checkpoint_time
                            if elapsed >= 0.5 or offset == size:
                                speed = (offset - checkpoint) / max(elapsed, 0.000001)
                                progress(download_progress(offset, size, speed))
                                checkpoint = offset
                                checkpoint_time = now
        finally:
            if owned:
                client.close()
        candidate = temporary
    check()
    progress("正在校验下载模型…")
    if candidate.stat().st_size != size or inspect_gguf(candidate, check, progress, allow_partial=True) != digest:
        raise ValueError("模型大小或 SHA-256 不符；文件已保留，未登记")
    check()
    if candidate != path:
        candidate.replace(path)
    return path


class ModelDownloader(LocalModelImporter):
    def run(self, request, *, persist=True):
        directory, source = request
        try:
            name = NAME if self.builtin_model == DEFAULT_MODEL else BUILTINS[self.builtin_model].filename
            path = download(Path(directory) / name, source, check=self.check, progress=self.progress, model=self.builtin_model)
        except Exception:
            if self.stop.is_set() or self.cancel_event.is_set():
                raise ImportCancelled("模型下载已取消，临时文件保留供续传") from None
            raise
        return super().run(path, persist=persist)
