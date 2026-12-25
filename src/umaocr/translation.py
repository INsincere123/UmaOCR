"""Private llama.cpp sidecar and OpenAI-compatible local text generation."""

import os
import re
import secrets
import socket
import threading
import time
from pathlib import Path

import httpx

from .builtin_models import BUILTINS
from .core import ROOT
from .glossary import OFFICIAL_PREFIX, TranslationPolicy
from .model_config import DEFAULT_MODEL, options, profile_for
from .model_import import (
    inspect_gguf,
    model_path,
    read_registry,
    write_registry,
)
from .model_presets import apply_preset
from .service import OwnedProcess

PROMPT_PREFIX = OFFICIAL_PREFIX


class LlamaAdapter:
    supports_context = True

    def __init__(self, settings, timeout=15, transport=None):
        self.settings = dict(settings)
        self.root = Path(settings.get("root", ROOT))
        self.registry_root = Path(settings.get("registry_root", self.root))
        self.stop_event = threading.Event()
        self.lifecycle_lock = threading.RLock()
        self.process = None
        self.resident_uncertain = False
        self.last_activity = 0
        self.info = {}
        self.transport = transport
        self.timeout = timeout
        self.alias = "umaocr-" + secrets.token_hex(16)
        self.client = httpx.Client(base_url="http://127.0.0.1:1", trust_env=False, timeout=timeout, transport=transport)

    def check_cancelled(self):
        if self.stop_event.is_set():
            raise RuntimeError("翻译模型加载已取消")

    def cancel_startup(self):
        self.stop_event.set()
        self.unload()

    def list_models(self):
        records = read_registry(self.registry_root)
        return [{"name": name, "source": str(self.registry_root / spec.path), "profile": "hy", **records.get(name, {})}
                for name in (DEFAULT_MODEL, *(key for key in BUILTINS if key != DEFAULT_MODEL))
                for spec in (BUILTINS[name],)] + [
                    {"name": name, **record} for name, record in records.items() if name not in BUILTINS]

    def unload(self):
        with self.lifecycle_lock:
            if self.process is not None:
                self.process.close()
                self.process = None
            self.resident_uncertain = False

    def _start(self, path, device, deadline):
        runtime = Path(self.settings.get("runtime_root", ROOT)) / "runtime/llama.cpp" / ("cpu" if device == "CPU" else "cuda")
        executable = runtime / "llama-server.exe"
        if not executable.is_file():
            raise FileNotFoundError(f"翻译运行时缺失，请运行 Prepare-Environment.bat：{executable}")
        self.root.joinpath("logs").mkdir(exist_ok=True)
        self.log_path = self.root / "logs" / f"llama-{self.alias}-{device}.log"
        last_error = None
        for attempt in range(3):
            self.check_cancelled()
            with socket.socket() as reservation:
                reservation.bind(("127.0.0.1", 0))
                port = reservation.getsockname()[1]
            token = secrets.token_hex(32)
            args = [executable, "-m", path, "--host", "127.0.0.1", "--port", str(port),
                    "--api-key", token, "--alias", self.alias, "--no-webui", "-np", str(self.settings.get("local_concurrency", 4)),
                    "-c", str(self.settings.get("local_context_k", 16) * 1024), "-n", str(options(self.settings)["num_predict"]),
                    "--reasoning-format", "deepseek", "--reasoning-budget", "0",
                    "--cache-ram", "0", "-lv", "4", "--reasoning", "off"]
            args += ["--device", "none", "-ngl", "0"] if device == "CPU" else ["-ngl", "all" if device == "GPU" else "auto", "--fit", "off" if device == "GPU" else "on"]
            env = {key: value for key, value in os.environ.items() if not key.startswith(("LLAMA_ARG_", "OLLAMA_"))}
            if device != "CPU" and self.settings.get("gpu_uuid"):
                env["CUDA_VISIBLE_DEVICES"] = self.settings["gpu_uuid"]
            env["PATH"] = str(runtime) + os.pathsep + str(Path(os.environ["SystemRoot"]) / "System32") + os.pathsep + os.environ["SystemRoot"]
            with self.lifecycle_lock:
                self.check_cancelled()
                self.client.close()
                self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", headers={"Authorization": f"Bearer {token}"},
                                          trust_env=False, timeout=self.timeout, transport=self.transport)
                with self.log_path.open("wb") as log:
                    self.process = OwnedProcess(args, cwd=runtime, log=log, env=env)
                self.resident_uncertain = True
                pid = self.process.pid
            try:
                while time.monotonic() < deadline:
                    self.check_cancelled()
                    with self.lifecycle_lock:
                        if self.process is None or self.process.poll() is not None:
                            raise RuntimeError(f"翻译子进程启动失败（退出码 {self.process.poll() if self.process else '已关闭'}）")
                    prewarming = False
                    try:
                        health = self.client.get("/health", timeout=1)
                        if health.status_code == 200:
                            response = self.client.get("/v1/models", timeout=1)
                            if response.status_code in (401, 403):
                                raise RuntimeError("端口服务身份不符，拒绝复用")
                            response.raise_for_status()
                            if not any(item.get("id") == self.alias for item in response.json().get("data", [])):
                                raise RuntimeError("端口服务身份不符，拒绝复用")
                            self.info = {"pid": pid, "port": port, "device": device, "path": str(path), "runtime": "b11609"}
                            prewarming = True
                            self.prewarm()
                            log_text = self.log_path.read_text(encoding="utf-8", errors="replace")
                            offload = re.findall(r"offloaded (\d+)/(\d+) layers", log_text)
                            actual = "GPU" if offload and int(offload[-1][0]) > 0 else "CPU"
                            if device == "GPU" and actual != "GPU":
                                raise RuntimeError("GPU 模式未成功卸载模型层，请检查显存和驱动")
                            self.info.update(device=actual, requested_device=device, offloaded_layers=offload[-1] if offload else None)
                            return
                    except (httpx.TransportError, httpx.HTTPStatusError) as error:
                        if prewarming:
                            raise RuntimeError(f"模型预热失败，不支持的聊天模板或文本生成请求：{error}") from error
                        last_error = error
                    self.stop_event.wait(0.15)
                raise TimeoutError("翻译模型加载超过 300 秒") from last_error
            except BaseException as error:
                self.unload()
                log_text = self.log_path.read_text(encoding="utf-8", errors="replace")
                if attempt < 2 and ("address already in use" in log_text.lower() or "failed to bind" in log_text.lower() or "身份不符" in str(error)):
                    continue
                raise RuntimeError(f"{error}；日志：{self.log_path}\n{log_text[-2000:]}") from error

    def connect(self):
        self.check_cancelled()
        self.unload()
        deadline = time.monotonic() + 300
        self.startup_deadline = deadline
        path = model_path(self.settings["model"], self.registry_root)
        digest = inspect_gguf(path, self.check_cancelled)
        records = read_registry(self.registry_root)
        if self.settings["model"] in BUILTINS:
            if digest != BUILTINS[self.settings["model"]].sha256:
                raise ValueError("内置 Hy-MT2 SHA-256 不符，请重新准备模型")
        elif records[self.settings["model"]].get("digest") not in ("unverified", digest):
            raise ValueError("GGUF 内容已变化，请重新登记文件")
        device = self.settings.get("device", "auto")
        if device not in ("auto", "GPU", "CPU"):
            raise ValueError("翻译设备须为 auto、GPU 或 CPU")
        try:
            self._start(path, device, deadline)
        except Exception as error:
            self.check_cancelled()
            # Invalid models/templates are not GPU failures and must remain visible.
            gpu_failure = any(word in str(error).lower() for word in ("cuda error", "cuda initialization", "failed to load cuda", "cublas error", "out of memory", "显存", "运行时缺失", "0xc0000135", "3221225781"))
            if device != "auto" or not gpu_failure:
                raise
            self._start(path, "CPU", deadline)
            self.info["fallback_reason"] = str(error)
        if self.settings["model"] not in BUILTINS:
            record = records[self.settings["model"]]
            record.update(digest=digest, fingerprint=digest)
            record.pop("legacy", None)
            write_registry(records, self.registry_root)
        return digest

    def prewarm(self):
        response = self.client.post("/v1/chat/completions", json={"model": self.alias, "stream": False,
            "messages": [{"role": "user", "content": "こんにちは"}], "max_tokens": 1, "temperature": 0}, timeout=max(0.1, min(self.settings.get("timeout_seconds", 120), 120, getattr(self, "startup_deadline", time.monotonic() + 120) - time.monotonic())))
        response.raise_for_status()
        self.check_cancelled()
        if not response.json().get("choices"):
            raise RuntimeError("模型不支持文本生成或聊天模板；请改选支持的 GGUF")
        self.last_activity = time.monotonic()
        return self.info

    def translate_response(self, text, context=None):
        self.check_cancelled()
        context = context or apply_preset(TranslationPolicy("general", model=self.settings["model"], profile=profile_for(self.settings)), self.settings).prepare(text)
        if context.text != text:
            raise ValueError("翻译上下文与原文不一致")
        sampling = options(self.settings)
        sampling.pop("num_ctx")
        sampling["max_tokens"] = sampling.pop("num_predict")
        body = {"model": self.alias, "stream": False,
                "messages": [{"role": "user", "content": context.prompt}], **sampling}
        from .performance import network_request

        with network_request():
            response = self.client.post("/v1/chat/completions", json=body)
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices", [])
        if not choices or choices[0].get("finish_reason") != "stop":
            raise RuntimeError("模型输出被截断或未正常结束，未保存译文")
        content = choices[0].get("message", {}).get("content")
        if not isinstance(content, str) or not content.strip() or re.search(r"</?think>|</?analysis>", content, re.I):
            raise RuntimeError("模型返回空译文或思考内容，未保存译文")
        self.last_activity = time.monotonic()
        usage, timings = data.get("usage", {}), data.get("timings", {})
        return {"message": {"content": content.strip()}, "done": True, "done_reason": "stop",
                "eval_count": usage.get("completion_tokens", 0), "prompt_eval_count": usage.get("prompt_tokens", 0),
                "eval_duration": timings.get("predicted_ms", 0) * 1_000_000, "raw": data}

    def translate(self, text, context=None):
        return self.translate_response(text, context)["message"]["content"]

    def close(self):
        self.unload()
        self.client.close()
