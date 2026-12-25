"""Compare single/batch scheduling with fixed text and simulated HTTP latency only."""

import argparse
import json
import shutil
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import httpx  # noqa: E402

from umaocr.api_translation import DEFAULT_API, ApiAdapter  # noqa: E402
from umaocr.core import ROOT, TextLine, load_settings  # noqa: E402
from umaocr.engine import Engine  # noqa: E402

TEXTS = ("一緒に練習する", "今日は休む", "様子を見る", "もう一度挑戦する",
         "結果を確認する", "次へ進む", "設定を変更する", "前に戻る")


def measure(enabled, delay):
    with tempfile.TemporaryDirectory(prefix="umaocr-api-batch-") as directory:
        root = Path(directory)
        (root / "config").mkdir()
        for name in ("development.yaml", "menu_ja_zh.json"):
            shutil.copy(ROOT / "config" / name, root / "config")
        config = load_settings(root)
        config["translation"]["mode"] = "general"
        engine = Engine(config, lambda event: None, root=root)
        engine._commit_backend(("api", DEFAULT_API, None, False, False,
                                {"concurrency": 1, "request_interval_seconds": 0, "batch_enabled": enabled}))
        starts = []

        def handle(request):
            starts.append(time.perf_counter())
            time.sleep(delay)
            prompt = json.loads(request.content)["messages"][0]["content"]
            if prompt.startswith("Translate each item independently"):
                items = json.loads(prompt.split("\n", 1)[1])
                content = json.dumps([{"id": item["id"], "translation": "模拟译文"} for item in items])
            else:
                content = "模拟译文"
            return httpx.Response(200, json={"choices": [{"message": {"content": content}, "finish_reason": "stop"}]})

        engine.translator_factory = lambda settings, timeout: ApiAdapter(
            settings, timeout, key="mock-only", transport=httpx.MockTransport(handle))
        engine.accept_ocr(engine.session, [TextLine(text, .99, (0, i * 90, 180, i * 90 + 30))
                                          for i, text in enumerate(TEXTS)], time.monotonic(), 1)
        engine.request_model("load")
        worker = threading.Thread(target=engine._translation_loop)
        engine.threads.append(worker)
        started = time.perf_counter()
        first = None
        worker.start()
        try:
            while time.perf_counter() - started < 15:
                with engine.lock:
                    count = sum(bool(row["translated"]) for row in engine.rows)
                if count and first is None:
                    first = (time.perf_counter() - started) * 1000
                if count == len(TEXTS):
                    break
                time.sleep(.005)
            else:
                raise RuntimeError("Simulated translation did not finish")
            return {"batch_enabled": enabled, "rows": len(TEXTS), "http_requests": len(starts),
                    "first_ms": round(first, 2), "all_ms": round((time.perf_counter() - started) * 1000, 2),
                    "metrics": dict(engine.metrics)}
        finally:
            if not engine.shutdown()["worker_threads_stopped"]:
                raise RuntimeError("Worker did not stop")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delay-ms", type=float, default=100)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if not 0 <= args.delay_ms <= 500:
        parser.error("--delay-ms must be between 0 and 500")
    output = args.output or ROOT / "reports/api-batch" / datetime.now().strftime("%Y%m%d-%H%M%S-%f.json")
    if output.exists():
        parser.error("Report already exists")
    report = {"transport": "httpx.MockTransport; no real keys or network", "delay_ms": args.delay_ms,
              "texts": TEXTS, "results": [measure(enabled, args.delay_ms / 1000) for enabled in (False, True)],
              "limitations": "Fixed synthetic texts; no OCR, game capture, remote API quality or billing validation."}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
    print(json.dumps({"report": str(output), "results": report["results"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
