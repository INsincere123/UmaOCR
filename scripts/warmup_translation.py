"""Load and prewarm a private translation sidecar, then release it."""

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from umaocr.core import load_settings
from umaocr.translation import LlamaAdapter


def main():
    settings = load_settings()["translation"]
    started = time.perf_counter()
    adapter = LlamaAdapter(settings, timeout=settings["timeout_seconds"])
    try:
        digest = adapter.connect()
        result = {"wall_ms": round((time.perf_counter() - started) * 1000, 2), "digest": digest, "loaded_model": adapter.info}
        (ROOT / "reports").mkdir(exist_ok=True)
        (ROOT / "reports/translation-warmup.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False), flush=True)
    finally:
        adapter.close()


if __name__ == "__main__":
    main()
