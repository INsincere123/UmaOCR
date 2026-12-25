"""Component checks only; this is not the UmaOCR application or a game benchmark."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def command(args: list[str], timeout: int = 60) -> dict:
    result = subprocess.run(
        args,
        check=False,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    return {
        "exit_code": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr,
    }


def translate(config: dict) -> dict:
    from umaocr.translation import LlamaAdapter

    settings = config["translation"]
    adapter = LlamaAdapter(settings, timeout=settings["timeout_seconds"])
    try:
        digest = adapter.connect()
        return {"digest": digest, "loaded": adapter.info, "translated": adapter.translate("今日はいい天気ですね。")}
    finally:
        adapter.close()


def ocr_check(config: dict, sample_path: str | None) -> dict:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    from umaocr.ocr import create_ocr

    reports = ROOT / "reports"
    if sample_path:
        image_path = Path(sample_path).resolve(strict=True)
        provenance = "user-provided; not necessarily a game screenshot"
        expected = None
    else:
        image_path = reports / "ocr-synthetic-ja.png"
        image = Image.new("RGB", (1000, 300), "white")
        fonts_dir = Path(os.environ["WINDIR"]) / "Fonts"
        font_path = next(
            (
                fonts_dir / name
                for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc")
                if (fonts_dir / name).exists()
            ),
            None,
        )
        if font_path is None:
            raise RuntimeError(
                "No Japanese font found; supply a Japanese screenshot with --sample."
            )
        font = ImageFont.truetype(str(font_path), 40)
        draw = ImageDraw.Draw(image)
        expected = [
            "トレーニングを開始します",
            "スピードが10上がった",
            "スキルを獲得する",
        ]
        for index, text in enumerate(expected):
            draw.text((30, 20 + index * 85), text, fill="black", font=font)
        image.save(image_path)
        provenance = "synthetic Japanese text; not game-load or game OCR proof"
    settings = config["ocr"]
    started = time.perf_counter()
    ocr = create_ocr(settings)
    init_ms = round((time.perf_counter() - started) * 1000, 2)
    runs = []
    for index in range(3):
        started = time.perf_counter()
        with Image.open(image_path) as sample_image:
            lines = ocr.recognize(np.asarray(sample_image.convert("RGB")))
        duration = round((time.perf_counter() - started) * 1000, 2)
        decoded = [
            {
                "rec_texts": [line.text for line in lines],
                "rec_scores": [line.confidence for line in lines],
                "boxes": [line.box for line in lines],
            }
        ]
        if not any(item.get("rec_texts") for item in decoded):
            raise RuntimeError("OCR produced no text.")
        recognized = [text for item in decoded for text in item.get("rec_texts", [])]
        if expected is not None and recognized != expected:
            raise RuntimeError(
                f"Synthetic Japanese OCR mismatch: expected {expected}, got {recognized}"
            )
        runs.append(
            {
                "phase": "first" if index == 0 else "warm",
                "wall_ms": duration,
                "results": decoded,
            }
        )
    model_files = []
    paths = list(ocr.model_files.values())
    for model_file in paths:
        with model_file.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        model_files.append(
            {
                "path": str(model_file),
                "size": model_file.stat().st_size,
                "sha256": digest,
            }
        )
    return {
        "sample": str(image_path),
        "provenance": provenance,
        "expected": expected,
        "init_ms": init_ms,
        "config": settings,
        "runs": runs,
        "model_files": model_files,
        "runtime": ocr.runtime_info(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ocr", action="store_true")
    parser.add_argument("--translation", action="store_true")
    parser.add_argument("--capture", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--sample", help="Optional Japanese image for OCR")
    args = parser.parse_args()
    (ROOT / "reports").mkdir(exist_ok=True)
    import yaml

    config = yaml.safe_load(
        (ROOT / "config" / "development.yaml").read_text(encoding="utf-8")
    )
    report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": sys.version,
        "executable": sys.executable,
        "checks": {},
        "game_validation": "not performed",
    }

    def check(name, action):
        print(f"Checking {name}...", flush=True)
        try:
            value = action()
            report["checks"][name] = {"status": "passed", "result": value}
        except Exception:  # noqa: BLE001 -- report each component failure and continue diagnostics
            report["checks"][name] = {
                "status": "failed",
                "error": traceback.format_exc(),
            }
        (ROOT / "reports" / "environment-check.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{name}: {report['checks'][name]['status']}", flush=True)
        if report["checks"][name]["status"] == "failed":
            print(report["checks"][name]["error"], file=sys.stderr, flush=True)

    def pip_check(interpreter):
        result = command([str(interpreter), "-m", "pip", "check"])
        if result["exit_code"]:
            raise RuntimeError(result)
        return result

    def imports():
        for module in (
            "PySide6.QtWidgets",
            "dxcam",
            "cv2",
            "httpx",
            "pydantic",
            "bs4",
            "win32api",
            "win32crypt",
            "win32event",
            "win32job",
            "win32gui",
            "win32process",
            "yaml",
            "psutil",
            "sqlite3",
        ):
            importlib.import_module(module)
        return {
            package: importlib.metadata.version(package)
            for package in (
                "PySide6",
                "dxcam",
                "opencv-contrib-python",
                "pydantic",
                "beautifulsoup4",
                "pywin32",
            )
        }

    check("main_dependencies", lambda: pip_check(sys.executable))
    check("main_imports", imports)
    wgc_python = ROOT / ".venv-wgc" / "Scripts" / "python.exe"
    check("wgc_dependencies", lambda: pip_check(wgc_python))

    def wgc_import():
        result = command(
            [
                str(wgc_python),
                "-c",
                "import windows_capture, cv2, numpy; print('WGC imports OK')",
            ]
        )
        if result["exit_code"]:
            raise RuntimeError(result)
        return result

    check("wgc_import", wgc_import)
    if args.ocr or args.all:
        check("ocr", lambda: ocr_check(config, args.sample))
    if args.translation or args.all:
        check("translation", lambda: translate(config))
    if args.capture or args.all:

        def capture():
            result = command(
                [sys.executable, str(ROOT / "scripts" / "check_capture_overlay.py")],
                timeout=90,
            )
            if result["exit_code"]:
                raise RuntimeError(result)
            return json.loads(
                (ROOT / "reports" / "capture-overlay.json").read_text(encoding="utf-8")
            )

        check("capture_overlay", capture)
    print(f"Report: {ROOT / 'reports' / 'environment-check.json'}")
    return int(any(item["status"] == "failed" for item in report["checks"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
