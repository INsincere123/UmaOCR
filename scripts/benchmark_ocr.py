"""Measure local OCR on a labeled offline dataset."""

import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import psutil
from PIL import Image, ImageDraw, ImageFont

from umaocr.core import load_settings
from umaocr.ocr import create_ocr


def edit_distance(first, second):
    previous = list(range(len(second) + 1))
    for row, a in enumerate(first, 1):
        current = [row]
        for column, b in enumerate(second, 1):
            current.append(
                min(
                    current[-1] + 1,
                    previous[column] + 1,
                    previous[column - 1] + (a != b),
                )
            )
        previous = current
    return previous[-1]


def synthetic_dataset(folder):
    folder.mkdir(parents=True, exist_ok=True)
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    font_path = next(
        (
            fonts / name
            for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc")
            if (fonts / name).is_file()
        ),
        None,
    )
    if font_path is None:
        raise RuntimeError("缺少日文字体，请通过 --dataset 提供已标注图片")
    cases = [
        (
            "baseline",
            40,
            "white",
            "black",
            ["トレーニングを開始します", "スピードが10上がった", "スキルを獲得する"],
        ),
        (
            "negation_numbers",
            32,
            "white",
            "black",
            ["スピードは10上がらない", "体力が20回復する", "成功率は80%です"],
        ),
        (
            "skill_names",
            32,
            "white",
            "black",
            [
                "弧線のプロフェッサー",
                "末脚のヒントLvが1上がった",
                "スキルPtが100増えた",
            ],
        ),
        (
            "dark_small",
            24,
            "#253146",
            "white",
            [
                "この選択肢では体力が減らない",
                "やる気が1段階上がった",
                "獲得スキルPtは120です",
            ],
        ),
        ("menu", 32, "#eee6db", "#30242b", ["ホーム", "トレーニング", "キャンセル"]),
        ("blank", 32, "white", "black", []),
    ]
    samples = []
    for name, size, background, foreground, lines in cases:
        image = Image.new("RGB", (1000, 300), background)
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(font_path), size)
        for index, text in enumerate(lines):
            draw.text((30, 20 + 85 * index), text, font=font, fill=foreground)
        path = folder / f"{name}.png"
        image.save(path)
        samples.append({"id": name, "image": path.name, "expected": lines})
    manifest = folder / "dataset.json"
    manifest.write_text(
        json.dumps(
            {
                "provenance": "synthetic Japanese text, not Steam screenshots",
                "font": str(font_path),
                "samples": samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return manifest


def worker(args):
    dataset = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    settings = load_settings()["ocr"]
    if args.device:
        settings["onnxruntime_device"] = args.device
    result = {
        "backend": "onnxruntime",
        "status": "failed",
        "settings": settings,
        "provenance": dataset.get("provenance", "user annotated images"),
        "samples": [],
    }
    try:
        started = time.perf_counter()
        model = create_ocr(settings)
        result["init_ms"] = round((time.perf_counter() - started) * 1000, 2)
        result["runtime"] = model.runtime_info()
        model_paths = model.model_files
        result["model_files"] = []
        for name, path in model_paths.items():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            result["model_files"].append(
                {
                    "name": name,
                    "path": str(path),
                    "size": path.stat().st_size,
                    "sha256": digest,
                }
            )
        for sample in dataset["samples"]:
            path = (args.dataset.parent / sample["image"]).resolve(strict=True)
            with Image.open(path) as image:
                frame = np.asarray(image.convert("RGB"))
            expected = sample["expected"]
            if not isinstance(expected, list) or not all(
                isinstance(line, str) for line in expected
            ):
                raise ValueError("expected 须为按阅读顺序排列的字符串列表")
            measurements = []
            outputs = []
            for _ in range(args.repeats + 1):
                cpu = time.process_time()
                started = time.perf_counter()
                lines = model.recognize(frame)
                measurements.append(
                    {
                        "wall_ms": round((time.perf_counter() - started) * 1000, 2),
                        "cpu_ms": round((time.process_time() - cpu) * 1000, 2),
                    }
                )
                outputs.append(lines)
            actual = [line.text for line in outputs[-1]]
            edits = edit_distance("\n".join(expected), "\n".join(actual))
            reference_chars = len("\n".join(expected))
            times = [item["wall_ms"] for item in measurements[1:]]
            result["samples"].append(
                {
                    "id": sample.get("id", path.name),
                    "image": str(path),
                    "image_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "shape": list(frame.shape),
                    "expected": expected,
                    "actual": actual,
                    "lines": [asdict(line) for line in outputs[-1]],
                    "exact_lines": actual == expected,
                    "stable_outputs": all(output == outputs[-1] for output in outputs),
                    "character_edits": edits,
                    "reference_chars": reference_chars,
                    "cer": round(edits / reference_chars, 4)
                    if reference_chars
                    else None,
                    "blank_false_positive": not expected and bool(actual),
                    "first_run": measurements[0],
                    "warm_runs": measurements[1:],
                    "warm_p50_ms": round(float(np.median(times)), 2),
                    "warm_p95_ms": round(float(np.percentile(times, 95)), 2),
                    "mean_cpu_ms": round(
                        float(np.mean([item["cpu_ms"] for item in measurements[1:]])), 2
                    ),
                }
            )
        samples = result["samples"]
        characters = sum(item["reference_chars"] for item in samples)
        result["summary"] = {
            "exact_samples": sum(item["exact_lines"] for item in samples),
            "sample_count": len(samples),
            "cer": round(
                sum(item["character_edits"] for item in samples) / characters, 4
            )
            if characters
            else None,
            "blank_false_positives": sum(
                item["blank_false_positive"] for item in samples
            ),
            "warm_p50_ms": round(
                float(
                    np.median(
                        [
                            run["wall_ms"]
                            for item in samples
                            if item["expected"]
                            for run in item["warm_runs"]
                        ]
                    )
                ),
                2,
            ),
            "warm_p95_ms": round(
                float(
                    np.percentile(
                        [
                            run["wall_ms"]
                            for item in samples
                            if item["expected"]
                            for run in item["warm_runs"]
                        ],
                        95,
                    )
                ),
                2,
            ),
        }
        result["status"] = "passed"
        if hasattr(model, "runtime_info"):
            result["runtime"] = model.runtime_info()
        if hasattr(model, "close"):
            model.close()
    except Exception:
        result["error"] = traceback.format_exc()
        print(result["error"], file=sys.stderr, flush=True)
    memory = psutil.Process().memory_info()
    result["peak_rss_mib"] = round(
        getattr(memory, "peak_wset", memory.rss) / 1024**2, 2
    )
    result["memory_scope"] = "actual inference worker process, Windows peak working set"
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return int(result["status"] != "passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("CPU", "GPU"))
    parser.add_argument(
        "--dataset",
        type=Path,
        help="JSON: samples=[{image, expected: [line, ...]}], paths relative to JSON",
    )
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/ocr-benchmark-small.json")
    args = parser.parse_args()
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not args.dataset:
        folder = ROOT / "reports/ocr-benchmark"
        folder.mkdir(parents=True, exist_ok=True)
        args.dataset = synthetic_dataset(folder)
    return worker(args)


if __name__ == "__main__":
    raise SystemExit(main())
