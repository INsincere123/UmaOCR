"""Verify CUDA execution and measure offline PP-OCRv6 Small recognition."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from umaocr.core import load_settings
from umaocr.ocr import create_ocr


def dataset(folder):
    folder.mkdir(parents=True, exist_ok=True)
    fixtures = ROOT / "tests/fixtures/game_text"
    reference = json.loads((fixtures / "ocr-reference.json").read_text(encoding="utf-8"))
    samples = [{**s, "image": str(fixtures / s["image"])} for s in reference["samples"]]
    for name, scale in (("event", 0.75), ("explanation", 1.5)):
        source = next(s for s in samples if s["id"] == name)
        with Image.open(source["image"]) as image:
            image = image.resize(tuple(round(v * scale) for v in image.size),
                                 Image.Resampling.LANCZOS)
            path = folder / f"{name}-{scale}.png"
            image.save(path)
        samples.append({**source, "id": f"{name}-{scale}", "image": str(path)})
    fonts = Path(os.environ["WINDIR"]) / "Fonts"
    font_path = next(fonts / name for name in ("meiryo.ttc", "YuGothM.ttc", "msgothic.ttc")
                     if (fonts / name).exists())
    cases = [
        ("brown_numbers_negation", "#f4f3f9", "#794016", 24,
         ["スピードは10上がらない", "体力が20回復する", "効果時間は3秒です"]),
        ("small_brown", "#edeef5", "#794016", 16,
         ["成功率は80%です", "スキルPtが100増えた"]),
        ("green_white", "#53d300", "white", 26, ["スペシャルウィーク"]),
        ("dark_white", "#253146", "white", 24, ["体力は減らない", "成功率は80%です"]),
        ("other_ink", "#f4f3f9", "#405ab0", 24, ["スピードが10上がった"]),
        ("blank", "white", "black", 24, []),
    ]
    for name, bg, fg, size, texts in cases:
        image = Image.new("RGB", (560, 150), bg)
        draw = ImageDraw.Draw(image)
        font = ImageFont.truetype(str(font_path), size)
        for index, text in enumerate(texts):
            draw.text((12, index * 42 + 5), text, font=font, fill=fg)
        path = folder / f"{name}.png"
        image.save(path)
        samples.append({"id": name, "image": str(path), "expected": texts})
    manifest = folder / "dataset.json"
    manifest.write_text(json.dumps({"provenance": "four manually transcribed game crops, "
                                  "two scaled variants and six synthetic controls",
                                  "samples": samples}, ensure_ascii=False, indent=2),
                        encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    folder = ROOT / "reports/ocr-generic"
    manifest = dataset(folder)
    if args.repeats < 2:
        parser.error("--repeats must be at least 2")
    output = folder / "benchmark.json"
    subprocess.run([sys.executable, str(ROOT / "scripts/benchmark_ocr.py"),
                    "--dataset", str(manifest), "--output", str(output),
                    "--repeats", str(args.repeats)], check=True)
    report = json.loads(output.read_text(encoding="utf-8"))
    settings = load_settings()["ocr"]
    settings.setdefault("onnx", {})["profile_dir"] = str(folder / "cuda-traces")
    model = create_ocr(settings)
    try:
        for sample in json.loads(manifest.read_text(encoding="utf-8"))["samples"][:4]:
            with Image.open(sample["image"]) as image:
                model.recognize(np.asarray(image.convert("RGB")))
        cuda_traces = model.profiling_report()
    finally:
        model.close()
    summary = {"benchmark": report["summary"],
               "game_validation": "not performed", "capture": "image files; no DXcam",
               "cuda_traces": cuda_traces,
               "gpu_verified": bool(cuda_traces) and all(trace["verified"] for trace in cuda_traces)
                               and report["runtime"]["actual_device"] == "GPU"}
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print(json.dumps(summary["benchmark"]), "CUDA verified:", summary["gpu_verified"])
    return int(not summary["gpu_verified"])


if __name__ == "__main__":
    raise SystemExit(main())
