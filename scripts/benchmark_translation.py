"""Compare official/game policies on reviewed synthetic text; one call per item/mode."""

import argparse
import datetime as dt
import json
import re
import sys
import time
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from umaocr.core import load_settings
from umaocr.glossary import TranslationPolicy, load_policy
from umaocr.quality import BenchmarkSession, run_quality, validate_dataset
from umaocr.translation import LlamaAdapter


def percentiles(values):
    return (
        {
            "p50_ms": round(float(np.median(values)), 2),
            "p95_ms": round(float(np.percentile(values, 95)), 2),
        }
        if values
        else {}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=ROOT / "config/translation-samples.json"
    )
    parser.add_argument(
        "--output", type=Path
    )
    parser.add_argument("--quality-regression", action="store_true", help="Run critical samples three times and generate an explicit review sheet")
    parser.add_argument("--cleanup", choices=("restore", "stop"), default="restore", help="Always release this benchmark’s private sidecar")
    args = parser.parse_args()
    if args.output is None:
        label = "translation-quality" if args.quality_regression else "translation-benchmark"
        stamp = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime("%Y%m%d-%H%M%S-%f")
        args.output = ROOT / "reports" / label / stamp / "report.json"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dataset = json.loads(args.dataset.read_text(encoding="utf-8-sig"))
    configuration = load_settings()
    settings = configuration["translation"]
    request_timeout = configuration["app"]["request_timeout_seconds"]
    # Benchmark the distributed dictionary, not machine-specific personal preferences.
    game = load_policy(overrides=ROOT / "reports/nonexistent-overrides.json", model=settings["model"])
    policies = {"general": TranslationPolicy("general", model=settings["model"]), "umamusume": game}
    menus = json.loads((ROOT / "config/menu_ja_zh.json").read_text(encoding="utf-8"))[
        "entries"
    ]
    if args.output.exists():
        raise ValueError("输出文件已存在，请使用新的运行目录，历史报告不会覆盖")
    if args.quality_regression:
        validate_dataset(dataset)
        if settings["model"] != "hy-mt2:1.8b-q8_0":
            raise ValueError("本轮质量回归要求当前模型为 hy-mt2:1.8b-q8_0；请先核对设置")
        print(f"Quality report: {args.output}", flush=True)
        result = run_quality(dataset, settings, policies, menus, LlamaAdapter(settings, timeout=request_timeout), args.output, cleanup=args.cleanup)
        print(f"Report: {args.output}", flush=True)
        print(json.dumps(result["summary"], ensure_ascii=False, indent=2), flush=True)
        return int(not result["request_checks_passed"])
    report = {
        "timestamp": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        "provenance": dataset["provenance"],
        "settings": settings,
        "policy_ids": {name: policy.identity for name, policy in policies.items()},
        "samples": [],
        "game_validation": "not performed",
        "manual_review": "pending",
        "passed_scope": "Request completion and explanation-prefix checks only; not semantic or terminology acceptance",
    }
    adapter = LlamaAdapter(settings, timeout=request_timeout)
    session = BenchmarkSession(adapter, args.cleanup)

    def save():
        args.output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    try:
        print("Loading and warming private model...", flush=True)
        report["model_digest"] = session.open()
        report["gpu_loaded"] = dict(adapter.info)
        adapter.translate("こんにちは。")  # Unmeasured token-generation warmup.
        for index, sample in enumerate(dataset["samples"]):
            row = {**sample, "results": {}}
            for mode in (
                ("general", "umamusume") if index % 2 == 0 else ("umamusume", "general")
            ):
                policy = policies[mode]
                context = policy.prepare(sample["ja"])
                started = time.perf_counter()
                result = {
                    "model_calls": 0,
                    "injected_terms": [
                        {"ja": term.ja, "zh": term.zh} for term in context.terms
                    ],
                }
                try:
                    exact = menus.get(sample["ja"]) or policy.exact(sample["ja"])
                    if exact is not None:
                        translated = exact
                        result["source"] = "local_exact"
                    else:
                        result["model_calls"] = 1
                        translated = adapter.translate(sample["ja"], context=context)
                        result["source"] = "model"
                    result.update(
                        translated=translated,
                        status="passed",
                        missing_terms=[
                            term.ja
                            for term in game.prepare(sample["ja"]).missing_terms(
                                translated
                            )
                        ],
                        injected_term_violations=[
                            term.ja for term in context.missing_terms(translated)
                        ],
                        numeric_review_needed=re.findall(r"\d+", sample["ja"])
                        != re.findall(r"\d+", translated),
                        explanation_detected=bool(
                            re.search(
                                r"^(?:翻译[：:]|译文[：:]|以下是|Terminology:|Context:|Source:)",
                                translated,
                                re.I,
                            )
                        ),
                    )
                except Exception as error:
                    result.update(status="failed", error=str(error))
                    if hasattr(error, "response"):
                        result["response"] = error.response.text[:1000]
                result["wall_ms"] = round((time.perf_counter() - started) * 1000, 2)
                row["results"][mode] = result
            report["samples"].append(row)
            save()
            print(
                f"{index + 1}/{len(dataset['samples'])} {sample['id']}: "
                + json.dumps(
                    {
                        mode: result.get("translated", result.get("error"))
                        for mode, result in row["results"].items()
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
        summary = {}
        for mode in policies:
            outputs = [sample["results"][mode] for sample in report["samples"]]
            common = [
                sample["results"][mode]["wall_ms"]
                for sample in report["samples"]
                if all(
                    result.get("source") == "model" and result["status"] == "passed"
                    for result in sample["results"].values()
                )
            ]
            term_outputs = [
                sample["results"][mode]
                for sample in report["samples"]
                if game.prepare(sample["ja"]).terms or game.exact(sample["ja"])
            ]
            # Exact character names use a direct comparison; sentence terms use the same
            # bounded constraints for both modes, and never a model-generated reference.
            term_ok = sum(
                result["status"] == "passed"
                and (
                    result.get("translated") == game.exact(sample["ja"])
                    if game.exact(sample["ja"])
                    else not result.get("missing_terms")
                )
                for sample in report["samples"]
                for result in [sample["results"][mode]]
                if game.prepare(sample["ja"]).terms or game.exact(sample["ja"])
            )
            summary[mode] = {
                "items": len(outputs),
                "model_calls": sum(item["model_calls"] for item in outputs),
                "local_exact": sum(
                    item.get("source") == "local_exact" for item in outputs
                ),
                "failures": sum(item["status"] != "passed" for item in outputs),
                "terminology_cases": len(term_outputs),
                "terminology_passed": term_ok,
                "injected_term_warnings": sum(
                    bool(item.get("injected_term_violations")) for item in outputs
                ),
                "explanation_outputs": sum(
                    item.get("explanation_detected", False) for item in outputs
                ),
                "common_model_items": len(common),
                "common_model_latency": percentiles(common),
                "pipeline_latency": percentiles([item["wall_ms"] for item in outputs]),
            }
        report["summary"] = summary
        report["passed"] = all(
            not result["failures"] and not result["explanation_outputs"]
            for result in summary.values()
        )
    except Exception:
        report["error"] = traceback.format_exc()
        report["passed"] = False
        raise
    finally:
        report["cleanup"] = session.close()
        if report["cleanup"].get("error") or report["cleanup"].get("preservation_error"):
            report["passed"] = False
        save()
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)
    return int(not report["passed"])


if __name__ == "__main__":
    raise SystemExit(main())
