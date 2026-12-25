"""Local translation quality evidence; semantic and independent review stay explicit."""

import datetime as dt
import json
import re
import time
import unicodedata

import httpx
import numpy as np

from .core import fingerprint
from .dictionary import atomic_write
from .model_config import options


def validate_dataset(dataset):
    if not isinstance(dataset, dict) or not isinstance(dataset.get("provenance"), str) or not isinstance(dataset.get("samples"), list) or not dataset["samples"]:
        raise ValueError("样本须包含来源说明与非空 samples 列表")
    ids = set()
    for sample in dataset["samples"]:
        if not isinstance(sample, dict) or any(not isinstance(sample.get(field), str) or not sample[field].strip() for field in ("id", "ja", "reference", "category")):
            raise ValueError("样本须包含非空 id、ja、reference、category")
        if sample["id"] in ids:
            raise ValueError(f"样本 ID 重复：{sample['id']}")
        ids.add(sample["id"])
        if not isinstance(sample.get("critical", False), bool) or not isinstance(sample.get("checks"), list) or not sample["checks"] or not all(isinstance(item, str) and item.strip() for item in sample["checks"]):
            raise ValueError(f"样本缺少有效检查要点：{sample['id']}")


def numbers(text):
    # Review hints only; never normalize or rewrite the text sent to the model.
    return re.findall(r"[+-]?\d+(?:\.\d+)?%?", unicodedata.normalize("NFKC", text))


def output_hints(text, translated, context):
    return {"numeric_review_needed": numbers(text) != numbers(translated),
            "injected_term_violations": [term.ja for term in context.missing_terms(translated)],
            "explanation_detected": bool(re.search(r"^(?:翻译[：:]|译文[：:]|以下是|Terminology:|Context:|Source:)", translated, re.I))}


class BenchmarkSession:
    """Benchmark owns a private sidecar and always closes it."""

    def __init__(self, adapter, cleanup="restore"):
        self.adapter, self.cleanup, self.report = adapter, cleanup, {}

    def open(self):
        digest = self.adapter.connect()
        self.report["loaded"] = dict(self.adapter.info)
        return digest

    def close(self):
        try:
            self.adapter.close()
            result = {"mode": self.cleanup, "action": "stopped_owned_service"}
        except Exception as error:
            result = {"action": "cleanup_failed", "error": str(error)}
        self.report["cleanup"] = result
        return result


def review_markdown(report):
    lines = ["# Hy-MT2 合成样本逐条开发审阅", "", "开发审阅不等于独立人工验收；符合只表示本轮输出在给定原文范围内符合检查要点。", "",
             "| ID / 轮次 | 日文 | 参考含义与检查要点 | 通用输出 | 赛马娘输出 | 开发审阅 | 用户确认 |",
             "| --- | --- | --- | --- | --- | --- | --- |"]

    def escape(value):
        return str(value).replace("|", "\\|").replace("\n", "<br>").replace("\r", "")

    for row in report["samples"]:
        modes = row["results"]
        outputs = [("[词典] " if modes[mode].get("source") == "local_exact" else "") + modes[mode].get("translated", modes[mode].get("error", "未执行")) for mode in ("general", "umamusume")]
        reviews = []
        for mode in ("general", "umamusume"):
            review = modes[mode].get("development_review", {})
            name = "通用" if mode == "general" else "赛马娘"
            reviews.append(f"{name}: {review.get('verdict', '需确认')} / {review.get('severity', '待定')} / {'、'.join(review.get('issues', []))} {review.get('note', '')}")
        lines.append("| " + " | ".join(escape(value) for value in (
            f"{row['id']} / {row['round']}", row["ja"], row["reference"] + "；" + "；".join(row["checks"]),
            *outputs, "；".join(reviews), "待确认")) + " |")
    return "\n".join(lines) + "\n"


def summarize_reviews(report):
    """Summarize explicitly authored reviews; never infer semantic acceptance from hints."""
    summary = {}
    issue_counts = {}
    for mode in ("general", "umamusume"):
        counts = {verdict: 0 for verdict in ("符合", "有问题", "需确认")}
        critical = {}
        for row in report["samples"]:
            result = row["results"][mode]
            review = result.get("development_review", {})
            verdict = review.get("verdict", "需确认")
            if verdict not in counts:
                raise ValueError("无效开发审阅结论")
            counts[verdict] += 1
            if row.get("critical"):
                critical.setdefault(row["id"], []).append(verdict)
            for issue in review.get("issues", []):
                entry = issue_counts.setdefault(issue, {"outputs": 0, "samples": set(), "by_verdict": {"符合": 0, "有问题": 0, "需确认": 0}})
                entry["outputs"] += 1
                entry["samples"].add(row["id"])
                entry["by_verdict"][verdict] += 1
        summary[mode] = {"output_verdicts": counts, "critical_sample_verdicts": {
            sample_id: "有问题" if "有问题" in values else "需确认" if "需确认" in values else "符合"
            for sample_id, values in critical.items()}}
    return {"modes": summary, "issues": {name: {"outputs": value["outputs"], "samples": sorted(value["samples"]), "by_verdict": value["by_verdict"]}
            for name, value in issue_counts.items()}, "independent_review": "pending"}


def run_quality(dataset, settings, policies, menus, adapter, output, *, cleanup="restore", session_factory=BenchmarkSession, progress=print):
    validate_dataset(dataset)
    report = {"timestamp": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
              "provenance": dataset["provenance"], "dataset_digest": fingerprint(dataset),
              "dictionary_digest": fingerprint({"entries": [(item.ja, item.zh, item.aliases, item.match) for item in policies["umamusume"].entries], "menus": menus}),
              "settings": settings, "effective_options": options(settings),
              "request_timeout_seconds": adapter.client.timeout.read,
              "policy_ids": {mode: policy.identity for mode, policy in policies.items()},
              "manual_review": "pending", "development_review": "pending", "game_validation": "not performed", "samples": []}
    for sample in dataset["samples"]:
        for round_number in range(1, (3 if sample.get("critical") else 1) + 1):
            report["samples"].append({**sample, "round": round_number, "results": {
                mode: {"request_status": "not_run", "model_calls": 0, "development_review": {"verdict": "需确认", "note": "待逐条开发审阅"}}
                for mode in policies}})

    def save():
        atomic_write(output, json.dumps(report, ensure_ascii=False, indent=2).encode("utf-8"))
        atomic_write(output.with_name("review.md"), review_markdown(report).encode("utf-8"))

    session = session_factory(adapter, cleanup)
    save()
    try:
        start = time.perf_counter()
        report["model_digest"] = session.open()
        report["session"] = session.report
        report["setup_ms"] = round((time.perf_counter() - start) * 1000, 2)
        start = time.perf_counter()
        adapter.translate("こんにちは。")
        report["warmup"] = {"model_calls": 1, "wall_ms": round((time.perf_counter() - start) * 1000, 2), "measured_samples": False}
        for index, row in enumerate(report["samples"]):
            for mode in (("general", "umamusume") if index % 2 == 0 else ("umamusume", "general")):
                result, policy = row["results"][mode], policies[mode]
                context = policy.prepare(row["ja"])
                result["semantic_hints"] = [{"ja": ja, "zh": zh} for ja, zh in context.semantic_hints]
                result["injected_terms"] = [{"ja": term.ja, "zh": term.zh} for term in context.terms]
                start = time.perf_counter()
                try:
                    exact = menus.get(row["ja"]) or policy.exact(row["ja"])
                    if exact is not None:
                        translated = exact
                        result["source"] = "local_exact"
                    else:
                        result.update(source="model", model_calls=1)
                        translated = adapter.translate(row["ja"], context=context)
                    result.update(translated=translated, request_status="completed", **output_hints(row["ja"], translated, context))
                except KeyboardInterrupt:
                    result.update(request_status="interrupted", error="用户中断")
                    raise
                except Exception as error:
                    result.update(request_status="failed", error=str(error))
                    if isinstance(error, httpx.ConnectError):
                        raise
                finally:
                    result["wall_ms"] = round((time.perf_counter() - start) * 1000, 2)
                    save()
            progress(f"{index + 1}/{len(report['samples'])} {row['id']}/{row['round']}: " + json.dumps({mode: result.get("translated", result.get("error")) for mode, result in row["results"].items()}, ensure_ascii=False), flush=True)
    except KeyboardInterrupt:
        report["interrupted"] = True
    except Exception as error:
        report["error"] = str(error)
    finally:
        report["session"] = session.report
        report["cleanup"] = session.close()
        report["finished_at"] = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()
        completed = [result for row in report["samples"] for result in row["results"].values()]
        report["request_checks_passed"] = (not report.get("error") and not report.get("interrupted")
                                           and not report["cleanup"].get("error") and not report["cleanup"].get("preservation_error")
                                           and all(item["request_status"] == "completed" and not item.get("explanation_detected") for item in completed))
        report["summary"] = {mode: {"outputs": len(report["samples"]),
            "model_calls": sum(row["results"][mode]["model_calls"] for row in report["samples"]),
            "local_exact": sum(row["results"][mode].get("source") == "local_exact" for row in report["samples"]),
            "failed_or_not_run": sum(row["results"][mode]["request_status"] != "completed" for row in report["samples"])} for mode in policies}
        for mode in policies:
            for status in ("failed", "not_run", "interrupted"):
                report["summary"][mode][status] = sum(row["results"][mode]["request_status"] == status for row in report["samples"])
            report["summary"][mode]["explanation_outputs"] = sum(bool(row["results"][mode].get("explanation_detected")) for row in report["samples"])
            times = [row["results"][mode]["wall_ms"] for row in report["samples"]
                     if row["results"][mode]["request_status"] == "completed" and row["results"][mode].get("source") == "model"]
            report["summary"][mode]["hot_model_latency"] = ({"p50_ms": round(float(np.median(times)), 2), "p95_ms": round(float(np.percentile(times, 95)), 2), "items": len(times)} if times else {})
            common = [row["results"][mode]["wall_ms"] for row in report["samples"]
                      if all(item["request_status"] == "completed" and item.get("source") == "model" for item in row["results"].values())]
            report["summary"][mode]["common_hot_model_latency"] = ({"p50_ms": round(float(np.median(common)), 2), "p95_ms": round(float(np.percentile(common, 95)), 2), "items": len(common)} if common else {})
        save()
    return report
