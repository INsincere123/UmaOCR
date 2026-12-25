import json

import httpx
import pytest

from umaocr.core import ROOT, load_settings
from umaocr.glossary import Term, TranslationPolicy
from umaocr.model_config import options
from umaocr.quality import (
    BenchmarkSession,
    numbers,
    run_quality,
    summarize_reviews,
    validate_dataset,
)


def dataset():
    return {"provenance": "合成样本", "samples": [
        {"id": "plain", "category": "数字", "ja": "速度が10上がる", "reference": "速度提高10", "checks": ["10是增量"], "critical": True},
        {"id": "exact", "category": "菜单", "ja": "ホーム", "reference": "主页", "checks": ["本地命中"], "critical": False}]}


class Adapter:
    def __init__(self, failure=None):
        self.settings = {**load_settings()["translation"], "model": "hy-mt2:1.8b-q8_0"}
        self.failure = failure
        self.info = {"device": "CPU", "runtime": "test"}
        self.calls = []
        self.connected = self.unloaded = self.closed = 0
        self.client = httpx.Client()

    def connect(self):
        self.connected += 1
        return "digest"

    def translate(self, text, context=None):
        self.calls.append((text, context))
        if context is not None and self.failure is not None:
            raise self.failure
        return "速度提高10" if context is not None else "你好"

    def close(self):
        self.closed += 1
        self.client.close()


def run(tmp_path, adapter):
    policies = {"general": TranslationPolicy("general", model=adapter.settings["model"]),
                "umamusume": TranslationPolicy("umamusume", (Term("速度", "速度", "测试"),), model=adapter.settings["model"])}
    return run_quality(dataset(), adapter.settings, policies, {"ホーム": "主页"}, adapter, tmp_path / "report.json",
                       session_factory=BenchmarkSession,
                       progress=lambda *args, **kwargs: None)


def test_dataset_preserves_50_ids_and_has_80_items_40_critical():
    data = json.loads((ROOT / "config/translation-samples.json").read_text(encoding="utf-8"))
    validate_dataset(data)
    assert len(data["samples"]) == 80 and sum(item["critical"] for item in data["samples"]) == 40
    assert [item["id"] for item in data["samples"][:50]] == [f"{prefix}{i:02}" for prefix in ("name", "role", "stat", "logic", "dialog") for i in range(1, 11)]
    assert data["samples"][50]["ja"] == "スピードが10上がり、120になった。"


@pytest.mark.parametrize("damage", ["duplicate", "missing_checks", "empty_ja", "critical_type"])
def test_validation_before_model_activity(tmp_path, damage):
    data = dataset()
    if damage == "duplicate":
        data["samples"].append(dict(data["samples"][0]))
    elif damage == "missing_checks":
        del data["samples"][0]["checks"]
    elif damage == "empty_ja":
        data["samples"][0]["ja"] = " "
    else:
        data["samples"][0]["critical"] = "yes"
    adapter = Adapter()
    try:
        with pytest.raises(ValueError):
            run_quality(data, adapter.settings, {}, {}, adapter, tmp_path / "report.json")
        assert not adapter.calls and adapter.connected == 0
        assert not (tmp_path / "report.json").exists()
    finally:
        adapter.close()


def test_rounds_calls_effective_options_and_explicit_pending_review(tmp_path):
    adapter = Adapter()
    # Keep the configured value distinct from the effective Hy-MT2 sampling preset.
    adapter.settings["temperature"] = 0
    report = run(tmp_path, adapter)
    assert report["request_checks_passed"] and report["manual_review"] == "pending"
    assert len(report["samples"]) == 4 and len(adapter.calls) == 7  # 6 model results + 1 warmup; 2 local menu results.
    assert adapter.connected == 1 and adapter.closed == 1
    assert report["settings"]["temperature"] == 0
    assert report["effective_options"] == options(adapter.settings) and report["effective_options"]["temperature"] == 0.7
    assert report["cleanup"]["action"] == "stopped_owned_service"
    assert report["summary"]["general"]["hot_model_latency"]["items"] == 3
    assert "用户确认" in (tmp_path / "review.md").read_text(encoding="utf-8")
    assert report["samples"][0]["results"]["general"]["development_review"]["verdict"] == "需确认"


@pytest.mark.parametrize("failure,status,count", [(httpx.ReadTimeout("timeout"), "failed", 7),
                                                  (httpx.ConnectError("disconnected"), "failed", 2),
                                                  (KeyboardInterrupt(), "interrupted", 2)])
def test_errors_and_interrupt_persist_partial_results_without_retry(tmp_path, failure, status, count):
    adapter = Adapter(failure=failure)
    report = run(tmp_path, adapter)
    assert not report["request_checks_passed"] and len(adapter.calls) == count
    assert report["samples"][0]["results"]["general"]["request_status"] == status
    persisted = json.loads((tmp_path / "report.json").read_text(encoding="utf-8"))
    assert persisted["cleanup"]["action"] == "stopped_owned_service" and adapter.unloaded == 0
    if not isinstance(failure, httpx.ReadTimeout):
        assert report["samples"][-1]["results"]["general"]["request_status"] == "not_run"


@pytest.mark.parametrize("cleanup", ["restore", "stop"])
def test_benchmark_always_closes_only_its_adapter(cleanup):
    adapter = Adapter()
    session = BenchmarkSession(adapter, cleanup)
    assert session.open() == "digest"
    assert session.close()["action"] == "stopped_owned_service"
    assert adapter.closed == 1


def test_numeric_normalization_is_hint_only():
    assert numbers("１０と２．５％と-３") == ["10", "2.5%", "-3"]
    assert numbers("20以下") == numbers("20未満")  # Equality is explicitly not semantic acceptance.


def test_single_bad_round_cannot_be_hidden_by_majority(tmp_path):
    report = run(tmp_path, Adapter())
    for row in report["samples"]:
        for result in row["results"].values():
            result["development_review"] = {"verdict": "符合", "issues": []}
    report["samples"][1]["results"]["umamusume"]["development_review"] = {"verdict": "有问题", "issues": ["边界条件"]}
    summary = summarize_reviews(report)
    assert summary["modes"]["umamusume"]["critical_sample_verdicts"]["plain"] == "有问题"
    assert summary["issues"]["边界条件"] == {"outputs": 1, "samples": ["plain"], "by_verdict": {"符合": 0, "有问题": 1, "需确认": 0}}
    assert summary["independent_review"] == "pending"


def test_cli_refuses_existing_report_before_starting_model(tmp_path, monkeypatch):
    import sys

    from scripts import benchmark_translation

    existing = tmp_path / "report.json"
    existing.write_text("historical evidence", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["benchmark_translation.py", "--quality-regression", "--output", str(existing)])
    with pytest.raises(ValueError, match="输出文件已存在"):
        benchmark_translation.main()
    assert existing.read_text(encoding="utf-8") == "historical evidence"
