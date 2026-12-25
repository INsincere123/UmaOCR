"""Offline fixed-text matcher comparison; never captures or calls a model/API."""

import argparse
import json
import sys
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from umaocr.core import ROOT
from umaocr.dependencies import collect_dependencies
from umaocr.glossary import Term, TranslationPolicy, load_policy
from umaocr.performance import percentiles
from umaocr.term_index import DependencyIndex, TermIndex


def run(terms, texts, rounds):
    data = {"menu": {}, "terms": {term.ja: {"ja": term.ja, "zh": term.zh,
            "aliases": list(term.aliases), "match": term.match} for term in terms}}
    old = TranslationPolicy("umamusume", terms)
    tracemalloc.start()
    started = time.perf_counter()
    index, dependencies = TermIndex(terms), DependencyIndex(data)
    build_ms = (time.perf_counter() - started) * 1000
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    new = replace(old, index=index)
    for text in texts:
        assert new.prepare(text) == old.prepare(text)
        assert dependencies.collect("umamusume", text) == collect_dependencies(data, "umamusume", text)
    # Warm identities/regex caches before timing. Alternate execution order.
    samples = {"old": [], "indexed": []}
    for iteration in range(rounds):
        for name in (("old", "indexed") if iteration % 2 == 0 else ("indexed", "old")):
            for text in texts:
                started = time.perf_counter()
                (old if name == "old" else new).prepare(text)
                collect_dependencies(data, "umamusume", text, index=dependencies if name == "indexed" else None)
                samples[name].append((time.perf_counter() - started) * 1000)
    stats = {name: percentiles(values) for name, values in samples.items()}
    return {"term_count": len(terms), "text_count": len(texts), "rounds": rounds,
            "build_ms": build_ms, "python_index_bytes": current, "python_peak_bytes": peak,
            "automaton_bytes": sum(item._automaton.get_stats()["total_size"] for item in (index, dependencies)),
            "latency": stats, "equivalent": True,
            "improved": stats["indexed"]["p50_ms"] < stats["old"]["p50_ms"]
            and stats["indexed"]["p95_ms"] <= stats["old"]["p95_ms"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "reports/term-index-benchmark.json")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    fixture = json.loads((ROOT / "tests/fixtures/game_text/ocr-lines.json").read_text(encoding="utf-8"))
    texts = [line["text"] for sample in fixture["samples"] for line in sample["lines"]]
    texts += ["スキルPtを獲得した。残り200m以下", "ミスターシービーとトレーニング", "用語はありません。"]
    synthetic = tuple(Term(f"用語{i:05}", f"术语{i}", "benchmark") for i in range(10000))
    report = {"limitations": "Fixed text only; no OCR, capture, model, API or game latency. Memory categories may overlap.",
              "builtin": run(load_policy().entries, texts, args.rounds),
              "synthetic": run(synthetic, ["用語00001と用語09999", "用語05000", "未登録の文章"], args.rounds)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if all(report[key]["improved"] for key in ("builtin", "synthetic")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
