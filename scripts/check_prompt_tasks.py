"""Offline prompt comparison; no OCR, model process, credentials or HTTP requests."""

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from umaocr.glossary import Term, TranslationPolicy


def samples():
    policy = TranslationPolicy("umamusume", (Term("スキル", "技能", "基础"),))
    cases = [
        ("short", "ありがとう！"),
        ("boundary40", "あ" * 40),
        ("long41", "あ" * 41),
        ("multiline", "また走ろう。\n一緒にね！"),
        ("term", "スキルを獲得した"),
        ("condition", "残り200m以下"),
        ("negation", "体力が10上がらない"),
    ]
    for name, text in cases:
        yield name, policy.prepare(text)
    yield "generic_short", replace(policy, model="other:latest").prepare("ありがとう！")
    yield "general", TranslationPolicy("general").prepare("ありがとう！")
    yield "custom", replace(policy, prompt_prefix="自定义前缀：\n", game_style="用户风格").prepare("ありがとう！")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true", help="Record before changing prompt policy")
    args = parser.parse_args()
    before_path = ROOT / "reports/prompt-tasks-before.json"
    rows = [{"case": name, "task": getattr(context, "task", "legacy"), "text": context.text,
             "chars": len(context.prompt), "fixed_chars": len(context.prompt) - len(context.text),
             "terms": [term.ja for term in context.terms], "prompt": context.prompt}
            for name, context in samples()]
    if args.baseline:
        output, report = before_path, {"scope": __doc__, "samples": rows}
    else:
        before = json.loads(before_path.read_text(encoding="utf-8"))
        old = {row["case"]: row for row in before["samples"]}
        for row in rows:
            row["before"] = old[row["case"]]
            row["fixed_reduction"] = 1 - row["fixed_chars"] / max(1, row["before"]["fixed_chars"])
        assert next(row for row in rows if row["case"] == "short")["fixed_reduction"] > 0
        output, report = ROOT / "reports/prompt-tasks.json", {"scope": __doc__, "samples": rows}
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    for row in rows:
        print(f"{row['case']}: {row['task']}, {row['chars']} chars, {len(row['terms'])} terms")


if __name__ == "__main__":
    main()
