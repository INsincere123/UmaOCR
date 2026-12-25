"""Explicit BWIKI character, skill and support-card name import; never run at startup."""

import argparse
import datetime as dt
import json
import re
import sys
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from umaocr.glossary import parse_entries
from umaocr.wiki_download import WikiApi, create_client, field, update_lock
from umaocr.wiki_terms import (
    ALL_CATALOGUES,
    CATALOGUES,
    EXTRA_CATALOGUES,
    extend_catalogues,
    skill_names,
    untranslated_markdown,
)

API = "https://wiki.biligame.com/umamusume/api.php"
WIKI = "https://wiki.biligame.com/umamusume/"
INDEX = "赛马娘一览"
NAVIGATION = {
    "首页",
    "赛马娘图鉴",
    "简中赛马娘一览",
    "简中赛马娘图鉴",
    "繁中赛马娘一览",
    "繁中赛马娘图鉴",
}
# Human-reviewed game UI terminology. Strategy wording is verified against BWIKI's
# 用语集; attribute labels against the Japanese-server character pages. Other UI
# translations are reviewed local conventions, not claimed official Chinese names.
BASIC = {
    "基础术语": [("適性", "适应性")],
    "属性": [
        ("スピード", "速度"),
        ("スタミナ", "耐力"),
        ("パワー", "力量"),
        ("根性", "根性"),
        ("賢さ", "智力"),
        ("体力", "体力"),
        ("やる気", "干劲"),
        ("スキルPt", "技能点"),
        ("スキルポイント", "技能点"),
    ],
    "跑法": [("逃げ", "领放"), ("先行", "先行"), ("差し", "居中"), ("追込", "追赶")],
    "距离场地": [
        ("短距離", "短距离"),
        ("マイル", "英里"),
        ("中距離", "中距离"),
        ("長距離", "长距离"),
        ("芝", "草地"),
        ("ダート", "泥地"),
        ("距離適性", "距离适应性"),
        ("バ場適性", "场地适应性"),
        ("脚質適性", "跑法适应性"),
    ],
    "育成": [
        ("ウマ娘", "赛马娘"),
        ("トレーナー", "训练员"),
        ("トレセン学園", "特雷森学园"),
        ("育成", "育成"),
        ("継承", "继承"),
        ("因子", "因子"),
        ("サポートカード", "支援卡"),
        ("サポートPt", "支援点"),
        ("友情トレーニング", "友情训练"),
        ("トレーニング", "训练"),
        ("お休み", "休息"),
        ("お出かけ", "外出"),
        ("保健室", "医务室"),
        ("絶好調", "绝佳"),
        ("好調", "良好"),
        ("普通", "普通"),
        ("不調", "不佳"),
        ("絶不調", "极差"),
        ("ヒントLv", "提示等级"),
        ("ヒントレベル", "提示等级"),
        ("スキル", "技能"),
        ("覚醒Lv", "觉醒等级"),
        ("才能開花", "才能开花"),
        ("固有スキル", "固有技能"),
        ("レース", "比赛"),
        ("目標レース", "目标比赛"),
    ],
    "菜单": [
        ("ホーム", "主页"),
        ("戻る", "返回"),
        ("閉じる", "关闭"),
        ("キャンセル", "取消"),
        ("確認", "确认"),
        ("設定", "设置"),
        ("プレゼント", "礼物"),
        ("ミッション", "任务"),
        ("ショップ", "商店"),
    ],
}


def build(client, interval=2, *, api=None):
    api = api or WikiApi(client, interval)
    parsed = api.get(
        {"action": "parse", "page": INDEX, "prop": "links", "format": "json"}
    )
    links = parsed["parse"]["links"]
    titles = list(
        dict.fromkeys(
            link["*"]
            for link in links
            if link["ns"] == 0 and link["*"] not in NAVIGATION
        )
    )
    by_id, skipped, conflicts = {}, [], []
    for start in range(0, len(titles), 10):
        data = api.get(
            {
                "action": "query",
                "titles": "|".join(titles[start : start + 10]),
                "prop": "revisions",
                "rvprop": "ids|timestamp|content",
                "rvslots": "main",
                "format": "json",
                "formatversion": 2,
                "redirects": 1,
            },
        )
        for page in data["query"]["pages"]:
            title = page["title"]
            if not page.get("revisions"):
                skipped.append({"page": title, "reason": "missing revision"})
                continue
            revision = page["revisions"][0]
            content = revision["slots"]["main"]["content"]
            ja, zh, role = (
                field(content, name) for name in ("日文名", "中文名", "角色ID")
            )
            if (
                not ja
                or not zh
                or not role
                or not role.isdigit()
                or re.search(r"[\u3040-\u30ff]", zh)
            ):
                skipped.append(
                    {
                        "page": title,
                        "reason": "unverified or untranslated name fields",
                        "ja": ja,
                        "zh": zh,
                        "role_id": role,
                    }
                )
                continue
            source = {
                "url": WIKI + quote(title, safe=""),
                "revision": revision["revid"],
                "timestamp": revision["timestamp"],
            }
            if role in by_id and (by_id[role]["ja"], by_id[role]["zh"]) != (ja, zh):
                conflicts.append(
                    {
                        "role_id": role,
                        "existing": {key: by_id[role][key] for key in ("ja", "zh")},
                        "page": title,
                        "ja": ja,
                        "zh": zh,
                    }
                )
                continue
            entry = by_id.setdefault(
                role,
                {
                    "ja": ja,
                    "zh": zh,
                    "category": "角色",
                    "role_id": role,
                    "aliases": [],
                    "sources": [],
                },
            )
            entry["sources"].append(source)
        print(f"Checked {min(start + 10, len(titles))}/{len(titles)} pages", flush=True)
    conflict_ids = {item["role_id"] for item in conflicts}
    entries = [
        entry for role, entry in sorted(by_id.items()) if role not in conflict_ids
    ]
    for category, terms in BASIC.items():
        source = {
            "url": WIKI
            + quote(
                "用语集"
                if category == "跑法"
                else "特别周"
                if category == "属性"
                else INDEX,
                safe="",
            ),
            "review": "人工核对；基础游戏 UI 译法，不声称属于国服官方术语标准",
        }
        entries.extend(
            {
                "ja": ja,
                "zh": zh,
                "category": category,
                "aliases": [],
                "match": "exact"
                if ja in ("芝", "先行", "好調", "普通", "不調", "絶不調")
                else "substring",
                "sources": [source],
            }
            for ja, zh in terms
        )
    report = {
        "index": WIKI + quote(INDEX, safe=""),
        "collected_at": dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        "listed_pages": len(titles),
        "verified_characters": len(by_id) - len(conflict_ids),
        "basic_terms": sum(map(len, BASIC.values())),
        "download": dict(api.metrics),
        "skipped": skipped,
        "conflicts": conflicts,
        "note": "仅覆盖当前日服列表可核对名称；衣装名和页面昵称字段未作为角色别名导入；不含全量技能、未在该列表出现的 NPC 或未来新增角色",
    }
    return {"version": 1, "provenance": report, "entries": entries}, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "config/glossary_ja_zh.json"
    )
    parser.add_argument(
        "--interval", type=float, default=2, help="正常请求间隔秒数，默认2，最小1"
    )
    parser.add_argument(
        "--refresh", action="store_true", help="重新验证快照（仍遵守冷却，不清除断点）"
    )
    parser.add_argument(
        "--offline", action="store_true", help="仅使用已完成批次快照，不联网"
    )
    parser.add_argument(
        "--browser-snapshot",
        type=Path,
        help="从目录内图鉴 JSON 快照更新，不联网；三个原图鉴必需，四个补充来源按已有文件导入",
    )
    args = parser.parse_args()
    with update_lock(ROOT / "cache/wiki-import/update.lock"):
        return run(args)


def run(args):
    if args.browser_snapshot:
        if args.refresh:
            raise ValueError("浏览器快照模式不能同时指定 --refresh")
        baseline = json.loads(args.output.read_text(encoding="utf-8-sig"))
        parse_entries(baseline)
        titles = CATALOGUES + tuple(
            title
            for title in EXTRA_CATALOGUES
            if (args.browser_snapshot / f"{title}.json").is_file()
        )
        replaced_categories = {"技能", "支援卡", "关联角色"} | {
            "因子" if title == "因子一览" else title
            for title in titles
            if title in EXTRA_CATALOGUES
        }
        glossary = {
            "version": 1,
            "entries": [
                e
                for e in baseline["entries"]
                if e["category"] not in replaced_categories
            ],
        }
        report = {
            "collected_at": dt.datetime.now(dt.timezone.utc).isoformat(),
            "mode": "browser-snapshot",
            "skipped": [],
            "conflicts": [],
            "download": {"network_requests": 0},
        }
        catalogues = {
            title: json.loads(
                (args.browser_snapshot / f"{title}.json").read_text(
                    encoding="utf-8-sig"
                )
            )
            for title in titles
        }
    else:
        glossary, report, catalogues = download(args)
    extend_catalogues(glossary, report, catalogues)
    glossary["provenance"] = report
    parse_entries(glossary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # A network/parser failure never replaces the current dictionary with an empty file.
    if not report["verified_characters"]:
        raise RuntimeError("No character names verified; current glossary preserved")
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(glossary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(args.output)
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports/glossary-import.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (ROOT / "reports/glossary-untranslated.md").write_text(
        untranslated_markdown(report), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: value
                for key, value in report.items()
                if key not in ("skipped", "conflicts")
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def download(args):
    with create_client() as client:
        api = WikiApi(
            client,
            args.interval,
            state_path=ROOT / "cache/wiki-import/state.json",
            refresh=args.refresh,
            offline=args.offline,
        )
        print(
            f"单进程、单连接更新：正常请求间隔 {args.interval:g} 秒，复用24小时快照；风控时立即停止并持久化冷却。",
            flush=True,
        )
        glossary, report = build(client, api=api)
        catalogues = {
            title: api.get(
                {
                    "action": "parse",
                    "page": title,
                    "prop": "text|revid",
                    "format": "json",
                }
            )
            for title in ALL_CATALOGUES
        }
        catalogues["技能速查表"] = skill_names(api, catalogues["技能速查表"])
        report["download"] = dict(api.metrics)
    return glossary, report, catalogues


if __name__ == "__main__":
    main()
