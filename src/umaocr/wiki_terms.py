"""Name-only extraction from the Japanese-server BWIKI catalogue tables."""

import re
from functools import cache
from html.parser import HTMLParser
from urllib.parse import quote

from bs4 import BeautifulSoup

from .core import normalize

WIKI = "https://wiki.biligame.com/umamusume/"
CATALOGUES = ("赛马娘图鉴", "技能速查表", "支援卡图鉴")
EXTRA_CATALOGUES = ("材料", "比赛", "因子一览", "育成状态")
ALL_CATALOGUES = CATALOGUES + EXTRA_CATALOGUES
NAME_HEADERS = {
    "赛马娘图鉴": ("图标", "名称"),
    "技能速查表": ("图标", "技能名", "简译名"),
    "支援卡图鉴": ("图标", "卡名", "中文名", "关联角色"),
    "材料": ("图标", "日文名", "中文名"),
    "比赛": ("图标", "名称", "中文名"),
    "因子一览": ("", "ID", "繁中名", "简中名"),
    "育成状态": ("名称", "名称中文"),
}
SKILL_QUERY = "[[分类:技能]][[稀有度::普通||传说||独特||独特·低星||剧情||进化]]|?技能名|?中文名|?繁译名|sort=ID|order=asc|limit=500"


class _ClosedTables(HTMLParser):
    """Attest explicit table/row/cell ends; Beautiful Soup repairs broken HTML."""

    def __init__(self):
        super().__init__()
        self.stack = []
        self.closed = set()

    def handle_starttag(self, tag, attrs):
        if tag in ("table", "tr", "td", "th"):
            self.stack.append((tag, self.getpos()))

    def handle_endtag(self, tag):
        if tag not in ("table", "tr", "td", "th"):
            return
        for index in range(len(self.stack) - 1, -1, -1):
            if self.stack[index][0] == tag:
                if index == len(self.stack) - 1:
                    self.closed.add(self.stack[index][1])
                del self.stack[index:]
                break

    def require_closed(self, element):
        if (element.sourceline, element.sourcepos) not in self.closed:
            raise ValueError("名称表缺失、不完整或列结构已变化，保留原词典")


def name_text(html):
    soup = BeautifulSoup(html, "html.parser")
    for br in soup.find_all("br"):
        br.replace_with(" ")
    return soup.get_text()


def name_tables(html, table_id):
    soup = BeautifulSoup(html, "html.parser")
    endings = _ClosedTables()
    endings.feed(html)
    endings.close()
    tables = soup.find_all("table", id=table_id) if table_id else soup.find_all("table")
    # Filter before removing nested nodes: decompose() destroys their metadata.
    tables = [table for table in tables if (
        table.find_parent("table", id=table_id) if table_id else table.find_parent("table")
    ) is None]
    result = []
    for table in tables:
        # Nested tables never contribute extra records or text to an outer table.
        endings.require_closed(table)
        for nested in table.find_all("table"):
            if nested.parent is not None:
                nested.decompose()
        rows = []
        for row in table.find_all("tr"):
            endings.require_closed(row)
            cells = []
            for cell in row.find_all(["td", "th"], recursive=False):
                endings.require_closed(cell)
                images = [img.get("alt", "") for img in cell.find_all("img")]
                for br in cell.find_all("br"):
                    br.replace_with("\n")
                cells.append({"text": cell.get_text(), "images": images})
            rows.append(cells)
        result.append(rows)
    return result


def compact_table(html, title):
    """Keep name columns only; reject truncated or changed catalogue layouts."""
    tables = name_tables(html, None if title in ("材料", "因子一览", "育成状态") else "CardSelectTr")
    headers = NAME_HEADERS[title]
    matches = [
        rows
        for rows in tables
        if rows and tuple(c["text"].strip() for c in rows[0][: len(headers)]) == headers
    ]
    if (
        len(matches) != 1
        or len(matches[0]) < 2
        or any(len(row) < len(headers) for row in matches[0][1:])
    ):
        raise ValueError(f"{title} 名称表缺失、不完整或列结构已变化，保留原词典")
    columns = len(headers)
    if (
        title in ("技能速查表", "比赛")
        and len(matches[0][0]) > 3
        and clean(matches[0][0][3]["text"]) == "繁译名"
    ):
        columns = 4
    if any(len(row) < columns for row in matches[0][1:]):
        raise ValueError(f"{title} 繁译名列不完整，保留原词典")
    return [row[:columns] for row in matches[0]]


def compact_catalogue(parsed):
    html = parsed.pop("text")["*"]
    soup = BeautifulSoup(html, "html.parser")
    if parsed["title"] == "技能速查表" and soup.find("table", id="CardSelectTr") is None:
        batches = soup.find_all(id="jn-json-batches")
        total = batches[0].get("data-total", "") if len(batches) == 1 else ""
        if not re.fullmatch(r"[0-9]+", total) or int(total) <= 0:
            raise ValueError("技能速查表未提供完整技能数量，保留原词典")
        parsed["skill_total"] = int(total)
    else:
        parsed["name_table"] = compact_table(html, parsed["title"])


def skill_names(api, data):
    """The current skill page renders SMW batches in React, not parse.text."""
    parsed = data["parse"]
    if "skill_total" not in parsed:
        return data
    rows = [
        [
            {"text": header, "images": []}
            for header in ("图标", "技能名", "简译名", "繁译名")
        ]
    ]
    offset, seen = 0, set()
    while True:
        batch = api.get(
            {
                "action": "ask",
                "query": SKILL_QUERY + f"|offset={offset}",
                "format": "json",
            }
        )
        results = batch["query"]["results"]
        if not isinstance(results, dict) or not results or seen.intersection(results):
            raise ValueError("技能数据批次为空、重复或结构变化，保留原词典")
        seen.update(results)
        for result in results.values():
            cells = [{"text": "", "images": []}]
            for field in ("技能名", "中文名", "繁译名"):
                values = result["printouts"].get(field, [])
                text = name_text(values[0]) if len(values) == 1 and isinstance(values[0], str) else ""
                cells.append({"text": clean(text), "images": []})
            rows.append(cells)
        next_offset = batch.get("query-continue-offset")
        if next_offset is None:
            break
        if (
            not isinstance(next_offset, int)
            or next_offset <= offset
            or len(seen) >= parsed["skill_total"]
        ):
            raise ValueError("技能分页异常，保留原词典")
        offset = next_offset
    if len(seen) != parsed["skill_total"]:
        raise ValueError("技能数量与网页不一致，保留原词典；请稍后刷新快照")
    return {**data, "parse": {**parsed, "name_table": rows}}


def clean(text):
    return " ".join(text.split())


def translated(ja, zh, *, allow_same=False):
    return (
        bool(ja and zh)
        and len(ja) <= 128
        and len(zh) <= 128
        and (allow_same or normalize(ja) != normalize(zh))
        and bool(re.search(r"[\u3400-\u9fff]", zh))
        and not re.search(r"[\u3040-\u30ff\uff66-\uff9f]", zh)
        and not any(
            word in zh
            for word in (
                "未实装",
                "未實裝",
                "未翻译",
                "未翻譯",
                "待翻译",
                "暂无",
                "未知",
            )
        )
    )


@cache
def chinese_converter():
    # Explicit importer only; normal recognition/translation never loads OpenCC.
    try:
        from opencc import OpenCC
    except ImportError as error:
        raise RuntimeError(
            "缺少繁简转换依赖，请运行 Prepare-Environment.bat 后重试；保留原词典"
        ) from error

    return OpenCC("t2s")


def choose_chinese(ja, primary, traditional="", *, allow_same=False):
    """Prefer an explicit Chinese name; fall back only to a named traditional column."""
    fallback = not translated(ja, primary, allow_same=allow_same)
    raw = (
        traditional
        if fallback and translated(ja, traditional, allow_same=allow_same)
        else primary
    )
    if not translated(ja, raw, allow_same=allow_same):
        return primary, {}
    simplified = chinese_converter().convert(raw)
    metadata = {}
    if raw != simplified or (fallback and raw == traditional):
        metadata = {
            "original_zh": raw,
            "conversion": "OpenCC t2s",
            "name_column": "繁中名／繁译名" if fallback else "中文名",
        }
    return simplified, metadata


def catalogue_entries(data, title):
    parsed = data["parse"]
    if (
        parsed.get("title") != title
        or not isinstance(parsed.get("revid"), int)
        or parsed["revid"] <= 0
    ):
        raise ValueError(f"{title} 来源标题或修订号无效，保留原词典")
    rows = parsed.get("name_table")
    if rows is None:
        rows = compact_table(parsed["text"]["*"], title)
    source = {
        "url": WIKI + quote(title, safe=""),
        "revision": parsed["revid"],
        "timestamp": data.get("captured_at", ""),
        "review": "日服图鉴名称列；读取时间不代表所有嵌入页面的修订时间",
    }
    entries, skipped = [], []
    for index, cells in enumerate(rows[1:], 1):
        role = None
        traditional = ""
        if title == "赛马娘图鉴":
            lines = [
                clean(line) for line in cells[1]["text"].splitlines() if clean(line)
            ]
            if len(lines) != 3:
                skipped.append(
                    {
                        "page": title,
                        "row": index,
                        "reason": "ambiguous character name lines",
                    }
                )
                continue
            ja, zh = lines[-2:]
            image = " ".join(cells[0]["images"])
            match = re.search(r"Chr icon (\d+) \d+", image)
            role = match[1] if match else None
            category = "角色"
        else:
            if title == "因子一览":
                ja, zh = clean(cells[0]["text"]), clean(cells[3]["text"])
                if (
                    not re.match(r"^因子1?:", ja)
                    or not clean(cells[1]["text"]).isdigit()
                ):
                    raise ValueError("因子标题或 ID 列变化，保留原词典")
                ja = re.sub(r"^因子1?:", "", ja)
                traditional = clean(cells[2]["text"])
            elif title == "育成状态":
                ja, zh = (clean(c["text"]) for c in cells[:2])
            else:
                ja, zh = (clean(c["text"]) for c in cells[1:3])
                if title in ("技能速查表", "比赛") and len(cells) > 3:
                    traditional = clean(cells[3]["text"])
            category = {"技能速查表": "技能", "支援卡图鉴": "支援卡"}.get(title, title)
            if category == "因子一览":
                category = "因子"
        zh, conversion = choose_chinese(
            ja, zh, traditional, allow_same=title in EXTRA_CATALOGUES
        )
        if not translated(ja, zh, allow_same=title in EXTRA_CATALOGUES) or (
            category == "角色" and not role
        ):
            skipped.append(
                {
                    "page": title,
                    "row": index,
                    "ja": ja,
                    "zh": zh,
                    "traditional_zh": traditional,
                    "reason": "untranslated, missing or ambiguous name",
                }
            )
        else:
            entry = {
                "ja": ja,
                "zh": zh,
                "category": category,
                "aliases": [],
                "match": "substring"
                if (category == "角色" and len(ja) >= 4)
                or (category in ("材料", "比赛", "育成状态") and len(ja) >= 4)
                else "exact",
                "sources": [{**source, **conversion}],
            }
            if role:
                entry["role_id"] = role
            entries.append(entry)
        # The associated character column also supplies NPC names absent from
        # the playable-character list. Never use the card caption as an alias.
        if title == "支援卡图鉴" and "】" in ja:
            name = ja.rsplit("】", 1)[-1].strip()
            chinese = clean(cells[3]["text"])
            if translated(name, chinese):
                entries.append(
                    {
                        "ja": name,
                        "zh": chinese,
                        "category": "关联角色",
                        "aliases": [],
                        "match": "substring" if len(name) >= 4 else "exact",
                        "sources": [source],
                    }
                )
    return entries, skipped, len(rows) - 1


def extend_catalogues(glossary, report, catalogues):
    """Baseline reviewed names win; conflicting new mappings are all excluded."""
    baseline = {normalize(e["ja"]): e for e in glossary["entries"]}
    candidates, rejected = {}, set()
    report["catalogues"] = {}
    for title in ALL_CATALOGUES:
        if title not in catalogues:
            continue
        entries, skipped, count = catalogue_entries(catalogues[title], title)
        report["skipped"].extend(skipped)
        report["catalogues"][title] = {
            "rows": count,
            "accepted_candidates": len(entries),
            "skipped_rows": len(skipped),
        }
        if not entries:
            raise ValueError(f"{title} 未能核对任何名称，保留原词典")
        for entry in entries:
            key = normalize(entry["ja"])
            previous = baseline.get(key) or candidates.get(key)
            if previous and normalize(previous["zh"]) != normalize(entry["zh"]):
                preserve = key in baseline or (
                    title in EXTRA_CATALOGUES
                    and previous["category"] in ("技能", "支援卡", "关联角色")
                )
                report["conflicts"].append(
                    {
                        "ja": entry["ja"],
                        "existing": previous["zh"],
                        "zh": entry["zh"],
                        "page": title,
                        "resolution": "keep reviewed baseline"
                        if preserve
                        else "exclude new mapping",
                    }
                )
                if not preserve:
                    rejected.add(key)
            elif previous:
                for source in entry["sources"]:
                    if source not in previous["sources"]:
                        previous["sources"].append(source)
            else:
                candidates[key] = entry
    glossary["entries"].extend(
        e for key, e in sorted(candidates.items()) if key not in rejected
    )
    report["verified_characters"] = sum(
        e["category"] == "角色" for e in glossary["entries"]
    )
    report["category_counts"] = {
        category: sum(e["category"] == category for e in glossary["entries"])
        for category in sorted({e["category"] for e in glossary["entries"]})
    }
    report["note"] = (
        "优先已有简中名，缺失时采用繁中列并以 OpenCC t2s 转简体；技能与支援卡整句匹配。原有角色／基础术语及主图鉴译名优先；同优先级新译名冲突排除。未译与冲突见报告。"
    )


def untranslated_markdown(report):
    def cell(value):
        return str(value or "（空）").replace("|", "\\|").replace("\n", " ")

    lines = [
        "# 术语导入待翻译与待核对清单",
        "",
        f"采集时间：{report['collected_at']}。本次共 {len(report['skipped'])} 行未导入。",
        "",
        "已优先采用简中名，缺失时用繁中名经 OpenCC t2s 转简体。以下记录两栏均不可采用的原文；同名原名、英文名称或含日文的中文栏也列为待核对，不代表一定需要改名。行号为采集时表格数据行，网页更新或排序后可能变化。",
        "",
        "补译可通过词典管理保存为个人词条；网站补齐中文名后再次更新。来源冲突另见同次 glossary-import.json 的 conflicts，不能直接当成未翻译项。",
        "",
    ]
    for title in report.get("catalogues", {}):
        items = [item for item in report["skipped"] if item.get("page") == title]
        lines.extend(
            [
                f"## {title}（{len(items)} 行）",
                "",
                f"来源：[{title}]({WIKI + quote(title, safe='')})",
                "",
                "| 原表行 | 日文 | 网页中文栏 | 网页繁中栏 | 未导入原因 |",
                "| --- | --- | --- | --- | --- |",
            ]
        )
        for item in items:
            reason = (
                "未翻译、缺少中文或无法确认译名"
                if item["reason"].startswith("untranslated")
                else item["reason"]
            )
            lines.append(
                f"| {cell(item.get('row'))} | {cell(item.get('ja'))} | {cell(item.get('zh'))} | {cell(item.get('traditional_zh'))} | {cell(reason)} |"
            )
        if not items:
            lines.append("| — | — | — | — | 无 |")
        lines.append("")
    return "\n".join(lines)
