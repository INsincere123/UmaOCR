import copy
import json
from argparse import Namespace

import pytest

from scripts.build_glossary import run
from umaocr.dictionary import DictionaryStore
from umaocr.glossary import TranslationPolicy, parse_entries
from umaocr.wiki_download import compact
from umaocr.wiki_terms import (
    CATALOGUES,
    catalogue_entries,
    choose_chinese,
    compact_table,
    extend_catalogues,
    skill_names,
)


def page(title, rows):
    headers = {
        "赛马娘图鉴": ["图标", "名称"],
        "技能速查表": ["图标", "技能名", "简译名"],
        "支援卡图鉴": ["图标", "卡名", "中文名", "关联角色"],
    }[title]
    table = '<table id="CardSelectTr">'
    for row in [headers, *rows]:
        table += "<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>"
    return {
        "parse": {"title": title, "revid": 12, "text": {"*": table + "</table>"}},
        "captured_at": "2026-10-16T04:00:00Z",
    }


def catalogues():
    return {
        "赛马娘图鉴": page(
            "赛马娘图鉴",
            [
                [
                    '<img alt="Chr icon 1001 100101 01.png">',
                    "【衣装】<br>スペシャルウィーク<br>特别周",
                ],
                [
                    '<img alt="Chr icon 1001 100102 01.png">',
                    "【别的衣装】<br>スペシャルウィーク<br>特别周",
                ],
            ],
        ),
        "技能速查表": page(
            "技能速查表",
            [
                ["", "末脚", "末段加速"],
                ["", "未翻訳", "未翻訳"],
                ["", "新スキル", "（未实装）"],
                ["", "別スキル", ""],
                ["", "右回り◎", "顺时针◎"],
                ["", "右回り○", "顺时针○"],
            ],
        ),
        "支援卡图鉴": page(
            "支援卡图鉴",
            [
                ["", "【ようこそ】駿川たづな", "【欢迎】骏川缰绳", "骏川缰绳"],
                ["", "【まだ】駿川たづな", "【まだ】駿川たづな", "骏川缰绳"],
            ],
        ),
    }


def test_real_layout_dedupes_costumes_preserves_symbols_and_npc_names():
    glossary = {"entries": []}
    report = {"skipped": [], "conflicts": []}
    extend_catalogues(glossary, report, catalogues())
    terms = parse_entries(glossary)
    assert report["verified_characters"] == 1
    assert len(terms) == 6
    assert terms["駿川たづな"].zh == "骏川缰绳"
    assert terms["右回り◎"].zh == "顺时针◎"
    assert terms["右回り○"].zh == "顺时针○"
    assert terms["末脚"].match == "exact"
    assert len(report["skipped"]) == 4
    policy = TranslationPolicy("umamusume", tuple(terms.values()))
    assert policy.exact("末脚") == "末段加速"
    assert not policy.prepare("末脚について話そう").terms
    assert "衣装" not in terms


def test_conflicts_keep_reviewed_baseline_and_exclude_all_new_variants():
    data = catalogues()
    data["技能速查表"] = page(
        "技能速查表",
        [
            ["", "同じスキル", "译名甲"],
            ["", "同じスキル", "译名乙"],
            ["", "同じスキル", "译名甲"],
            ["", "末脚", "末段加速"],
        ],
    )
    baseline = {
        "ja": "スペシャルウィーク",
        "zh": "小特",
        "category": "角色",
        "role_id": "1001",
        "sources": [{"review": "人工核对"}],
    }
    glossary, report = {"entries": [baseline]}, {"skipped": [], "conflicts": []}
    extend_catalogues(glossary, report, data)
    terms = parse_entries(glossary)
    assert terms["スペシャルウィーク"].zh == "小特"
    assert "同じスキル" not in terms
    assert report["conflicts"]


@pytest.mark.parametrize(
    "html",
    [
        '<table id="CardSelectTr"><tr><td>图标</td><td>技能名</td><td>简译名</td></tr>',
        '<table id="CardSelectTr"><tr><td>图标</td><td>技能名</td><td>简译名</td></tr><tr><td>x</td></tr></table>',
        '<table id="CardSelectTr"><tr><td>图标</td><td>简译名</td><td>技能名</td></tr><tr><td>x</td></tr></table>',
    ],
)
def test_missing_truncated_and_changed_columns_fail_closed(html):
    with pytest.raises(ValueError, match="保留原词典"):
        compact_table(html, "技能速查表")


def test_cached_tables_discard_unrelated_body_and_skill_descriptions():
    raw = catalogues()["技能速查表"]
    raw["parse"]["text"]["*"] += "<p>ARTICLE BODY NOT TO STORE</p>"
    saved = compact(raw)
    assert "text" not in saved["parse"]
    assert "ARTICLE BODY" not in json.dumps(saved)
    assert catalogue_entries(raw, "技能速查表") == catalogue_entries(
        saved, "技能速查表"
    )


class SkillApi:
    def __init__(self, batches):
        self.batches = batches
        self.calls = []

    def get(self, params):
        self.calls.append(params)
        return compact(self.batches.pop(0))


def batch(names, next_offset=None):
    result = {
        "query": {
            "results": {
                name: {
                    "printouts": {"技能名": [name], "中文名": [zh]},
                    "unrelated": "body",
                }
                for name, zh in names
            }
        }
    }
    if next_offset is not None:
        result["query-continue-offset"] = next_offset
    return result


def test_react_skill_page_uses_all_continued_batches_with_name_only_cache():
    data = compact(
        {
            "parse": {
                "title": "技能速查表",
                "revid": 12,
                "text": {"*": '<div id="jn-json-batches" data-total="2"></div>'},
            }
        }
    )
    api = SkillApi(
        [batch([("末脚", "末段<br>加速")], 500), batch([("集中力", "集中力提升")])]
    )
    result = skill_names(api, data)
    entries, skipped, count = catalogue_entries(result, "技能速查表")
    assert count == len(entries) == 2 and not skipped
    assert entries[0]["zh"] == "末段 加速"
    assert api.calls[-1]["query"].endswith("|offset=500")
    assert "unrelated" not in json.dumps(result)


def test_skill_api_preserves_bare_ampersands():
    api = SkillApi([batch([("コール&レスポンス", "打call&互动")])])
    result = skill_names(
        api, {"parse": {"title": "技能速查表", "revid": 12, "skill_total": 1}}
    )
    entries, skipped, _ = catalogue_entries(result, "技能速查表")
    assert not skipped
    assert (entries[0]["ja"], entries[0]["zh"]) == ("コール&レスポンス", "打call&互动")


@pytest.mark.parametrize(
    "batches,total",
    [
        ([batch([("末脚", "末段加速")])], 2),
        ([batch([("末脚", "末段加速")], 500), batch([("末脚", "末段加速")])], 2),
        ([batch([("末脚", "末段加速")], 0)], 2),
    ],
)
def test_skill_partial_duplicate_and_invalid_continuation_preserve_dictionary(
    batches, total
):
    with pytest.raises(ValueError, match="保留原词典"):
        skill_names(SkillApi(batches), {"parse": {"skill_total": total}})


def test_snapshot_failure_never_replaces_output(tmp_path):
    output = tmp_path / "glossary.json"
    original = json.dumps(
        {
            "entries": [
                {
                    "ja": "名前",
                    "zh": "名字",
                    "category": "角色",
                    "role_id": "1001",
                    "sources": [{"review": "checked"}],
                }
            ]
        }
    )
    output.write_text(original, encoding="utf-8")
    snapshots = copy.deepcopy(catalogues())
    snapshots["技能速查表"]["parse"]["text"]["*"] = "<html>not a table</html>"
    for title in CATALOGUES:
        (tmp_path / f"{title}.json").write_text(
            json.dumps(snapshots[title]), encoding="utf-8"
        )
    with pytest.raises(ValueError):
        run(Namespace(output=output, browser_snapshot=tmp_path, refresh=False))
    assert output.read_text(encoding="utf-8") == original


def test_large_dictionary_sources_are_indexed_once(tmp_path, monkeypatch):
    import umaocr.dictionary as dictionary

    builtin = tmp_path / "terms.json"
    entries = [
        {
            "ja": f"用語{index}",
            "zh": f"术语{index}",
            "category": "测试术语",
            "sources": [{"review": f"来源{index}"}],
        }
        for index in range(2000)
    ]
    builtin.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    calls = []
    original = dictionary.normalize

    def counted(value):
        calls.append(value)
        return original(value)

    monkeypatch.setattr(dictionary, "normalize", counted)
    listing = DictionaryStore(tmp_path, builtin).listing("terms")
    assert len(listing["rows"]) == 2000
    assert len(calls) == 2000
    assert all(
        row["source"] == [{"review": row["ja"].replace("用語", "来源")}]
        for row in listing["rows"]
    )


def extra_page(title, headers, rows):
    html = (
        '<table class="wikitable"><tr>'
        + "".join(f"<th>{h}</th>" for h in headers)
        + "</tr>"
    )
    html += (
        "".join(
            "<tr>" + "".join(f"<td>{c}</td>" for c in row) + "</tr>" for row in rows
        )
        + "</table>"
    )
    return {
        "parse": {"title": title, "revid": 13, "text": {"*": html}},
        "captured_at": "2026-10-16T04:00:00Z",
    }


def test_extra_sources_names_only_and_explicit_same_name():
    material = extra_page(
        "材料",
        ["图标", "日文名", "中文名"],
        [
            ["", "虹の解放結晶", "彩虹開放結晶"],
            ["", "女神像", "女神像"],
        ],
    )
    status = extra_page(
        "育成状态",
        ["名称", "名称中文", "描述", "描述中文"],
        [
            ["夜ふかし気味", "時常熬夜", "ARTICLE BODY", "不会导入的说明"],
        ],
    )
    for title, data in (("材料", material), ("育成状态", status)):
        saved = compact(data)
        assert "ARTICLE BODY" not in json.dumps(saved)
        entries, skipped, _ = catalogue_entries(saved, title)
        assert not skipped
        assert all(
            e["match"] == ("substring" if len(e["ja"]) >= 4 else "exact")
            for e in entries
        )
    entries, _, _ = catalogue_entries(material, "材料")
    assert entries[0]["zh"] == "彩虹开放结晶"
    assert entries[0]["sources"][0]["original_zh"] == "彩虹開放結晶"
    assert entries[1]["zh"] == "女神像"


def test_factor_prefers_simplified_and_falls_back_to_traditional_without_descriptions():
    factor = extra_page(
        "因子一览",
        ["", "ID", "繁中名", "简中名", "效果中文"],
        [
            ["因子:スピード", "101", "速力", "速度", "速度提升的因子"],
            ["因子:無人島シナリオ", "201", "無人島劇本", "", "耐力和智力"],
            ["因子1:展開窺い", "301", "觀察情勢", "窥视展开", "技能Hint"],
            ["因子:未翻訳", "401", "（未實裝）", "", ""],
        ],
    )
    entries, skipped, count = catalogue_entries(compact(factor), "因子一览")
    assert count == 4 and len(skipped) == 1
    assert [(e["ja"], e["zh"]) for e in entries] == [
        ("スピード", "速度"),
        ("無人島シナリオ", "无人岛剧本"),
        ("展開窺い", "窥视展开"),
    ]
    assert all(e["match"] == "exact" for e in entries)
    assert entries[1]["sources"][0]["name_column"] == "繁中名／繁译名"


def test_new_factor_variant_never_removes_primary_skill_mapping():
    data = catalogues()
    data["因子一览"] = extra_page(
        "因子一览",
        ["", "ID", "繁中名", "简中名"],
        [
            ["因子:末脚", "101", "尾段加速", "末脚冲刺"],
        ],
    )
    glossary, report = {"entries": []}, {"skipped": [], "conflicts": []}
    extend_catalogues(glossary, report, data)
    assert parse_entries(glossary)["末脚"].zh == "末段加速"
    assert report["conflicts"][0]["resolution"] == "keep reviewed baseline"


def test_skill_traditional_column_is_retained_and_used_when_simplified_is_missing():
    data = extra_page(
        "技能速查表",
        ["图标", "技能名", "简译名", "繁译名"],
        [
            ["", "風花疾走", "", "風花疾馳"],
        ],
    )
    data["parse"]["text"]["*"] = data["parse"]["text"]["*"].replace(
        'class="wikitable"', 'id="CardSelectTr"'
    )
    entries, skipped, _ = catalogue_entries(compact(data), "技能速查表")
    assert not skipped and entries[0]["zh"] == "风花疾驰"
    assert entries[0]["ja"] == "風花疾走"


def test_conversion_preserves_primary_wording_and_symbols():
    assert choose_chinese("右回り◎", "顺时针◎", "右回轉◎")[0] == "顺时针◎"
    assert choose_chinese("右回り◎", "", "右回轉◎")[0] == "右回转◎"


def test_multiple_matching_tables_and_invalid_factor_ids_fail_closed():
    material = extra_page(
        "材料", ["图标", "日文名", "中文名"], [["", "マニー", "金币"]]
    )
    material["parse"]["text"]["*"] *= 2
    with pytest.raises(ValueError, match="保留原词典"):
        compact(material)
    factor = extra_page(
        "因子一览",
        ["", "ID", "繁中名", "简中名"],
        [["因子:スピード", "unknown", "", "速度"]],
    )
    with pytest.raises(ValueError, match="保留原词典"):
        catalogue_entries(factor, "因子一览")


def test_nested_tables_comments_entities_and_inline_names_preserve_name_boundaries():
    data = page("赛马娘图鉴", [[
        '<img alt="Chr icon 1001 100101 01.png"><table><tr><td>忽略嵌套图片<img alt="wrong"></td></tr></table>',
        '<span>【衣装】</span><br/><b>スペシャル</b>ウィーク<!-- ignore --><br>特&#21035;周',
    ]])
    rows = compact_table(data["parse"]["text"]["*"], "赛马娘图鉴")
    assert rows[1][0] == {"text": "", "images": ["Chr icon 1001 100101 01.png"]}
    assert rows[1][1]["text"] == "【衣装】\nスペシャルウィーク\n特别周"
    entries, skipped, count = catalogue_entries(compact(data), "赛马娘图鉴")
    assert count == 1 and not skipped
    assert (entries[0]["ja"], entries[0]["zh"], entries[0]["role_id"]) == ("スペシャルウィーク", "特别周", "1001")


def test_extra_catalogue_ignores_all_nested_tables_before_removing_them():
    data = extra_page("材料", ["图标", "日文名", "中文名"], [[
        '<table><tr><td>忽略<table><tr><td>内部</td></tr></table></td></tr></table>',
        "マニー", "金币",
    ]])
    entries, skipped, count = catalogue_entries(compact(data), "材料")
    assert count == 1 and not skipped
    assert (entries[0]["ja"], entries[0]["zh"]) == ("マニー", "金币")


@pytest.mark.parametrize("suffix", ["", "<!-- </table> -->", '<script>"</table>"</script>'])
def test_parser_repair_cannot_accept_truncated_table_after_complete_rows(suffix):
    html = page("技能速查表", [["", "末脚", "末段加速"]])["parse"]["text"]["*"]
    with pytest.raises(ValueError, match="保留原词典"):
        compact_table(html.removesuffix("</table>") + suffix, "技能速查表")


@pytest.mark.parametrize("missing", ["</tr>", "</td>", "</td></tr>"])
def test_repaired_partial_last_row_cannot_replace_complete_dictionary(missing):
    html = page("技能速查表", [["", "末脚", "末段加速"]])["parse"]["text"]["*"]
    head, end = html.rsplit(missing, 1)
    with pytest.raises(ValueError, match="保留原词典"):
        compact_table(head + end, "技能速查表")


def test_table_identification_accepts_single_quotes_and_tbody():
    html = page("技能速查表", [["", "末脚", "末段加速"]])["parse"]["text"]["*"]
    html = html.replace('id="CardSelectTr"', "id='CardSelectTr'").replace("<tr>", "<tbody><tr>", 1)
    html = html.replace("</table>", "</tbody></table>")
    result = compact({"parse": {"title": "技能速查表", "revid": 12, "text": {"*": html}}})
    assert result["parse"]["name_table"][1][1]["text"] == "末脚"


def test_react_batch_attributes_use_html_parser_and_reject_ambiguous_totals():
    html = "<div data-total='2' class='batch' id='jn-json-batches'></div>"
    data = {"parse": {"title": "技能速查表", "revid": 12, "text": {"*": html}}}
    assert compact(data)["parse"]["skill_total"] == 2
    data["parse"]["text"]["*"] *= 2
    with pytest.raises(ValueError, match="完整技能数量"):
        compact(data)


def test_skill_names_keep_inline_fragments_entities_and_br_spacing():
    api = SkillApi([batch([("<b>コール</b>&amp;レスポンス", "打<b>call</b>&amp;互动<br>提升")])])
    result = skill_names(api, {"parse": {"title": "技能速查表", "revid": 12, "skill_total": 1}})
    rows = result["parse"]["name_table"]
    assert rows[1][1]["text"] == "コール&レスポンス"
    assert rows[1][2]["text"] == "打call&互动 提升"
