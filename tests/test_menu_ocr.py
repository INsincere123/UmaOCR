import numpy as np

from umaocr.core import TextLine
from umaocr.grouping import group_lines
from umaocr.menu_ocr import refine_menu


def menu():
    return [
        TextLine(text, 0.99, (10, y, 120, y + 30))
        for y, text in zip(
            (10, 70, 130, 190), ("メニュー", "フレンド", "オプション", "フォト")
        )
    ]


def test_menu_separates_adjacent_buttons_and_badges():
    lines = menu() + [
        TextLine("トレーニンク", 0.94, (204, 497, 362, 532)),
        TextLine("パス", 0.99, (259, 525, 320, 559)),
        TextLine("育成プラン", 0.99, (218, 585, 360, 619)),
        TextLine("シート", 0.95, (246, 615, 332, 648)),
        TextLine("ウマ娘", 0.99, (90, 672, 155, 702)),
        TextLine("NEW", 0.99, (115, 701, 185, 729)),
    ]
    frame = np.zeros((800, 400, 3), np.uint8)
    items = group_lines(refine_menu(lines, frame, None))
    assert [item.text for item in items[4:]] == [
        "トレーニング\nパス",
        "育成プラン\nシート",
        "ウマ娘",
    ]
    ordinary = lines[1:]
    assert refine_menu(ordinary, frame, None) is ordinary


def test_menu_recovers_only_confirmed_pixels_and_skips_clipped_button():
    lines = menu() + [
        TextLine("アビリテ", 0.95, (530, 520, 647, 558)),
        TextLine("ヘルプ", 0.99, (557, 1116, 643, 1140)),
    ]
    frame = np.zeros((1156, 768, 3), np.uint8)
    result = refine_menu(
        lines, frame, lambda crops: [("アビリティ", 0.98), ("トレーナー", 0.99)]
    )
    assert group_lines(result)[-1].text == "トレーナー\nアビリティ"
    failed = refine_menu(
        lines, frame, lambda crops: [("アビリティ", 0.4), ("別の行", 0.99)]
    )
    assert failed == lines[:-1]


def test_panel_restores_menu_coordinates_and_reads_navigation():
    from umaocr.menu_ocr import read_panel, wide_menu_bounds

    frame = np.zeros((1150, 2052, 3), np.uint8)
    frame = frame[:, 1026:]
    frame[14:70, 86:768] = (20, 210, 130)
    assert wide_menu_bounds(frame) is None
    frame[97:119, 114:722] = (20, 210, 130)
    assert wide_menu_bounds(frame) == (43, 811)

    def read(crop):
        assert crop.shape[1] == 768
        return menu() + [TextLine("NEW.", 0.99, (10, 220, 80, 245))]

    labels = [
        "ジューク",
        "ボックス",
        "因子",
        "ログ",
        "編成情報",
        "ローテーション",
        "アイテム",
        "リグエスト",
        "メニュー",
    ]

    def recognize(crops):
        if len(crops) == 1:
            return [("リクエスト", 0.95)]
        return [(label, 0.99) for label in labels]

    lines = read_panel(frame, read, recognize)
    assert [line.box[0] for line in lines if line.menu_panel and line.box[0] < 811] == [
        53
    ] * 4
    items = group_lines(lines)
    assert len(items) == 11
    assert {"ジューク\nボックス", "アイテム\nリクエスト"} <= {
        item.text for item in items
    }


def test_landscape_rejects_false_title_and_uses_whole_frame():
    from umaocr.menu_ocr import read_panel

    frame = np.zeros((575, 1026, 3), np.uint8)
    frame[7:35, 556:897] = (20, 210, 130)
    frame[48:60, 570:874] = (20, 210, 130)
    calls = []

    def read(crop):
        calls.append(crop.shape[1])
        return []

    assert read_panel(frame, read, None) == []
    assert calls == [383, 1026]


def test_only_verified_menu_matches_skip_motion_probe(tmp_path):
    from umaocr.core import FrameRequest, load_settings
    from umaocr.engine import Engine

    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text(
        '{"entries":{"フォト":"照片"}}', encoding="utf-8"
    )
    engine = Engine(load_settings(), lambda event: None, root=tmp_path)
    try:
        lines = [
            TextLine(text, score, (10, y, 100, y + 25), menu_panel=panel)
            for y, text, score, panel in [
                (10, "フォト", 0.99, True),
                (70, "フォト", 0.99, False),
                (130, "フォト", 0.7, True),
                (190, "未登録", 0.99, True),
            ]
        ]
        request = FrameRequest(
            engine.session,
            np.zeros((250, 150, 3), np.uint8),
            1,
            reason="probe",
            sampled_at=1,
        )
        items = engine._confirmed_items(group_lines(lines), request)
        assert [item.box for item in items] == [lines[0].box]
    finally:
        engine.shutdown()
