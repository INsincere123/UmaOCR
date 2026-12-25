import json
import shutil
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from umaocr.core import ROOT, Region, TextLine, load_settings, save_settings
from umaocr.engine import Engine
from umaocr.tracking import (
    WindowSnapshot,
    WindowsProvider,
    absolute_region,
    logical_rect,
    relative_region,
    resolve_region,
    validate_relative,
)


@pytest.mark.parametrize("requested", [None, "UmamusumePrettyDerby_Jpn.exe", "UMAMUSUMEPRETTYDERBY.EXE"])
def test_discovery_accepts_both_steam_names_and_keeps_largest_main_window(monkeypatch, requested):
    processes = {1: "UmamusumePrettyDerby_Jpn.exe", 2: "umamusumeprettyderby.EXE",
                 3: "UmamusumePrettyDerby.exe.backup", 4: "OtherGame.exe", 5: None}
    monkeypatch.setattr("umaocr.tracking.psutil.process_iter", lambda attrs: [
        SimpleNamespace(pid=pid, info={"name": name}) for pid, name in processes.items()])
    owners = {10: 1, 11: 1, 20: 2, 21: 2, 30: 3, 40: 4, 50: 5}

    def enum_windows(callback, data):
        for hwnd in owners:
            callback(hwnd, data)
        return True

    provider = WindowsProvider.__new__(WindowsProvider)
    provider.process = SimpleNamespace(GetWindowThreadProcessId=lambda hwnd: (1, owners[hwnd]))
    provider.gui = SimpleNamespace(
        GetWindow=lambda hwnd, command: 1 if hwnd == 21 else 0,
        EnumWindows=enum_windows)
    provider.snapshot = lambda hwnd, pid: snapshot(
        hwnd=hwnd, pid=pid, client=(0, 0, 1200 if hwnd == 11 else 800, 600))
    found = provider.discover() if requested is None else provider.discover(requested)
    assert [(value.pid, value.hwnd) for value in found] == [(1, 11), (2, 20)]


@pytest.mark.parametrize("process_name", ["UmamusumePrettyDerby_Jpn.exe", "UmamusumePrettyDerby.exe", "UMAMUSUMEPRETTYDERBY.EXE"])
def test_both_process_settings_roundtrip_without_resetting_roi(tmp_path, process_name):
    (tmp_path / "config").mkdir()
    shutil.copyfile(ROOT / "config/development.yaml", tmp_path / "config/development.yaml")
    config = load_settings(tmp_path)
    config["window_binding"].update(process_name=process_name, relative_roi=[0.1, 0.2, 0.9, 0.9])
    save_settings(config, tmp_path)
    restored = load_settings(tmp_path)
    assert restored["window_binding"]["process_name"] == process_name
    assert restored["window_binding"]["relative_roi"] == [0.1, 0.2, 0.9, 0.9]
    config["window_binding"]["process_name"] = "OtherGame.exe"
    save_settings(config, tmp_path)
    with pytest.raises(ValueError, match="绑定配置"):
        load_settings(tmp_path)


def snapshot(**values):
    return replace(
        WindowSnapshot(
            100, 123, "game", (100, 100, 900, 700), "one", (0, 0, 1920, 1080), 96, True
        ),
        **values,
    )


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries":{}}', encoding="utf-8")
    instance = Engine(load_settings(), lambda event: None, root=tmp_path)
    instance.online = True
    yield instance
    instance.shutdown()


def test_relative_migration_and_move_preserve_native_roi():
    old = snapshot()
    region = Region("one", old.monitor, (180, 220, 820, 640))
    relative = relative_region(region, old.client)
    assert relative == (0.1, 0.2, 0.9, 0.9)
    new = resolve_region(relative, (200, 200, 1000, 800), {"one": old.monitor})
    assert absolute_region(new) == (280, 320, 920, 740)


def test_roi_resize_cross_screen_and_negative_coordinates():
    monitors = {"left": (-1920, 0, 0, 1080), "right": (0, 0, 3840, 2160)}
    region = resolve_region((0.1, 0.2, 0.9, 0.9), (-1800, 100, -800, 900), monitors)
    assert region.screen == "left" and absolute_region(region) == (
        -1700,
        260,
        -900,
        820,
    )
    assert logical_rect(
        (-1800, 150, -900, 750), monitors["left"], (-1280, 0, 1280, 720)
    ) == (-1200, 100, 600, 400)
    with pytest.raises(ValueError, match="跨越"):
        resolve_region((0, 0, 1, 1), (-500, 100, 500, 800), monitors)
    with pytest.raises(ValueError, match="跨越"):
        resolve_region((0, 0, 1, 1), (3500, 0, 4500, 600), monitors)


@pytest.mark.parametrize(
    "values", [(0, 0, 1, float("nan")), (0, 0, 2, 1), (True, 0, 1, 1), (0, 0, 0, 1)]
)
def test_invalid_relative_region_is_rejected(values):
    with pytest.raises(ValueError):
        validate_relative(values)


def test_old_region_outside_client_requires_reselection():
    with pytest.raises(ValueError, match="重新框选"):
        relative_region(
            Region("one", (0, 0, 1920, 1080), (10, 10, 400, 300)), snapshot().client
        )


def accept(engine, capture_version=None):
    return engine.accept_ocr(
        engine.session,
        [TextLine("本文です", 1, (10, 10, 200, 50))],
        time.monotonic(),
        1,
        capture_version=capture_version,
    )


def test_pure_move_preserves_rows_jobs_ignored_boxes_and_inflight_result(engine):
    old = snapshot()
    region = resolve_region((0, 0, 1, 1), old.client, {"one": old.monitor})
    engine.follow_window(
        region, old, layout_changed=True, ignored_regions=[(300, 300, 400, 400)]
    )
    engine.running = True
    accept(engine)
    row, session = engine.rows[0], engine.session
    job = engine.jobs.pop(row["key"])
    engine.inflight.add(row["key"])
    new = replace(old, client=(200, 100, 1000, 700))
    engine.follow_window(
        resolve_region((0, 0, 1, 1), new.client, {"one": old.monitor}), new
    )
    assert engine.session == session and engine.rows[0] is row
    assert engine.manual_boxes == [(300, 300, 400, 400)]
    assert row["key"] in engine.inflight
    engine.complete_translation(
        row["key"],
        job.text,
        result="这是正文",
        context=job.context,
        request_session=job.session,
        policy_generation=job.policy_generation,
        page_generation=job.page_generation,
    )
    assert row["translated"] == "这是正文"


def test_resize_invalidates_old_geometry_results_but_keeps_text_cache(engine):
    old = snapshot()
    region = resolve_region((0, 0, 1, 1), old.client, {"one": old.monitor})
    engine.follow_window(region, old, layout_changed=True)
    accept(engine)
    row = engine.rows[0]
    engine.cache.store(row["key"], row["text"], "正文", context=engine._translation_context(row["text"]))
    session, version = engine.session, engine.capture_version
    new = replace(old, client=(100, 100, 1100, 800), dpi=144)
    engine.follow_window(
        resolve_region((0, 0, 1, 1), new.client, {"one": old.monitor}),
        new,
        layout_changed=True,
    )
    assert not engine.rows and not engine.manual_boxes
    assert not engine.accept_ocr(
        session,
        [TextLine("旧文本", 1, (10, 10, 100, 40))],
        0,
        1,
        capture_version=version,
    )
    accept(engine, engine.capture_version)
    assert engine.rows[0]["translated"] == "正文"


def test_suspension_hides_until_revalidation_and_does_not_override_manual_pause(engine):
    old = snapshot()
    region = resolve_region((0, 0, 1, 1), old.client, {"one": old.monitor})
    engine.follow_window(region, old, layout_changed=True)
    engine.set_running(True)
    accept(engine)
    row = engine.rows[0]
    engine.suspend_capture(True)
    assert engine.running and not engine.display_ready
    engine.offer_frame(engine.session, np.zeros((600, 800, 3), np.uint8), 1)
    assert engine.frames.empty()
    engine.suspend_capture(False)
    assert engine.force and not engine.display_ready
    accept(engine, engine.capture_version)
    assert engine.display_ready and engine.rows[0] is row
    engine.suspend_capture(True)
    engine.set_running(False)
    engine.suspend_capture(False)
    assert not engine.running and not engine.force


def test_old_ocr_after_move_is_rejected_and_replacement_scan_is_forced(engine):
    old = snapshot()
    region = resolve_region((0, 0, 1, 1), old.client, {"one": old.monitor})
    engine.follow_window(region, old, layout_changed=True)
    engine.running = True
    engine.force = True
    engine.offer_frame(engine.session, np.zeros((600, 800, 3), np.uint8), 0)
    pending = engine.frames.get_nowait()
    engine.ocr_busy = True
    new = replace(old, client=(200, 100, 1000, 700))
    engine.follow_window(
        resolve_region((0, 0, 1, 1), new.client, {"one": old.monitor}), new
    )
    assert engine.force
    assert not accept(engine, pending.capture_version)
    engine.offer_frame(engine.session, np.zeros((600, 800, 3), np.uint8), 1)
    assert engine.frames.get_nowait().capture_version == engine.capture_version


def test_window_sampler_rejects_motion_or_occlusion_before_capture(engine):
    old = snapshot()
    engine.window_sampler = lambda hwnd, pid: old
    assert engine.window_matches(old)
    for changed in (
        replace(old, minimized=True),
        replace(old, visible=False),
        replace(old, client=(101, 100, 901, 700)),
        replace(old, hwnd=101),
    ):
        engine.window_sampler = lambda hwnd, pid, current=changed: current
        assert not engine.window_matches(old)
    engine.window_sampler = lambda hwnd, pid: replace(old, foreground=False)
    assert engine.window_matches(old)


def test_binding_and_modes_roundtrip_without_transient_handles(engine):
    shutil.copyfile(
        ROOT / "config/development.yaml", engine.root / "config/development.yaml"
    )
    engine.config["window_binding"]["relative_roi"] = [0.1, 0.2, 0.9, 0.9]
    engine.config["ui"].update(display_mode="fixed", original_opacity=76)
    save_settings(engine.config, engine.root)
    restored = load_settings(engine.root)
    assert restored["window_binding"]["relative_roi"] == [0.1, 0.2, 0.9, 0.9]
    assert (
        restored["ui"]["display_mode"] == "fixed"
        and restored["ui"]["original_opacity"] == 76
    )
    saved = json.loads(
        (engine.root / "data/user-settings.json").read_text(encoding="utf-8")
    )
    assert not {"hwnd", "pid"}.intersection(saved["window_binding"])


def test_capture_worker_reuses_backend_on_move_and_drops_frame_moved_during_grab(
    engine,
):
    entered, release = threading.Event(), threading.Event()
    captures, closes, updates = [], [], []
    old = snapshot()
    region = resolve_region((0, 0, 1, 1), old.client, {"one": old.monitor})

    class Capture:
        def __init__(self, region):
            captures.append(region)
            self.region = region

        def update_region(self, region):
            updates.append(region)
            self.region = region

        def grab(self):
            if not entered.is_set():
                entered.set()
                assert release.wait(2)
            return np.zeros((600, 800, 3), np.uint8)

        def close(self):
            closes.append(True)

    engine.capture_factory = Capture
    engine.ocr_ready = True
    engine.follow_window(region, old, layout_changed=True)
    engine.running = engine.force = True
    worker = threading.Thread(target=engine._capture_loop, daemon=True)
    engine.threads.append(worker)
    worker.start()
    try:
        assert entered.wait(2)
        new = replace(old, client=(200, 100, 1000, 700))
        engine.follow_window(
            resolve_region((0, 0, 1, 1), new.client, {"one": old.monitor}), new
        )
        release.set()
        request = engine.frames.get(timeout=2)
        assert (
            request.geometry == new
            and request.capture_version == engine.capture_version
        )
        assert len(captures) == 1 and len(updates) == 1 and not closes
        engine.follow_window(None, None, suspended=True)
        deadline = time.monotonic() + 2
        while not closes and time.monotonic() < deadline:
            time.sleep(0.01)
        assert len(closes) == 1
    finally:
        release.set()
        engine.shutdown()
    assert len(closes) == 1
