from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest

from umaocr.binding import WindowBinding
from umaocr.core import Region, load_settings
from umaocr.engine import Engine
from umaocr.tracking import WindowSnapshot


class Combo:
    def __init__(self):
        self.items, self.index = [], 0

    def blockSignals(self, value):
        pass

    def clear(self):
        self.items = []

    def addItem(self, title, value):
        self.items.append(value)

    def findData(self, value):
        return self.items.index(value) if value in self.items else -1

    def setCurrentIndex(self, index):
        self.index = index

    def currentData(self):
        return self.items[self.index] if self.items else None


class Provider:
    def __init__(self):
        self.value = WindowSnapshot(
            10, 123, "game", (100, 100, 900, 700), "one", (0, 0, 1920, 1080), 96, True
        )
        self.values = [self.value]

    def snapshot(self, hwnd, pid):
        return self.value if self.value and self.value.hwnd == hwnd else None

    def discover(self, process):
        return self.values

    def monitors(self):
        return {"one": (0, 0, 1920, 1080)}


@pytest.fixture
def binding(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries":{}}', encoding="utf-8")
    config = load_settings()
    config["translation"]["mode"] = "umamusume"
    config["region"] = None
    config["window_binding"]["relative_roi"] = None
    engine = Engine(config, lambda event: None, root=tmp_path)
    panel = SimpleNamespace(
        config=config,
        engine=engine,
        game_windows=Combo(),
        binding_label=SimpleNamespace(setText=lambda value: None),
        region_label=SimpleNamespace(setText=lambda value: None),
        probe=SimpleNamespace(busy=False),
        original=SimpleNamespace(hide=lambda: None),
        overlay_blocked=False,
        closing=False,
        selecting=False,
        persist=lambda: None,
        set_status=lambda text: None,
    )
    tracker = WindowBinding(panel, Provider())
    yield tracker
    engine.shutdown()


def test_first_bind_uses_whole_client_and_follows_move_without_clearing_ignore(binding):
    binding.poll()
    engine = binding.panel.engine
    assert binding.settings["relative_roi"] == [0.0, 0.0, 1.0, 1.0]
    assert engine.region.crop == (100, 100, 900, 700)
    session = engine.session
    engine.set_ignored_regions([(20, 20, 60, 60)])
    session = engine.session
    binding.provider.value = replace(binding.current, client=(200, 100, 1000, 700))
    binding.poll()
    assert engine.session == session and engine.manual_boxes == [(20, 20, 60, 60)]
    assert engine.region.crop == (200, 100, 1000, 700)


def test_visible_management_handles_join_foreground_companions(binding):
    binding.poll()
    handles = []
    binding.provider.set_companion_windows = lambda values, pid: handles.append((values, pid))
    binding.panel.isVisible = lambda: True
    binding.panel.winId = lambda: 99
    binding.panel.original.isVisible = lambda: False
    binding.panel.dictionary_dialog = SimpleNamespace(isVisible=lambda: True, winId=lambda: 201)
    binding.panel.correction_dialog = SimpleNamespace(isVisible=lambda: True, winId=lambda: 202)
    binding.poll()
    assert handles[-1] == ([201, 202, 99], binding.current.pid)
    binding.panel.dictionary_dialog.isVisible = lambda: False
    binding.poll()
    assert handles[-1][0] == [202, 99]


def test_old_roi_migrates_and_outside_requires_reselection(binding):
    old = Region("one", (0, 0, 1920, 1080), (180, 220, 820, 640))
    binding.panel.config["region"] = asdict(old)
    binding.poll()
    assert binding.settings["relative_roi"] == [0.1, 0.2, 0.9, 0.9]
    binding.settings["relative_roi"] = None
    binding.current = None
    binding.selected_pid = None
    binding.last_discovery = float("-inf")
    binding.panel.config["region"] = asdict(
        Region("one", old.monitor, (0, 0, 800, 600))
    )
    binding.poll()
    assert binding.needs_selection and binding.panel.engine.suspended


def test_minimized_start_does_not_destroy_saved_roi_or_force_migration(binding):
    binding.provider.value = replace(
        binding.provider.value, minimized=True, client=(-32000, -32000, -31200, -31400)
    )
    binding.provider.values = [binding.provider.value]
    binding.poll()
    assert binding.settings["relative_roi"] is None and not binding.needs_selection
    assert binding.panel.engine.suspended


def test_multiple_instances_require_selection_and_bound_instance_is_not_replaced(
    binding,
):
    first = binding.provider.value
    second = replace(first, hwnd=20, pid=456)
    binding.provider.values = [first, second]
    binding.poll()
    assert binding.current is None and binding.panel.engine.suspended
    binding.panel.game_windows.setCurrentIndex(1)
    binding.bind()
    assert binding.current == first
    binding.provider.value = replace(first, foreground=False)
    binding.poll()
    assert binding.current.pid == first.pid and not binding.panel.engine.suspended


def test_close_rebuild_and_resize_reset_page_and_clear_ignored_regions(binding):
    binding.poll()
    engine = binding.panel.engine
    engine.running = True
    engine.set_ignored_regions([(20, 20, 60, 60)])
    session = engine.session
    binding.provider.value = replace(
        binding.current, hwnd=11, client=(100, 100, 1000, 800), dpi=144
    )
    binding.provider.values = [binding.provider.value]
    binding.last_discovery = float("-inf")
    binding.poll()
    assert engine.session > session and engine.running and not engine.manual_boxes
    binding.provider.value = None
    binding.provider.values = []
    binding.last_discovery = float("-inf")
    binding.poll()
    assert engine.region is None and engine.running and engine.suspended


def test_lost_selected_instance_never_automatically_switches_to_an_existing_other_game(
    binding,
):
    first = binding.provider.value
    second = replace(first, hwnd=20, pid=456)
    binding.provider.values = [first, second]
    binding.selected_pid = first.pid
    binding.poll()
    binding.provider.value = None
    binding.provider.values = [second]
    binding.last_discovery = float("-inf")
    binding.poll()
    binding.last_discovery = float("-inf")
    binding.poll()
    assert binding.current is None and binding.panel.engine.suspended
    # A newly launched process remains eligible for automatic reconnect.
    third = replace(first, hwnd=30, pid=789)
    binding.provider.value = third
    binding.provider.values = [second, third]
    binding.last_discovery = float("-inf")
    binding.poll()
    assert binding.current == third


def test_binding_registers_exact_visible_control_panel_and_subtitle_handles(binding):
    registered = []
    binding.provider.set_companion_windows = lambda handles, pid: registered.append(
        (handles, pid)
    )
    binding.panel.isVisible = lambda: True
    binding.panel.winId = lambda: 30
    binding.panel.subtitle = SimpleNamespace(isVisible=lambda: True, winId=lambda: 20)
    binding.panel.original.isVisible = lambda: False
    binding.poll()
    binding.poll()
    assert registered[-1] == ([20, 30], 123)


def test_settings_handle_registered_only_while_visible(binding):
    registered = []
    binding.provider.set_companion_windows = lambda handles, pid: registered.append((handles, pid))
    binding.panel.original.isVisible = lambda: False
    binding.panel.isVisible = lambda: False
    binding.panel.settings_dialog = SimpleNamespace(isVisible=lambda: True, winId=lambda: 40)
    binding.poll()
    binding.poll()
    assert 40 in registered[-1][0] and registered[-1][1] == 123
    binding.panel.settings_dialog.isVisible = lambda: False
    binding.poll()
    assert 40 not in registered[-1][0]


def test_background_exclusion_checks_do_not_suspend_hwnd_capture(binding):
    binding.poll()
    engine = binding.panel.engine
    session, version = engine.session, engine.capture_version
    binding.panel.overlay_blocked = binding.panel.probe.busy = True
    binding.provider.value = replace(binding.current, foreground=False)
    binding.poll()
    assert not engine.suspended
    assert engine.session == session and engine.capture_version == version
    binding.provider.value = replace(binding.current, minimized=True)
    binding.poll()
    assert engine.suspended and not engine.display_ready


def test_confirmed_divider_survives_reload_resize_and_portrait(binding, tmp_path):
    import shutil

    import numpy as np

    from umaocr.core import ROOT, save_settings

    binding.poll()
    engine = binding.panel.engine
    binding.set_roi(engine.region, 0.42)
    shutil.copy(ROOT / "config/development.yaml", tmp_path / "config")
    save_settings(engine.config, tmp_path)
    restored = load_settings(tmp_path)
    assert restored["window_binding"]["divider_ratio"] == 0.42
    for width, height, expected in [(800, 600, 336), (1000, 600, 420),
                                    (600, 800, None), (800, 600, 336)]:
        binding.provider.value = replace(binding.current, client=(100, 100, width + 100, height + 100))
        binding.poll()
        for value in (0, 255):
            engine.offer_frame(engine.session, np.full((height, width, 3), value, np.uint8), value+1)
            assert engine.divider == expected
