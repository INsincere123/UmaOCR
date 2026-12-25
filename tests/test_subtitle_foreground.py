import os
from types import SimpleNamespace

from umaocr.tracking import WindowsProvider


def provider():
    state = SimpleNamespace(
        hwnd=10,
        owners={10: 100, 20: os.getpid(), 30: os.getpid(), 40: 200},
        visible={10, 20, 30, 40},
    )

    instance = WindowsProvider.__new__(WindowsProvider)
    instance.process = SimpleNamespace(
        GetWindowThreadProcessId=lambda hwnd: (1, state.owners.get(hwnd, 0)),
    )
    instance.gui = SimpleNamespace(
        GetForegroundWindow=lambda: state.hwnd,
        IsWindowVisible=lambda hwnd: hwnd in state.visible,
    )
    instance.companion_windows = frozenset()
    instance.companion_pid = None
    return instance, state


def test_only_registered_visible_app_windows_retain_bound_game_foreground():
    instance, state = provider()
    instance.set_companion_windows([20, 40], 100)
    assert instance.companion_windows == {20}
    assert instance.is_foreground(100)
    state.hwnd = 20
    assert instance.is_foreground(100)
    assert not instance.is_foreground(101)  # another game instance
    state.hwnd = 30  # unregistered window in the same Python process
    assert not instance.is_foreground(100)


def test_registered_control_panel_keeps_game_active_but_external_apps_do_not():
    instance, state = provider()
    instance.set_companion_windows([20, 30], 100)
    state.hwnd = 30
    assert instance.is_foreground(100)
    state.hwnd = 40  # unrelated app
    assert not instance.is_foreground(100)
    state.hwnd = 20
    state.visible.remove(20)
    assert not instance.is_foreground(100)


def test_recreated_subtitle_handle_replaces_old_allowlist():
    instance, state = provider()
    instance.set_companion_windows([20], 100)
    instance.set_companion_windows([30], 100)
    state.hwnd = 20
    assert not instance.is_foreground(100)
    state.hwnd = 30
    assert instance.is_foreground(100)
