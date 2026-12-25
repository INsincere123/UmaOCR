"""UI-side window tracking, kept separate from OCR and translation state."""

import time
from dataclasses import asdict

from .core import Region
from .tracking import WindowsProvider, relative_region, resolve_region


class WindowBinding:
    def __init__(self, panel, provider=None):
        self.panel = panel
        self.provider = provider or WindowsProvider()
        panel.engine.window_sampler = self.provider.snapshot
        self.current = None
        self.selected_pid = None
        self.blocked_pids = set()
        self.needs_selection = False
        self.last_discovery = float("-inf")
        self.candidates = []
        self.last_label = None

    @property
    def settings(self):
        return self.panel.config["window_binding"]

    @property
    def enabled(self):
        return self.settings["enabled"]

    def label(self, text):
        if text != self.last_label:
            self.last_label = text
            self.panel.binding_label.setText(text)

    def bind(self):
        self.settings["enabled"] = True
        self.selected_pid = self.panel.game_windows.currentData()
        self.blocked_pids.clear()
        self.current = None
        self.last_discovery = float("-inf")
        self.poll()
        self.panel.persist()

    def unbind(self):
        was_bound = self.enabled
        self.settings["enabled"] = False
        self.current = None
        engine = self.panel.engine
        engine.follow_window(engine.region, None, suspended=False)
        if engine.region:
            if was_bound:
                self.settings["screen_divider_ratio"] = self.settings.get("divider_ratio")
            self.panel.config["region"] = asdict(engine.region)
        self.label("屏幕区域模式 · 不跟随游戏窗口")
        self.panel.persist()

    def discover(self):
        self.candidates = self.provider.discover(self.settings["process_name"])
        combo = self.panel.game_windows
        combo.blockSignals(True)
        combo.clear()
        combo.addItem("选择游戏实例", None)
        for value in self.candidates:
            combo.addItem(f"{value.title or '赛马娘'} · PID {value.pid}", value.pid)
        if self.selected_pid is not None:
            combo.setCurrentIndex(max(0, combo.findData(self.selected_pid)))
        elif len(self.candidates) == 1:
            combo.setCurrentIndex(1)
        combo.blockSignals(False)
        candidates = [
            v
            for v in self.candidates
            if (self.selected_pid is not None and v.pid == self.selected_pid)
            or (self.selected_pid is None and v.pid not in self.blocked_pids)
        ]
        if len(candidates) == 1:
            return candidates[0]
        return None

    def set_roi(self, region, divider_ratio=None):
        if self.current is None:
            raise ValueError("请等待游戏主窗口出现后重新框选")
        actual = self.provider.snapshot(self.current.hwnd, self.current.pid)
        if (
            actual is None
            or actual.client != self.current.client
            or actual.dpi != self.current.dpi
        ):
            raise ValueError("框选期间游戏窗口已变化，请重新框选")
        self.settings["relative_roi"] = list(relative_region(region, actual.client))
        self.settings["divider_ratio"] = divider_ratio
        self.needs_selection = False
        self.panel.config["region"] = asdict(region)
        self.panel.engine.set_region(region)
        self.current = actual
        self.panel.persist()
        self.poll()

    def poll(self):
        panel, engine = self.panel, self.panel.engine
        if not self.enabled or panel.closing:
            return
        if panel.selecting:
            engine.suspend_capture(True)
            return
        previous = self.current
        # Qt can recreate HWNDs when lock/style flags change. Refresh the exact
        # visible app handles; unrelated windows in our process stay excluded.
        if hasattr(self.provider, "set_companion_windows"):
            handles = [
                int(widget.winId())
                for name in ("subtitle", "original", "settings_dialog", "dictionary_dialog", "correction_dialog")
                if (widget := getattr(panel, name, None)) is not None
                and widget.isVisible()
            ]
            if panel.isVisible():
                handles.append(int(panel.winId()))
            self.provider.set_companion_windows(
                handles, previous.pid if previous else self.selected_pid
            )
        try:
            snapshot = (
                self.provider.snapshot(previous.hwnd, previous.pid)
                if previous
                else None
            )
            if snapshot is None or not snapshot.visible:
                if time.monotonic() - self.last_discovery >= 1:
                    self.last_discovery = time.monotonic()
                    found = self.discover()
                    if found:
                        snapshot = found
            if snapshot is None:
                self.current = None
                # Do not silently jump to a different already-running instance.
                if previous:
                    self.blocked_pids.update(
                        v.pid for v in self.candidates if v.pid != previous.pid
                    )
                    self.selected_pid = None
                engine.follow_window(None, None, suspended=True)
                self.label(
                    "等待游戏主窗口"
                    if len(self.candidates) < 2
                    else "发现多个游戏实例，请选择后绑定"
                )
                return
            self.current = snapshot
            self.selected_pid = snapshot.pid
            if snapshot.minimized or not snapshot.visible:
                engine.follow_window(engine.region, snapshot, suspended=True)
                self.label("游戏最小化或不可见，已暂挂")
                return
            relative = self.settings["relative_roi"]
            if relative is None and not self.needs_selection:
                saved = panel.config.get("region")
                try:
                    relative = (
                        relative_region(
                            Region(
                                saved["screen"],
                                tuple(saved["monitor"]),
                                tuple(saved["crop"]),
                            ),
                            snapshot.client,
                        )
                        if saved
                        else (0.0, 0.0, 1.0, 1.0)
                    )
                    self.settings["relative_roi"] = list(relative)
                    panel.persist()
                except ValueError:
                    self.needs_selection = True
            if self.needs_selection:
                engine.follow_window(None, snapshot, suspended=True)
                self.label("已找到游戏，原区域不在客户区内，请重新框选")
                return
            try:
                region = resolve_region(
                    relative, snapshot.client, self.provider.monitors()
                )
            except ValueError as error:
                engine.follow_window(engine.region, snapshot, suspended=True)
                self.label(str(error))
                return
            layout_changed = (
                previous is None
                or previous.layout != snapshot.layout
                or engine.region is None
            )
            ignored = (
                panel.config.get("ignored_regions", [])
                if previous is None
                and panel.config.get("region")
                and region == engine.region
                else ()
            )
            # HWND capture remains valid while other desktop windows are in
            # front. Exclusion checks gate display, not capture/translation.
            suspended = False
            engine.follow_window(
                region,
                snapshot,
                suspended=suspended,
                layout_changed=layout_changed,
                ignored_regions=ignored,
            )
            if layout_changed:
                panel.original.hide()
                if previous is not None:
                    panel.set_status(
                        "游戏尺寸、DPI 或主窗口已变化，已清空忽略区域并重新校准"
                    )
                panel.config["region"] = asdict(region)
                panel.persist()
            left, top, right, bottom = region.crop
            panel.region_label.setText(
                f"{right - left} × {bottom - top} · 起点 ({left}, {top}) · DPI {snapshot.dpi}"
            )
            self.label(
                f"已绑定 PID {snapshot.pid} · "
                + (
                    "后台窗口捕获中 · 字幕已隐藏"
                    if not snapshot.foreground
                    else "覆盖层检查／安全暂挂"
                    if suspended
                    else "游戏窗口捕获中"
                )
            )
        except (OSError, ValueError, KeyError) as error:
            engine.suspend_capture(True)
            self.label(f"窗口跟随暂挂：{error}")
