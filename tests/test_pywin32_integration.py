"""Native migration contracts; only own test windows/processes and dummy secrets."""

import _winapi
import ctypes
import json
import msvcrt
import os
import sys
import time
from ctypes import wintypes
from types import SimpleNamespace

import psutil
import pytest
import pywintypes
import win32api
import win32con
import win32gui
import win32job

from umaocr import api_translation, capture, service, windows
from umaocr.api_translation import protect
from umaocr.service import OwnedProcess
from umaocr.tracking import WindowsProvider


def native_dpapi(data, decrypt=False):
    """Original raw Windows blob format, independent of the pywin32 adapter."""
    class Blob(ctypes.Structure):
        _fields_ = [("size", wintypes.DWORD), ("data", ctypes.POINTER(ctypes.c_ubyte))]

    buffer = ctypes.create_string_buffer(data)
    source = Blob(len(data), ctypes.cast(buffer, ctypes.POINTER(ctypes.c_ubyte)))
    target = Blob()
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    function = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    function.argtypes = [ctypes.POINTER(Blob), ctypes.c_void_p, ctypes.c_void_p,
                         ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(Blob)]
    function.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p
    assert function(ctypes.byref(source), None, None, None, None, 1, ctypes.byref(target))
    try:
        return ctypes.string_at(target.data, target.size)
    finally:
        kernel.LocalFree(target.data)


def test_existing_dpapi_blob_and_new_blob_are_bidirectionally_compatible():
    plaintext = "dummy-迁移密钥".encode()
    assert protect(native_dpapi(plaintext), decrypt=True) == plaintext
    assert native_dpapi(protect(plaintext), decrypt=True) == plaintext


@pytest.mark.parametrize("decrypt", [False, True])
def test_native_dpapi_failure_never_exposes_library_input_or_message(monkeypatch, decrypt):
    def fail(*args):
        raise pywintypes.error(13, "Crypt", "dummy-private-error-body")

    name = "CryptUnprotectData" if decrypt else "CryptProtectData"
    monkeypatch.setattr(api_translation.win32crypt, name, fail)
    with pytest.raises(ValueError, match="API 密钥") as error:
        protect(b"dummy-private-input", decrypt=decrypt)
    assert "dummy-private" not in str(error.value)
    assert error.value.__suppress_context__


def wait_for(predicate):
    deadline = time.monotonic() + 5
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert predicate()


def test_owned_child_is_assigned_before_running_and_preserves_spawn_contract(tmp_path, monkeypatch):
    created, assigned = [], []
    create = _winapi.CreateProcess
    assign = win32job.AssignProcessToJobObject
    resume = service.win32process.ResumeThread
    marker = tmp_path / "child-result.json"

    def creating(*args):
        startup = args[-1]
        assert startup.lpAttributeList == {"handle_list": [startup.hStdOutput]}
        assert startup.hStdError == startup.hStdOutput
        assert args[5] & win32con.CREATE_SUSPENDED
        assert args[5] & service.subprocess.CREATE_NO_WINDOW
        result = create(*args)
        created.append(result)
        return result

    def assigning(job, process):
        assert not marker.exists()
        assert not os.get_handle_inheritable(int(job))
        flags = win32job.QueryInformationJobObject(job, 9)["BasicLimitInformation"]["LimitFlags"]
        assert flags & win32job.JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        assign(job, process)
        assigned.append((job, process))

    def resuming(thread):
        assert assigned and win32job.IsProcessInJob(assigned[0][1], assigned[0][0])
        return resume(thread)

    monkeypatch.setattr(_winapi, "CreateProcess", creating)
    monkeypatch.setattr(win32job, "AssignProcessToJobObject", assigning)
    monkeypatch.setattr(service.win32process, "ResumeThread", resuming)
    code = ("import os,sys,json; from pathlib import Path; "
            "Path('child-result.json').write_text(json.dumps([os.getcwd(),os.environ['UMAOCR_TEST_VALUE'],sys.argv[1]])); "
            "print('stdout-marker',flush=True); print('stderr-marker',file=sys.stderr,flush=True)")
    with (tmp_path / "child.log").open("wb") as log:
        handle = msvcrt.get_osfhandle(log.fileno())
        inherited = os.get_handle_inheritable(handle)
        child = OwnedProcess([sys.executable, "-c", code, "含 空格\"参数"], cwd=tmp_path,
                             env={**os.environ, "UMAOCR_TEST_VALUE": "test-env"}, log=log)
        try:
            assert os.get_handle_inheritable(handle) == inherited
            wait_for(lambda: child.poll() is not None)
            assert child.poll() == 0
        finally:
            child.close()
    assert len(created) == len(assigned) == 1
    assert json.loads(marker.read_text()) == [str(tmp_path), "test-env", "含 空格\"参数"]
    output = (tmp_path / "child.log").read_text()
    assert "stdout-marker" in output and "stderr-marker" in output


@pytest.mark.parametrize("stage", ["limits", "assign", "resume", "restore_inheritance"])
def test_startup_failure_cleans_job_suspended_process_and_thread(tmp_path, monkeypatch, stage):
    handles, jobs = [], []
    create = _winapi.CreateProcess
    create_job = win32job.CreateJobObject
    inherit = os.set_handle_inheritable

    def creating(*args):
        value = create(*args)
        handles.append(value)
        return value

    def creating_job(*args):
        value = create_job(*args)
        jobs.append(int(value))
        return value

    def fail(*args):
        raise pywintypes.error(5, "test-operation", "injected startup failure")

    def inheriting(handle, value):
        if not value:
            raise OSError(0, "injected restore failure", None, 5)
        return inherit(handle, value)

    monkeypatch.setattr(_winapi, "CreateProcess", creating)
    monkeypatch.setattr(win32job, "CreateJobObject", creating_job)
    if stage == "restore_inheritance":
        monkeypatch.setattr(os, "set_handle_inheritable", inheriting)
    else:
        module, name = {
            "limits": (win32job, "SetInformationJobObject"),
            "assign": (win32job, "AssignProcessToJobObject"),
            "resume": (service.win32process, "ResumeThread"),
        }[stage]
        monkeypatch.setattr(module, name, fail)
    with (tmp_path / "child.log").open("wb") as log:
        with pytest.raises(OSError) as error:
            OwnedProcess([sys.executable, "-c", "from pathlib import Path; Path('unexpected').touch()"],
                         cwd=tmp_path, log=log)
    assert error.value.winerror == 5
    assert not (tmp_path / "unexpected").exists()
    for process, thread, pid, _ in handles:
        assert not psutil.pid_exists(pid)
        for handle in (process, thread):
            with pytest.raises(pywintypes.error):
                win32api.GetHandleInformation(handle)
    for handle in jobs:
        with pytest.raises(pywintypes.error):
            win32api.GetHandleInformation(handle)


def test_kill_on_close_still_cleans_child_when_explicit_termination_fails(tmp_path, monkeypatch):
    with (tmp_path / "child.log").open("wb") as log:
        child = OwnedProcess([sys.executable, "-c", "import time; time.sleep(60)"], cwd=tmp_path, log=log)

    def fail(*args):
        raise pywintypes.error(5, "TerminateJobObject", "injected failure")

    monkeypatch.setattr(win32job, "TerminateJobObject", fail)
    try:
        with pytest.raises(OSError):
            child.close()
        assert child.job is None and child.process is None
        wait_for(lambda: not psutil.pid_exists(child.pid))
        child.close()
    finally:
        child.close()


def test_job_close_kills_owned_grandchild(tmp_path):
    code = ("import subprocess,sys,time; from pathlib import Path; "
            "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(60)']); "
            "Path('grandchild.pid').write_text(str(p.pid)); time.sleep(60)")
    with (tmp_path / "child.log").open("wb") as log:
        child = OwnedProcess([sys.executable, "-c", code], cwd=tmp_path, log=log)
    try:
        wait_for(lambda: (tmp_path / "grandchild.pid").exists() and (tmp_path / "grandchild.pid").stat().st_size > 0)
        grandchild = int((tmp_path / "grandchild.pid").read_text())
        assert psutil.pid_exists(grandchild)
    finally:
        child.close()
    wait_for(lambda: not psutil.pid_exists(child.pid) and not psutil.pid_exists(grandchild))


@windows.physical_coordinates
def test_hidden_native_window_snapshot_monitor_mapping_and_destroyed_target():
    hwnd = win32gui.CreateWindowEx(0, "STATIC", "UmaOCR 隐藏测试", win32con.WS_OVERLAPPEDWINDOW,
                                  60, 60, 320, 200, 0, 0, 0, None)
    provider = WindowsProvider()
    try:
        value = provider.snapshot(hwnd, os.getpid())
        assert value.title == "UmaOCR 隐藏测试" and not value.visible and not value.minimized
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
        x, y = win32gui.ClientToScreen(hwnd, (left, top))
        assert value.client == (x, y, x + right - left, y + bottom - top)
        assert capture.native_monitors()[value.screen] == value.monitor
        assert capture.monitor_for_window(hwnd) == (value.screen, value.monitor)
        assert provider.snapshot(hwnd, os.getpid() + 1) is None
        win32gui.MoveWindow(hwnd, 80, 90, 400, 250, False)
        assert provider.snapshot(hwnd).client != value.client
    finally:
        win32gui.DestroyWindow(hwnd)
    assert provider.snapshot(hwnd) is None


def test_window_race_and_companion_checks_keep_foreground_rules(monkeypatch):
    provider = WindowsProvider()
    pid = os.getpid()

    def owner(hwnd):
        if hwnd == 99:
            raise pywintypes.error(1400, "GetWindowThreadProcessId", "destroyed window")
        return 1, pid if hwnd == 1 else 12345

    foreground = [1]
    provider.process = SimpleNamespace(GetWindowThreadProcessId=owner)
    provider.gui = SimpleNamespace(IsWindowVisible=lambda hwnd: hwnd != 3,
                                   GetForegroundWindow=lambda: foreground[0], IsWindow=lambda hwnd: True)
    provider.set_companion_windows([1, 2, 3, 99], 12345)
    assert provider.companion_windows == frozenset({1})
    assert provider.is_foreground(12345)
    assert not provider.is_foreground(12346)
    foreground[0] = 99
    assert not provider.is_foreground(12345)
    assert provider.snapshot(99) is None


def test_hotkey_failure_dispatch_and_close_are_isolated(monkeypatch):
    registered, removed, warnings, events = [], [], [], []

    def register(hwnd, identifier, modifiers, key):
        assert modifiers & win32con.MOD_NOREPEAT
        if identifier == 102:
            raise pywintypes.error(1409, "RegisterHotKey", "already registered")
        registered.append(identifier)

    monkeypatch.setattr(windows.win32gui, "RegisterHotKey", register)
    monkeypatch.setattr(windows.win32gui, "UnregisterHotKey", lambda hwnd, identifier: removed.append(identifier))
    app = SimpleNamespace(installNativeEventFilter=lambda value: None, removeNativeEventFilter=lambda value: None)
    actions = {name: lambda name=name: events.append(name) for name in ("toggle", "hide", "refresh", "select")}
    hotkeys = windows.Hotkeys(app, actions, warnings.append, 456)
    message = wintypes.MSG()
    message.message, message.wParam = win32con.WM_HOTKEY, 103
    message.hWnd = 456
    assert hotkeys.nativeEventFilter(None, ctypes.addressof(message)) == (True, 0)
    message.wParam = 102
    assert hotkeys.nativeEventFilter(None, ctypes.addressof(message)) == (False, 0)
    hotkeys.close()
    hotkeys.close()
    assert events == ["refresh"]
    assert registered == removed == [101, 103, 104]
    assert len(warnings) == 1 and "F7" in warnings[0]


def test_hotkey_rebind_keeps_previous_registration_on_conflict(monkeypatch):
    registered = {}

    def register(hwnd, identifier, mods, key):
        assert hwnd == 456
        if key == ord("X"):
            raise pywintypes.error(1409, "RegisterHotKey", "already registered")
        registered[identifier] = (mods, key)

    monkeypatch.setattr(windows.win32gui, "RegisterHotKey", register)
    monkeypatch.setattr(windows.win32gui, "UnregisterHotKey", lambda hwnd, i: registered.pop(i))
    app = SimpleNamespace(installNativeEventFilter=lambda value: None, removeNativeEventFilter=lambda value: None)
    keys = windows.Hotkeys(app, dict.fromkeys(windows.DEFAULT_KEYS, print), pytest.fail, 456)
    original = registered.copy()
    for value in ("F7", "Ctrl+X", "A"):
        assert not keys.change("toggle", value)
        assert registered == original
    assert keys.change("toggle", "Ctrl+Shift+A")
    assert 101 not in registered
    assert registered[keys.ids["toggle"]] == (6 | win32con.MOD_NOREPEAT, ord("A"))
    assert keys.change("toggle", "")
    assert len(registered) == 3
    keys.close()
    assert not registered
