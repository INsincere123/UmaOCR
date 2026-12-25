import io
import json
import subprocess
import sys
import threading
import time
from dataclasses import replace

import numpy as np
import pytest

from umaocr.capture_geometry import client_crop
from umaocr.core import Region, TextLine, load_settings
from umaocr.engine import Engine
from umaocr.tracking import WindowSnapshot
from umaocr.window_capture import WgcCapture, local_roi, read_packet, write_packet


def snapshot():
    return WindowSnapshot(10, 20, "game", (100, 100, 140, 130), "one", (0, 0, 800, 600), 144, False)


def test_client_surface_offsets_are_exact_not_centered():
    assert client_crop((60, 70), (108, 135, 148, 165), [(100, 100, 160, 170)]) == (8, 35, 48, 65)
    assert client_crop((40, 30), (108, 135, 148, 165), []) == (0, 0, 40, 30)
    with pytest.raises(ValueError):
        client_crop((61, 70), (108, 135, 148, 165), [(100, 100, 160, 170)])
    with pytest.raises(ValueError):
        client_crop((60, 70), (108, 135, 148, 165), [(100, 100, 160, 170), (101, 100, 161, 170)])


def test_roi_movement_negative_desktop_and_dpi_use_native_pixels():
    geometry = replace(snapshot(), client=(-500, 100, -460, 130), monitor=(-800, 0, 0, 600))
    region = Region("one", geometry.monitor, (305, 105, 335, 125))
    assert local_roi(region, geometry) == (5, 5, 35, 25)
    with pytest.raises(ValueError):
        local_roi(Region("one", geometry.monitor, (0, 0, 40, 30)), geometry)


def test_packet_limits_and_truncation():
    stream = io.BytesIO()
    write_packet(stream, {"status": "frame"}, b"abc")
    stream.seek(0)
    assert read_packet(stream) == ({"status": "frame", "bytes": 3}, b"abc")
    with pytest.raises(ValueError):
        read_packet(io.BytesIO(b"\xff\xff\xff\xff"))
    with pytest.raises(EOFError):
        read_packet(io.BytesIO(stream.getvalue()[:-1]))
    raw = json.dumps({"bytes": -1}).encode()
    with pytest.raises(ValueError):
        read_packet(io.BytesIO(len(raw).to_bytes(4, "little") + raw))


@pytest.fixture
def captures(tmp_path):
    interpreter = tmp_path / ".venv-wgc/Scripts/python.exe"
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    script = tmp_path / "fake_capture.py"
    script.write_text('''import sys,json,struct,time
first=json.loads(sys.stdin.buffer.readline())
def send(header,data=b''):
 header['bytes']=len(data)
 raw=json.dumps(header).encode()
 sys.stdout.buffer.write(struct.pack('<I',len(raw))+raw+data)
 sys.stdout.buffer.flush()
g=first['geometry'];r=first['roi'];w=r[2]-r[0];h=r[3]-r[1]
seq=0
for raw in sys.stdin.buffer:
 cmd=json.loads(raw)
 if cmd['op']=='close':break
 time.sleep(.02)
 seq+=1
 if seq>1:
  send({'generation':first['generation'],'status':'idle'})
 else:
  send({'generation':first['generation'],'status':'frame','identity':[g['pid'],g['hwnd']],
        'sequence':seq,'captured_at':time.monotonic(),'client_size':[40,30],'size':[w,h]},bytes([3,7,11])*(w*h))
''', encoding="utf-8")
    values = []

    def create(**kwargs):
        def start(args, **options):
            return subprocess.Popen([sys.executable, "-u", str(script)], **options)
        value = WgcCapture(Region("one", (0, 0, 800, 600), (100, 100, 140, 130)), snapshot(),
                           root=tmp_path, process_factory=start,
                           validator=lambda *args: (snapshot().client, []), **kwargs)
        values.append(value)
        return value

    yield create
    for value in values:
        value.close()


def wait_for(predicate):
    deadline = time.monotonic() + 3
    while not predicate():
        assert time.monotonic() < deadline
        time.sleep(.01)


def test_real_pipe_one_pending_request_static_frame_and_cleanup(captures):
    capture = captures()
    assert capture.grab() is None
    for _ in range(20):
        capture.grab()
    wait_for(lambda: capture.received)
    assert capture.sequence == 1
    frame = capture.grab()
    observed_at = capture.grabbed_at
    observed_token = capture.grabbed_token
    assert observed_token == (capture.generation, capture.sequence)
    assert observed_at == capture.captured_at
    assert frame.shape == (30, 40, 3) and np.all(frame == (3, 7, 11))
    wait_for(lambda: not capture.pending)
    assert np.array_equal(capture.grab(), frame)
    assert capture.grabbed_at == observed_at  # Stability polls do not manufacture new callbacks.
    assert capture.grabbed_token == observed_token
    frame[:] = 0
    assert np.all(capture.grab() == (3, 7, 11))  # Consumer cannot mutate retained pixels.
    capture.close()
    capture.close()
    assert capture.process.poll() == 0 and not capture.reader.is_alive() and capture.latest is None


def test_minimize_and_resize_reject_cached_frame(captures):
    capture = captures()
    capture.grab()
    wait_for(lambda: capture.received)
    capture.validator = lambda *args: ((100, 100, 141, 130), [])
    with pytest.raises(ValueError, match="尺寸"):
        capture.grab()
    assert capture.latest is None
    def minimized(*args):
        raise ValueError("最小化")
    capture.validator = minimized
    with pytest.raises(ValueError, match="最小化"):
        capture.grab()
    capture.validator = lambda *args: (snapshot().client, [])
    with pytest.raises(RuntimeError, match="重建会话"):
        capture.grab()  # Restore requires a new session, never a pre-minimize image.


def test_first_frame_deadline_and_dead_child(captures):
    now = [0.0]
    capture = captures(clock=lambda: now[0])
    now[0] = 16
    with pytest.raises(RuntimeError, match="15"):
        capture.grab()
    other = captures()
    other.process.kill()
    other.process.wait()
    with pytest.raises(RuntimeError):
        other.grab()


@pytest.mark.parametrize("patch", [{"generation": "old"}, {"identity": [20, 99]},
                                   {"size": [2, 2]}, {"client_size": [41, 30]}, {"sequence": 0}])
def test_reader_rejects_obsolete_identity_generation_size_and_sequence(patch):
    value = WgcCapture.__new__(WgcCapture)
    value.lock, value.closed, value.generation = threading.Lock(), False, "new"
    value.clock = time.monotonic
    value.geometry, value.roi, value.sequence = snapshot(), (0, 0, 40, 30), 0
    value.latest, value.error = None, ""
    header = dict(generation="new", status="frame", identity=[20, 10], size=[40, 30],
                  client_size=[40, 30], sequence=1, captured_at=time.monotonic())
    header.update(patch)
    stream = io.BytesIO()
    write_packet(stream, header, bytes(40 * 30 * 3))
    stream.seek(0)
    value.process = type("Child", (), {"stdout": stream})()
    value._read()
    assert value.error and value.latest is None


@pytest.fixture
def engine(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/menu_ja_zh.json").write_text('{"entries": {}}', encoding="utf-8")
    instance = Engine(load_settings(), lambda event: None, root=tmp_path)
    instance.online = True
    yield instance
    instance.shutdown()


def test_focus_preserves_jobs_minimize_invalidates_old_work(engine):
    geometry = snapshot()
    region = Region("one", geometry.monitor, geometry.client)
    engine.follow_window(region, geometry, layout_changed=True)
    lines = [TextLine("本文です", .99, (0, 0, 30, 20))]
    engine.accept_ocr(engine.session, lines, 0, 1)
    row = engine.rows[0]
    jobs, session, version = dict(engine.jobs), engine.session, engine.capture_version
    engine.follow_window(region, replace(geometry, foreground=True))
    assert engine.jobs == jobs and engine.session == session and engine.capture_version == version
    pending = jobs[row["key"]]
    engine.follow_window(region, replace(geometry, minimized=True), suspended=True)
    assert not engine.jobs and not engine.display_ready
    engine.complete_translation(row["key"], row["text"], result="旧请求结果", request_session=pending.session,
                                page_generation=pending.page_generation, store_result=False)
    assert not row["translated"]
    assert not engine.accept_ocr(session, lines, 0, 1, capture_version=version)
    engine.follow_window(region, geometry)
    assert not engine.display_ready
    assert engine.accept_ocr(engine.session, lines, 0, 1, capture_version=engine.capture_version)
    assert engine.display_ready


@pytest.mark.parametrize("bound", [True, False])
def test_capture_thread_selects_backend_and_closes_on_pause(engine, monkeypatch, bound):
    from umaocr import capture, window_capture

    opened, closed, seen = threading.Event(), threading.Event(), []

    class Backend:
        def __init__(self, *args, **kwargs):
            seen.append(args)
            if bound:
                assert kwargs["capture_hz"] == engine.config["app"]["capture_hz"]
            opened.set()

        def grab(self):
            return np.zeros((30, 40, 3), np.uint8)

        def close(self):
            closed.set()

    monkeypatch.setattr(capture, "DxCapture", Backend)
    monkeypatch.setattr(window_capture, "WgcCapture", Backend)
    geometry = snapshot()
    region = Region("one", geometry.monitor, geometry.client)
    engine.follow_window(region, geometry if bound else None, layout_changed=True)
    engine.ocr_ready = engine.running = True
    engine.offer_frame = lambda *args: None
    thread = threading.Thread(target=engine._capture_loop)
    engine.threads.append(thread)
    thread.start()
    assert opened.wait(2)
    assert len(seen[0]) == (2 if bound else 1)
    engine.set_running(False)
    assert closed.wait(2)


def test_missing_environment_is_explicit_no_screen_fallback(tmp_path):
    geometry = snapshot()
    with pytest.raises(RuntimeError, match="Prepare-Environment"):
        WgcCapture(Region("one", geometry.monitor, geometry.client), geometry, root=tmp_path)
