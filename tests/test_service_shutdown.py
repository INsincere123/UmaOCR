import os
import subprocess
import sys
import time

import httpx
import psutil
import pytest

from umaocr.core import ROOT, load_settings
from umaocr.service import OwnedProcess
from umaocr.translation import LlamaAdapter


def wait_gone(pid):
    deadline = time.monotonic() + 5
    while psutil.pid_exists(pid) and time.monotonic() < deadline:
        time.sleep(0.03)
    assert not psutil.pid_exists(pid)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_close_owns_only_one_of_two_children(tmp_path):
    with (tmp_path / "child.log").open("wb") as log:
        first = OwnedProcess([sys.executable, "-c", "import time;time.sleep(60)"], cwd=tmp_path, log=log)
        second = OwnedProcess([sys.executable, "-c", "import time;time.sleep(60)"], cwd=tmp_path, log=log)
    try:
        assert first.poll() is None and second.poll() is None
        first.close()
        first.close()
        wait_gone(first.pid)
        assert second.poll() is None
    finally:
        first.close()
        second.close()
    wait_gone(second.pid)


@pytest.mark.skipif(os.name != "nt", reason="Windows Job Object")
def test_abrupt_parent_exit_kills_owned_child(tmp_path):
    script = tmp_path / "parent.py"
    script.write_text(f'''import os,sys,time
sys.path.insert(0, {str(ROOT / 'src')!r})
from umaocr.service import OwnedProcess
from pathlib import Path
with open({str(tmp_path / 'child.log')!r}, 'wb') as log:
    child = OwnedProcess([sys.executable, '-c', 'import time;time.sleep(60)'], cwd={str(tmp_path)!r}, log=log)
Path({str(tmp_path / 'pid')!r}).write_text(str(child.pid))
time.sleep(0.2)
os._exit(0)
''', encoding="utf-8")
    subprocess.run([sys.executable, str(script)], check=True, timeout=10)
    wait_gone(int((tmp_path / "pid").read_text()))


def test_cancelled_adapter_never_starts_or_contacts_service():
    adapter = LlamaAdapter(load_settings()["translation"], transport=httpx.MockTransport(lambda request: pytest.fail("HTTP after cancellation")))
    adapter.cancel_startup()
    with pytest.raises(RuntimeError, match="取消"):
        adapter.connect()
    adapter.close()
