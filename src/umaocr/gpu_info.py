"""Bounded driver-only NVIDIA discovery, called outside the GUI thread."""
import csv
import io
import os
import shutil
import subprocess
from pathlib import Path


def parse_gpus(text):
    devices = []
    for row in csv.reader(io.StringIO(text), skipinitialspace=True):
        if len(row) != 4:
            continue
        index, uuid, name, memory = (value.strip() for value in row)
        try:
            memory = int(memory)
            number = int(index)
        except ValueError:
            continue
        if number >= 0 and memory > 0 and uuid.startswith("GPU-") and name:
            devices.append({"index": number, "uuid": uuid, "name": name, "memory_mib": memory})
    return devices


def detect_gpus():
    executable = shutil.which("nvidia-smi")
    if not executable:
        for path in (Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32/nvidia-smi.exe",
                     Path(os.environ.get("ProgramW6432", "C:/Program Files")) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"):
            if path.is_file():
                executable = str(path)
                break
    if not executable:
        return []
    try:
        result = subprocess.run(
            [executable, "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), check=False)
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_gpus(result.stdout) if result.returncode == 0 else []
