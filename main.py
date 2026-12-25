import os
import subprocess
import sys
from pathlib import Path

import pywintypes
import win32event
import win32process
from win32com.shell import shell, shellcon

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def elevate(batch):
    args = [str(ROOT / "main.py"), "--elevated"]
    if batch:
        args.append("--batch")
    args.extend(sys.argv[1:])
    try:
        result = shell.ShellExecuteEx(
            lpVerb="runas",
            lpFile=sys.executable,
            lpParameters=subprocess.list2cmdline(args),
            lpDirectory=str(ROOT),
            fMask=shellcon.SEE_MASK_NOCLOSEPROCESS,
            nShow=0 if batch else 1,
        )
    except pywintypes.error as error:
        if error.winerror == 1223:
            print("已取消管理员授权，UmaOCR 未启动。")
            return 0
        print(f"申请管理员权限失败：{error}", file=sys.stderr)
        return 1
    process = result["hProcess"]
    try:
        win32event.WaitForSingleObject(process, win32event.INFINITE)
        return win32process.GetExitCodeProcess(process)
    finally:
        process.Close()


def launch():
    elevated_child = sys.argv[1:2] == ["--elevated"]
    if elevated_child:
        del sys.argv[1]
        if sys.argv[1:2] == ["--batch"]:
            del sys.argv[1]
            os.environ["UMAOCR_BAT_ERROR_HANDLER"] = "1"
    batch = os.environ.get("UMAOCR_BAT_ERROR_HANDLER") == "1"
    if batch:
        (ROOT / "logs").mkdir(exist_ok=True)
        sys.stdout = sys.stderr = (ROOT / "logs/app-latest.log").open(
            "a" if elevated_child else "w", encoding="utf-8", buffering=1
        )
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    if not shell.IsUserAnAdmin():
        if elevated_child:
            print("未获得管理员权限，UmaOCR 未启动。", file=sys.stderr)
            return 1
        return elevate(batch)

    from umaocr.app import main

    return main()


if __name__ == "__main__":
    raise SystemExit(launch())
