"""Standard-library installer invoked by the portable Python before dependencies exist."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from umaocr.builtin_models import BUILTINS
from umaocr.model_config import DEFAULT_MODEL


def valid(path, expected):
    if not path.is_file():
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == expected


def installed(root, manifest):
    folder = root / "runtime/llama.cpp"
    try:
        record = json.loads((folder / "provenance.json").read_text("utf-8"))
        files = {Path(name): digest for name, digest in record["files"].items()}
        required = {Path(target) / "llama-server.exe" for target in ("cpu", "cuda")}
        required.update(
            [Path("licenses/llama.cpp-LICENSE"), Path("licenses/NVIDIA-CUDA-EULA.html")]
        )
        return (
            record["version"] == manifest["version"]
            and [
                {k: item[k] for k in ("name", "sha256", "target")}
                for item in record["assets"]
            ]
            == manifest["assets"]
            and required <= files.keys()
            and files[Path("licenses/llama.cpp-LICENSE")] == manifest["license_sha256"]
            and all(
                (folder / name).resolve().is_relative_to(folder.resolve())
                and valid(folder / name, digest)
                for name, digest in files.items()
            )
        )
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False


def resources(root, source, skip):
    mirror = source == "modelscope"
    jobs = []
    manifest = json.loads((root / "src/umaocr/ocr_models.json").read_text("utf-8"))
    for preset, models in manifest.items():
        for kind, asset in models.items():
            folder = root / ".models/ocr" / preset / asset["revision"] / kind
            host = "modelscope.cn/models" if mirror else "huggingface.co"
            revision = asset["ms_revision" if mirror else "revision"]
            for name, digest in asset["files"].items():
                url = f"https://{host}/PaddlePaddle/{asset['repo']}/resolve/{revision}/{name}"
                jobs.append((folder / name, url, digest))
    if skip:
        return jobs, False
    spec = BUILTINS[DEFAULT_MODEL]
    if not (root / spec.path).exists():
        jobs.append((root / spec.path, spec.url(source), spec.sha256))
    runtime = json.loads((root / "config/llama-runtime.json").read_text("utf-8"))
    needed = not installed(root, runtime)
    if needed:
        prefix = "https://ghproxy.net/" if mirror else ""
        for asset in runtime["assets"]:
            url = f"{prefix}{runtime['repository']}/releases/download/{runtime['version']}/{asset['name']}"
            jobs.append(
                (root / ".downloads/llama.cpp" / asset["name"], url, asset["sha256"])
            )
    else:
        print("llama.cpp 文件校验通过，跳过运行包下载")
    return jobs, needed


def fetch(args, source):
    jobs, needed = resources(ROOT, source, args.skip_translation)
    cache = ROOT / ".downloads/setup"
    cache.mkdir(parents=True, exist_ok=True)
    pending = []
    lines = []
    for path, url, digest in jobs:
        if valid(path, digest):
            continue
        temp = cache / (digest[:12] + "-" + path.name)
        pending.append((temp, path, digest))
        if not valid(temp, digest):
            lines.extend([url, f" out={temp.name}", f" checksum=sha-256={digest}"])
    if lines:
        plan = cache / "queue.txt"
        plan.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"aria2 并发下载 {len(lines) // 3} 个资源")
        command = [
            args.aria,
            "--no-conf",
            "-j3",
            "-x16",
            "-s16",
            "-k4M",
            "-c",
            "--auto-file-renaming=false",
            "--enable-color=false",
            "--allow-overwrite=true",
            "--check-integrity=true",
            "--file-allocation=none",
            "--summary-interval=5",
            "--max-tries=5",
            "--retry-wait=3",
            "--lowest-speed-limit=32K",
            "-d",
            ".downloads/setup",
            "-i",
            ".downloads/setup/queue.txt",
        ]
        result = subprocess.run(command)
        if result.returncode:
            print("下载未完成，使用单连接重试并取消低速限制")
            command[command.index("-x16")] = "-x1"
            command[command.index("-s16")] = "-s1"
            command.remove("--lowest-speed-limit=32K")
            subprocess.run(command, check=True)
    for temp, path, digest in pending:
        if not valid(temp, digest):
            raise ValueError(f"SHA-256 mismatch: {temp}")
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".gguf":
            temp.rename(path)
        else:
            temp.replace(path)
    return needed


def dependencies(args, wgc=False):
    folder = ROOT / (".venv-wgc" if wgc else ".venv")
    python = folder / "Scripts/python.exe"
    print(f"{folder.name} 检查 Python 与依赖")
    if not python.exists():
        subprocess.run([sys.executable, "-I", "-m", "venv", folder], check=True)
    subprocess.run(
        [
            python,
            "-I",
            "-c",
            "import sys;sys.exit(sys.version_info[:2] != (3,13) or sys.maxsize < 2**32)",
        ],
        check=True,
    )
    locks = ["requirements-wgc" if wgc else "requirements"]
    uv = [
        args.uv,
        "--no-config",
        "--no-python-downloads",
        "pip",
    ]
    uv_repair = []
    if not wgc and not args.main_only:
        locks.append("requirements-ocr")
        if args.dev:
            locks.append("requirements-dev")
        if any((folder / "Lib/site-packages").glob("onnxruntime-*.dist-info")):
            subprocess.run(
                [*uv, "uninstall", "--python", python, "onnxruntime"], check=True
            )
            uv_repair = ["--reinstall-package", "onnxruntime-gpu"]
    index = (
        "https://mirrors.aliyun.com/pypi/simple/"
        if os.getenv("UMAOCR_SETUP_SOURCE") == "modelscope"
        else "https://pypi.org/simple"
    )
    requirements = [arg for lock in locks for arg in ("-r", lock + ".lock.txt")]
    subprocess.run(
        [
            *uv,
            "install",
            "--python",
            python,
            "--default-index",
            index,
            *uv_repair,
            *requirements,
        ],
        check=True,
    )
    subprocess.run([python, "-m", "pip", "check"], check=True)
    print(f"{folder.name} 依赖检查通过")


def clean_install_cache(root, *, translation):
    """Remove only installer-owned files after all requested checks succeeded."""
    downloads = root / ".downloads"
    if downloads.resolve() != root.resolve() / ".downloads":
        print("跳过清理：下载目录指向其他位置")
        return
    print("清理 uv 缓存和安装压缩包")
    cache = downloads / "uv-cache"
    try:
        if cache.exists() and cache.resolve() == cache:
            shutil.rmtree(cache)
    except OSError as exc:
        print(f"未能清理 uv 缓存：{exc}")

    try:
        plan = (root / "tools/bootstrap.txt").read_text("ascii").splitlines()
        archives = [(downloads, line[5:]) for line in plan if line.startswith(" out=")]
        if translation:
            manifest = json.loads(
                (root / "config/llama-runtime.json").read_text("utf-8")
            )
            archives.extend(
                (downloads / "llama.cpp", item["name"]) for item in manifest["assets"]
            )
        for folder, name in archives:
            path = folder / name
            if (
                not name.endswith((".zip", ".tar.gz"))
                or path.name != name
                or path.resolve() != path
                or path.with_name(name + ".aria2").exists()
            ):
                continue
            try:
                path.unlink(missing_ok=True)
            except OSError as exc:
                print(f"未能清理 {name}：{exc}")
    except (OSError, ValueError, KeyError) as exc:
        print(f"安装包清理未完成：{exc}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("uv")
    parser.add_argument("aria")
    parser.add_argument("--main-only", action="store_true")
    parser.add_argument("--skip-translation", action="store_true")
    parser.add_argument("--dev", action="store_true")
    args = parser.parse_args()
    os.chdir(ROOT)
    os.environ["UV_CACHE_DIR"] = str(ROOT / ".downloads/uv-cache")
    os.environ["UV_CONCURRENT_DOWNLOADS"] = "8"
    print("[3/4] 安装依赖，准备所选资源")
    start = time.monotonic()
    failed = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        tasks = {pool.submit(dependencies, args): "主环境"}
        if not args.main_only:
            tasks[pool.submit(dependencies, args, True)] = "窗口捕获"
            assets = pool.submit(
                fetch, args, os.getenv("UMAOCR_SETUP_SOURCE", "huggingface")
            )
            tasks[assets] = "模型与运行库"
        while tasks:
            done, _ = wait(tasks, timeout=10, return_when=FIRST_COMPLETED)
            for task in done:
                label = tasks.pop(task)
                if task.exception():
                    failed.append(label)
                    print(f"{label} 失败：{task.exception()}")
                else:
                    print(f"{label} 完成")
            if tasks:
                print(
                    f"已用 {int(time.monotonic() - start)} 秒，正在准备：{'、'.join(tasks.values())}"
                )
    if failed:
        raise SystemExit("准备失败：" + "、".join(failed) + "，请检查上方错误并重试")
    print("[4/4] 最终校验")
    if not args.main_only:
        scripts = ["prepare_ocr_models"]
        if not args.skip_translation:
            if assets.result():
                scripts.append("prepare_llama_runtime")
            scripts.append("download_hy_model")
        for script in scripts:
            print(f"执行 {script}")
            subprocess.run(
                [ROOT / ".venv/Scripts/python.exe", "-u", f"scripts/{script}.py"],
                check=True,
            )

    clean_install_cache(ROOT, translation=not (args.main_only or args.skip_translation))


if __name__ == "__main__":
    main()
