"""Explicit preparation of pinned portable CPU/CUDA runtime; no system install."""

import hashlib
import json
import os
import shutil
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def prepare(root=ROOT):
    manifest = json.loads((root / "config/llama-runtime.json").read_text(encoding="utf-8"))
    cache = root / ".downloads/llama.cpp"
    cache.mkdir(parents=True, exist_ok=True)
    proxy = "https://ghproxy.net/" if os.getenv("UMAOCR_SETUP_SOURCE") == "modelscope" else ""
    inventory = []
    with httpx.Client(follow_redirects=True, timeout=120) as client:
        for asset in manifest["assets"]:
            archive = cache / asset["name"]
            url = f"{proxy}https://github.com/ggml-org/llama.cpp/releases/download/{manifest['version']}/{asset['name']}"
            if not archive.exists():
                temporary = archive.with_suffix(".part")
                print(f"Downloading {asset['name']}", flush=True)
                with client.stream("GET", url) as response, temporary.open("wb") as output:
                    response.raise_for_status()
                    for chunk in response.iter_bytes(1024 * 1024):
                        output.write(chunk)
                with temporary.open("rb") as stream:
                    digest = hashlib.file_digest(stream, "sha256").hexdigest()
                if digest != asset["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {temporary}")
                temporary.replace(archive)
            with archive.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != asset["sha256"]:
                    raise ValueError(f"SHA-256 mismatch: {archive}")
            destination = root / "runtime/llama.cpp" / asset["target"]
            destination.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(archive) as contents:
                for member in contents.infolist():
                    target = (destination / member.filename).resolve()
                    if not target.is_relative_to(destination.resolve()):
                        raise ValueError("Unsafe runtime archive path")
                    if not member.is_dir():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with contents.open(member) as source, target.open("wb") as output:
                            shutil.copyfileobj(source, output)
            inventory.append({**asset, "url": url})
            print(f"Verified and extracted {asset['name']}", flush=True)
        licenses = root / "runtime/llama.cpp/licenses"
        licenses.mkdir(parents=True, exist_ok=True)
        license_url = f"{proxy}https://raw.githubusercontent.com/ggml-org/llama.cpp/{manifest['version']}/LICENSE"
        response = client.get(license_url)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != manifest["license_sha256"]:
            raise ValueError("SHA-256 mismatch: llama.cpp LICENSE")
        (licenses / "llama.cpp-LICENSE").write_bytes(response.content)
        # Redistributable CUDA DLLs are covered by NVIDIA's CUDA Toolkit EULA.
        response = client.get("https://docs.nvidia.com/cuda/eula/index.html")
        response.raise_for_status()
        (licenses / "NVIDIA-CUDA-EULA.html").write_bytes(response.content)
    files = {str(path.relative_to(root / "runtime/llama.cpp")): hashlib.sha256(path.read_bytes()).hexdigest()
             for path in (root / "runtime/llama.cpp").rglob("*") if path.is_file() and path.name != "provenance.json"}
    (root / "runtime/llama.cpp/provenance.json").write_text(json.dumps({"version": manifest["version"], "assets": inventory, "files": files}, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare()
