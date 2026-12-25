"""Explicit, pinned official GGUF download. Inference uses the file directly."""

import hashlib
import json
import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from umaocr.model_download import MS_REVISION, NAME, REVISION, SIZE, SOURCES
from umaocr.model_download import download as download_model
from umaocr.model_import import BUILTIN_SHA256 as SHA256


def download(path, source="huggingface"):
    return download_model(path, source, progress=lambda text: print(text, flush=True))


def main():
    directory = ROOT / ".downloads/hy-mt2"
    directory.mkdir(parents=True, exist_ok=True)
    source = os.getenv("UMAOCR_SETUP_SOURCE", "huggingface")
    url = SOURCES[source][1]
    revision = MS_REVISION if source == "modelscope" else REVISION
    download(directory / NAME, source)
    # ModelScope published LICENSE.txt separately from the weights.
    license_revision = "00451019639c4214392db1f02a9ee824e223f1e4" if source == "modelscope" else revision
    license_url = f"{url.rsplit('/', 2)[0]}/{license_revision}/LICENSE.txt"
    with httpx.Client(follow_redirects=True, timeout=30) as client:
        response = client.get(license_url)
        response.raise_for_status()
        (directory / "LICENSE.txt").write_bytes(response.content)
    (directory / "provenance.json").write_text(json.dumps({"revision": revision, "url": url, "size": SIZE, "sha256": SHA256, "license_url": license_url, "license_sha256": hashlib.sha256(response.content).hexdigest()}, indent=2), encoding="utf-8")
    print("Verified Hy-MT2 GGUF; no copy or model service required", flush=True)


if __name__ == "__main__":
    main()
