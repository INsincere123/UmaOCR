"""Pinned local OCR assets. Network access exists only in explicit preparation."""

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path

import yaml

from .core import ROOT

MANIFEST = Path(__file__).with_name("ocr_models.json")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def checked(path, expected):
    if not path.is_file():
        raise RuntimeError(f"OCR 模型文件缺失：{path}；请运行 Prepare-OCR-Models.bat")
    if digest(path) != expected:
        raise RuntimeError(f"OCR 模型文件校验失败：{path}；请运行 Prepare-OCR-Models.bat")


def dictionary_bytes(config):
    # The upstream CTC decoder appends space and prepends blank itself.
    chars = config["PostProcess"]["character_dict"]
    if not chars or any(not isinstance(c, str) or "\n" in c or "\r" in c for c in chars):
        raise ValueError("OCR 字典格式无效")
    return ("\n".join(chars) + "\n").encode("utf-8")


def atomic_write(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(content)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def download(path, url, expected):
    if path.is_file() and digest(path) == expected:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as output, urllib.request.urlopen(url, timeout=60) as response:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        checked(Path(temporary), expected)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def prepare_models(root=ROOT, *, modelscope=False):
    """Prepare both v6 tiers; existing valid files survive interrupted downloads."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for preset, models in manifest.items():
        for kind, asset in models.items():
            folder = root / ".models/ocr" / preset / asset["revision"] / kind
            if modelscope:
                base = f"https://modelscope.cn/models/PaddlePaddle/{asset['repo']}/resolve/{asset['ms_revision']}"
            else:
                base = f"https://huggingface.co/PaddlePaddle/{asset['repo']}/resolve/{asset['revision']}"
            for filename, sha in asset["files"].items():
                print(f"Preparing {preset}/{kind}/{filename}", flush=True)
                download(folder / filename, f"{base}/{filename}", sha)
            if kind == "recognition":
                config = yaml.safe_load((folder / "inference.yml").read_text(encoding="utf-8"))
                atomic_write(folder / "dictionary.txt", dictionary_bytes(config))


def resolve_models(settings, root=ROOT):
    preset = "v6_small"
    overrides = settings.get("onnx", {})
    if overrides.get("recognition_model") and not overrides.get("dictionary"):
        raise ValueError("v6 自定义识别模型必须提供匹配 dictionary")
    info = {"preset": preset, "custom_overrides": [], "revisions": {}}
    options = {}
    defaults = {}
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    for kind, asset in manifest[preset].items():
        folder = root / ".models/ocr" / preset / asset["revision"] / kind
        defaults[kind] = folder / "inference.onnx"
        info["revisions"][kind] = asset["revision"]
        # Metadata is required only for assets that have not been overridden.
        if overrides.get(f"{kind}_model") and (kind != "recognition" or overrides.get("dictionary")):
            continue
        checked(folder / "inference.yml", asset["files"]["inference.yml"])
        config = yaml.safe_load((folder / "inference.yml").read_text(encoding="utf-8"))
        if kind == "detection":
            post = config["PostProcess"]
            options.update(det_db_thresh=post["thresh"], det_db_box_thresh=post["box_thresh"],
                           det_db_unclip_ratio=post["unclip_ratio"], det_db_max_candidates=post["max_candidates"])
        else:
            defaults["dictionary"] = folder / "dictionary.txt"
            if not overrides.get("dictionary"):
                expected = hashlib.sha256(dictionary_bytes(config)).hexdigest()
                checked(defaults["dictionary"], expected)
    files = {}
    for kind, key in (("detection", "detection_model"), ("recognition", "recognition_model"), ("dictionary", "dictionary")):
        value = overrides.get(key)
        path = Path(value) if value else defaults[kind]
        path = path if path.is_absolute() else root / path
        if value:
            info["custom_overrides"].append(kind)
        elif kind != "dictionary":
            checked(path, manifest[preset][kind]["files"]["inference.onnx"])
        if not path.is_file():
            preparation = "Prepare-OCR-Models.bat"
            raise RuntimeError(f"OCR 模型文件缺失：{path}；请核对配置或运行 {preparation}")
        files[kind] = path
    info["sha256"] = {kind: digest(path) for kind, path in files.items()}
    return files, {**options, **overrides}, info
