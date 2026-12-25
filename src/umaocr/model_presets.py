"""Versioned per-model presets, validated before atomic persistence."""

import json
import math
from dataclasses import replace

from .dictionary import atomic_write

PRESET_FILE = "data/model-presets.json"
PARAMETERS = {
    "num_ctx": (128, 131072, int), "num_predict": (1, 32768, int),
    "temperature": (0, 2, float), "top_p": (0, 1, float),
    "top_k": (0, 1000, int), "repeat_penalty": (0.01, 10, float),
}


def validate_preset(data):
    allowed = {"version", "name", "profile", "prompt_prefix", "game_style", "parameters"}
    if not isinstance(data, dict) or set(data) - allowed or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("预设须为 version: 1 的 UmaOCR JSON，且不含未知字段")
    if data.get("profile") not in ("hy", "generic"):
        raise ValueError("预设 profile 须为 hy 或 generic")
    result = {"version": 1, "profile": data["profile"], "name": data.get("name", "导入预设")}
    for key, limit in (("name", 128), ("prompt_prefix", 16384), ("game_style", 16384)):
        if key not in data and key != "name":
            continue
        value = result["name"] if key == "name" else data[key]
        if not isinstance(value, str) or len(value) > limit or (key == "name" and not value.strip()):
            raise ValueError(f"预设 {key} 须为不超过 {limit} 字符的文本")
        result[key] = value
    params = data.get("parameters", {})
    if not isinstance(params, dict) or set(params) - PARAMETERS.keys():
        raise ValueError("预设包含不支持的推理参数")
    result["parameters"] = {}
    defaults = dict(num_ctx=4096, num_predict=512, temperature=0, top_p=1, top_k=40, repeat_penalty=1)
    if result["profile"] == "hy":
        defaults.update(temperature=0.7, top_p=0.6, top_k=20, repeat_penalty=1.05)
    for key, value in {**defaults, **params}.items():
        low, high, kind = PARAMETERS[key]
        if type(value) not in (int, float) or (kind is int and type(value) is not int) or not math.isfinite(value) or not low <= value <= high:
            raise ValueError(f"预设参数 {key} 须在 {low} 至 {high} 之间" + ("，且为整数" if kind is int else ""))
        result["parameters"][key] = value
    return result


def read_presets(root):
    path = root / PRESET_FILE
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("models"), dict):
        raise ValueError("模型预设记录格式无效")
    return {name: validate_preset(preset) for name, preset in data["models"].items()}


def write_presets(root, presets):
    atomic_write(root / PRESET_FILE, json.dumps({"version": 1, "models": presets}, ensure_ascii=False, indent=2).encode("utf-8"))


def apply_preset(policy, settings):
    preset = settings.get("model_presets", {}).get(settings["model"], {})
    return replace(policy, prompt_prefix=preset.get("prompt_prefix"), game_style=preset.get("game_style"))
