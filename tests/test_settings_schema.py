"""Public configuration contracts across YAML, saved settings and API options."""

import copy
import json

import pytest
import yaml

from umaocr.api_limits import DEFAULT_ADVANCED, validate_advanced
from umaocr.core import ROOT, load_settings, save_settings


@pytest.fixture
def project(tmp_path):
    (tmp_path / "config").mkdir()
    (tmp_path / "config/development.yaml").write_bytes((ROOT / "config/development.yaml").read_bytes())
    return tmp_path


def save_yaml(project, path, value):
    file = project / "config/development.yaml"
    config = yaml.safe_load(file.read_text(encoding="utf-8"))
    target = config
    for part in path[:-1]:
        target = target[part]
    target[path[-1]] = value
    file.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")


def test_configuration_roundtrip_retains_custom_backend_options_and_defaults(project):
    save_yaml(project, ("ocr", "onnx", "detection_model"), "模型/检测.onnx")
    save_yaml(project, ("translation", "custom_sampling"), {"top_k": 40})
    config = load_settings(project)
    original = copy.deepcopy(config)
    assert config["app"]["capture_hz"] == 16
    assert config["translation"]["api_advanced"] == {**DEFAULT_ADVANCED, "concurrency": 4}
    config["ui"].update(font_px=27, original_opacity=63, overlay_geometry=[-200, 50, 500, 220])
    config["translation"].update(backend="api", model_profiles={"custom-model": "generic"})
    config["translation"]["api"] = {"base_url": "HTTPS://EXAMPLE.COM:443/v1/", "model": " model "}
    config["translation"]["api_advanced"] = {"concurrency": 3, "request_interval_seconds": 0.25, "batch_enabled": False}
    save_settings(config, project)
    restored = load_settings(project)
    assert restored["ui"] == config["ui"]
    assert "story_context" not in restored["app"]
    assert restored["translation"]["model_profiles"] == {"custom-model": "generic"}
    assert restored["translation"]["api_advanced"] == config["translation"]["api_advanced"]
    assert restored["translation"]["api"] == {"base_url": "https://example.com/v1", "model": "model"}
    assert restored["ocr"] == original["ocr"]
    assert restored["translation"]["custom_sampling"] == {"top_k": 40}
    assert "custom_sampling" not in json.loads((project / "data/user-settings.json").read_text(encoding="utf-8"))


def test_legacy_migrations_ui_clamping_and_relative_roi(project):
    save_yaml(project, ("ocr", "backend"), "paddle")
    save_yaml(project, ("translation", "download_source"), "obsolete")
    save_yaml(project, ("ui", "font_px"), "100")
    save_yaml(project, ("ui", "opacity"), 0)
    save_yaml(project, ("ui", "original_opacity"), 110)
    save_yaml(project, ("window_binding", "relative_roi"), [0, 0.1, 1, 0.9])
    config = load_settings(project)
    assert "backend" not in config["ocr"]
    assert config["translation"]["download_source"] == "modelscope"
    assert (config["ui"]["font_px"], config["ui"]["opacity"], config["ui"]["original_opacity"]) == (48, 20, 100)
    assert config["window_binding"]["relative_roi"] == [0.0, 0.1, 1.0, 0.9]


@pytest.mark.parametrize("path,value,message", [
    (("translation", "backend"), "cloud", "翻译后端"),
    (("translation", "device"), "cuda", "翻译设备"),
    (("translation", "mode"), "unknown", "翻译模式"),
    (("translation", "model"), "  ", "翻译模型名称"),
    (("translation", "model_profiles"), {"m": "unknown"}, "翻译模型档案"),
    (("app", "capture_hz"), 0, "捕获频率"),
    (("app", "capture_hz"), "4", "捕获频率"),
    (("app", "confidence"), True, "捕获频率"),
    (("app", "max_wait_ms"), 100, "捕获频率"),
    (("app", "request_timeout_seconds"), float("inf"), "捕获频率"),
    (("ui", "display_mode"), "auto", "字幕模式"),
    (("ui", "overlay_geometry"), [1, 2, "3", 4], "字幕位置"),
    (("window_binding", "enabled"), "true", "游戏窗口绑定"),
    (("window_binding", "process_name"), "other.exe", "游戏窗口绑定"),
    (("window_binding", "relative_roi"), [0, 0, 2, 1], "超出客户区"),
])
def test_invalid_configuration_reports_project_owned_chinese_message(project, path, value, message):
    save_yaml(project, path, value)
    with pytest.raises(ValueError, match=message) as error:
        load_settings(project)
    assert "validation error" not in str(error.value)
    assert "input_value" not in str(error.value)


def test_invalid_saved_value_does_not_rewrite_user_settings(project):
    (project / "data").mkdir()
    path = project / "data/user-settings.json"
    original = '{"translation_backend": "private-invalid-value"}'
    path.write_text(original, encoding="utf-8")
    with pytest.raises(ValueError, match="翻译后端") as error:
        load_settings(project)
    assert "private-invalid-value" not in str(error.value)
    assert path.read_text(encoding="utf-8") == original


@pytest.mark.parametrize("value,message", [
    ([], "高级选项格式"),
    ({"concurrency": "2"}, "并发数"),
    ({"request_interval_seconds": True}, "请求间隔"),
    ({"batch_enabled": 1}, "须为布尔值"),
])
def test_api_advanced_preserves_strict_validation_and_error_messages(value, message):
    with pytest.raises(ValueError, match=message):
        validate_advanced(value)


def test_api_advanced_ignores_unrelated_fields_and_does_not_mutate_input():
    original = {"concurrency": 2, "unused": "discard"}
    assert validate_advanced(original) == {"concurrency": 2, "request_interval_seconds": 0.0, "batch_enabled": True}
    assert original == {"concurrency": 2, "unused": "discard"}
