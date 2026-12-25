import hashlib
import io
import json
import shutil

import numpy as np
import pytest
import yaml

from umaocr import ocr_models
from umaocr.core import ROOT, load_settings, save_settings
from umaocr.ocr_runtime import validate_ctc_output


def test_ctc_checks_blank_space_and_actual_class_count(tmp_path):
    from onnxocr.rec_postprocess import CTCLabelDecode

    # Runtime class count includes upstream blank and space in addition to
    # the exact ordered characters extracted from the official configuration.
    dictionary = tmp_path / "dictionary.txt"
    dictionary.write_text("日\n本\n", encoding="utf-8")
    decoder = CTCLabelDecode(str(dictionary), use_space_char=True)
    characters = decoder.character
    assert characters == ["blank", "日", "本", " "]
    outputs = [np.zeros((2, 10, 4), dtype=np.float32)]
    validate_ctc_output(outputs, characters)
    with pytest.raises(ValueError, match="字典类别不匹配"):
        validate_ctc_output(outputs, characters[:-1])


@pytest.fixture
def assets(tmp_path, monkeypatch):
    manifest = {}
    preset = "v6_small"
    manifest[preset] = {}
    for kind in ("detection", "recognition"):
        folder = tmp_path / ".models/ocr" / preset / "revision" / kind
        folder.mkdir(parents=True)
        model = folder / "inference.onnx"
        model.write_bytes(f"{preset}/{kind}".encode())
        config = {"PostProcess": (
            {"character_dict": ["日", "本", "a"]} if kind == "recognition" else
            {"thresh": 0.2, "box_thresh": 0.45, "unclip_ratio": 1.4, "max_candidates": 3000})}
        meta = folder / "inference.yml"
        meta.write_text(yaml.safe_dump(config), encoding="utf-8")
        if kind == "recognition":
            (folder / "dictionary.txt").write_bytes(ocr_models.dictionary_bytes(config))
        manifest[preset][kind] = {"repo": "fixture", "revision": "revision", "files": {
            "inference.onnx": ocr_models.digest(model), "inference.yml": ocr_models.digest(meta)}}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(ocr_models, "MANIFEST", path)
    return tmp_path


def test_legacy_ocr_preferences_are_retired_without_losing_other_settings(tmp_path):
    (tmp_path / "config").mkdir()
    shutil.copyfile(ROOT / "config/development.yaml", tmp_path / "config/development.yaml")
    config = load_settings(tmp_path)
    config["ui"]["font_px"] = 27
    save_settings(config, tmp_path)
    path = tmp_path / "data/user-settings.json"
    old = json.loads(path.read_text(encoding="utf-8"))
    old.update(ocr_backend="openvino", ocr_model_preset="v5", story_context=True,
               main_content_only=True, umamusume_profile=True)
    path.write_text(json.dumps(old), encoding="utf-8")
    restored = load_settings(tmp_path)
    assert restored["ui"]["font_px"] == 27
    assert restored["ocr"] == config["ocr"]
    save_settings(restored, tmp_path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert not set(saved).intersection({"ocr_backend", "ocr_model_preset", "story_context",
                                        "main_content_only", "umamusume_profile"})


def test_resolve_checks_all_assets_and_official_parameters(assets):
    files, options, info = ocr_models.resolve_models({}, assets)
    assert files["dictionary"].read_text(encoding="utf-8").splitlines() == ["日", "本", "a"]
    assert options["det_db_box_thresh"] == 0.45
    assert options["det_db_max_candidates"] == 3000
    assert info["preset"] == "v6_small" and info["revisions"]["recognition"] == "revision"
    files["recognition"].write_bytes(b"corrupt")
    with pytest.raises(RuntimeError, match="校验失败"):
        ocr_models.resolve_models({}, assets)


def test_custom_recognition_requires_dictionary_and_takes_precedence(assets):
    options = {"recognition_model": "custom.onnx"}
    (assets / "custom.onnx").write_bytes(b"custom")
    with pytest.raises(ValueError, match="必须提供"):
        ocr_models.resolve_models({"onnx": options}, assets)
    (assets / "custom.txt").write_text("日\n", encoding="utf-8")
    options.update(dictionary="custom.txt", det_db_box_thresh=0.7)
    files, resolved, info = ocr_models.resolve_models({"onnx": options}, assets)
    assert files["recognition"] == assets / "custom.onnx"
    assert info["custom_overrides"] == ["recognition", "dictionary"]
    assert resolved["det_db_box_thresh"] == 0.7


def test_dictionary_corruption_is_not_silently_repaired(assets):
    files, _, _ = ocr_models.resolve_models({}, assets)
    files["dictionary"].write_text("wrong\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="校验失败"):
        ocr_models.resolve_models({}, assets)


def test_missing_model_does_not_fall_back_to_v5_or_download(assets, monkeypatch):
    files, _, _ = ocr_models.resolve_models({}, assets)
    files["detection"].unlink()
    monkeypatch.setattr(ocr_models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    with pytest.raises(RuntimeError, match="文件缺失"):
        ocr_models.resolve_models({}, assets)


def test_download_failure_preserves_existing_file_and_removes_temporary(tmp_path, monkeypatch):
    path = tmp_path / "model.onnx"
    path.write_bytes(b"existing")
    monkeypatch.setattr(ocr_models.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"bad"))
    sha = hashlib.sha256(b"new").hexdigest()
    with pytest.raises(RuntimeError, match="校验失败"):
        ocr_models.download(path, "https://example.invalid/model", sha)
    assert path.read_bytes() == b"existing"
    assert list(tmp_path.iterdir()) == [path]
    monkeypatch.setattr(ocr_models.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"new"))
    ocr_models.download(path, "https://example.invalid/model", sha)
    assert path.read_bytes() == b"new"
    monkeypatch.setattr(ocr_models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    ocr_models.download(path, "https://example.invalid/model", sha)


def test_prepare_repairs_dictionary_without_redownloading_valid_assets(assets, monkeypatch):
    monkeypatch.setattr(ocr_models.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected network"))
    files, _, _ = ocr_models.resolve_models({}, assets)
    files["dictionary"].unlink()
    ocr_models.prepare_models(assets)
    ocr_models.resolve_models({}, assets)


def test_tight_v6_boxes_keep_explanation_paragraph_and_manual_boundary():

    from umaocr.core import TextLine
    from umaocr.grouping import group_lines

    lines = [TextLine(text, 0.99, box) for text, box in (
        ('この項目をOFFにすることで「ストーリー」の視聴時や、育', (9, 6, 454, 19)),
        ('成オープニング、ムービーをスキップする時に確認メッセー', (9, 30, 453, 44)),
        ('ジが表示されないようになります', (9, 52, 253, 66)),
    )]
    groups = group_lines(lines)
    assert [len(g.members) for g in groups] == [3]
    groups = group_lines(lines, manual_boxes=[(0, 45, 460, 50)])
    assert [len(g.members) for g in groups] == [2, 1]
