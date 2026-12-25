"""Model rows and reset confirmation owned by the control panel."""

import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QRadioButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .builtin_models import BUILTINS, recommended_model
from .gpu_info import detect_gpus
from .model_config import DEFAULT_MODEL
from .model_download import SOURCES
from .model_import import builtin_files_present, model_path, read_registry


class ModelManagement(QWidget):
    gpuDetected = Signal(object)
    startupChecked = Signal(bool)

    def __init__(self, panel):
        super().__init__()
        self.panel = panel
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        service = QGroupBox("翻译服务")
        layout.addWidget(service)
        api_row = QHBoxLayout(service)
        self.api_enabled = QCheckBox("API 翻译")
        self.api_enabled.toggled.connect(panel.api_toggled)
        self.api_config = QPushButton("配置 API…")
        self.api_config.clicked.connect(panel.configure_api)
        self.api_status = QLabel()
        self.api_status.setTextFormat(Qt.TextFormat.PlainText)
        api_row.addWidget(self.api_enabled)
        api_row.addWidget(self.api_status, 1)
        api_row.addWidget(self.api_config)
        self.local_group = QGroupBox("本地模型")
        layout.addWidget(self.local_group)
        self.local_layout = QVBoxLayout(self.local_group)
        layout = self.local_layout
        self.builtin_toggle = QToolButton()
        self.builtin_toggle.setText("内置模型管理")
        self.builtin_toggle.setCheckable(True)
        self.builtin_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.builtin_toggle.setArrowType(Qt.ArrowType.RightArrow)
        layout.addWidget(self.builtin_toggle)
        self.builtin_body = QWidget()
        builtin_layout = QVBoxLayout(self.builtin_body)
        builtin_layout.setContentsMargins(0, 0, 0, 0)
        self.builtin_body.hide()
        self.builtin_toggle.toggled.connect(self.builtin_body.setVisible)
        self.builtin_toggle.toggled.connect(lambda expanded: self.builtin_toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow))
        layout.addWidget(self.builtin_body)
        self.startup_notice_checked = False
        self.probe_worker = None
        self.closing = False
        self.gpus = []
        self.browsed = False
        self.pending_recommendation = None
        self.recommended = recommended_model()
        self.hardware = QLabel("正在读取显卡信息…")
        self.hardware.setWordWrap(True)
        self.hardware.setTextFormat(Qt.TextFormat.PlainText)
        builtin_layout.addWidget(self.hardware)
        self.gpu_choice = QComboBox()
        self.gpu_choice.hide()
        self.gpu_choice.setPlaceholderText("此前显卡不可用，请重新选择")
        self.gpu_choice.currentIndexChanged.connect(self.gpu_changed)
        builtin_layout.addWidget(self.gpu_choice)
        self.builtin_choice = QComboBox()
        current = panel.config["translation"]["model"]
        for name, spec in BUILTINS.items():
            if name == "hy-mt2:7b-q4_k_m":
                self.builtin_choice.insertSeparator(self.builtin_choice.count())
            self.builtin_choice.addItem(spec.label, name)
        self.builtin_choice.setCurrentIndex(max(0, self.builtin_choice.findData(current)))
        self.builtin_choice.currentIndexChanged.connect(self.browse_builtin)
        builtin_layout.addWidget(self.builtin_choice)
        self.builtin_rows = QVBoxLayout()
        builtin_layout.addLayout(self.builtin_rows)
        self.rows = QVBoxLayout()
        layout.addLayout(self.rows)
        self.progress = QLabel()
        self.progress.setWordWrap(True)
        self.progress.hide()
        self.layout().addWidget(self.progress)
        self.controls = {}
        self.row_widgets = {}
        self.refresh()
        self.gpuDetected.connect(self.receive_gpus)
        self.startupChecked.connect(self.finish_startup_check)
        QTimer.singleShot(0, self.scan_gpus)

    def scan_gpus(self):
        if self.closing or self.panel.engine.stop.is_set() or self.probe_worker is not None:
            return
        def run():
            try:
                devices = detect_gpus()
            except Exception:
                devices = []
            try:
                self.gpuDetected.emit(devices)
                root = Path(self.panel.config["translation"].get("registry_root", self.panel.engine.root))
                self.startupChecked.emit(builtin_files_present(root))
            except RuntimeError:
                pass  # The panel can close while the bounded probe finishes.
        self.probe_worker = threading.Thread(target=run, name="umaocr-gpu-probe")
        self.probe_worker.start()

    def finish_startup_check(self, has_builtin):
        if self.startup_notice_checked:
            return
        self.startup_notice_checked = True
        if (self.closing or self.panel.engine.stop.is_set() or has_builtin
                or self.panel.config["translation"].get("backend") == "api"):
            return
        self.panel.show_missing_builtin_notice()

    def stop_workers(self):
        self.closing = True
        if self.probe_worker is not None:
            self.probe_worker.join(6)
            if self.probe_worker.is_alive():
                raise RuntimeError("显卡检测尚未停止，请稍后重试退出")

    def receive_gpus(self, devices):
        if self.closing or self.panel.engine.stop.is_set():
            return
        self.gpus = devices
        self.gpu_choice.blockSignals(True)
        self.gpu_choice.clear()
        for gpu in devices:
            self.gpu_choice.addItem(f"{gpu['name']} · {gpu['memory_mib'] / 1024:g} GiB", gpu["uuid"])
        saved = self.panel.config["translation"].get("gpu_uuid", "")
        index = self.gpu_choice.findData(saved) if saved else -1
        if index < 0 and devices and not saved:
            index = max(range(len(devices)), key=lambda i: devices[i]["memory_mib"])
        self.gpu_choice.setCurrentIndex(index)
        self.gpu_choice.setVisible(len(devices) > 1 or bool(saved and index < 0))
        self.gpu_choice.blockSignals(False)
        self.update_recommendation()

    def gpu_changed(self):
        if self.panel.engine.model_state not in ("unloaded", "failed"):
            return
        self.panel.config["translation"]["gpu_uuid"] = self.gpu_choice.currentData() or ""
        self.panel.persist()
        self.update_recommendation()

    def update_recommendation(self):
        settings = self.panel.config["translation"]
        selected = self.gpu_choice.currentData()
        gpu = next((item for item in self.gpus if item["uuid"] == selected), None)
        self.recommended = recommended_model(gpu["memory_mib"] if gpu and settings.get("device") != "CPU" else 0)
        text = (f"你的显卡：{gpu['name']} · {gpu['memory_mib'] / 1024:g} GiB 总显存" if gpu
                else "未检测到可用的 NVIDIA 显卡。")
        if settings.get("gpu_uuid") and not gpu:
            text = "此前选择的显卡当前不可用，请重新选择显卡或使用 CPU。"
        if settings.get("device") == "CPU":
            text = "当前使用 CPU。"
        self.hardware.setText(text)
        if not settings.get("_model_selection_explicit", True) and not self.browsed:
            self.pending_recommendation = self.recommended
            self.builtin_choice.blockSignals(True)
            self.builtin_choice.setCurrentIndex(self.builtin_choice.findData(self.recommended))
            self.builtin_choice.blockSignals(False)
        self.refresh()

    def browse_builtin(self):
        self.browsed = True
        self.refresh()

    def apply_initial_recommendation(self):
        settings = self.panel.config["translation"]
        if (not settings.get("gpu_uuid") and self.gpu_choice.currentData()
                and settings.get("backend") != "api"
                and self.panel.engine.model_state in ("unloaded", "failed")):
            settings["gpu_uuid"] = self.gpu_choice.currentData()
            self.panel.persist()
        if (not settings.get("_model_selection_explicit", True) and settings.get("backend") != "api"
                and self.panel.engine.model_state in ("unloaded", "failed")):
            # Apply at an explicit load/start boundary, never halfway through editing.
            name = self.selected_builtin() if self.browsed else self.pending_recommendation or recommended_model()
            self.panel.engine.select_model(name)
            settings["_model_selection_explicit"] = True
            self.panel.persist()

    def selected_builtin(self):
        return self.builtin_choice.currentData() or DEFAULT_MODEL

    def use_builtin(self):
        name = self.selected_builtin()
        if self.panel.engine.model_available(name):
            try:
                self.panel.engine.select_model(name)
                self.panel.config["translation"]["_model_selection_explicit"] = True
                self.panel.persist()
                self.refresh()
            except (ValueError, OSError) as error:
                self.set_progress(str(error))
        else:
            self.panel.download_builtin_model()

    def set_progress(self, text):
        self.progress.setText(text)
        self.progress.setVisible(bool(text))

    def refresh(self, state=None):
        engine = self.panel.engine
        state = state if isinstance(state, str) else engine.model_state
        ready = state in ("unloaded", "failed")
        api = self.panel.config["translation"].get("backend") == "api"
        self.api_enabled.blockSignals(True)
        self.api_enabled.setChecked(api)
        self.api_enabled.blockSignals(False)
        editable = state in ("unloaded", "loaded", "failed")
        self.api_enabled.setEnabled(editable)
        self.api_config.setEnabled(editable)
        self.local_group.setVisible(not api)
        self.api_status.setText(("已连接" if state == "loaded" else "未连接") if api else "当前使用本地模型")
        if api:
            ready = False
        self.builtin_choice.setEnabled(not api and state in ("unloaded", "failed"))
        self.gpu_choice.setEnabled(not api and state in ("unloaded", "failed"))
        root = Path(self.panel.config["translation"].get("registry_root", engine.root))
        try:
            records = read_registry(root)
        except (ValueError, OSError):
            records = None
        sources = engine.model_sources.copy()
        builtin = self.selected_builtin()
        imported = [name for name in sources if name not in BUILTINS]
        available = set()
        if records is not None:
            for model in (*BUILTINS, *imported):
                try:
                    model_path(model, root, records=records)
                except (ValueError, OSError):
                    continue
                available.add(model)
        records = records or {}
        for index in range(self.builtin_choice.count()):
            name = self.builtin_choice.itemData(index)
            if name in BUILTINS:
                markers = (["推荐"] if name == self.recommended else []) + (["已下载"] if name in available else [])
                trait = ("复杂文本，占用更高、响应较慢" if name.startswith("hy-mt2:7b-") else
                         "低占用" if name.endswith("q4_k_m") else
                         "精度与占用均衡" if name.endswith("q6_k") else "量化损失更小")
                label = BUILTINS[name].label + " · " + trait + (f"（{' · '.join(markers)}）" if markers else "")
                if self.builtin_choice.itemText(index) != label:
                    self.builtin_choice.setItemText(index, label)
        wanted = {builtin, *imported}
        for model in self.row_widgets.keys() - wanted:
            widget = self.row_widgets.pop(model)
            (self.builtin_rows if model in BUILTINS else self.rows).removeWidget(widget)
            widget.hide()
            widget.deleteLater()
            del self.controls[model]
        selected = self.panel.config["translation"]["model"]
        presets = self.panel.config["translation"].get("model_presets", {})
        for model in (builtin, *imported):
            if model not in self.row_widgets:
                self._create_row(model)
            controls = self.controls[model]
            source = records.get(model, {}).get("source", sources.get(model, ""))
            active = model == selected
            exists = model in available
            status = "已加载" if not api and active and state == "loaded" else "未加载" if exists else "文件缺失"
            if model in BUILTINS:
                if model not in records:
                    source = str(root / BUILTINS[model].path)
                controls["description"].setText(f"状态：{status} · 下载大小：{BUILTINS[model].size / 1e9:.2f} GB")
                self.builtin_path_label.setText(source)
                editable = not api and state == "unloaded"
                controls["path"].setEnabled(editable)
                controls["detect"].setEnabled(editable)
                controls["download"].setText("当前使用" if active and exists else "选用此模型" if exists else "下载并选用")
                controls["download"].setEnabled(editable and not (active and exists))
            else:
                label = Path(source).name or model
                preset = presets.get(model, {}).get("name")
                controls["description"].setText(
                    f"{label} · {status}\n{source or '未登记路径'}" + (f"\n预设：{preset}" if preset else "")
                )
                controls["preset"].setEnabled(ready)
                controls["remove"].setEnabled(ready or (not api and active and state == "loaded"))
        for index, model in enumerate(imported):
            widget = self.row_widgets[model]
            if self.rows.indexOf(widget) != index:
                self.rows.removeWidget(widget)
                self.rows.insertWidget(index, widget)

    def _create_row(self, model):
        box = QWidget()
        vertical = QVBoxLayout(box)
        vertical.setContentsMargins(0, 4, 0, 4)
        description = QLabel()
        description.setWordWrap(True)
        description.setTextFormat(Qt.TextFormat.PlainText)
        vertical.addWidget(description)
        buttons = QHBoxLayout()
        vertical.addLayout(buttons)
        controls = {"description": description}

        def button(key, title, action):
            widget = QPushButton(title)
            widget.clicked.connect(action)
            buttons.addWidget(widget)
            controls[key] = widget

        if model in BUILTINS:
            button("path", "选择文件…", lambda: self.panel.import_local_model(builtin=True))
            button("detect", "检测", self.panel.detect_builtin_model)
            button("download", "", self.use_builtin)
            details = QPushButton("详细信息")
            details.setCheckable(True)
            path_label = QLabel()
            path_label.setWordWrap(True)
            path_label.setTextFormat(Qt.TextFormat.PlainText)
            path_label.hide()
            details.toggled.connect(path_label.setVisible)
            buttons.addWidget(details)
            vertical.addWidget(path_label)
            self.builtin_path_label = path_label
        else:
            button("preset", "导入预设…", lambda: self.panel.import_model_preset(model))
            button("remove", "卸载", lambda: self.panel.remove_local_model(model))
        self.controls[model] = controls
        self.row_widgets[model] = box
        (self.builtin_rows if model in BUILTINS else self.rows).addWidget(box)


class ModelDownloadDialog(QDialog):
    def __init__(self, parent, source="modelscope", model=DEFAULT_MODEL):
        super().__init__(parent)
        self.setWindowTitle("下载内置 Hy-MT2 模型")
        layout = QVBoxLayout(self)
        spec = BUILTINS[model]
        layout.addWidget(QLabel(f"{spec.label} · {spec.size / 1e9:.2f} GB"))
        layout.addWidget(QLabel("选择下载源"))
        self.source = QComboBox()
        for key, (label, _) in SOURCES.items():
            self.source.addItem(label, key)
        index = self.source.findData(source)
        self.source.setCurrentIndex(max(0, index))
        layout.addWidget(self.source)
        hint = QLabel("下载到软件默认模型目录，校验完成后即可加载使用。")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        cancel = QPushButton("取消")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.confirm = QPushButton("下载并选用")
        self.confirm.clicked.connect(self.accept)
        buttons.addWidget(self.confirm)


class ResetDialog(QDialog):
    def __init__(self, parent):
        super().__init__(parent)
        self.setWindowTitle("重置 UmaOCR")
        self.resize(520, 280)
        layout = QVBoxLayout(self)
        group = QButtonGroup(self)
        self.settings_only = QRadioButton("仅清空设置")
        self.all_data = QRadioButton("清空设置及全部用户数据")
        for radio in (self.settings_only, self.all_data):
            group.addButton(radio)
            layout.addWidget(radio)
        self.settings_only.setChecked(True)
        self.details = QLabel()
        self.details.setWordWrap(True)
        layout.addWidget(self.details)
        self.all_data.toggled.connect(self.update_details)
        self.update_details()
        buttons = QHBoxLayout()
        layout.addLayout(buttons)
        cancel = QPushButton("取消")
        cancel.setDefault(True)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self.confirm = QPushButton("重置并退出")
        self.confirm.clicked.connect(self.accept)
        buttons.addWidget(self.confirm)

    def update_details(self):
        self.details.setText(
            "恢复界面、区域与绑定、识别、翻译参数、模型预设及下载源默认值，清除已保存的 API 密钥。\n"
            + ("同时清空模型登记、个人词典及禁用记录、自动译文、人工修正与全部历史；人工修正和历史无法撤销。\n"
               if self.all_data.isChecked() else "保留模型登记、个人词典、自动译文、人工修正与历史。\n")
            + "两种方式均保留模型权重、识别模型、运行库、内置词典、日志和报告。完成后退出，下次请手动启动。"
        )
