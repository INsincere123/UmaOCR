import logging
import os
import sys

from PySide6.QtCore import QObject, QTimer, Signal
from PySide6.QtWidgets import QApplication, QMessageBox

from .core import ROOT, load_settings
from .engine import Engine
from .ui import ControlPanel


class EventBus(QObject):
    event = Signal(object)


def main():
    (ROOT / "logs").mkdir(exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(ROOT / "logs/application.log", encoding="utf-8"),
            logging.StreamHandler(),
        ],
    )
    app = QApplication(sys.argv)
    app.setApplicationName("UmaOCR")
    app.setStyle("Fusion")
    try:
        config = load_settings()
    except Exception as error:
        logging.exception("配置读取失败")
        if os.environ.get("UMAOCR_BAT_ERROR_HANDLER") != "1":
            QMessageBox.critical(
                None,
                "配置读取失败",
                f"请检查 config/development.yaml 和 data/user-settings.json：\n{error}",
            )
        return 1
    bus = EventBus()
    engine = Engine(config, bus.event.emit)
    panel = ControlPanel(config, engine, bus)
    QTimer.singleShot(100, engine.start_workers)
    # Strong references last until the Qt event loop exits.
    app.panel = panel
    app.engine = engine
    return app.exec()
