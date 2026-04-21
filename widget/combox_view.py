# coding: utf-8
import sys

from PyQt5.QtGui import QIcon
from PyQt5.QtWidgets import QApplication

from qfluentwidgets import ComboBox, setCustomStyleSheet

from widget.custom_style import COMBOX_STYLE


class ComboxView(ComboBox):

    def __init__(self, parent=None):
        super().__init__(parent)

        self.setFixedSize(156, 42)
        self.setIcon(QIcon("../resource/model.png"))
        items = ['检测模型', '分类模型']
        self.addItems(items)
        self.setCurrentIndex(0)
        setCustomStyleSheet(self, COMBOX_STYLE, COMBOX_STYLE)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    w = ComboxView()
    w.show()
    app.exec()
