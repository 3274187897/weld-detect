# coding: utf-8
import sys
from qfluentwidgets import FluentIcon as FIF
from PyQt5.QtWidgets import QApplication

from qfluentwidgets import PrimaryPushButton, setCustomStyleSheet
from widget.custom_style import LEFT_BUTTON_STYLE


class ButtonView(PrimaryPushButton):

    def __init__(self, icon, text, width, height, style, parent=None):
        super().__init__(parent)

        self.setIcon(icon)
        self.setText(text)
        self.setFixedSize(width, height)
        setCustomStyleSheet(self, style, style)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    w = ButtonView(FIF.SYNC, "重置", 120, 80, LEFT_BUTTON_STYLE)
    w.show()
    app.exec()
