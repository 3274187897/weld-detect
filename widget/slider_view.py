# coding: utf-8
import sys

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication
from qfluentwidgets import Slider


class SliderView(Slider):

    def __init__(self, parent=None):
        super().__init__(parent)
        # 水平方向
        self.setOrientation(Qt.Horizontal)
        # 控件宽度
        self.setFixedWidth(200)
        # 设置最小值
        self.setMinimum(0)
        # 设置最大值
        self.setMaximum(100)
        # 步长
        self.setSingleStep(5)
        # 设置当前值
        self.setValue(50)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    w = SliderView()
    w.show()
    app.exec()
