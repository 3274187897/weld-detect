# coding: utf-8
import sys

from PyQt5.QtGui import QPixmap
from qfluentwidgets import ImageLabel
from PyQt5.QtWidgets import QApplication


class ImageView(ImageLabel):

    def __init__(self, width, height, path, parent=None):
        super().__init__(parent)

        self.setImage(QPixmap(path))
        self.setBorderRadius(0, 0, 0, 0)
        self.setFixedSize(width, height)

    def refreshImage(self, width, height, path):
        # 支持 QPixmap 或文件路径
        if isinstance(path, QPixmap):
            self.setImage(path)
        else:
            self.setImage(QPixmap(path))
        self.setBorderRadius(0, 0, 0, 0)
        self.setFixedSize(width, height)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    w = ImageView(260, 150, "../resource/boqi.gif")
    w.refreshImage(260, 150, "../resource/Gyro.jpg")
    w.show()
    app.exec()
