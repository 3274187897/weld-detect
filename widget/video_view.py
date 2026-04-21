# coding: utf-8
import sys

from PyQt5.QtCore import Qt, QUrl
from PyQt5.QtWidgets import QApplication
from qfluentwidgets.multimedia import VideoWidget


class VideoView(VideoWidget):

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("检测区域框选操作示例")
        self.setFixedSize(1024, 768)
        self.setVideo(QUrl.fromLocalFile("../resource/video_test.mp4"))
        self.play()



if __name__ == "__main__":
    app = QApplication(sys.argv)

    w = VideoView()
    w.show()
    app.exec()
