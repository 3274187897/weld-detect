from PyQt5.QtCore import QRect, Qt
from PyQt5.QtGui import QPainter, QPen
from PyQt5.QtWidgets import QLabel
import platform
if platform.system() == 'Windows':
    class MyLabel(QLabel):
        x0 = 211
        y0 = 21
        x1 = 816
        y1 = 309
        flag = False
        show_draw = False
        m_scaleValue = 1.0

        # 鼠标点击事件
        def mousePressEvent(self, event):
            try:
                self.flag = True
                self.show_draw = True
                self.x0 = event.pos().x()
                self.y0 = event.pos().y()
            except Exception as e:
                print(f"Error in mousePressEvent: {e}")

        # 鼠标释放事件
        def mouseReleaseEvent(self, event):
            self.flag = False

        # 鼠标移动事件
        def mouseMoveEvent(self, event):
            if self.flag:
                # print(f"鼠标移动: x1={self.x1}, y1={self.y1}")  # 调试输出
                self.x1 = event.pos().x()
                self.y1 = event.pos().y()
                self.update()

        # 绘制事件
        def paintEvent(self, event):
            super().paintEvent(event)
            if self.show_draw:
                # print(f"绘制矩形: ({self.x0}, {self.y0}) -> ({self.x1}, {self.y1})")
                rect = QRect(self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0)
                # abs(self.x1 - self.x0), abs(self.y1 - self.y0)
                painter = QPainter(self)
                painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
                painter.drawRect(rect)

        def cancelDrawing(self):
            self.show_draw = False
            self.update()

        def wheelEvent(self, event):
            self.changeWheelValue(event.pos(), event.angleDelta().y())
            event.accept()

        def changeWheelValue(self, event, numSteps):

            # 保存当前缩放值
            oldScale = self.m_scaleValue
            print(oldScale)
            # 根据滚轮方向调整缩放值
            if numSteps > 0:
                self.m_scaleValue *= 1.1
            else:
                self.m_scaleValue *= 0.9
            # 限制缩放值的范围
            if self.m_scaleValue > 2.0:  # 设置一个合理的最大缩放值，可根据需求调整
                self.m_scaleValue = 2.0
            if self.m_scaleValue < 1.0:  # 设置一个合理的最小缩放值，可根据需求调整
                self.m_scaleValue = 1.0
            # self.update()
elif platform.system() == 'Linux':
    class MyLabel(QLabel):
        def __init__(self, parent=None):
            super().__init__(parent)
            # 设置固定矩形的坐标
            self.x0, self.y0 = 513, 232
            self.x1, self.y1 = 1436, 495
            self.m_scaleValue = 1.0

        def paintEvent(self, event):
            """绘制固定矩形"""
            super().paintEvent(event)
            painter = QPainter(self)
            painter.setPen(QPen(Qt.red, 2, Qt.SolidLine))
            rect = QRect(self.x0, self.y0, self.x1 - self.x0, self.y1 - self.y0)
            painter.drawRect(rect)

        def wheelEvent(self, event):
            """缩放功能"""
            self.changeWheelValue(event.angleDelta().y())
            event.accept()

        def changeWheelValue(self, numSteps):
            """控制缩放比例"""
            oldScale = self.m_scaleValue
            print(oldScale)
            if numSteps > 0:
                self.m_scaleValue *= 1.1
            else:
                self.m_scaleValue *= 0.9
            self.m_scaleValue = max(1.0, min(self.m_scaleValue, 2.0))
