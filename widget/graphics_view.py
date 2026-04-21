# coding: utf-8
import sys

from PyQt5 import QtWidgets, QtCore, QtGui
from PyQt5.QtGui import QPixmap, QPainter
from PyQt5.QtWidgets import QApplication, QGraphicsView, QGraphicsScene, QGraphicsEllipseItem, QVBoxLayout, QWidget, \
    QGraphicsPixmapItem
from PyQt5.QtCore import Qt


class GraphicsView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)

        self.vbox_layout = QVBoxLayout()
        self.setLayout(self.vbox_layout)
        # 设置无边框
        self.setStyleSheet("QWidget { border: none; }")
        # 加载图片
        self.pixmap = None
        # 在场景中添加一个图片图形项
        self.pixmap_item = None
        # 创建一个场景
        self.scene = QGraphicsScene()
        # 创建一个视图
        self.view = QGraphicsView()
        self.view.setScene(self.scene)
        self.vbox_layout.addWidget(self.view)
        # 设置对齐方式为居中
        self.view.setAlignment(Qt.AlignCenter)
        # 设置渲染提示，启用平滑渲染
        self.view.setRenderHint(QPainter.SmoothPixmapTransform)
        # 将指定的矩形适配到视图中
        self.view.fitInView(self.scene.sceneRect(), Qt.KeepAspectRatioByExpanding)
        # 禁用水平和垂直滚动条
        self.view.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.view.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # 设置拖拽模式为手形滚动
        self.view.setDragMode(QGraphicsView.ScrollHandDrag)
        # 设置视图更新模式为最小视口更新
        self.view.setViewportUpdateMode(QGraphicsView.MinimalViewportUpdate)
        # 设置场景的可视区域
        self.view.setSceneRect(self.scene.itemsBoundingRect())


    def refreshImage(self, path):
        # 清除原图片并加载新图片
        self.scene.clear()
        # 加载图片
        self.pixmap = QPixmap(path)
        # 在场景中添加一个图片图形项
        self.pixmap_item = QGraphicsPixmapItem(self.pixmap)
        # 重置图片项变换（包括旋转和平移）
        self.pixmap_item.setTransform(QtGui.QTransform())
        # 确保位置归零
        self.pixmap_item.setPos(0, 0)
        # 重置视图的滚动位置
        self.view.setSceneRect(self.pixmap_item.boundingRect())
        self.view.ensureVisible(self.pixmap_item)
        # 完整显示图片并居中
        self.view.fitInView(
            self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
        )
        self.view.centerOn(self.pixmap_item)
        # 强制重绘
        self.view.viewport().update()

        self.scene.addItem(self.pixmap_item)
        self.scene.update()


if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = GraphicsView()
    window.refreshImage("../resource/Gyro.jpg")
    #window.setGeometry(100, 100, 400, 300)
    window.show()
    sys.exit(app.exec_())
