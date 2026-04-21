from PyQt5.QtWidgets import (QApplication, QGraphicsView, QGraphicsScene,
                             QGraphicsRectItem, QGraphicsPixmapItem, QMainWindow, QWidget,
                             QVBoxLayout, QFrame)  # 导入QFrame
from PyQt5.QtGui import (QPainter, QPen, QPixmap, QMouseEvent,
                         QWheelEvent)
from PyQt5.QtCore import (QRectF, QPointF, QRect, Qt)
import sys

class MyGraphicsView(QGraphicsView):
    def __init__(self, parent=None):
        super().__init__(parent)
        # 初始化矩形坐标（缩小初始坐标，避免超出视图范围，测试更友好）
        self.x0 = 20
        self.y0 = 20
        self.x1 = 200
        self.y1 = 200
        self.flag = False  # 鼠标是否按下
        self.show_draw = True  # 强制初始显示矩形（解决无框问题）
        self.m_scaleValue = 1.0  # 缩放比例

        # 初始化Graphics View相关组件
        self.scene = QGraphicsScene(self)  # 场景
        self.setScene(self.scene)  # 绑定场景到View
        self.rect_item = None  # 绘制的矩形项
        self.pixmap_item = None  # 图像项（用于显示背景图）

        # 配置View的渲染属性（PyQt5兼容）
        self.setRenderHint(QPainter.Antialiasing)  # 抗锯齿
        self.setRenderHint(QPainter.SmoothPixmapTransform)  # 平滑缩放图像
        self.setDragMode(QGraphicsView.NoDrag)  # 关闭默认拖曳模式

        # 初始化矩形项（确保添加到场景并显示，解决无框问题）
        self._init_rect_item()
        # 设置场景范围（确保矩形在视图可见范围内，解决无框问题）
        self.scene.setSceneRect(0, 0, 1000, 800)  # 覆盖足够大的范围

    # ========== 新增：初始化矩形项（确保矩形被正确创建和显示） ==========
    def _init_rect_item(self):
        """初始化矩形项，设置显眼的画笔属性"""
        self.rect_item = QGraphicsRectItem()
        # 设置红色粗画笔（更容易看到，解决无框问题）
        self.rect_item.setPen(QPen(
            Qt.red,
            3,  # 画笔宽度加大
            Qt.SolidLine,
            Qt.SquareCap,
            Qt.MiterJoin
        ))
        self.rect_item.setVisible(True)  # 强制显示
        self.scene.addItem(self.rect_item)  # 添加到场景
        self._update_rect_item()  # 初始化矩形位置

    # ========== 核心：坐标转换工具 ==========
    def map_view_to_scene(self, point):
        """将View的像素坐标转换为Scene的逻辑坐标"""
        return self.mapToScene(point)

    def map_scene_to_view(self, point):
        """将Scene的逻辑坐标转换为View的像素坐标"""
        return self.mapFromScene(point)

    # ========== 重写鼠标按下事件 ==========
    def mousePressEvent(self, event: QMouseEvent):
        try:
            if event.button() == Qt.LeftButton and self.isEnabled():
                self.flag = True
                self.show_draw = True
                self.rect_item.setVisible(True)  # 确保鼠标按下时矩形显示
                # 方案1：用Scene坐标（推荐，适配缩放）
                scene_pos = self.map_view_to_scene(event.pos())
                self.x0 = scene_pos.x()
                self.y0 = scene_pos.y()
                # 方案2：用View坐标（测试用，注释上面3行，取消下面2行注释）
                # self.x0 = event.pos().x()
                # self.y0 = event.pos().y()
        except Exception as e:
            print(f"Error in mousePressEvent: {e}")
        super().mousePressEvent(event)  # 保留父类的事件处理

    # ========== 重写鼠标释放事件 ==========
    def mouseReleaseEvent(self, event: QMouseEvent):
        if event.button() == Qt.LeftButton:
            self.flag = False
        super().mouseReleaseEvent(event)

    # ========== 重写鼠标移动事件 ==========
    def mouseMoveEvent(self, event: QMouseEvent):
        if self.flag and self.show_draw:
            # 方案1：用Scene坐标
            scene_pos = self.map_view_to_scene(event.pos())
            self.x1 = scene_pos.x()
            self.y1 = scene_pos.y()
            # 方案2：用View坐标（测试用，注释上面3行，取消下面2行注释）
            # self.x1 = event.pos().x()
            # self.y1 = event.pos().y()
            self._update_rect_item()  # 更新矩形
        super().mouseMoveEvent(event)

    # ========== 辅助：更新绘制的矩形项 ==========
    def _update_rect_item(self):
        """根据x0,y0,x1,y1更新场景中的矩形项（处理坐标反转）"""
        if self.rect_item is not None and self.show_draw:
            # 构建QRectF，确保矩形始终正常显示（处理x0>x1或y0>y1）
            rect = QRectF(
                min(self.x0, self.x1), min(self.y0, self.y1),
                abs(self.x1 - self.x0), abs(self.y1 - self.y0)
            )
            self.rect_item.setRect(rect)

    # ========== 取消绘制 ==========
    def cancelDrawing(self):
        self.show_draw = False
        if self.rect_item is not None:
            self.rect_item.hide()  # 隐藏矩形
        self.update()

    # ========== 重写滚轮事件 ==========
    def wheelEvent(self, event: QWheelEvent):
        # PyQt6：angleDelta()返回QPoint，y()获取垂直偏移
        num_steps = event.angleDelta().y()
        mouse_pos = event.pos()
        self.changeWheelValue(mouse_pos, num_steps)
        event.accept()  # 接受事件，阻止传递

    # ========== 缩放逻辑（以鼠标为中心缩放） ==========
    def changeWheelValue(self, mouse_pos, num_steps):
        old_scale = self.m_scaleValue
        # 调整缩放值（步长1.1，范围1.0~2.0）
        if num_steps > 0:
            self.m_scaleValue *= 1.1
        else:
            self.m_scaleValue *= 0.9
        self.m_scaleValue = max(1.0, min(self.m_scaleValue, 2.0))

        # 应用缩放（以鼠标位置为中心）
        if self.m_scaleValue != old_scale:
            scene_pos = self.map_view_to_scene(mouse_pos)
            scale_factor = self.m_scaleValue / old_scale
            self.scale(scale_factor, scale_factor)
            # 修正视图位置，确保鼠标位置不变
            new_scene_pos = self.map_view_to_scene(mouse_pos)
            delta = scene_pos - new_scene_pos
            self.translate(delta.x(), delta.y())

        # 缩放后更新矩形
        if self.show_draw and self.rect_item is not None:
            self._update_rect_item()

    # ========== 可选：设置背景图像 ==========
    def setPixmap(self, pixmap: QPixmap):
        """添加图像到场景（对应QLabel的setPixmap）"""
        if self.pixmap_item is not None:
            self.scene.removeItem(self.pixmap_item)
        self.pixmap_item = QGraphicsPixmapItem(pixmap)
        self.scene.addItem(self.pixmap_item)
        self.scene.setSceneRect(QRectF(pixmap.rect()))

# ========== 测试/调用示例：主窗口代码 ==========
class MainWindow(QMainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("MyGraphicsView 测试（PyQt6）")
        self.resize(1000, 800)  # 设置主窗口大小，确保视图有足够空间

        # 创建中心部件和布局
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        self.verticalLayout = QVBoxLayout(central_widget)

        # 初始化MyGraphicsView（对应你原代码的调用逻辑）
        self.graphicsView = MyGraphicsView(parent=central_widget)
        self.graphicsView.setEnabled(True)

        # 配置尺寸策略（保留你原有的配置）
        sizePolicy = self.graphicsView.sizePolicy()
        sizePolicy.setHorizontalStretch(5)
        sizePolicy.setVerticalStretch(5)
        sizePolicy.setHeightForWidth(self.graphicsView.sizePolicy().hasHeightForWidth())
        self.graphicsView.setSizePolicy(sizePolicy)

        # 保留你原有的样式和框架设置
        self.graphicsView.setMinimumSize(0, 0)
        self.graphicsView.setFocusPolicy(Qt.NoFocus)
        self.graphicsView.setStyleSheet("border:0px;")  # 去掉边框
        # 修复错误：使用QFrame.NoFrame（QGraphicsView继承自QFrame）
        self.graphicsView.setFrameShape(QFrame.NoFrame)  # 去掉框架

        # 将视图添加到布局（设置拉伸因子，确保占满空间）
        self.verticalLayout.addWidget(self.graphicsView)
        self.verticalLayout.setStretchFactor(self.graphicsView, 1)  # 占满布局

# ========== 运行程序 ==========
if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())