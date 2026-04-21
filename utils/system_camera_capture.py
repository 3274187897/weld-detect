"""
系统相机捕获模块
使用新的相机接口架构
"""

import datetime
import platform
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5 import QtCore
import cv2
import numpy as np

from utils.camera_interface import CameraManager

SCROLLBAR_POLICY = QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff


class CameraCapture:
    """相机捕获类，使用统一的相机接口"""
    
    def __init__(self, parent=None, camera_type="system"):
        self.ui = parent.center_middle_camera_widget
        # 初始化
        self.similarity_widget = None
        self.image_path = None

        # 创建场景和图像项，用于在graphicsView中显示相机图像
        self.scene = None
        self.pixmap_item = None

        # 对比度
        self.camera_contrast = 50
        # 亮度（Gamma）
        self.camera_gamma = 50
        
        # 保存原始图像用于调整
        self.original_frame = None
        self.current_frame = None

        # 使用统一的相机管理器
        self.camera_manager = CameraManager(parent, camera_type)
        self.camera = self.camera_manager.get_camera()

        # 使用定时器控制显示视频的帧率
        self.timer_camera = QTimer()
        self.timer_camera.timeout.connect(self.update_frame)
        
        # 初始化相机
        self.camera_init()

    def camera_init(self):
        """初始化相机"""
        if self.camera.initialize():
            self.timer_camera.start(30)  # 30ms间隔，约33fps
            return True
        return False

    def update_frame(self):
        """更新视频帧"""
        try:
            # 从相机获取图像
            frame = self.camera.get_frame()
            if frame is None:
                return

            # 保存原始图像
            self.original_frame = frame.copy()
            self.current_frame = frame.copy()

            # 调整图像尺寸以适应显示
            frame = cv2.resize(frame, (1024, 480), interpolation=cv2.INTER_LINEAR)
            new_width = int(frame.shape[1] / 4.0 * 3.0)
            new_height = int(frame.shape[0] / 4.0 * 3.0)
            frame = cv2.resize(frame, (new_width, new_height))

            # 转换为 QImage
            if len(frame.shape) == 2:  # 灰度图像
                img = QImage(
                    frame.data,
                    frame.shape[1],
                    frame.shape[0],
                    frame.strides[0],
                    QImage.Format.Format_Grayscale8,
                )
            else:  # 彩色图像
                # 确保是RGB格式（OpenCV使用BGR）
                if frame.shape[2] == 3:
                    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                else:
                    rgb_frame = frame
                    
                img = QImage(
                    rgb_frame.data,
                    rgb_frame.shape[1],
                    rgb_frame.shape[0],
                    rgb_frame.strides[0],
                    QImage.Format.Format_RGB888,
                )

            # 将 QImage 转为 QPixmap
            pixmap = QPixmap.fromImage(img)

            # 使用QGraphicsScene和QGraphicsPixmapItem显示图像
            if self.scene is None:
                from PyQt5 import QtWidgets
                from PyQt5.QtCore import Qt

                self.scene = QtWidgets.QGraphicsScene()
                self.ui.view.setScene(self.scene)

            if self.pixmap_item is None:
                from PyQt5 import QtWidgets
                from PyQt5.QtCore import Qt

                self.pixmap_item = QtWidgets.QGraphicsPixmapItem(pixmap)
                self.scene.addItem(self.pixmap_item)

                # 每次创建pixmap_item时，重置sceneRect并居中显示
                self.ui.view.setSceneRect(QtCore.QRectF())
                self.ui.view.fitInView(
                    self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
                )
                print("视频流pixmap_item已创建并居中")
            else:
                # 更新已有的pixmap
                self.pixmap_item.setPixmap(pixmap)

            self.ui.view.setHorizontalScrollBarPolicy(SCROLLBAR_POLICY)
            self.ui.view.setVerticalScrollBarPolicy(SCROLLBAR_POLICY)

        except Exception as e:
            print(f"更新视频帧失败: {e}")

    def set_camera_brightness(self, value):
        """设置相机亮度"""
        self.camera_gamma = value
        self.camera.set_brightness(value)

    def set_camera_contrast(self, value):
        """设置相机对比度"""
        self.camera_contrast = value
        self.camera.set_contrast(value)

    def take_photo(self):
        """拍照"""
        nowtime = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")[:-3]
        frame = self.camera.take_photo()
        
        if frame is not None:
            # OpenCV 默认使用 BGR 格式
            # 此处不进行 BGR -> RGB 转换，因为外部调用者通常使用 cv2.imwrite 保存，该函数期望 BGR
            # 如果之前进行了转换导致颜色奇怪，是因为保存时再次被当作 BGR 处理了
            bgr_frame = frame
            
            # 调整图像尺寸
            capture_frame = cv2.resize(
                bgr_frame, (1024, 480), interpolation=cv2.INTER_LINEAR
            )
            
            # 再次调整到显示尺寸
            new_width = int(capture_frame.shape[1] / 4.0 * 3.0)
            new_height = int(capture_frame.shape[0] / 4.0 * 3.0)
            capture_frame = cv2.resize(capture_frame, (new_width, new_height))
            
            # 检查是否有框选区域
            if hasattr(self.ui.view, "x0") and hasattr(self.ui.view, "x1"):
                # 红框坐标是场景坐标，需要转换为图像坐标
                x0 = int(max(0, self.ui.view.x0))
                y0 = int(max(0, self.ui.view.y0))
                x1 = int(min(new_width, self.ui.view.x1))
                y1 = int(min(new_height, self.ui.view.y1))
                
                # 检查是否有有效的框选区域
                if x0 < x1 and y0 < y1 and x1 > 0 and y1 > 0:
                    cropped_frame = capture_frame[y0:y1, x0:x1]
                    print(f"截取红框区域: x0={x0}, y0={y0}, x1={x1}, y1={y1}")
                else:
                    # 无效区域，使用整个图像
                    cropped_frame = capture_frame
            else:
                cropped_frame = capture_frame
            
            return cropped_frame, nowtime
        
        return None, None

    def camera_clean(self):
        """清理相机资源"""
        # 检查QTimer是否存在且有效
        if hasattr(self, 'timer_camera') and self.timer_camera is not None:
            try:
                self.timer_camera.stop()
            except RuntimeError:
                # QTimer可能已经被删除
                pass
        if self.camera:
            self.camera.release()

    def __del__(self):
        """析构函数"""
        try:
            self.camera_clean()
        except Exception:
            # 忽略析构函数中的任何异常
            pass

    def open_camera(self):
        """打开相机"""
        return self.camera.start_capture()

    def get_frame(self):
        """获取当前帧"""
        return self.camera.get_frame()

    def release_camera(self):
        """释放相机"""
        self.camera.release()