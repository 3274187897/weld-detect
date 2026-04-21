import datetime
import platform

import cv2
import numpy as np
from PyQt5.QtCore import QTimer

from PyQt5.QtGui import QImage, QPixmap
from PyQt5 import QtCore

from driver import mvsdk

SCROLLBAR_POLICY = QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff


class CameraCapture:
    def __init__(self, parent=None):
        self.ui = parent.center_middle_camera_widget
        # 初始化
        self.similarity_widget = None
        self.image_path = None

        # 创建场景和图像项，用于在graphicsView中显示相机图像
        self.scene = None
        self.pixmap_item = None

        # 对比度
        self.camera_contrast = 100
        # 亮度（Gamma）
        self.camera_gamma = 100

        # 相机初始化标志
        self.camera_initialized = False
        # 关闭标志位
        self.close_initialized = False
        # 相机设备列表
        self.DevList = None
        # 相机
        self.Camera = None
        # 分配RGB buffer，用来存放ISP输出的图像
        self.pFrameBuffer = None
        # 计算水平和垂直偏移量
        self.x_offset = None
        self.y_offset = None
        # 视频Pixmap的尺寸信息
        self.video_width = None
        self.video_height = None
        # 读取配置文件
        # self.settings = QSettings("./config/config.ini", QSettings.Format.IniFormat)
        # 文件保存路径
        # self.save_path = self.settings.value("savepath", "./photos/")
        # print("保存路径：", self.save_path)

        # 使用定时器控制显示视频的帧率（必须在camera_init之前创建）
        self.timer_camera = QTimer()
        self.timer_camera.timeout.connect(self.update_frame)
        # self.timer_camera.stop()
        # self.timer_camera.start(60)

        # 初始化相机
        self.camera_init()
        # 获取时间和数字来命名照片
        # self.read_config()

    def camera_init(self):
        if self.camera_initialized:
            print("Camera already initialized, skipping initialization.")
            return
        self.DevList = mvsdk.CameraEnumerateDevice()
        if len(self.DevList) < 1:
            print("No camera was found!")
            return
        # 打开相机
        try:
            # 初始化摄像头
            self.Camera = mvsdk.CameraInit(self.DevList[0])
            # 应用相机参数
            mvsdk.CameraSetContrast(self.Camera, self.camera_contrast)
            mvsdk.CameraSetGamma(self.Camera, self.camera_gamma)
            # 处理帧率的变化
            mvsdk.CameraSetFrameSpeed(self.Camera, 60)
            # 处理饱和度的变化
            mvsdk.CameraSetSaturation(self.Camera, 100)
        except mvsdk.CameraException as e:
            print(f"CameraInit Failed({e.error_code}): {e.message}")
            return
        # 获取相机特性描述
        cap = mvsdk.CameraGetCapability(self.Camera)
        # 判断是黑白相机还是彩色相机,True为黑白相机,False为彩色相机
        mono_camera = cap.sIspCapacity.bMonoSensor != 0
        if mono_camera:
            mvsdk.CameraSetIspOutFormat(self.Camera, mvsdk.CAMERA_MEDIA_TYPE_MONO8)
        else:
            mvsdk.CameraSetIspOutFormat(self.Camera, mvsdk.CAMERA_MEDIA_TYPE_BGR8)
        # 相机模式设置为连续采集
        mvsdk.CameraSetTriggerMode(self.Camera, 0)
        # 设置自动曝光,曝光时间30s
        mvsdk.CameraSetAeState(self.Camera, 1)
        mvsdk.CameraSetExposureTime(self.Camera, 30 * 1000)
        # 让SDK内部取图线程开始工作
        mvsdk.CameraPlay(self.Camera)

        # 计算RGB buffer所需的大小，这里直接按照相机的最大分辨率来分配
        frame_buffer_size = (
                cap.sResolutionRange.iWidthMax
                * cap.sResolutionRange.iHeightMax
                * (1 if mono_camera else 3)
        )
        # 分配RGB buffer，用来存放ISP输出的图像
        self.pFrameBuffer = mvsdk.CameraAlignMalloc(frame_buffer_size)
        # 设置相机已初始化标志
        self.camera_initialized = True
        # 启动定时器，开始获取图像
        self.timer_camera.start(60)  # 设置帧率，单位为毫秒

    # 获取图像
    def update_frame(self):
        print("^&^&^&^&^&^&^&^&^&^&^&^&^&^&^&^&")
        try:
            # 从相机获取图像
            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(self.Camera, 200)
            mvsdk.CameraImageProcess(
                self.Camera, pRawData, self.pFrameBuffer, FrameHead
            )
            mvsdk.CameraReleaseImageBuffer(self.Camera, pRawData)
            if platform.system() == "Windows":
                mvsdk.CameraFlipFrameBuffer(self.pFrameBuffer, FrameHead, 1)

            # 转换帧数据为 numpy 数组
            frame_data = (mvsdk.c_ubyte * FrameHead.uBytes).from_address(
                self.pFrameBuffer
            )
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            frame = frame.reshape(
                (
                    FrameHead.iHeight,
                    FrameHead.iWidth,
                    1 if FrameHead.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3,
                )
            )

            # 如果相机是彩色的，将BGR转换为RGB
            if FrameHead.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_BGR8:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # 调整图像尺寸
            frame = cv2.resize(frame, (1024, 480), interpolation=cv2.INTER_LINEAR)
            # 在这里进一步调整图像大小，例如将图像缩小到原来的一半（可根据需求调整比例）
            new_width = int(frame.shape[1] / 4.0 * 3.0)
            new_height = int(frame.shape[0] / 4.0 * 3.0)
            frame = cv2.resize(frame, (new_width, new_height))
            # 转换为 QImage
            if FrameHead.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8:
                img = QImage(
                    frame.data,
                    frame.shape[1],
                    frame.shape[0],
                    frame.strides[0],
                    QImage.Format.Format_Grayscale8,
                )
            else:
                img = QImage(
                    frame.data,
                    frame.shape[1],
                    frame.shape[0],
                    frame.strides[0],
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
                # 这样可以确保视频流始终居中，不受之前场景设置的影响
                self.ui.view.setSceneRect(QtCore.QRectF())
                self.ui.view.fitInView(
                    self.pixmap_item, Qt.AspectRatioMode.KeepAspectRatio
                )
                print("视频流pixmap_item已创建并居中")
            else:
                # 更新已有的pixmap
                self.pixmap_item.setPixmap(pixmap)

            print("===================================")

            self.ui.view.setHorizontalScrollBarPolicy(SCROLLBAR_POLICY)
            self.ui.view.setVerticalScrollBarPolicy(SCROLLBAR_POLICY)

            # 获取graphicsView的尺寸信息
            view_width = self.ui.view.width()
            view_height = self.ui.view.height()

            # 获取视频Pixmap的尺寸信息
            self.video_width = pixmap.width()
            self.video_height = pixmap.height()
            # 计算水平和垂直偏移量
            self.x_offset = (view_width - self.video_width) // 2
            self.y_offset = (view_height - self.video_height) // 2
        except KeyboardInterrupt:
            print("程序被用户中断")
            self.camera_clean()
        except mvsdk.CameraException as e:
            if e.error_code != mvsdk.CAMERA_STATUS_TIME_OUT:
                print(f"CameraGetImageBuffer failed({e.error_code}): {e.message}")

    def read_config(self):
        print("可以读取config")

    def set_camera_brightness(self, value):
        """设置相机亮度（Gamma），范围0-100"""
        if self.camera_initialized and self.Camera:
            try:
                # 将滑块值(0-100)映射到相机参数范围
                self.camera_gamma = int(value * 2)  # 0-200范围
                mvsdk.CameraSetGamma(self.Camera, self.camera_gamma)
                print(f"相机亮度设置为: {self.camera_gamma}")
            except Exception as e:
                print(f"设置相机亮度失败: {e}")

    def set_camera_contrast(self, value):
        """设置相机对比度，范围0-100"""
        if self.camera_initialized and self.Camera:
            try:
                # 将滑块值(0-100)映射到相机参数范围
                self.camera_contrast = int(value * 2)  # 0-200范围
                mvsdk.CameraSetContrast(self.Camera, self.camera_contrast)
                print(f"相机对比度设置为: {self.camera_contrast}")
            except Exception as e:
                print(f"设置相机对比度失败: {e}")

    # 拍照
    def take_photo(self):
        nowtime = datetime.datetime.now().strftime("%Y%m%d%H%M%S%f")[
            :-3
        ]  # 使用毫秒级时间戳
        try:
            pRawData, FrameHead = mvsdk.CameraGetImageBuffer(self.Camera, 2000)
            mvsdk.CameraImageProcess(
                self.Camera, pRawData, self.pFrameBuffer, FrameHead
            )
            mvsdk.CameraReleaseImageBuffer(self.Camera, pRawData)

            if platform.system() == "Windows":
                mvsdk.CameraFlipFrameBuffer(self.pFrameBuffer, FrameHead, 1)

            frame_data = (mvsdk.c_ubyte * FrameHead.uBytes).from_address(
                self.pFrameBuffer
            )
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            frame = frame.reshape(
                (
                    FrameHead.iHeight,
                    FrameHead.iWidth,
                    1 if FrameHead.uiMediaType == mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3,
                )
            )

            # 调整图像尺寸
            capture_frame = cv2.resize(
                frame, (1024, 480), interpolation=cv2.INTER_LINEAR
            )

            # 再次调整到显示尺寸（和update_frame中一致）
            new_width = int(capture_frame.shape[1] / 4.0 * 3.0)
            new_height = int(capture_frame.shape[0] / 4.0 * 3.0)
            capture_frame = cv2.resize(capture_frame, (new_width, new_height))

            # 检查是否有框选区域
            if hasattr(self.ui.view, "x0") and hasattr(
                    self.ui.view, "x1"
            ):
                # 红框坐标是场景坐标，需要转换为图像坐标
                # 场景坐标就是pixmap坐标（因为pixmap_item位置在(0,0)）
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
                    print("红框区域无效，使用整个图像")
            else:
                # 没有框选区域，使用整个图像
                cropped_frame = capture_frame
                print("未检测到红框，使用整个图像")

            save_path = f"{self.save_path}/{nowtime}.jpg"
            cv2.imwrite(save_path, cropped_frame)

            # 设置图像预览
            thumbnail_size = (90, 45)  # 调整预览图像的大小
            thumbnail = cv2.resize(cropped_frame, thumbnail_size)  # 调整图像大小
            thumbnail = cv2.cvtColor(thumbnail, cv2.COLOR_BGR2RGB)  # 转换为RGB格式
            image = QImage(
                thumbnail.data,
                thumbnail.shape[1],
                thumbnail.shape[0],
                thumbnail.strides[0],
                QImage.Format.Format_RGB888,
            )
            print(f"截取视频画面图片成功，保存到: {save_path}")
            return save_path  # 返回保存的路径
        except mvsdk.CameraException as e:
            print("CameraGetImageBuffer failed({}): {}".format(e.error_code, e.message))
            return None
        except Exception as e:
            print(f"拍照过程中发生错误: {e}")
            return None

    def camera_clean(self):
        """清理相机资源"""
        # 释放相机资源
        try:
            if self.camera_initialized and self.Camera is not None:
                print("Releasing camera and buffer")
                mvsdk.CameraUnInit(self.Camera)
                mvsdk.CameraAlignFree(self.pFrameBuffer)
                if hasattr(self, "timer_camera"):
                    self.timer_camera.stop()
                # 重置标志变量
                self.camera_initialized = False
        except Exception as e:
            print("Error during cleanup:", e)

    def __del__(self):
        self.camera_clean()

    def open_camera(self):
        """打开相机"""
        try:
            self.camera = cv2.VideoCapture(self.camera_index)
            if self.camera.isOpened():
                # 设置相机分辨率（可选）
                self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
                self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)
                print(f"相机 {self.camera_index} 已打开")
                return True
            else:
                print(f"无法打开相机 {self.camera_index}")
                return False
        except Exception as e:
            print(f"打开相机出错: {e}")
            return False

    def get_frame(self):
        """获取当前帧"""
        if self.camera is None or not self.camera.isOpened():
            return None

        ret, frame = self.camera.read()
        if ret:
            # 将 BGR 转换为 RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return frame_rgb
        return None

    def release_camera(self):
        """释放相机资源"""
        if hasattr(self, "camera") and self.camera is not None:
            self.camera.release()
            self.camera = None
            print("相机已释放")


if __name__ == "__main__":
    print("Camera capture")
    camera = CameraCapture()
    camera.camera_init()
