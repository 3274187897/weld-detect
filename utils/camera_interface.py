"""
相机接口定义文件
支持系统相机和工业相机的统一接口
"""

from abc import ABC, abstractmethod
from PyQt5.QtCore import QTimer
from PyQt5.QtGui import QImage, QPixmap
import cv2
import numpy as np


class CameraInterface(ABC):
    """相机接口基类"""
    
    def __init__(self, parent=None):
        self.parent = parent
        self.camera_initialized = False
        self.timer_camera = QTimer()
        
    @abstractmethod
    def initialize(self):
        """初始化相机"""
        pass
    
    @abstractmethod
    def start_capture(self):
        """开始捕获图像"""
        pass
    
    @abstractmethod
    def stop_capture(self):
        """停止捕获图像"""
        pass
    
    @abstractmethod
    def get_frame(self):
        """获取一帧图像"""
        pass
    
    @abstractmethod
    def take_photo(self):
        """拍照"""
        pass
    
    @abstractmethod
    def set_brightness(self, value):
        """设置亮度"""
        pass
    
    @abstractmethod
    def set_contrast(self, value):
        """设置对比度"""
        pass
    
    @abstractmethod
    def release(self):
        """释放相机资源"""
        pass


class SystemCamera(CameraInterface):
    """系统相机实现（使用OpenCV）"""
    
    def __init__(self, parent=None, camera_index=0):
        super().__init__(parent)
        self.camera_index = camera_index
        self.cap = None
        self.frame_width = 640
        self.frame_height = 480
        
    def initialize(self):
        """初始化系统相机"""
        try:
            self.cap = cv2.VideoCapture(self.camera_index)
            if not self.cap.isOpened():
                print(f"无法打开系统相机 {self.camera_index}")
                return False
                
            # 设置相机参数
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.frame_width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.frame_height)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            
            self.camera_initialized = True
            print(f"系统相机 {self.camera_index} 初始化成功")
            return True
            
        except Exception as e:
            print(f"系统相机初始化失败: {e}")
            return False
    
    def start_capture(self):
        """开始捕获图像"""
        if self.camera_initialized and self.cap:
            self.timer_camera.start(30)  # 30ms间隔，约33fps
            return True
        return False
    
    def stop_capture(self):
        """停止捕获图像"""
        if hasattr(self, 'timer_camera'):
            self.timer_camera.stop()
    
    def get_frame(self):
        """获取一帧图像"""
        if not self.camera_initialized or not self.cap:
            return None
            
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None
    
    def take_photo(self):
        """拍照"""
        if not self.camera_initialized or not self.cap:
            return None
            
        ret, frame = self.cap.read()
        if ret:
            return frame
        return None
    
    def set_brightness(self, value):
        """设置亮度（系统相机的亮度设置）"""
        if self.cap:
            # OpenCV的亮度设置范围通常是-100到100
            brightness_value = int((value - 50) * 2)  # 将0-100映射到-100到100
            self.cap.set(cv2.CAP_PROP_BRIGHTNESS, brightness_value)
    
    def set_contrast(self, value):
        """设置对比度（系统相机的对比度设置）"""
        if self.cap:
            # OpenCV的对比度设置范围通常是0到2
            contrast_value = value / 50.0  # 将0-100映射到0-2
            self.cap.set(cv2.CAP_PROP_CONTRAST, contrast_value)
    
    def release(self):
        """释放相机资源"""
        self.stop_capture()
        if self.cap:
            self.cap.release()
            self.cap = None
        self.camera_initialized = False


class IndustrialCamera(CameraInterface):
    """工业相机实现（使用海康SDK）"""
    
    def __init__(self, parent=None):
        super().__init__(parent)
        try:
            from driver import mvsdk
            self.mvsdk = mvsdk
            self.sdk_available = True
        except (ImportError, OSError):
            self.sdk_available = False
            self.mvsdk = None
            
        self.Camera = None
        self.DevList = None
        self.pFrameBuffer = None
        
    def initialize(self):
        """初始化工业相机"""
        if not self.sdk_available:
            print("工业相机SDK不可用")
            return False
            
        try:
            self.DevList = self.mvsdk.CameraEnumerateDevice()
            if len(self.DevList) < 1:
                print("未找到工业相机")
                return False
                
            # 初始化相机
            self.Camera = self.mvsdk.CameraInit(self.DevList[0])
            
            # 设置相机参数
            self.mvsdk.CameraSetContrast(self.Camera, 100)
            self.mvsdk.CameraSetGamma(self.Camera, 100)
            self.mvsdk.CameraSetFrameSpeed(self.Camera, 60)
            self.mvsdk.CameraSetSaturation(self.Camera, 100)
            
            # 获取相机能力
            cap = self.mvsdk.CameraGetCapability(self.Camera)
            mono_camera = cap.sIspCapacity.bMonoSensor != 0
            
            if mono_camera:
                self.mvsdk.CameraSetIspOutFormat(self.Camera, self.mvsdk.CAMERA_MEDIA_TYPE_MONO8)
            else:
                self.mvsdk.CameraSetIspOutFormat(self.Camera, self.mvsdk.CAMERA_MEDIA_TYPE_BGR8)
                
            # 设置连续采集模式
            self.mvsdk.CameraSetTriggerMode(self.Camera, 0)
            self.mvsdk.CameraSetAeState(self.Camera, 1)
            self.mvsdk.CameraSetExposureTime(self.Camera, 30 * 1000)
            
            # 启动相机
            self.mvsdk.CameraPlay(self.Camera)
            
            # 分配缓冲区
            frame_buffer_size = (
                cap.sResolutionRange.iWidthMax
                * cap.sResolutionRange.iHeightMax
                * (1 if mono_camera else 3)
            )
            self.pFrameBuffer = self.mvsdk.CameraAlignMalloc(frame_buffer_size)
            
            self.camera_initialized = True
            print("工业相机初始化成功")
            return True
            
        except Exception as e:
            print(f"工业相机初始化失败: {e}")
            return False
    
    def start_capture(self):
        """开始捕获图像"""
        if self.camera_initialized and self.sdk_available:
            self.timer_camera.start(60)  # 60ms间隔
            return True
        return False
    
    def stop_capture(self):
        """停止捕获图像"""
        if hasattr(self, 'timer_camera'):
            self.timer_camera.stop()
    
    def get_frame(self):
        """获取一帧图像"""
        if not self.camera_initialized or not self.sdk_available:
            return None
            
        try:
            pRawData, FrameHead = self.mvsdk.CameraGetImageBuffer(self.Camera, 200)
            self.mvsdk.CameraImageProcess(
                self.Camera, pRawData, self.pFrameBuffer, FrameHead
            )
            self.mvsdk.CameraReleaseImageBuffer(self.Camera, pRawData)
            
            if platform.system() == "Windows":
                self.mvsdk.CameraFlipFrameBuffer(self.pFrameBuffer, FrameHead, 1)
                
            # 转换为numpy数组
            frame_data = (self.mvsdk.c_ubyte * FrameHead.uBytes).from_address(
                self.pFrameBuffer
            )
            frame = np.frombuffer(frame_data, dtype=np.uint8)
            frame = frame.reshape((
                FrameHead.iHeight,
                FrameHead.iWidth,
                1 if FrameHead.uiMediaType == self.mvsdk.CAMERA_MEDIA_TYPE_MONO8 else 3,
            ))
            
            # 如果是彩色图像，转换颜色空间
            if FrameHead.uiMediaType == self.mvsdk.CAMERA_MEDIA_TYPE_BGR8:
                frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                
            return frame
            
        except Exception as e:
            print(f"获取工业相机图像失败: {e}")
            return None
    
    def take_photo(self):
        """拍照"""
        return self.get_frame()
    
    def set_brightness(self, value):
        """设置亮度"""
        if self.camera_initialized and self.Camera:
            try:
                gamma_value = int(value * 2)  # 0-100映射到0-200
                self.mvsdk.CameraSetGamma(self.Camera, gamma_value)
            except Exception as e:
                print(f"设置工业相机亮度失败: {e}")
    
    def set_contrast(self, value):
        """设置对比度"""
        if self.camera_initialized and self.Camera:
            try:
                contrast_value = int(value * 2)  # 0-100映射到0-200
                self.mvsdk.CameraSetContrast(self.Camera, contrast_value)
            except Exception as e:
                print(f"设置工业相机对比度失败: {e}")
    
    def release(self):
        """释放相机资源"""
        self.stop_capture()
        if self.Camera and self.sdk_available:
            try:
                self.mvsdk.CameraUnInit(self.Camera)
                if self.pFrameBuffer:
                    self.mvsdk.CameraAlignFree(self.pFrameBuffer)
            except Exception as e:
                print(f"释放工业相机资源失败: {e}")
        self.camera_initialized = False


class CameraManager:
    """相机管理器，负责创建和切换不同类型的相机"""
    
    def __init__(self, parent=None, camera_type="system"):
        """
        初始化相机管理器
        
        Args:
            parent: 父窗口
            camera_type: 相机类型 ("system" 或 "industrial")
        """
        self.parent = parent
        self.camera_type = camera_type
        self.camera = None
        self.create_camera()
        
    def create_camera(self):
        """根据类型创建相机实例"""
        if self.camera_type == "system":
            self.camera = SystemCamera(self.parent)
            print("使用系统相机")
        elif self.camera_type == "industrial":
            self.camera = IndustrialCamera(self.parent)
            print("使用工业相机")
        else:
            # 默认使用系统相机
            self.camera = SystemCamera(self.parent)
            print("默认使用系统相机")
    
    def switch_camera(self, camera_type):
        """切换相机类型"""
        if self.camera:
            self.camera.release()
            
        self.camera_type = camera_type
        self.create_camera()
        
        # 初始化新相机
        return self.camera.initialize()
    
    def get_camera(self):
        """获取当前相机实例"""
        return self.camera
    
    def __getattr__(self, name):
        """代理所有方法调用到当前相机实例"""
        if self.camera:
            return getattr(self.camera, name)
        raise AttributeError(f"'CameraManager' object has no attribute '{name}'")