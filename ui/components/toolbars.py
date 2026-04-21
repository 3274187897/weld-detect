from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout
from qfluentwidgets import CardWidget, SubtitleLabel
from qfluentwidgets import FluentIcon as FIF
from widget.button_view import ButtonView
# from widget.combox_view import ComboxView
from widget.slider_view import SliderView
from widget.custom_style import LEFT_BUTTON_STYLE, BUTTON_STYLE, RIGHT_BUTTON_STYLE

class TopToolbar(CardWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(68)
        self.hbox_layout = QHBoxLayout(self)
        self.hbox_layout.setAlignment(Qt.AlignLeft)

        # 对比试块设置按钮
        self.reference_block_button = ButtonView(FIF.PAUSE_BOLD, "对比试块", 120, 42, LEFT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.reference_block_button)
        
        self.hbox_layout.addStretch(1)
        
        # 模型选择下拉框
        # self.model_combox = ComboxView()
        # self.hbox_layout.addWidget(self.model_combox)
        
        # 重置按钮
        self.reset_button = ButtonView(FIF.UPDATE, "重置", 84, 42, LEFT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.reset_button)
        
        # 重置参数按钮 (用于图片模式重置缩放/旋转)
        self.reset_view_button = ButtonView(FIF.SYNC, "复位", 84, 42, LEFT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.reset_view_button)
        
        # 框选按钮
        self.rect_select_button = ButtonView(FIF.FIT_PAGE, "框选", 84, 42, LEFT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.rect_select_button)
        
        # 拍照按钮
        self.camera_image_button = ButtonView(FIF.CAMERA, "拍照", 84, 42, LEFT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.camera_image_button)
        
        # 相机预测按钮
        self.predict_camera_button = ButtonView(FIF.CONSTRACT, "预测", 84, 42, LEFT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.predict_camera_button)
        
        self.hbox_layout.addStretch(1)
        
        # 选择本地图像按钮
        self.image_select_button = ButtonView(FIF.FOLDER, "选择", 84, 42, BUTTON_STYLE)
        self.hbox_layout.addWidget(self.image_select_button)
        
        # 删除按钮
        self.delete_button = ButtonView(FIF.DELETE, "删除", 84, 42, BUTTON_STYLE)
        self.hbox_layout.addWidget(self.delete_button)
        
        # 本地预测按钮
        self.predict_image_button = ButtonView(FIF.CONSTRACT, "预测", 84, 42, BUTTON_STYLE)
        self.hbox_layout.addWidget(self.predict_image_button)

class BottomToolbar(CardWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(68)
        self.hbox_layout = QHBoxLayout(self)
        self.hbox_layout.setAlignment(Qt.AlignLeft)

        # 放大按钮
        self.zoom_in_button = ButtonView(FIF.ZOOM_IN, "放大", 84, 42, RIGHT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.zoom_in_button)
        
        # 缩小按钮
        self.zoom_out_button = ButtonView(FIF.ZOOM_OUT, "缩小", 84, 42, RIGHT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.zoom_out_button)
        
        # 左旋按钮
        self.left_arrow_button = ButtonView(FIF.LEFT_ARROW, "左旋", 84, 42, RIGHT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.left_arrow_button)
        
        # 右旋按钮
        self.right_arrow_button = ButtonView(FIF.RIGHT_ARROW, "右旋", 84, 42, RIGHT_BUTTON_STYLE)
        self.hbox_layout.addWidget(self.right_arrow_button)
        
        self.hbox_layout.addStretch(1)
        
        # 对比度控制
        self.contrast_text_label = SubtitleLabel("对比度[50]")
        self.contrast_text_label.setStyleSheet("""
            SubtitleLabel {
                font-family: "Microsoft YaHei";
                color: #009FAA;
            }
        """)
        self.hbox_layout.addWidget(self.contrast_text_label)
        self.contrast_slider = SliderView()
        self.hbox_layout.addWidget(self.contrast_slider)
        
        self.hbox_layout.addStretch(1)
        
        # 亮度控制
        self.exposure_text_label = SubtitleLabel("亮度[50]")
        self.exposure_text_label.setStyleSheet("""
            SubtitleLabel {
                font-family: "Microsoft YaHei";
                color: #009FAA;
            }
        """)
        self.hbox_layout.addWidget(self.exposure_text_label)
        self.exposure_slider = SliderView()
        self.hbox_layout.addWidget(self.exposure_slider)
