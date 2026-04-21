import sys

from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QApplication
from qfluentwidgets import CardWidget, SubtitleLabel

# from utils.camera_capture import CameraCapture  # 工业相机版本（需要海康SDK）
from utils.system_camera_capture import CameraCapture  # 系统相机版本（使用OpenCV）

from widget.graphics_view import GraphicsView
from ui.main_window_ops import MainWindowOpsMixin

from ui.components.header import HeaderWidget
from ui.components.left_panel import LeftPanel
from ui.components.right_panel import RightPanel
from ui.components.toolbars import TopToolbar, BottomToolbar

class MainWindow(MainWindowOpsMixin, QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("MainView")
        self.setWindowTitle(" ")

        # 1. 窗体布局
        self.main_vbox_layout = QVBoxLayout(self)
        self.main_vbox_layout.setContentsMargins(0, 0, 0, 0)
        self.main_vbox_layout.setSpacing(0)

        # 1.1 Header
        self.header = HeaderWidget(self)
        self.main_vbox_layout.addWidget(self.header)

        # 1.2 Body
        self.body_card_widget = CardWidget(self)
        self.main_vbox_layout.addWidget(self.body_card_widget)
        self.body_hbox_layout = QHBoxLayout(self.body_card_widget)

        # 1.2.1 左侧区域
        self.left_panel = LeftPanel(self)
        self.body_hbox_layout.addWidget(self.left_panel, 1)

        # 1.2.2 中部区域
        self.center_card_widget = CardWidget(self)
        self.body_hbox_layout.addWidget(self.center_card_widget, 4)
        self.center_vbox_layout = QVBoxLayout(self.center_card_widget)

        # 1.2.2.1 上部工具条
        self.top_toolbar = TopToolbar(self)
        self.center_vbox_layout.addWidget(self.top_toolbar)

        # 1.2.2.2 中部焊缝检测区域
        self.center_middle_camera_widget = GraphicsView()
        self.center_vbox_layout.addWidget(self.center_middle_camera_widget)

        # 1.2.2.3 底部工具条
        self.bottom_toolbar = BottomToolbar(self)
        self.center_vbox_layout.addWidget(self.bottom_toolbar)

        # 1.2.2.4 底部版权
        self.center_bottom_card_widget = CardWidget(self)
        self.center_bottom_card_widget.setFixedHeight(56)
        self.center_bottom_hbox_layout = QHBoxLayout(self.center_bottom_card_widget)
        self.center_bottom_hbox_layout.setAlignment(Qt.AlignCenter)
        self.copyright_text_label = SubtitleLabel('版权所有 © 浙大宁波理工学院')
        self.copyright_text_label.setStyleSheet("""
            SubtitleLabel {
                font-family: "Microsoft YaHei";
                color: #777;
            }
        """)
        self.center_bottom_hbox_layout.addWidget(self.copyright_text_label)
        self.center_vbox_layout.addWidget(self.center_bottom_card_widget)

        # 1.2.3 右侧区域
        self.right_panel = RightPanel(self)
        self.body_hbox_layout.addWidget(self.right_panel, 1)

        # 映射旧的引用以保持方法逻辑不变 (也可在大规模重构中直接修改方法)
        self.color_card_table = self.left_panel.color_card_table
        self.scale_table = self.left_panel.scale_table
        self.run_info_list = self.left_panel.run_info_list
        self.colour_card_image_label = self.left_panel.colour_card_image_label
        self.scale_image_label = self.left_panel.scale_image_label
        
        self.reference_block_button = self.top_toolbar.reference_block_button
        # self.model_combox = self.top_toolbar.model_combox
        self.reset_button = self.top_toolbar.reset_button
        self.reset_view_button = self.top_toolbar.reset_view_button
        self.rect_select_button = self.top_toolbar.rect_select_button
        self.camera_image_button = self.top_toolbar.camera_image_button
        self.predict_camera_button = self.top_toolbar.predict_camera_button
        self.image_select_button = self.top_toolbar.image_select_button
        self.delete_button = self.top_toolbar.delete_button
        self.predict_image_button = self.top_toolbar.predict_image_button
        
        self.zoom_in_button = self.bottom_toolbar.zoom_in_button
        self.zoom_out_button = self.bottom_toolbar.zoom_out_button
        self.left_arrow_button = self.bottom_toolbar.left_arrow_button
        self.right_arrow_button = self.bottom_toolbar.right_arrow_button
        self.contrast_slider = self.bottom_toolbar.contrast_slider
        self.exposure_slider = self.bottom_toolbar.exposure_slider
        self.contrast_text_label = self.bottom_toolbar.contrast_text_label
        self.exposure_text_label = self.bottom_toolbar.exposure_text_label
        
        self.detect_table = self.right_panel.detect_table

        # ========== 信号连接 ==========
        self.reference_block_button.clicked.connect(self.onReferenceBlock)
        self.reset_button.clicked.connect(self.onReset)
        self.reset_view_button.clicked.connect(self.onResetView)
        self.rect_select_button.clicked.connect(self.onRectSelect)
        self.camera_image_button.clicked.connect(self.onCameraImage)
        self.predict_camera_button.clicked.connect(self.onPredictCamera)
        self.image_select_button.clicked.connect(self.onImageSelect)
        self.delete_button.clicked.connect(self.onDelete)
        self.predict_image_button.clicked.connect(self.onPredictImage)
        
        self.zoom_in_button.clicked.connect(self.onZoomIn)
        self.zoom_out_button.clicked.connect(self.onZoomOut)
        self.left_arrow_button.clicked.connect(self.onLeftArrow)
        self.right_arrow_button.clicked.connect(self.onRightArrow)
        self.contrast_slider.valueChanged.connect(self.onContrast)
        self.exposure_slider.valueChanged.connect(self.onExposure)

        # ========== 摄像头初始化操作 ========== #
        # 标志：True=视频流模式，False=图片模式
        self.is_graphics_mode = True
        # 初始化系统相机
        self.camera = CameraCapture(self)
        # ========== 摄像头初始化操作 ========== #

        # 控件初始化
        self.setup_ui()


if __name__ == '__main__':
    # 用来防止多进程卡死
    #multiprocessing.freeze_support()

    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    print(window.width(), window.height())
    sys.exit(app.exec())
