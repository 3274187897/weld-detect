from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QVBoxLayout, QHBoxLayout
from qfluentwidgets import CardWidget, SubtitleLabel
from widget.image_view import ImageView
from widget.table_view import TableView
from widget.list_view import ListView

class LeftPanel(CardWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.left_vbox_layout = QVBoxLayout(self)

        # 1.2.1.1 黑度对比色卡文字标签
        self.colour_card_widget = CardWidget(self)
        self.colour_card_widget.setFixedHeight(50)
        self.colour_card_hbox_layout = QHBoxLayout(self.colour_card_widget)
        self.left_vbox_layout.addWidget(self.colour_card_widget)
        self.colour_card_text_label = SubtitleLabel('黑度色卡')
        self.colour_card_hbox_layout.addWidget(self.colour_card_text_label)

        # 1.2.1.2 黑度对比色卡图像
        self.colour_card_image_widget = CardWidget(self)
        self.colour_card_image_hbox_layout = QHBoxLayout(self.colour_card_image_widget)
        self.left_vbox_layout.addWidget(self.colour_card_image_widget)
        self.colour_card_image_label = ImageView(260, 150, QPixmap("resource/boqi.gif"))
        self.colour_card_image_hbox_layout.addWidget(self.colour_card_image_label)

        # 1.2.1.3 色卡黑度值表格
        self.color_card_table = TableView()
        self.left_vbox_layout.addWidget(self.color_card_table)

        # 1.2.1.4 标尺刻度标签
        self.scale_widget = CardWidget(self)
        self.scale_widget.setFixedHeight(50)
        self.scale_hbox_layout = QHBoxLayout(self.scale_widget)
        self.left_vbox_layout.addWidget(self.scale_widget)
        self.scale_text_label = SubtitleLabel('标尺刻度')
        self.scale_hbox_layout.addWidget(self.scale_text_label)

        # 1.2.1.5 标尺刻度图像
        self.scale_image_widget = CardWidget(self)
        self.scale_image_hbox_layout = QHBoxLayout(self.scale_image_widget)
        self.left_vbox_layout.addWidget(self.scale_image_widget)
        self.scale_image_label = ImageView(260, 50, QPixmap("resource/Gyro.jpg"))
        self.scale_image_hbox_layout.addWidget(self.scale_image_label)

        # 1.2.1.6 标尺刻度表格
        self.scale_table = TableView()
        self.left_vbox_layout.addWidget(self.scale_table)

        # 1.2.1.7 运行信息标签文字
        self.exec_info_widget = CardWidget(self)
        self.exec_info_widget.setFixedHeight(50)
        self.exec_info_hbox_layout = QHBoxLayout(self.exec_info_widget)
        self.left_vbox_layout.addWidget(self.exec_info_widget)
        self.exec_info_label = SubtitleLabel('运行信息')
        self.exec_info_hbox_layout.addWidget(self.exec_info_label)

        # 1.2.1.8 运行信息列表
        self.run_info_list = ListView()
        self.left_vbox_layout.addWidget(self.run_info_list, 1) # 添加权重，让其占用更多剩余空间
        
        # 知识库信息标题 (原本在右侧，按代码看是在left_vbox也可以，但原代码在1.2.3.3又加了一次)
        # 修正：原代码1.2.3.3中也将qa_info_widget添加到了left_vbox_layout，这可能是个bug
        # self.left_vbox_layout.addWidget(self.qa_info_widget) 
