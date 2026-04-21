from PyQt5.QtWidgets import QVBoxLayout, QHBoxLayout
from qfluentwidgets import CardWidget, SubtitleLabel
from widget.table_view import TableView
from widget.list_view import ListView

class RightPanel(CardWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.right_vbox_layout = QVBoxLayout(self)

        # 1.2.3.1 检测结果
        self.detect_card_widget = CardWidget(self)
        self.detect_card_widget.setFixedHeight(50)
        self.detect_hbox_layout = QHBoxLayout(self.detect_card_widget)
        self.right_vbox_layout.addWidget(self.detect_card_widget)
        self.detect_text_label = SubtitleLabel('检测结果')
        self.detect_hbox_layout.addWidget(self.detect_text_label)

        # 1.2.3.2 检测结果表格
        # 注意：TableView(self, False) 需要传入 parent
        self.detect_table = TableView(self, False)
        self.right_vbox_layout.addWidget(self.detect_table)

        # 1.2.3.3 知识库信息
        self.qa_info_widget = CardWidget(self)
        self.qa_info_widget.setFixedHeight(50)
        self.qa_info_hbox_layout = QHBoxLayout(self.qa_info_widget)
        self.qa_info_label = SubtitleLabel('知识库信息')
        self.qa_info_hbox_layout.addWidget(self.qa_info_label)
        self.right_vbox_layout.addWidget(self.qa_info_widget)

        # 1.2.3.4 知识库信息列表
        self.knowledge_list = ListView()
        self.right_vbox_layout.addWidget(self.knowledge_list)
