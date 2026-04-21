from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QHBoxLayout
from qfluentwidgets import CardWidget, TitleLabel

class HeaderWidget(CardWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setFixedHeight(72)
        self.setStyleSheet("""
            CardWidget {
                background-color: #D0E2FF;
            }
        """)
        self.head_hbox_layout = QHBoxLayout(self)
        self.head_hbox_layout.setAlignment(Qt.AlignCenter)
        self.logo_text_label = TitleLabel('射线缺陷智能检测与判读系统')
        self.logo_text_label.setStyleSheet("""
            LargeTitleLabel {
                font-family: "Microsoft YaHei";
            }
        """)
        self.head_hbox_layout.addWidget(self.logo_text_label)
