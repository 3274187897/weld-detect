# coding: utf-8
import sys
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont
from PyQt5.QtWidgets import QApplication, QListWidgetItem

from qfluentwidgets import ListWidget


class ListView(ListWidget):

    def __init__(self, parent=None):
        super().__init__(parent)

        # 设置表格全局字体大小
        self.list_font = QFont()
        self.list_font.setPointSize(10)

        self.setAlternatingRowColors(True)
        self.setSelectRightClickedRow(True)
        
        # 确保垂直滚动条在需要时显示
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        
        # 启用自动换行，防止长文本被截断
        self.setWordWrap(True)

    def refreshData(self, data_item):
        item = QListWidgetItem(data_item)
        item.setFont(self.list_font)
        self.insertItem(0, item)

        # self.setStyleSheet("Demo{background: rgb(249, 249, 249)} ")


if __name__ == "__main__":
    app = QApplication(sys.argv)
    w = ListView()
    w.show()
    w.refreshData('白金之星')
    w.refreshData('绿色法皇')
    app.exec()
