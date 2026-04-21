# coding: utf-8
import sys
from PyQt5.QtGui import QFont, QBrush, QColor
from PyQt5.QtCore import Qt
from PyQt5.QtWidgets import QApplication, QTableWidgetItem, QHeaderView, QAbstractItemView

from qfluentwidgets import TableWidget


class TableView(TableWidget):

    def __init__(self, parent=None, title_show=True):
        super().__init__(parent)

        # 设置表格全局字体大小
        self.table_font = QFont()
        self.table_font.setPointSize(10)
        self.setBorderVisible(True)
        self.setBorderRadius(0)
        self.setWordWrap(False)
        self.resizeColumnsToContents()
        # 禁用所有编辑触发方式
        self.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.verticalHeader().hide()
        self.horizontalHeader().setVisible(title_show)
        self.setStyleSheet("""
            QTableWidget {
                border: 0.5px solid #eee;
                font-size: 11px;
            }
        """)

    def refreshData(self, rows_num, cols_num, height, head_labels, data_array):
        self.setRowCount(rows_num)
        self.setColumnCount(cols_num)
        self.setFixedHeight(height)
        self.setHorizontalHeaderLabels(head_labels)
        for i, data in enumerate(data_array):
            for j in range(cols_num):
                item = QTableWidgetItem(data[j])
                item.setTextAlignment(Qt.AlignCenter)
                item.setFont(self.table_font)
                if data[j] in ['缺陷数量', '0个', '1个', '2个', '3个', '4个', '5个', '6个', '7个', '8个', '9个']:
                    item.setBackground(QBrush(QColor(255, 220, 220)))
                if data[j] in ['缺陷类型', '未熔合', '未焊透', '气孔', '圆形缺陷', '条形缺陷']:
                    item.setBackground(QBrush(QColor(200, 255, 200)))
                self.setItem(i, j, item)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    head_labels = ['类型', '大小']
    data_array = [
        ['缺陷类型', '未熔合'],
        ['宽度(W)', '120'],
        ['深度(H)', '0.7']
    ]
    w = TableView()
    w.refreshData(3, 2, 170, head_labels, data_array)
    w.show()
    app.exec()
