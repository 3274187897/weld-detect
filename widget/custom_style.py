COMBOX_STYLE = """
    ComboBox {
        background-color: #347ECC;              /* 背景色 */
        border: none;                           /* 边框 */
        font-family: 'Microsoft YaHei';         /* 字体 */
        font-size: 19px;                        /* 字体大小 */
        color: white;                           /* 文字颜色 */
        border-radius: 0px;                     /* 圆角半径 */
    }
    ComboBox:hover {                            /* 鼠标悬停状态 */
        background-color: #409EFF;
    }
    ComboBox:pressed {                          /* 鼠标按下状态 */
        background-color: #409EFF;
    }
"""

BUTTON_STYLE = """
    PrimaryPushButton {
        background-color: #529B2E;              /* 背景色 */
        border: none;                           /* 边框 */
        font-family: 'Microsoft YaHei';         /* 字体 */
        font-size: 19px;                        /* 字体大小 */
        color: white;                           /* 文字颜色 */
        border-radius: 0px;                     /* 圆角半径 */
    }
    PrimaryPushButton:hover {                   /* 鼠标悬停状态 */
        background-color: #67C23A;
    }
    PrimaryPushButton:pressed {                 /* 鼠标按下状态 */
        background-color: #67C23A;
    }
"""

LEFT_BUTTON_STYLE = BUTTON_STYLE + """
    PrimaryPushButton {
        background-color: #347ECC;              /* 背景色 */
    }
    PrimaryPushButton:hover {                   /* 鼠标悬停状态 */
        background-color: #409EFF;
    }
    PrimaryPushButton:pressed {                 /* 鼠标按下状态 */
        background-color: #409EFF;
    }
"""

RIGHT_BUTTON_STYLE = BUTTON_STYLE + """
    PrimaryPushButton {
        background-color: #C35755;              /* 背景色 */
    }
    PrimaryPushButton:hover {                   /* 鼠标悬停状态 */
        background-color: #F56C6C;
    }
    PrimaryPushButton:pressed {                 /* 鼠标按下状态 */
        background-color: #F56C6C;
    }
"""
