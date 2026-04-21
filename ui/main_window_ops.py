import os

import cv2
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtWidgets import QFileDialog, QGraphicsScene

from widget.video_view import VideoView
from weld_detect.weld_pipeline import run_weld_pipeline


current_zoom = 1.0


class MainWindowOpsMixin:
    def setup_ui(self):
        black_card_pixmap = QPixmap(260, 150)
        black_card_pixmap.fill(Qt.black)
        self.colour_card_image_label.refreshImage(260, 150, black_card_pixmap)

        head_labels = ['类型', '灰度均值', '深度(H)']
        data_array = [
            ['第一类型', '0', '-'],
            ['第二类型', '0', '-'],
            ['第三类型', '0', '-'],
            ['第四类型', '0', '-'],
        ]
        self.color_card_table.refreshData(4, 3, 192, head_labels, data_array)

        black_scale_pixmap = QPixmap(260, 50)
        black_scale_pixmap.fill(Qt.black)
        self.scale_image_label.refreshImage(260, 50, black_scale_pixmap)

        head_labels = ['标尺长度', '像素长度']
        data_array = [['200mm', '300px']]
        self.scale_table.refreshData(1, 2, 80, head_labels, data_array)

        self.setStyleSheet(
            'MainView {background: white} PrimaryPushButton{padding: 5px 10px; font:15px "Microsoft YaHei"}'
        )
        self.resize(1920, 1080)
        self.update_button_states()

    def update_button_states(self):
        if self.is_graphics_mode:
            self.zoom_in_button.setEnabled(False)
            self.zoom_out_button.setEnabled(False)
            self.left_arrow_button.setEnabled(False)
            self.right_arrow_button.setEnabled(False)
            self.contrast_slider.setEnabled(False)
            self.exposure_slider.setEnabled(False)
            self.camera_image_button.setEnabled(True)
            self.delete_button.setEnabled(False)
            self.reset_button.setEnabled(False)
            self.reset_view_button.setEnabled(False)
        else:
            self.zoom_in_button.setEnabled(True)
            self.zoom_out_button.setEnabled(True)
            self.left_arrow_button.setEnabled(True)
            self.right_arrow_button.setEnabled(True)
            self.contrast_slider.setEnabled(True)
            self.exposure_slider.setEnabled(True)
            self.camera_image_button.setEnabled(True)
            self.delete_button.setEnabled(True)
            self.reset_button.setEnabled(True)
            self.reset_view_button.setEnabled(True)

    def onResetView(self):
        print("复位查看参数")
        global current_zoom
        self.center_middle_camera_widget.view.resetTransform()
        current_zoom = 1.0

        self.contrast_slider.setValue(50)
        self.exposure_slider.setValue(50)
        self.contrast_text_label.setText("对比度[50]")
        self.exposure_text_label.setText("亮度[50]")

        if hasattr(self.center_middle_camera_widget, 'pixmap_item') and self.center_middle_camera_widget.pixmap_item is not None:
            self.center_middle_camera_widget.pixmap_item.setRotation(0)
            self.center_middle_camera_widget.view.setSceneRect(
                self.center_middle_camera_widget.pixmap_item.boundingRect()
            )
            self.center_middle_camera_widget.view.fitInView(
                self.center_middle_camera_widget.pixmap_item,
                QtCore.Qt.AspectRatioMode.KeepAspectRatio
            )
            self.center_middle_camera_widget.view.centerOn(self.center_middle_camera_widget.pixmap_item)

        self.run_info_list.refreshData("已复位图片查看参数")

    def onReferenceBlock(self):
        print(self.reference_block_button.text())

    def onReset(self):
        self.run_info_list.refreshData(self.reset_button.text() + '操作')
        print("重置所有参数到初始值")

        global current_zoom
        self.center_middle_camera_widget.view.resetTransform()
        current_zoom = 1.0

        self.contrast_slider.setValue(50)
        self.exposure_slider.setValue(50)
        self.contrast_text_label.setText("对比度[50]")
        self.exposure_text_label.setText("亮度[50]")

        if hasattr(self.center_middle_camera_widget, 'pixmap_item') and self.center_middle_camera_widget.pixmap_item is not None:
            self.center_middle_camera_widget.pixmap_item.setRotation(0)

        if not self.is_graphics_mode:
            print("从图片模式切回视频流模式")
            self.is_graphics_mode = True
            self.image_path = None
            self.original_image_frame = None

            self.center_middle_camera_widget.view.setScene(None)
            if self.center_middle_camera_widget.scene:
                self.center_middle_camera_widget.scene.clear()
                self.center_middle_camera_widget.scene = QGraphicsScene()
            self.center_middle_camera_widget.pixmap_item = None

            if hasattr(self, "camera") and self.camera:
                if hasattr(self.camera, "scene") and self.camera.scene:
                    self.camera.scene.clear()
                self.camera.scene = None
                self.camera.pixmap_item = None
                self.start_video_stream()

            self.update_button_states()
            self.center_middle_camera_widget.view.viewport().update()

        self.run_info_list.refreshData("已重置所有参数到初始值")

    def onRectSelect(self):
        print(self.rect_select_button.text())
        v = VideoView()
        v.show()

    def onCameraImage(self):
        print(self.camera_image_button.text())
        if not hasattr(self, 'camera') or self.camera is None:
            print("相机未初始化，无法拍照")
            return

        photo, timestamp = self.camera.take_photo()
        if photo is not None:
            print("拍照成功")
            if not os.path.exists("./photos"):
                os.makedirs("./photos")
            file_path = f"./photos/photo_{timestamp}.jpg"
            cv2.imwrite(file_path, photo)
            print(f"照片已自动保存到: {file_path}")
            self.run_info_list.refreshData(f"拍照成功并自动保存: {file_path}")
        else:
            print("拍照失败")
            self.run_info_list.refreshData("拍照失败")

    def onDelete(self):
        if hasattr(self, 'image_path') and self.image_path and os.path.exists(self.image_path):
            try:
                path_to_delete = self.image_path
                os.remove(path_to_delete)
                print(f"物理删除成功: {path_to_delete}")
                self.run_info_list.refreshData(f"物理删除成功: {path_to_delete}")
                self.image_path = None
            except Exception as e:
                print(f"物理删除失败: {e}")
                self.run_info_list.refreshData(f"物理删除失败: {e}")

        self.onReset()

    def onPredictCamera(self):
        print(self.predict_camera_button.text())
        if not hasattr(self, 'camera') or self.camera is None:
            print("相机未初始化")
            self.run_info_list.refreshData("相机未初始化")
            return
        if not hasattr(self.camera, 'original_frame') or self.camera.original_frame is None:
            print("没有可用的相机帧")
            self.run_info_list.refreshData("没有可用的相机帧")
            return

        try:
            current_frame = self.camera.original_frame.copy()
            self.run_info_list.refreshData("正在进行检测+切片+分类...")
            result = run_weld_pipeline(current_frame)
            if result['success']:
                self.run_info_list.refreshData("处理完成: 已回显 CARD/RULER 与焊缝分类分段")
                # 回显左侧：黑度色卡(CARD) + 标尺刻度(RULER)
                self.extract_and_display_card_ruler(
                    current_frame,
                    result.get('filtered_detections', []),
                    ruler_measure=result.get("ruler_measure"),
                    card_stripes=result.get("card_stripes"),
                )
                # 回显左侧：标尺像素长度（来自流水线的 ruler_measure）
                ruler_m = result.get("ruler_measure")
                if isinstance(ruler_m, dict) and ruler_m.get("pixel_length", 0):
                    head_labels = ['标尺长度', '像素长度']
                    data_array = [['200mm', f"{int(ruler_m['pixel_length'])}px"]]
                    self.scale_table.refreshData(1, 2, 80, head_labels, data_array)
                if result['result_image'] is not None:
                    self.display_detection_result(result['result_image'])

                filtered = result.get('filtered_detections', [])
                segments = result.get('resnet_segments', [])
                # “检测结果”回显以 ResNet 缺陷分类为准（resnet_segments）
                if segments:
                    head_labels = ['Key', 'Value']
                    data_array = [['焊缝分段数', f"{len(segments)}段"]]
                    for i, seg in enumerate(segments, 1):
                        data_array.append([f'缺陷类别_{i}', seg['class_name']])
                        data_array.append([f'置信度_{i}', f"{seg['confidence']:.4f}"])
                        data_array.append([
                            f'位置_{i}',
                            f"({seg['bbox'][0]:.0f}, {seg['bbox'][1]:.0f})-({seg['bbox'][2]:.0f}, {seg['bbox'][3]:.0f})"
                        ])
                    self.detect_table.refreshData(len(data_array), 2, 340, head_labels, data_array)
                else:
                    self.detect_table.refreshData(1, 2, 340, ['Key', 'Value'], [['检测结果', '未获得缺陷分类结果']])
            else:
                self.run_info_list.refreshData(f"处理失败: {result.get('error', '')}")
                self.detect_table.refreshData(1, 2, 340, ['Key', 'Value'], [['检测结果', '处理失败']])

        except Exception as e:
            print(f"检测异常: {str(e)}")
            self.run_info_list.refreshData(f"检测异常: {str(e)}")

    def onImageSelect(self):
        print(self.image_select_button.text())
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "请选择检测影像文件",
            "./photos",
            "Image Files (*.jpg *.png *.bmp)"
        )

        if file_path:
            print("Selected file:", file_path)
            self.is_graphics_mode = False
            self.original_image_frame = None
            if hasattr(self, 'camera') and self.camera:
                self.camera.timer_camera.stop()
            self.display_image(file_path)
            self.update_button_states()
            self.run_info_list.refreshData(f"已加载本地图片: {file_path}")
        else:
            print("No file selected")

    def onPredictImage(self):
        print(self.predict_image_button.text())
        if not hasattr(self, 'image_path') or not self.image_path:
            print("未加载图片")
            self.run_info_list.refreshData("请先选择要检测的图片")
            return
        if not hasattr(self, 'original_image_frame') or self.original_image_frame is None:
            print("图片数据不可用")
            self.run_info_list.refreshData("图片数据不可用")
            return

        try:
            self.run_info_list.refreshData("正在进行检测+切片+分类...")
            result = run_weld_pipeline(self.image_path)
            if result['success']:
                self.run_info_list.refreshData("处理完成: 已回显 CARD/RULER 与焊缝分类分段")
                # 回显左侧：黑度色卡(CARD) + 标尺刻度(RULER)
                if hasattr(self, 'original_image_frame') and self.original_image_frame is not None:
                    src = self.original_image_frame
                else:
                    src = cv2.imread(self.image_path)
                if src is not None:
                    self.extract_and_display_card_ruler(
                        src,
                        result.get('filtered_detections', []),
                        ruler_measure=result.get("ruler_measure"),
                        card_stripes=result.get("card_stripes"),
                    )
                # 回显左侧：标尺像素长度（来自流水线的 ruler_measure）
                ruler_m = result.get("ruler_measure")
                if isinstance(ruler_m, dict) and ruler_m.get("pixel_length", 0):
                    head_labels = ['标尺长度', '像素长度']
                    data_array = [['200mm', f"{int(ruler_m['pixel_length'])}px"]]
                    self.scale_table.refreshData(1, 2, 80, head_labels, data_array)
                if result['result_image'] is not None:
                    self.display_detection_result(result['result_image'])

                filtered = result.get('filtered_detections', [])
                segments = result.get('resnet_segments', [])
                # “检测结果”回显以 ResNet 缺陷分类为准（resnet_segments）
                if segments:
                    head_labels = ['Key', 'Value']
                    data_array = [['焊缝分段数', f"{len(segments)}段"]]
                    for i, seg in enumerate(segments, 1):
                        data_array.append([f'缺陷类别_{i}', seg['class_name']])
                        data_array.append([f'置信度_{i}', f"{seg['confidence']:.4f}"])
                        data_array.append([
                            f'位置_{i}',
                            f"({seg['bbox'][0]:.0f}, {seg['bbox'][1]:.0f})-({seg['bbox'][2]:.0f}, {seg['bbox'][3]:.0f})"
                        ])
                    self.detect_table.refreshData(len(data_array), 2, 200, head_labels, data_array)
                else:
                    self.detect_table.refreshData(1, 2, 200, ['Key', 'Value'], [['检测结果', '未获得缺陷分类结果']])
            else:
                self.run_info_list.refreshData(f"处理失败: {result.get('error', '')}")
                self.detect_table.refreshData(1, 2, 200, ['Key', 'Value'], [['检测结果', '处理失败']])

        except Exception as e:
            print(f"检测异常: {str(e)}")
            self.run_info_list.refreshData(f"检测异常: {str(e)}")

    def display_image(self, file_path):
        try:
            self.original_image_frame = cv2.imread(file_path)
            if self.original_image_frame is None:
                print(f"OpenCV 无法从路径加载图片: {file_path}")
                return

            pixmap = QPixmap(file_path)
            if pixmap.isNull():
                print(f"QPixmap 无法加载图片: {file_path}")
                return

            if self.center_middle_camera_widget.scene is None:
                self.center_middle_camera_widget.scene = QtWidgets.QGraphicsScene()
            self.center_middle_camera_widget.scene.clear()

            self.center_middle_camera_widget.pixmap_item = QtWidgets.QGraphicsPixmapItem(pixmap)
            self.center_middle_camera_widget.scene.addItem(self.center_middle_camera_widget.pixmap_item)
            self.center_middle_camera_widget.view.setScene(self.center_middle_camera_widget.scene)
            self.center_middle_camera_widget.view.fitInView(
                self.center_middle_camera_widget.pixmap_item,
                Qt.AspectRatioMode.KeepAspectRatio
            )
            self.center_middle_camera_widget.view.setSceneRect(
                self.center_middle_camera_widget.pixmap_item.sceneBoundingRect()
            )
            self.center_middle_camera_widget.view.centerOn(self.center_middle_camera_widget.pixmap_item)
            self.image_path = file_path
        except Exception as e:
            print(f"显示图片失败: {e}")

    def onZoomIn(self):
        print(self.zoom_in_button.text())
        if not self.center_middle_camera_widget.pixmap_item:
            return
        self.center_middle_camera_widget.view.scale(1.2, 1.2)

    def onZoomOut(self):
        print(self.zoom_out_button.text())
        if not self.center_middle_camera_widget.pixmap_item:
            return
        self.center_middle_camera_widget.view.scale(0.8, 0.8)

    def onLeftArrow(self):
        print(self.left_arrow_button.text())
        if not self.center_middle_camera_widget.pixmap_item:
            return
        self.center_middle_camera_widget.pixmap_item.setRotation(self.center_middle_camera_widget.pixmap_item.rotation() + 90)
        self.center_middle_camera_widget.view.fitInView(
            self.center_middle_camera_widget.pixmap_item,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio
        )
        self.center_middle_camera_widget.view.setSceneRect(
            self.center_middle_camera_widget.pixmap_item.sceneBoundingRect()
        )

    def onRightArrow(self):
        print(self.right_arrow_button.text())
        if not self.center_middle_camera_widget.pixmap_item:
            return
        self.center_middle_camera_widget.pixmap_item.setRotation(self.center_middle_camera_widget.pixmap_item.rotation() - 90)
        self.center_middle_camera_widget.view.fitInView(
            self.center_middle_camera_widget.pixmap_item,
            QtCore.Qt.AspectRatioMode.KeepAspectRatio
        )
        self.center_middle_camera_widget.view.setSceneRect(
            self.center_middle_camera_widget.pixmap_item.sceneBoundingRect()
        )

    def onContrast(self):
        value = self.contrast_slider.value()
        self.contrast_text_label.setText("对比度[" + str(value) + "]")
        self.adjust_image_contrast(value)

    def onExposure(self):
        value = self.exposure_slider.value()
        self.exposure_text_label.setText("亮度[" + str(value) + "]")
        self.adjust_image_brightness(value)

    def display_detection_result(self, result_image_bgr):
        try:
            rgb_image = cv2.cvtColor(result_image_bgr, cv2.COLOR_BGR2RGB)
            height, width, channel = rgb_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_img)

            if self.center_middle_camera_widget.scene is None:
                self.center_middle_camera_widget.scene = QtWidgets.QGraphicsScene()
            self.center_middle_camera_widget.scene.clear()

            self.center_middle_camera_widget.pixmap_item = QtWidgets.QGraphicsPixmapItem(pixmap)
            self.center_middle_camera_widget.scene.addItem(self.center_middle_camera_widget.pixmap_item)
            self.center_middle_camera_widget.view.setScene(self.center_middle_camera_widget.scene)
            self.center_middle_camera_widget.view.fitInView(
                self.center_middle_camera_widget.pixmap_item,
                Qt.AspectRatioMode.KeepAspectRatio
            )
            self.center_middle_camera_widget.view.setSceneRect(
                self.center_middle_camera_widget.pixmap_item.sceneBoundingRect()
            )
            self.center_middle_camera_widget.view.centerOn(self.center_middle_camera_widget.pixmap_item)
            self.image_path = "detection_result"
            self.original_image_frame = result_image_bgr.copy()
            print("检测结果图片已显示到画布")
        except Exception as e:
            print(f"显示检测结果失败: {e}")

    def extract_and_display_card_ruler(self, source_image_bgr, detections, ruler_measure=None, card_stripes=None):
        try:
            if source_image_bgr is None:
                return

            img_h, img_w = source_image_bgr.shape[:2]

            def _best_bbox(target: str):
                best = None
                best_conf = -1.0
                for det in detections or []:
                    name = str(det.get('class_name', '')).upper()
                    if target in name:
                        conf = float(det.get('confidence', 0.0))
                        if conf >= best_conf:
                            best_conf = conf
                            best = det.get('bbox')
                return best

            card_bbox = _best_bbox('CARD')
            ruler_bbox = _best_bbox('RULER')

            if card_bbox:
                card_roi = None
                x1, y1, x2, y2 = [int(round(v)) for v in card_bbox]
                x1 = max(0, min(img_w - 1, x1))
                y1 = max(0, min(img_h - 1, y1))
                x2 = max(0, min(img_w, x2))
                y2 = max(0, min(img_h, y2))
                if x2 > x1 and y2 > y1:
                    card_roi = source_image_bgr[y1:y2, x1:x2]
                if card_roi is not None and card_roi.size > 0:
                    # 底片优先使用流水线提供的增强结果（extract_dark_stripes 内部 CLAHE+Gaussian）
                    if isinstance(card_stripes, dict) and card_stripes.get("background_gray") is not None:
                        bg = card_stripes.get("background_gray")
                        try:
                            if bg is not None and hasattr(bg, "shape") and bg.shape[:2] == card_roi.shape[:2]:
                                card_roi = cv2.cvtColor(bg, cv2.COLOR_GRAY2BGR)
                        except Exception:
                            pass

                    # 叠加“最小矩形 + 4条黑条纹”到色卡回显图（ROI坐标系）
                    if isinstance(card_stripes, dict) and card_stripes.get("rect"):
                        overlay = card_roi.copy()
                        rect = card_stripes.get("rect") or {}
                        try:
                            rx1 = int(rect.get("left", 0))
                            ry1 = int(rect.get("top", 0))
                            rx2 = int(rect.get("right", 0))
                            ry2 = int(rect.get("bottom", 0))
                            cv2.rectangle(overlay, (rx1, ry1), (rx2, ry2), (0, 255, 0), 2)

                            stripes = card_stripes.get("dark_stripes") or []
                            # 从左到右对应 第一~第四类型
                            for s in stripes[:4]:
                                lx = int(s.get("left", 0))
                                rx = int(s.get("right", 0))
                                cv2.rectangle(overlay, (lx, ry1), (rx, ry2), (0, 0, 255), 2)
                        except Exception:
                            pass
                        card_roi = overlay

                    card_resized = cv2.resize(card_roi, (260, 150))
                    card_rgb = cv2.cvtColor(card_resized, cv2.COLOR_BGR2RGB)
                    h, w, c = card_rgb.shape
                    q_img = QImage(card_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
                    card_pixmap = QPixmap.fromImage(q_img)
                    self.colour_card_image_label.refreshImage(260, 150, card_pixmap)
                    self.run_info_list.refreshData("已提取黑度色卡区域")

                    # 刷新色卡表格：像素均值 -> 灰度均值（从左到右四条对应第一~第四类型）
                    if isinstance(card_stripes, dict):
                        gray_means = card_stripes.get("gray_means") or []
                        head_labels = ['类型', '灰度均值', '深度(H)']
                        data_array = []
                        for i in range(4):
                            v = float(gray_means[i]) if i < len(gray_means) else 0.0
                            data_array.append([f'第{i+1}类型', f"{v:.1f}", '-'])
                        self.color_card_table.refreshData(4, 3, 192, head_labels, data_array)

            if ruler_bbox:
                ruler_roi = None
                x1, y1, x2, y2 = [int(round(v)) for v in ruler_bbox]
                x1 = max(0, min(img_w - 1, x1))
                y1 = max(0, min(img_h - 1, y1))
                x2 = max(0, min(img_w, x2))
                y2 = max(0, min(img_h, y2))
                if x2 > x1 and y2 > y1:
                    ruler_roi = source_image_bgr[y1:y2, x1:x2]
                if ruler_roi is not None and ruler_roi.size > 0:
                    # 底片优先使用流水线提供的增强 ruler ROI
                    if isinstance(ruler_measure, dict) and ruler_measure.get("background_bgr") is not None:
                        bg = ruler_measure.get("background_bgr")
                        try:
                            if bg is not None and hasattr(bg, "shape") and bg.shape[:2] == ruler_roi.shape[:2]:
                                ruler_roi = bg
                        except Exception:
                            pass

                    # 在“标尺刻度”回显图上画左右端点绿线（ROI 坐标系）
                    if isinstance(ruler_measure, dict) and ruler_measure.get("pixel_length", 0):
                        lx = int(ruler_measure.get("left_x", 0))
                        rx = int(ruler_measure.get("right_x", 0))
                        roi_h, roi_w = ruler_roi.shape[:2]
                        lx = max(0, min(roi_w - 1, lx))
                        rx = max(0, min(roi_w - 1, rx))
                        if rx < lx:
                            lx, rx = rx, lx
                        overlay = ruler_roi.copy()
                        cv2.line(overlay, (lx, 0), (lx, roi_h - 1), (0, 255, 0), 2)
                        cv2.line(overlay, (rx, 0), (rx, roi_h - 1), (0, 255, 0), 2)
                        ruler_roi = overlay

                    ruler_resized = cv2.resize(ruler_roi, (260, 50))
                    ruler_rgb = cv2.cvtColor(ruler_resized, cv2.COLOR_BGR2RGB)
                    h, w, c = ruler_rgb.shape
                    q_img = QImage(ruler_rgb.data, w, h, 3 * w, QImage.Format_RGB888)
                    ruler_pixmap = QPixmap.fromImage(q_img)
                    self.scale_image_label.refreshImage(260, 50, ruler_pixmap)
                    self.run_info_list.refreshData("已提取标尺刻度区域")
        except Exception as e:
            print(f"提取 CARD/RULER 区域失败: {e}")

    def adjust_image_contrast(self, contrast_value):
        if not self.is_graphics_mode:
            if self.original_image_frame is None:
                return
            original_frame = self.original_image_frame.copy()
        else:
            if not hasattr(self, 'camera') or self.camera is None:
                return
            if not hasattr(self.camera, 'original_frame') or self.camera.original_frame is None:
                return
            original_frame = self.camera.original_frame.copy()

        alpha = contrast_value / 50.0
        adjusted = cv2.convertScaleAbs(original_frame, alpha=alpha, beta=0)

        if len(adjusted.shape) == 2:
            q_img = QImage(
                adjusted.data,
                adjusted.shape[1],
                adjusted.shape[0],
                adjusted.strides[0],
                QImage.Format_Grayscale8,
            )
        else:
            rgb_image = adjusted
            if len(adjusted.shape) == 3 and adjusted.shape[2] == 3:
                rgb_image = cv2.cvtColor(adjusted, cv2.COLOR_BGR2RGB)
            height, width, channel = rgb_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)

        new_pixmap = QPixmap.fromImage(q_img)
        if hasattr(self.center_middle_camera_widget, 'pixmap_item') and self.center_middle_camera_widget.pixmap_item is not None:
            self.center_middle_camera_widget.pixmap_item.setPixmap(new_pixmap)
            self.center_middle_camera_widget.view.setSceneRect(
                self.center_middle_camera_widget.pixmap_item.sceneBoundingRect()
            )
            self.center_middle_camera_widget.view.centerOn(self.center_middle_camera_widget.pixmap_item)

    def adjust_image_brightness(self, brightness_value):
        if not self.is_graphics_mode:
            if self.original_image_frame is None:
                return
            original_frame = self.original_image_frame.copy()
        else:
            if not hasattr(self, 'camera') or self.camera is None:
                return
            if not hasattr(self.camera, 'original_frame') or self.camera.original_frame is None:
                return
            original_frame = self.camera.original_frame.copy()

        beta = (brightness_value - 50) * 2
        adjusted = cv2.convertScaleAbs(original_frame, alpha=1.0, beta=beta)

        if len(adjusted.shape) == 2:
            q_img = QImage(
                adjusted.data,
                adjusted.shape[1],
                adjusted.shape[0],
                adjusted.strides[0],
                QImage.Format_Grayscale8,
            )
        else:
            rgb_image = adjusted
            if len(adjusted.shape) == 3 and adjusted.shape[2] == 3:
                rgb_image = cv2.cvtColor(adjusted, cv2.COLOR_BGR2RGB)
            height, width, channel = rgb_image.shape
            bytes_per_line = 3 * width
            q_img = QImage(rgb_image.data, width, height, bytes_per_line, QImage.Format_RGB888)

        new_pixmap = QPixmap.fromImage(q_img)
        if hasattr(self.center_middle_camera_widget, 'pixmap_item') and self.center_middle_camera_widget.pixmap_item is not None:
            self.center_middle_camera_widget.pixmap_item.setPixmap(new_pixmap)
            self.center_middle_camera_widget.view.setSceneRect(
                self.center_middle_camera_widget.pixmap_item.sceneBoundingRect()
            )
            self.center_middle_camera_widget.view.centerOn(self.center_middle_camera_widget.pixmap_item)

    def start_video_stream(self):
        if hasattr(self.camera, "timer_camera"):
            self.camera.timer_camera.start(60)
            print("视频流已启动")

    def stop_video_stream(self):
        if hasattr(self.camera, "timer_camera"):
            self.camera.timer_camera.stop()
            print("视频流已停止")
