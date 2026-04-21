import os
from typing import Any, Dict, List, Tuple, Union

import cv2
import numpy as np

from weld_detect.area_slicer import slice_area_region, DEFAULT_SAVE_DIR as SLICE_CACHE_DIR
from weld_detect.detector import detect_from_image, detect_weld_defect
from weld_detect.extract_dark_stripes import DarkStripeParams, extract_dark_stripes
from weld_detect.extract_ruler_length import extract_ruler_pixel_length
from weld_detect.resnet_loader import classify_weld_image


def _filter_3_targets(detections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    allowed = {"AREA", "CARD", "RULER"}
    out = []
    for det in detections:
        name = str(det.get("class_name", "")).upper()
        if name in allowed:
            out.append(det)
    return out


def _clear_slice_cache(slice_dir: str):
    if not os.path.isdir(slice_dir):
        os.makedirs(slice_dir, exist_ok=True)
        return
    for name in os.listdir(slice_dir):
        path = os.path.join(slice_dir, name)
        try:
            if os.path.isfile(path):
                os.remove(path)
        except Exception:
            pass


def _numeric_slice_files(slice_dir: str) -> List[Dict[str, Any]]:
    items = []
    for name in os.listdir(slice_dir):
        stem, ext = os.path.splitext(name)
        if ext.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        if not stem.isdigit():
            continue
        items.append({"left": int(stem), "path": os.path.join(slice_dir, name)})
    items.sort(key=lambda x: x["left"])
    return items


def _merge_adjacent(preds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged = []
    current = None
    for p in preds:
        if current is None:
            current = {
                "class_name": p["class_name"],
                "start": p["start"],
                "end": p["end"],
                "confs": [p["confidence"]],
            }
            continue

        if p["class_name"] == current["class_name"]:
            current["end"] = max(current["end"], p["end"])
            current["confs"].append(p["confidence"])
        else:
            current["avg_confidence"] = float(np.mean(current["confs"]))
            merged.append(current)
            current = {
                "class_name": p["class_name"],
                "start": p["start"],
                "end": p["end"],
                "confs": [p["confidence"]],
            }

    if current is not None:
        current["avg_confidence"] = float(np.mean(current["confs"]))
        merged.append(current)

    return merged


def _to_non_overlapping_preds(preds: List[Dict[str, Any]], area_w: int) -> List[Dict[str, Any]]:
    """
    将重叠切片预测转换为不重叠区间：
    相邻切片用“起始位置中点”作为分界线，避免框交叉。
    """
    if not preds:
        return []

    ordered = sorted(preds, key=lambda x: x["start"])
    out = []
    n = len(ordered)

    for i, p in enumerate(ordered):
        if i == 0:
            left = max(0, int(p["start"]))
        else:
            prev = ordered[i - 1]
            left = int(round((prev["start"] + p["start"]) / 2.0))

        if i == n - 1:
            right = min(area_w, int(p["end"]))
        else:
            nxt = ordered[i + 1]
            right = int(round((p["start"] + nxt["start"]) / 2.0))

        left = max(0, min(area_w, left))
        right = max(0, min(area_w, right))
        if right <= left:
            continue

        out.append(
            {
                "class_name": p["class_name"],
                "confidence": p["confidence"],
                "start": left,
                "end": right,
            }
        )

    return out


def _color_for_label(label: str) -> tuple:
    # 固定类别配色（BGR），避免哈希导致不同类别撞色
    fixed_colors = {
        "AREA": (255, 255, 0),    # 青黄
        "CARD": (0, 255, 0),      # 绿
        "RULER": (255, 0, 255),   # 紫
        "LP": (255, 0, 0),        # 蓝
        "LF": (0, 0, 255),        # 红
    }
    key = str(label).upper()
    if key in fixed_colors:
        return fixed_colors[key]

    # 兜底颜色（未知类别）
    fallback = [
        (0, 165, 255),
        (0, 255, 255),
        (255, 255, 255),
    ]
    idx = sum(ord(ch) for ch in key) % len(fallback)
    return fallback[idx]


def _draw_bbox(img: np.ndarray, bbox: List[float], label: str, color: tuple):
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    h, w = img.shape[:2]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w - 1, x2))
    y2 = max(0, min(h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return
    cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
    cv2.putText(img, label, (x1 + 4, max(20, y1 + 18)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)


def _best_det_bbox(detections: List[Dict[str, Any]], class_name: str) -> List[float]:
    """
    在 detections 中取指定类别(包含匹配)的最高置信度 bbox。
    找不到则返回空列表。
    """
    target = str(class_name).upper()
    best = None
    best_conf = -1.0
    for d in detections or []:
        name = str(d.get("class_name", "")).upper()
        if target in name:
            conf = float(d.get("confidence", 0.0))
            if conf >= best_conf:
                best_conf = conf
                best = d.get("bbox")
    return best or []


def _sanitize_bbox_int(bbox: List[float], w: int, h: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = [int(round(v)) for v in bbox]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox 非法")
    return x1, y1, x2, y2


def _draw_vertical_line(img: np.ndarray, x: int, y1: int, y2: int, color=(0, 255, 0), thickness: int = 2):
    h, w = img.shape[:2]
    x = int(max(0, min(w - 1, x)))
    y1 = int(max(0, min(h - 1, y1)))
    y2 = int(max(0, min(h - 1, y2)))
    if y2 < y1:
        y1, y2 = y2, y1
    cv2.line(img, (x, y1), (x, y2), color, int(thickness))


def _to_gray(image_bgr_or_gray: np.ndarray) -> np.ndarray:
    if image_bgr_or_gray.ndim == 2:
        return image_bgr_or_gray
    if image_bgr_or_gray.ndim == 3 and image_bgr_or_gray.shape[2] == 3:
        return cv2.cvtColor(image_bgr_or_gray, cv2.COLOR_BGR2GRAY)
    raise ValueError("不支持的图像格式")


def _enhance_like_dark_stripes(
    bgr: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: Tuple[int, int] = (6, 6),
    gaussian_kernel: Tuple[int, int] = (5, 5),
) -> np.ndarray:
    """
    与 extract_dark_stripes 预处理一致：
    灰度 -> CLAHE -> GaussianBlur。
    返回 BGR（便于 UI 直接绘制彩色标记）。
    """
    if bgr is None or bgr.size == 0:
        return bgr
    gray = _to_gray(bgr)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(tile_grid_size))
    enhanced = clahe.apply(gray)
    blurred = cv2.GaussianBlur(enhanced, tuple(gaussian_kernel), 0)
    return cv2.cvtColor(blurred, cv2.COLOR_GRAY2BGR)


def run_weld_pipeline(
    image: Union[str, np.ndarray],
    slice_dir: str = SLICE_CACHE_DIR,
    detector_conf: float = 0.6,
    detector_iou: float = 0.7,
    detector_device: str = "cuda",
    resnet_device: str = "cuda",
) -> Dict[str, Any]:
    """
    一体化主入口，返回可直接回显的 result_image(BGR)
    """
    result = {
        "success": False,
        "result_image": None,
        "detections": [],
        "filtered_detections": [],
        "resnet_segments": [],
        "ruler_measure": None,  # {pixel_length,left_x,right_x,left_x_global,right_x_global,ruler_bbox}
        "card_stripes": None,  # {card_bbox, rect, dark_stripes, gray_means}
        "error": "",
    }

    try:
        if isinstance(image, str):
            frame = cv2.imread(image)
            if frame is None:
                raise ValueError(f"无法读取图片: {image}")
            det = detect_weld_defect(
                image_path=image,
                conf_thres=detector_conf,
                iou_thres=detector_iou,
                device=detector_device,
                save_result=False,
            )
        else:
            frame = image.copy()
            det = detect_from_image(
                image=frame,
                conf_thres=detector_conf,
                iou_thres=detector_iou,
                device=detector_device,
                save_result=False,
            )

        if not det.get("success", False):
            raise RuntimeError("detector 检测失败")

        detections = det.get("detections", [])
        filtered = _filter_3_targets(detections)
        vis = frame.copy()

        # 先画 CARD / RULER
        for d in filtered:
            name = str(d.get("class_name", "")).upper()
            if name in {"CARD", "RULER"}:
                _draw_bbox(vis, d["bbox"], name, _color_for_label(name))

        # 黑度色卡：在 CARD ROI 内提取最小矩形 + 4条暗条纹 + 灰度均值（不画到主画布）
        card_bbox = _best_det_bbox(filtered, "CARD")
        if card_bbox:
            try:
                fh, fw = frame.shape[:2]
                cx1, cy1, cx2, cy2 = _sanitize_bbox_int(card_bbox, fw, fh)
                card_roi = frame[cy1:cy2, cx1:cx2]

                # 在 ROI 坐标系中运行算法
                p = DarkStripeParams(top_k=4)
                ds = extract_dark_stripes(card_roi, params=p, return_preprocessed=True)
                if ds.get("success", False) and ds.get("rect") and ds.get("dark_stripes") is not None:
                    rect = ds["rect"]
                    stripes = ds.get("dark_stripes", [])

                    gray = _to_gray(card_roi)
                    rt = int(rect["top"])
                    rb = int(rect["bottom"])
                    rt = max(0, min(gray.shape[0] - 1, rt))
                    rb = max(rt + 1, min(gray.shape[0], rb))

                    # 按从左到右排序并取前4条
                    stripes_sorted = sorted(stripes, key=lambda s: int(s.get("center_img", 0)))[:4]
                    gray_means: List[float] = []
                    for s in stripes_sorted:
                        lx = int(s.get("left", 0))
                        rx = int(s.get("right", 0))
                        lx = max(0, min(gray.shape[1] - 1, lx))
                        rx = max(0, min(gray.shape[1], rx))
                        if rx <= lx:
                            gray_means.append(0.0)
                            continue
                        roi = gray[rt:rb, lx:rx]
                        gray_means.append(float(np.mean(roi)) if roi.size else 0.0)

                    result["card_stripes"] = {
                        "card_bbox": [int(cx1), int(cy1), int(cx2), int(cy2)],
                        "rect": rect,  # ROI坐标
                        "dark_stripes": stripes_sorted,  # ROI坐标
                        "gray_means": gray_means,  # 与 stripes_sorted 对齐
                        "background_gray": ds.get("preprocessed_gray"),  # CLAHE+Gaussian 的底片（ROI灰度）
                    }
            except Exception:
                pass

        # 标尺刻度：提取像素长度与左右端点（端点绿线在UI的标尺刻度小图中回显）
        ruler_bbox = _best_det_bbox(filtered, "RULER")
        if ruler_bbox:
            try:
                fh, fw = frame.shape[:2]
                rx1, ry1, rx2, ry2 = _sanitize_bbox_int(ruler_bbox, fw, fh)
                ruler_roi = frame[ry1:ry2, rx1:rx2]
                # 回显底片：增强策略与黑度色卡区域保持一致（灰度+CLAHE+Gaussian）
                ruler_roi_display = _enhance_like_dark_stripes(ruler_roi)
                m = extract_ruler_pixel_length(ruler_roi)
                if m.get("success", False):
                    left_x = int(m["left_x"])
                    right_x = int(m["right_x"])
                    left_x_global = int(rx1 + left_x)
                    right_x_global = int(rx1 + right_x)
                    result["ruler_measure"] = {
                        "pixel_length": int(m["pixel_length"]),
                        "left_x": left_x,
                        "right_x": right_x,
                        "left_x_global": left_x_global,
                        "right_x_global": right_x_global,
                        "ruler_bbox": [int(rx1), int(ry1), int(rx2), int(ry2)],
                        "background_bgr": ruler_roi_display,  # 增强后的底片（ROI BGR）
                    }
            except Exception:
                # 尺度提取失败不影响主流程
                pass

        # 找 AREA（取置信度最高的一个）
        area_candidates = [d for d in filtered if str(d.get("class_name", "")).upper() == "AREA"]
        area_bbox = None
        if area_candidates:
            area_bbox = sorted(area_candidates, key=lambda x: x.get("confidence", 0), reverse=True)[0]["bbox"]

        resnet_segments = []
        if area_bbox is not None:
            # 切片
            slice_result = slice_area_region(
                image=frame,
                area_bbox=area_bbox,
                overlap=0.6,
                save_dir=slice_dir,
                clear_old=True,
            )
            if not slice_result.get("success", False):
                raise RuntimeError(f"AREA 切片失败: {slice_result.get('error', '')}")

            files = _numeric_slice_files(slice_dir)
            if files:
                # 分类每个切片
                slice_preds = []
                for item in files:
                    patch = cv2.imread(item["path"])
                    if patch is None:
                        continue
                    cls = classify_weld_image(patch, device=resnet_device)
                    if not cls.get("success", False):
                        continue
                    patch_w = patch.shape[1]
                    slice_preds.append(
                        {
                            "class_name": cls["predicted_class"],
                            "confidence": float(cls["confidence"]),
                            "start": int(item["left"]),
                            "end": int(item["left"] + patch_w),
                        }
                    )

                if slice_preds:
                    # 业务规则：同一张焊缝图若同时出现 LP 和 LF，则统一按 LP 处理
                    class_set = {p["class_name"] for p in slice_preds}
                    if "LP" in class_set and "LF" in class_set:
                        for p in slice_preds:
                            if p["class_name"] == "LF":
                                p["class_name"] = "LP"

                    # 映射回原图坐标
                    x1, y1, x2, y2 = [int(round(v)) for v in area_bbox]
                    area_w = max(1, x2 - x1)
                    # 先把重叠切片映射成不重叠区间，再做同类合并，避免交叉框
                    non_overlap_preds = _to_non_overlapping_preds(slice_preds, area_w=area_w)
                    merged = _merge_adjacent(non_overlap_preds)
                    for seg in merged:
                        gx1 = x1 + seg["start"]
                        gx2 = x1 + seg["end"]
                        gx1 = max(x1, min(x2, gx1))
                        gx2 = max(x1, min(x2, gx2))
                        if gx2 <= gx1:
                            continue
                        label = f"{seg['class_name']} {seg['avg_confidence']:.2f}"
                        color = _color_for_label(seg["class_name"])
                        cv2.rectangle(vis, (gx1, y1), (gx2, y2), color, 3)
                        cv2.putText(
                            vis,
                            label,
                            (gx1 + 4, max(20, y1 + 22)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                        resnet_segments.append(
                            {
                                "class_name": seg["class_name"],
                                "confidence": seg["avg_confidence"],
                                "bbox": [int(gx1), int(y1), int(gx2), int(y2)],
                            }
                        )

        result.update(
            {
                "success": True,
                "result_image": vis,
                "detections": detections,
                "filtered_detections": filtered,
                "resnet_segments": resnet_segments,
            }
        )
    except Exception as e:
        result["error"] = str(e)
    finally:
        # 预测结束后清理切片缓存
        _clear_slice_cache(slice_dir)

    return result
