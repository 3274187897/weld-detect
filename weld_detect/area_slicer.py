"""
AREA区域切片模块
功能:
1) 从上一步检测结果中提取 AREA 框
2) 对 AREA 区域做滑窗正方形切片
3) 切片边长 = 输入图片高度
4) 重叠度 = 60%
5) 从 0 开始编号保存到 weld_detect/image_slice_cache
"""

import os
import shutil
from typing import Dict, Any, List, Optional, Tuple, Union

import cv2
import numpy as np


DEFAULT_SAVE_DIR = os.path.join(os.path.dirname(__file__), "image_slice_cache")
DEFAULT_OVERLAP = 0.6


def _load_image(image: Union[str, np.ndarray]) -> np.ndarray:
    if isinstance(image, np.ndarray):
        return image
    if isinstance(image, str):
        frame = cv2.imread(image)
        if frame is None:
            raise ValueError(f"无法读取图片: {image}")
        return frame
    raise TypeError("image 仅支持图片路径(str)或 numpy.ndarray(BGR)")


def _get_area_bbox_from_result(detector_result: Dict[str, Any]) -> Optional[List[float]]:
    detections = detector_result.get("detections", [])
    for det in detections:
        cls_name = str(det.get("class_name", "")).upper()
        if cls_name == "AREA":
            return det.get("bbox")
    return None


def _sanitize_bbox(bbox: List[float], width: int, height: int) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = bbox
    x1 = max(0, min(width - 1, int(round(x1))))
    y1 = max(0, min(height - 1, int(round(y1))))
    x2 = max(0, min(width, int(round(x2))))
    y2 = max(0, min(height, int(round(y2))))
    if x2 <= x1 or y2 <= y1:
        raise ValueError("AREA bbox 非法，无法裁剪")
    return x1, y1, x2, y2


def _prepare_save_dir(save_dir: str, clear_old: bool = True):
    if clear_old and os.path.exists(save_dir):
        shutil.rmtree(save_dir)
    os.makedirs(save_dir, exist_ok=True)


def slice_area_region(
    image: Union[str, np.ndarray],
    area_bbox: List[float],
    overlap: float = DEFAULT_OVERLAP,
    save_dir: str = DEFAULT_SAVE_DIR,
    clear_old: bool = True,
) -> Dict[str, Any]:
    """
    按规则切片 AREA 区域并保存

    Args:
        image: 输入图片路径或BGR图像
        area_bbox: AREA框 [x1, y1, x2, y2]
        overlap: 重叠度(0~1)，默认0.6
        save_dir: 保存目录
        clear_old: 是否清空旧缓存

    Returns:
        dict: {
            success: bool,
            slice_count: int,
            tile_size: int,
            stride: int,
            save_dir: str,
            files: list[str],
            error: str
        }
    """
    result = {
        "success": False,
        "slice_count": 0,
        "tile_size": 0,
        "stride": 0,
        "save_dir": save_dir,
        "files": [],
        "error": "",
    }

    try:
        frame = _load_image(image)
        img_h, img_w = frame.shape[:2]
        x1, y1, x2, y2 = _sanitize_bbox(area_bbox, img_w, img_h)
        area_img = frame[y1:y2, x1:x2]
        area_h, area_w = area_img.shape[:2]
        if area_h <= 0 or area_w <= 0:
            raise ValueError("AREA 区域为空")

        # 正方形边长 = AREA区域高度（避免使用整图高度导致仅1张切片）
        tile_size = area_h
        if tile_size <= 0:
            raise ValueError("输入图片高度非法")

        # 重叠度60%，步长 = 边长*(1-0.6) = 0.4*边长
        overlap = float(overlap)
        if not (0 <= overlap < 1):
            raise ValueError("overlap 必须在 [0, 1) 范围内")
        stride = max(1, int(round(tile_size * (1 - overlap))))

        _prepare_save_dir(save_dir, clear_old=clear_old)

        # 当前 tile_size 已按 area_h 设置，理论上无需高度补边

        files = []

        # 生成切片起点:
        # 1) 常规滑窗从左到右
        # 2) 若最后不足一个完整正方形，则补一张“右侧对齐”的切片（向左回切）
        if area_w <= tile_size:
            left_positions = [0]
        else:
            left_positions = list(range(0, area_w - tile_size + 1, stride))
            right_aligned_left = area_w - tile_size
            if left_positions[-1] != right_aligned_left:
                left_positions.append(right_aligned_left)

        for left in left_positions:
            right = left + tile_size
            tile = area_img[:, left:right]

            # 高度兜底（正常不会触发）
            if tile.shape[0] < tile_size:
                pad_h = tile_size - tile.shape[0]
                tile = cv2.copyMakeBorder(tile, 0, pad_h, 0, 0, cv2.BORDER_CONSTANT, value=(0, 0, 0))

            # 按切片起始像素值命名
            save_path = os.path.join(save_dir, f"{left}.jpg")
            cv2.imwrite(save_path, tile)
            files.append(save_path)

        result.update(
            {
                "success": True,
                "slice_count": len(files),
                "tile_size": tile_size,
                "stride": stride,
                "files": files,
            }
        )
    except Exception as e:
        result["error"] = str(e)

    return result


def slice_area_from_detector_result(
    image: Union[str, np.ndarray],
    detector_result: Dict[str, Any],
    overlap: float = DEFAULT_OVERLAP,
    save_dir: str = DEFAULT_SAVE_DIR,
    clear_old: bool = True,
) -> Dict[str, Any]:
    """
    直接使用上一步检测结果进行 AREA 切片
    detector_result 推荐使用 weld_detect.detector 的返回结构
    """
    area_bbox = _get_area_bbox_from_result(detector_result)
    if area_bbox is None:
        return {
            "success": False,
            "slice_count": 0,
            "tile_size": 0,
            "stride": 0,
            "save_dir": save_dir,
            "files": [],
            "error": "检测结果中未找到 AREA 类别",
        }

    return slice_area_region(
        image=image,
        area_bbox=area_bbox,
        overlap=overlap,
        save_dir=save_dir,
        clear_old=clear_old,
    )


