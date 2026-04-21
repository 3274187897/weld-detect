from __future__ import annotations

import os
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
from scipy.signal import find_peaks


@dataclass(frozen=True)
class DarkStripeParams:
    # 预处理
    clahe_cliplimit: float = 2.0
    clahe_tile_size: Tuple[int, int] = (6, 6)
    gaussian_kernel: Tuple[int, int] = (5, 5)

    # 列方向：找白条纹波峰，用于确定左右边界
    col_peak_distance: int = 20
    col_peak_prominence: float = 20.0
    col_peak_height: float = 100.0

    # 行方向：找稳定区间，用于确定上下边界
    std_threshold: float = 10.0
    window_size: int = 5
    gray_range_offset: float = 10.0

    # 暗条纹（波谷）参数
    dark_stripe_offset: int = 5
    dark_valley_distance: int = 15
    dark_valley_prominence: float = 5.0
    dark_valley_height: float = 5.0
    top_k: int = 4


def _load_gray(image: Union[str, np.ndarray]) -> np.ndarray:
    if isinstance(image, str):
        if not os.path.exists(image):
            raise FileNotFoundError(f"图片不存在: {image}")
        img = cv2.imread(image, cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise ValueError(f"无法读取图片: {image}")
        return img

    if isinstance(image, np.ndarray):
        if image.size == 0:
            raise ValueError("输入图像为空")
        if image.ndim == 2:
            return image.astype(np.uint8, copy=False)
        if image.ndim == 3 and image.shape[2] == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        raise TypeError("image 仅支持 GRAY(H,W) 或 BGR(H,W,3) 的 numpy.ndarray")

    raise TypeError("image 仅支持图片路径(str)或 numpy.ndarray(BGR/GRAY)")


def _preprocess_gray(img_gray: np.ndarray, p: DarkStripeParams) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=float(p.clahe_cliplimit), tileGridSize=tuple(p.clahe_tile_size))
    enhanced = clahe.apply(img_gray)
    blurred = cv2.GaussianBlur(enhanced, tuple(p.gaussian_kernel), 0)
    return blurred


def _find_col_boundaries(col_mean: np.ndarray, p: DarkStripeParams) -> Tuple[int, int, Dict[str, Any]]:
    peaks, properties = find_peaks(
        col_mean,
        distance=int(p.col_peak_distance),
        prominence=float(p.col_peak_prominence),
        height=float(p.col_peak_height),
    )
    sorted_peaks = np.sort(peaks)
    dbg: Dict[str, Any] = {"white_peaks": sorted_peaks.tolist()}

    if len(sorted_peaks) < 2:
        return 0, int(len(col_mean) - 1), dbg

    left_white_peak = int(sorted_peaks[0])
    right_white_peak = int(sorted_peaks[-1])
    dbg.update({"left_white_peak": left_white_peak, "right_white_peak": right_white_peak})

    left_boundary = left_white_peak
    for j in range(left_white_peak, 0, -1):
        if col_mean[j] < col_mean[j - 1]:
            left_boundary = j
            break

    right_boundary = right_white_peak
    for j in range(right_white_peak, len(col_mean) - 1):
        if col_mean[j] < col_mean[j + 1]:
            right_boundary = j
            break

    left_boundary = int(max(0, min(left_boundary, len(col_mean) - 2)))
    right_boundary = int(max(left_boundary + 1, min(right_boundary, len(col_mean) - 1)))
    dbg.update({"left_boundary": left_boundary, "right_boundary": right_boundary})
    return left_boundary, right_boundary, dbg


def _find_best_row_segment(row_mean: np.ndarray, p: DarkStripeParams) -> Tuple[int, int, Dict[str, Any]]:
    w = int(p.window_size)
    if w <= 1:
        return 0, int(len(row_mean)), {"row_gray_range": None, "stable_segments": []}

    stable_points_gray: List[float] = []
    for i in range(0, len(row_mean) - w):
        window = row_mean[i : i + w]
        if float(np.std(window)) <= float(p.std_threshold):
            stable_points_gray.append(float(np.mean(window)))

    if stable_points_gray:
        median_gray = float(np.median(stable_points_gray))
    else:
        median_gray = float(np.median(row_mean))

    gray_min = median_gray - float(p.gray_range_offset)
    gray_max = median_gray + float(p.gray_range_offset)
    gray_threshold = gray_max

    stable_segments: List[Tuple[int, int]] = []
    i = 0
    while i < len(row_mean) - w:
        window = row_mean[i : i + w]
        avg_gray = float(np.mean(window))
        std_gray = float(np.std(window))

        if gray_min <= avg_gray <= gray_max and std_gray <= float(p.std_threshold):
            start = i
            j = i
            while j < len(row_mean):
                v = float(row_mean[j])
                if v >= gray_max or v <= gray_min:
                    break
                seg = row_mean[start : j + 1]
                if len(seg) >= w:
                    seg_std = float(np.std(seg))
                    seg_avg = float(np.mean(seg))
                    if seg_std > float(p.std_threshold) or seg_avg >= gray_threshold:
                        break
                j += 1
            end = j
            if end - start >= w:
                stable_segments.append((start, end))
                i = end
            else:
                i += 1
        else:
            i += 1

    dbg: Dict[str, Any] = {
        "row_gray_range": [float(gray_min), float(gray_max)],
        "stable_points_count": int(len(stable_points_gray)),
        "stable_segments": [{"start": int(s), "end": int(e), "len": int(e - s)} for s, e in stable_segments],
    }

    if not stable_segments:
        return 0, int(len(row_mean)), dbg

    best = max(stable_segments, key=lambda x: x[1] - x[0])
    return int(best[0]), int(best[1]), dbg


def _find_dark_stripes_in_rect(
    img_blur: np.ndarray,
    rect: Tuple[int, int, int, int],
    p: DarkStripeParams,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    left, top, right, bottom = rect
    left = int(max(0, left))
    top = int(max(0, top))
    right = int(min(img_blur.shape[1] - 1, right))
    bottom = int(min(img_blur.shape[0], bottom))
    if right <= left or bottom <= top:
        return [], {"error": "rect 非法"}

    col_mean_in_rect = np.mean(img_blur[top:bottom, left : right + 1], axis=0)
    inverted = -col_mean_in_rect + float(np.max(col_mean_in_rect))

    valleys, props = find_peaks(
        inverted,
        distance=int(p.dark_valley_distance),
        prominence=float(p.dark_valley_prominence),
        height=float(p.dark_valley_height),
    )

    prominences = props.get("prominences", np.array([], dtype=np.float32))
    order = np.argsort(prominences)[::-1] if len(valleys) else np.array([], dtype=np.int64)
    top_k = int(max(0, p.top_k))
    top_valleys = valleys[order[: min(top_k, len(valleys))]] if len(valleys) else np.array([], dtype=np.int64)
    top_valleys_sorted = np.sort(top_valleys)

    stripes: List[Dict[str, Any]] = []
    for idx, valley_pos_in_rect in enumerate(top_valleys_sorted.tolist()):
        center_img = int(left + valley_pos_in_rect)
        l = int(max(left, center_img - int(p.dark_stripe_offset)))
        r = int(min(right, center_img + int(p.dark_stripe_offset)))
        stripes.append(
            {
                "index": int(idx + 1),
                "center_img": center_img,
                "center_rect": int(valley_pos_in_rect),
                "left": l,
                "right": r,
                "width": int(max(0, r - l)),
            }
        )

    dbg = {
        "valley_count": int(len(valleys)),
        "top_valleys_rect": top_valleys_sorted.tolist(),
    }
    return stripes, dbg


def extract_dark_stripes(
    image: Union[str, np.ndarray],
    params: Optional[DarkStripeParams] = None,
    return_preprocessed: bool = False,
) -> Dict[str, Any]:
    """
    从整图提取最大有效矩形与暗条纹位置（核心算法接口）
    """
    p = params or DarkStripeParams()
    result: Dict[str, Any] = {
        "success": False,
        "rect": None,  # {left, top, right, bottom, width, height}
        "dark_stripes": [],
        "preprocessed_gray": None,  # return_preprocessed=True 时返回（CLAHE+Gaussian后的灰度图）
        "debug": {"params": asdict(p)},
        "error": "",
    }

    try:
        img_gray = _load_gray(image)
        img_blur = _preprocess_gray(img_gray, p)

        col_mean = np.mean(img_blur, axis=0)
        row_mean = np.mean(img_blur, axis=1)

        left_boundary, right_boundary, dbg_col = _find_col_boundaries(col_mean, p)
        row_start, row_end, dbg_row = _find_best_row_segment(row_mean, p)

        rect_left = int(left_boundary)
        rect_right = int(right_boundary)
        rect_top = int(row_start)
        rect_bottom = int(row_end)

        rect_right = int(max(rect_left + 1, min(rect_right, img_gray.shape[1] - 1)))
        rect_bottom = int(max(rect_top + 1, min(rect_bottom, img_gray.shape[0])))

        rect = (rect_left, rect_top, rect_right, rect_bottom)
        stripes, dbg_valley = _find_dark_stripes_in_rect(img_blur, rect, p)

        result.update(
            {
                "success": True,
                "rect": {
                    "left": rect_left,
                    "top": rect_top,
                    "right": rect_right,
                    "bottom": rect_bottom,
                    "width": int(rect_right - rect_left),
                    "height": int(rect_bottom - rect_top),
                },
                "dark_stripes": stripes,
                "preprocessed_gray": (img_blur if return_preprocessed else None),
                "debug": {
                    **result["debug"],
                    "col": dbg_col,
                    "row": dbg_row,
                    "valley": dbg_valley,
                },
            }
        )
    except Exception as e:
        result["error"] = str(e)

    return result


__all__ = ["DarkStripeParams", "extract_dark_stripes"]

