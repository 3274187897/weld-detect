import os
from typing import Any, Dict, Union

import cv2
import numpy as np

#每隔 SAMPLE_STEP 像素采样一次
#与上一次采样点的灰度差值大于DIFF_THRESHOLD，则认为到达边界
SAMPLE_STEP = 3
DIFF_THRESHOLD = 5

# 预处理参数
CLAHE_CLIPLIMIT = 2.0
CLAHE_TILE_SIZE = (6, 6)
GAUSSIAN_KERNEL = (5, 5)


def _load_ruler_image(ruler_image: Union[str, np.ndarray]) -> np.ndarray:
    if isinstance(ruler_image, np.ndarray):
        if ruler_image.size == 0:
            raise ValueError("输入的 RULER 图像为空")
        return ruler_image
    if isinstance(ruler_image, str):
        if not os.path.exists(ruler_image):
            raise FileNotFoundError(f"图片不存在: {ruler_image}")
        frame = cv2.imread(ruler_image)
        if frame is None:
            raise ValueError(f"无法读取图片: {ruler_image}")
        return frame
    raise TypeError("ruler_image 仅支持 str 路径或 numpy.ndarray")


def _smooth_1d(x: np.ndarray, win: int = 11) -> np.ndarray:
    win = int(win)
    if win <= 1:
        return x
    if win % 2 == 0:
        win += 1
    kernel = np.ones(win, dtype=np.float32) / float(win)
    pad = win // 2
    x_pad = np.pad(x.astype(np.float32), (pad, pad), mode="edge")
    return np.convolve(x_pad, kernel, mode="valid")


def _preprocess_gray(img_gray: np.ndarray) -> np.ndarray:
    """
    对标尺灰度图进行预处理：CLAHE 增强对比度 + 高斯模糊去噪
    """
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIPLIMIT, tileGridSize=CLAHE_TILE_SIZE)
    enhanced = clahe.apply(img_gray)
    blurred = cv2.GaussianBlur(enhanced, GAUSSIAN_KERNEL, 0)
    return blurred


def _boundary_by_step_diff(
    profile: np.ndarray,
    direction: str,
    step: int = SAMPLE_STEP,
    diff_threshold: float = DIFF_THRESHOLD,
) -> int:
    w = int(profile.shape[0])
    if w <= 1:
        return 0

    prof = _smooth_1d(profile, win=max(5, min(31, w // 10 * 2 + 1)))
    step = max(1, int(step))
    thr = float(diff_threshold)
    # 每隔 step 像素采样一次，与上一次采样点比较差值，
    # 只要第一次出现超过阈值就立即返回该采样点作为边界。
    if direction == "left":
        prev_val = float(prof[0])
        x = step
        while x < w:
            v = float(prof[x])
            d = abs(v - prev_val)
            if d > thr:
                return int(x)
            prev_val = v
            x += step
        # 兜底
        return 0

    if direction == "right":
        prev_val = float(prof[w - 1])
        x = w - 1 - step
        while x >= 0:
            v = float(prof[x])
            d = abs(v - prev_val)
            if d > thr:
                return int(x)
            prev_val = v
            x -= step
        return w - 1

    raise ValueError("direction 必须为 'left' 或 'right'")


def _boundary_by_slope(profile: np.ndarray) -> tuple:
    """
    左边界取左半区最强下降沿，右边界取右半区最强上升沿。
    """
    prof = profile.astype(np.float32)
    w = int(prof.shape[0])
    if w <= 2:
        return 0, max(1, w - 1)

    # 先平滑再求梯度，降低噪声影响
    smooth = _smooth_1d(prof, win=max(7, min(41, (w // 8) * 2 + 1)))
    grad = np.gradient(smooth)

    mid = w // 2
    left_region = grad[: max(1, mid)]
    right_region = grad[mid:]

    left_x = int(np.argmin(left_region))
    right_x = int(np.argmax(right_region) + mid)

    left_x = max(0, min(left_x, w - 2))
    right_x = max(left_x + 1, min(right_x, w - 1))
    return left_x, right_x


def extract_ruler_pixel_length(
    ruler_image: Union[str, np.ndarray],
) -> Dict[str, Any]:
    result = {
        "success": False,
        "pixel_length": 0,
        "left_x": 0,
        "right_x": 0,
        "error": "",
    }

    try:
        ruler = _load_ruler_image(ruler_image)
    except Exception as e:
        result["error"] = str(e)
        return result

    gray = cv2.cvtColor(ruler, cv2.COLOR_BGR2GRAY)
    # 预处理：增强对比度并去噪
    gray_processed = _preprocess_gray(gray)
    
    # 按列取均值灰度曲线
    profile = gray_processed.mean(axis=0)
    left_step = _boundary_by_step_diff(profile, direction="left", step=SAMPLE_STEP, diff_threshold=DIFF_THRESHOLD)
    right_step = _boundary_by_step_diff(profile, direction="right", step=SAMPLE_STEP, diff_threshold=DIFF_THRESHOLD)

    # 主算法：步进差分；若跨度异常则自动切换斜率法兜底
    w = int(profile.shape[0])
    span_step = int(right_step - left_step + 1)
    min_reasonable_span = int(max(8, round(w * 0.45)))
    max_reasonable_span = int(round(w * 0.98))

    if span_step < min_reasonable_span or span_step > max_reasonable_span:
        left_x, right_x = _boundary_by_slope(profile)
    else:
        left_x, right_x = int(left_step), int(right_step)

    left_x = int(max(0, min(left_x, ruler.shape[1] - 2)))
    right_x = int(max(left_x + 1, min(int(right_x), ruler.shape[1] - 1)))

    pixel_length = int(right_x - left_x + 1)

    result.update(
        {
            "success": True,
            "pixel_length": pixel_length,
            "left_x": int(left_x),
            "right_x": int(right_x),
        }
    )
    return result

