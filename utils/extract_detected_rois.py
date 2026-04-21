"""调用 `weld_detect.detector` 检测并裁剪 ROI（工具模块）。"""

from __future__ import annotations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from weld_detect.detector import detect_weld_defect


_IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def _sanitize_bbox(bbox: List[float], w: int, h: int) -> Optional[Tuple[int, int, int, int]]:
    if not bbox or len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1 = max(0, min(w - 1, x1))
    y1 = max(0, min(h - 1, y1))
    x2 = max(0, min(w, x2))
    y2 = max(0, min(h, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return x1, y1, x2, y2


def _ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def _safe_name(s: str) -> str:
    out = []
    for ch in str(s):
        if ch.isalnum() or ch in {"-", "_"}:
            out.append(ch)
        else:
            out.append("_")
    return "".join(out) or "UNK"


def extract_detected_rois_to_sibling_folder(
    image_path: str,
    conf_thres: float = 0.6,
    iou_thres: float = 0.7,
    device: str = "cuda",
    allowed_classes: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    对单张图片调用 detector，并将 ROI 裁剪到同级目录的 result_image/ 下。
    """
    p = Path(image_path)
    result: Dict[str, Any] = {
        "success": False,
        "image_path": str(p),
        "out_dir": "",
        "saved": [],
        "num_detections": 0,
        "error": "",
    }

    if not p.exists():
        result["error"] = f"图片不存在: {p}"
        return result

    img = cv2.imread(str(p))
    if img is None:
        result["error"] = f"无法读取图片: {p}"
        return result

    det = detect_weld_defect(
        image_path=str(p),
        conf_thres=float(conf_thres),
        iou_thres=float(iou_thres),
        device=str(device),
        save_result=False,
    )
    if not det.get("success", False):
        result["error"] = det.get("error", "") or "detector 检测失败"
        return result

    detections = det.get("detections", []) or []
    result["num_detections"] = int(len(detections))

    allow = None
    if allowed_classes:
        allow = {str(x).upper() for x in allowed_classes}

    out_dir = p.parent / "result_image"
    _ensure_dir(out_dir)
    result["out_dir"] = str(out_dir)

    h, w = img.shape[:2]
    saved = []
    for idx, d in enumerate(detections, 1):
        cls = str(d.get("class_name", "UNK")).upper()
        if allow is not None and cls not in allow:
            continue

        bbox = d.get("bbox", [])
        box = _sanitize_bbox(bbox, w=w, h=h)
        if box is None:
            continue
        x1, y1, x2, y2 = box
        roi = img[y1:y2, x1:x2]
        if roi.size == 0:
            continue

        conf = float(d.get("confidence", 0.0))
        name = f"{p.stem}__{_safe_name(cls)}__{idx:02d}__{conf:.3f}.jpg"
        save_path = out_dir / name
        cv2.imwrite(str(save_path), roi)
        saved.append(str(save_path))

    result["saved"] = saved
    result["success"] = True
    return result


def _iter_images(root: Path, recursive: bool) -> List[Path]:
    if root.is_file():
        return [root]
    if not root.is_dir():
        return []
    pattern = "**/*" if recursive else "*"
    files = []
    for p in root.glob(pattern):
        if p.is_file() and p.suffix.lower() in _IMG_EXT:
            files.append(p)
    return sorted(files)


__all__ = [
    "extract_detected_rois_to_sibling_folder",
    "_iter_images",
]

