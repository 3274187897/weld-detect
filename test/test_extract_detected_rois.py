"""
测试/运行脚本：调用 detector 并裁剪 ROI 到 result_image/

固定参数版本：直接运行即可
    python test/test_extract_detected_rois.py
"""

from __future__ import annotations

from pathlib import Path

from utils.extract_detected_rois import extract_detected_rois_to_sibling_folder, _iter_images


IMAGE_PATH = "../photos/00611.bmp"  # 填单张图片路径，优先使用；如: "./photos/0001.jpg"
IMAGE_DIR = "./photos"  # 批量目录（当 IMAGE_PATH 为空时生效）
RECURSIVE = True  # 是否递归扫描目录

CONF_THRES = 0.6
IOU_THRES = 0.7
DEVICE = "cuda"  # "cuda" 或 "cpu"

# 仅导出指定类别；None 表示不过滤
ALLOWED_CLASSES = ["AREA", "CARD", "RULER"]


def run():
    allowed = ALLOWED_CLASSES

    if IMAGE_PATH:
        r = extract_detected_rois_to_sibling_folder(
            IMAGE_PATH,
            conf_thres=CONF_THRES,
            iou_thres=IOU_THRES,
            device=DEVICE,
            allowed_classes=allowed,
        )
        if not r.get("success", False):
            raise SystemExit(r.get("error", "failed"))
        print(f"saved {len(r['saved'])} files -> {r['out_dir']}")
        return

    root = Path(IMAGE_DIR)
    images = _iter_images(root, recursive=bool(RECURSIVE))
    if not images:
        raise SystemExit(f"未找到图片: {IMAGE_DIR}")

    total_saved = 0
    for p in images:
        r = extract_detected_rois_to_sibling_folder(
            str(p),
            conf_thres=CONF_THRES,
            iou_thres=IOU_THRES,
            device=DEVICE,
            allowed_classes=allowed,
        )
        if r.get("success", False):
            total_saved += len(r.get("saved", []))

    print(f"done. images={len(images)}, saved={total_saved}")


if __name__ == "__main__":
    run()

