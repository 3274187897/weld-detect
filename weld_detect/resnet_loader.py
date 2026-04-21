import os
import time
from typing import Dict, Any, Optional, List, Union

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms

from net.ResNet import resnet18, resnet50, resnet152


# 配置参数
DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "resnet_detect.pt")
DEFAULT_MODEL_NAME = "resnet18"
DEFAULT_ATTENTION = None
DEFAULT_IMAGE_SIZE = 224
DEFAULT_DEVICE = "cuda"
DEFAULT_SLICE_CACHE_DIR = os.path.join(os.path.dirname(__file__), "image_slice_cache")
DEFAULT_STITCH_OUTPUT = os.path.join(DEFAULT_SLICE_CACHE_DIR, "weld_strip_result.jpg")


# 全局模型实例与缓存配置
_classifier_instance = None
_loaded_config = None


def _resolve_device(device: str) -> torch.device:
    return torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")


class WeldResNetClassifier:
    def __init__(
        self,
        model_path: str = DEFAULT_MODEL_PATH,
        model_name: str = DEFAULT_MODEL_NAME,
        attention: Optional[str] = DEFAULT_ATTENTION,
        image_size: int = DEFAULT_IMAGE_SIZE,
        device: str = DEFAULT_DEVICE,
    ):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"模型文件不存在: {model_path}")

        self.device = _resolve_device(device)
        self.image_size = image_size
        self.model_path = model_path
        self.model_name = model_name
        self.attention = attention

        checkpoint = torch.load(model_path, map_location=self.device)

        self.classes = checkpoint.get("classes", None)
        if not self.classes:
            raise ValueError("模型未包含classes信息")

        num_classes = len(self.classes)
        self.model = self._build_model(model_name, num_classes, attention)

        state_dict = checkpoint.get("model_state_dict")
        if state_dict is None:
            state_dict = checkpoint.get("state_dict", checkpoint)
        self.model.load_state_dict(state_dict)

        self.model.to(self.device)
        self.model.eval()

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @staticmethod
    def _build_model(model_name: str, num_classes: int, attention: Optional[str]):
        model_kwargs = {"num_classes": num_classes}
        if attention:
            model_kwargs["att"] = attention

        if model_name == "resnet18":
            return resnet18(progress=True, **model_kwargs)
        if model_name == "resnet50":
            return resnet50(progress=True, **model_kwargs)
        if model_name == "resnet152":
            return resnet152(progress=True, **model_kwargs)

        raise ValueError(f"不支持的模型: {model_name}")

    def _image_to_pil(self, image: Union[str, np.ndarray, Image.Image]) -> Image.Image:
        if isinstance(image, str):
            pil_image = Image.open(image)
            return pil_image.convert("RGB") if pil_image.mode != "RGB" else pil_image

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                return Image.fromarray(image).convert("RGB")
            if image.ndim == 3 and image.shape[2] == 3:
                rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                return Image.fromarray(rgb)
            raise ValueError("numpy图像格式不支持，期望灰度(H,W)或BGR(H,W,3)")

        if isinstance(image, Image.Image):
            return image.convert("RGB") if image.mode != "RGB" else image

        raise TypeError("image仅支持: 图片路径(str)、numpy.ndarray、PIL.Image")

    def predict(self, image: Union[str, np.ndarray, Image.Image]) -> Dict[str, Any]:
        pil_image = self._image_to_pil(image)
        input_tensor = self.transform(pil_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            start = time.time()
            outputs = self.model(input_tensor)
            inference_time = time.time() - start
            probabilities = torch.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)

        predicted_index = int(predicted_idx.cpu().item())
        confidence_value = float(confidence.cpu().item())
        all_probs = probabilities.cpu().numpy().tolist()

        return {
            "success": True,
            "predicted_class": self.classes[predicted_index],
            "predicted_index": predicted_index,
            "confidence": confidence_value,
            "inference_time": inference_time,
            "all_probabilities": dict(zip(self.classes, all_probs)),
            "classes": self.classes,
            "device": str(self.device),
            "model_name": self.model_name,
            "model_path": self.model_path,
        }


def get_resnet_classifier(
    model_path: str = DEFAULT_MODEL_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    attention: Optional[str] = DEFAULT_ATTENTION,
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = DEFAULT_DEVICE,
) -> WeldResNetClassifier:
    """获取或创建分类器实例（单例模式）"""
    global _classifier_instance, _loaded_config

    config = {
        "model_path": model_path,
        "model_name": model_name,
        "attention": attention,
        "image_size": image_size,
        "device": "cpu" if device == "cpu" else ("cuda" if torch.cuda.is_available() else "cpu"),
    }

    if _classifier_instance is None or _loaded_config != config:
        _classifier_instance = WeldResNetClassifier(
            model_path=model_path,
            model_name=model_name,
            attention=attention,
            image_size=image_size,
            device=device,
        )
        _loaded_config = config

    return _classifier_instance


def classify_weld_image(
    image: Union[str, np.ndarray, Image.Image],
    model_path: str = DEFAULT_MODEL_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    attention: Optional[str] = DEFAULT_ATTENTION,
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = DEFAULT_DEVICE,
) -> Dict[str, Any]:

    result = {
        "success": False,
        "predicted_class": None,
        "predicted_index": -1,
        "confidence": 0.0,
        "inference_time": 0.0,
        "all_probabilities": {},
        "classes": [],
        "device": "",
        "model_name": model_name,
        "model_path": model_path,
        "error": "",
    }

    try:
        classifier = get_resnet_classifier(
            model_path=model_path,
            model_name=model_name,
            attention=attention,
            image_size=image_size,
            device=device,
        )
        result.update(classifier.predict(image))
    except Exception as e:
        result["error"] = str(e)

    return result


def classify_batch(
    image_paths: List[str],
    model_path: str = DEFAULT_MODEL_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    attention: Optional[str] = DEFAULT_ATTENTION,
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = DEFAULT_DEVICE,
) -> List[Dict[str, Any]]:
    results = []
    for image_path in image_paths:
        results.append(
            classify_weld_image(
                image=image_path,
                model_path=model_path,
                model_name=model_name,
                attention=attention,
                image_size=image_size,
                device=device,
            )
        )
    return results


def _collect_ordered_slice_files(slice_dir: str) -> List[Dict[str, Any]]:
    if not os.path.isdir(slice_dir):
        return []

    valid_ext = {".jpg", ".jpeg", ".png", ".bmp"}
    items = []
    for name in os.listdir(slice_dir):
        ext = os.path.splitext(name)[1].lower()
        if ext not in valid_ext:
            continue
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            continue
        left = int(stem)
        items.append({"path": os.path.join(slice_dir, name), "left": left})

    items.sort(key=lambda x: x["left"])
    return items


def _class_color(class_name: str) -> tuple:
    # 为不同类别生成稳定颜色(BGR)
    palette = [
        (0, 0, 255),
        (0, 165, 255),
        (0, 255, 255),
        (0, 255, 0),
        (255, 255, 0),
        (255, 0, 0),
        (255, 0, 255),
        (128, 0, 255),
        (255, 128, 0),
    ]
    idx = abs(hash(class_name)) % len(palette)
    return palette[idx]


def predict_and_stitch_weld_from_cache(
    slice_dir: str = DEFAULT_SLICE_CACHE_DIR,
    output_path: str = DEFAULT_STITCH_OUTPUT,
    model_path: str = DEFAULT_MODEL_PATH,
    model_name: str = DEFAULT_MODEL_NAME,
    attention: Optional[str] = DEFAULT_ATTENTION,
    image_size: int = DEFAULT_IMAGE_SIZE,
    device: str = DEFAULT_DEVICE,
) -> Dict[str, Any]:
    result = {
        "success": False,
        "output_path": output_path,
        "slice_count": 0,
        "merged_count": 0,
        "merged_segments": [],
        "error": "",
    }

    try:
        slices = _collect_ordered_slice_files(slice_dir)
        if not slices:
            raise ValueError(f"未在目录中找到可用切片: {slice_dir}")

        # 逐张预测
        predictions = []
        tile_h = None
        tile_w = None
        for item in slices:
            img = cv2.imread(item["path"])
            if img is None:
                raise ValueError(f"切片读取失败: {item['path']}")

            if tile_h is None:
                tile_h, tile_w = img.shape[:2]

            cls_res = classify_weld_image(
                image=img,
                model_path=model_path,
                model_name=model_name,
                attention=attention,
                image_size=image_size,
                device=device,
            )
            if not cls_res["success"]:
                raise RuntimeError(f"分类失败: {item['path']} -> {cls_res['error']}")

            predictions.append(
                {
                    "path": item["path"],
                    "left": item["left"],
                    "right": item["left"] + tile_w,
                    "predicted_class": cls_res["predicted_class"],
                    "confidence": cls_res["confidence"],
                    "image": img,
                }
            )

        # 相邻同类合并
        merged_segments = []
        current = None
        for pred in predictions:
            if current is None:
                current = {
                    "class_name": pred["predicted_class"],
                    "start": pred["left"],
                    "end": pred["right"],
                    "confidences": [pred["confidence"]],
                }
            elif pred["predicted_class"] == current["class_name"]:
                current["end"] = max(current["end"], pred["right"])
                current["confidences"].append(pred["confidence"])
            else:
                current["avg_confidence"] = float(np.mean(current["confidences"]))
                merged_segments.append(current)
                current = {
                    "class_name": pred["predicted_class"],
                    "start": pred["left"],
                    "end": pred["right"],
                    "confidences": [pred["confidence"]],
                }
        if current is not None:
            current["avg_confidence"] = float(np.mean(current["confidences"]))
            merged_segments.append(current)

        # 重建整条焊缝（重叠区域做平均融合）
        weld_width = max(p["right"] for p in predictions)
        acc = np.zeros((tile_h, weld_width, 3), dtype=np.float32)
        cnt = np.zeros((tile_h, weld_width, 1), dtype=np.float32)

        for pred in predictions:
            l, r = pred["left"], pred["right"]
            patch = pred["image"][:, : (r - l)]
            acc[:, l:r, :] += patch.astype(np.float32)
            cnt[:, l:r, :] += 1.0

        cnt = np.maximum(cnt, 1.0)
        strip = (acc / cnt).astype(np.uint8)

        # 画类别框（整高度框）
        vis = strip.copy()
        for seg in merged_segments:
            color = _class_color(seg["class_name"])
            x1 = max(0, int(seg["start"]))
            x2 = min(weld_width - 1, int(seg["end"]))
            cv2.rectangle(vis, (x1, 0), (x2, tile_h - 1), color, 2)
            label = f"{seg['class_name']} {seg['avg_confidence']:.2f}"
            cv2.putText(
                vis,
                label,
                (x1 + 4, min(24, tile_h - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2,
                cv2.LINE_AA,
            )

        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        cv2.imwrite(output_path, vis)

        # 输出可读结构
        merged_out = []
        for seg in merged_segments:
            merged_out.append(
                {
                    "class_name": seg["class_name"],
                    "start": int(seg["start"]),
                    "end": int(seg["end"]),
                    "avg_confidence": float(seg["avg_confidence"]),
                }
            )

        result.update(
            {
                "success": True,
                "slice_count": len(predictions),
                "merged_count": len(merged_out),
                "merged_segments": merged_out,
            }
        )
    except Exception as e:
        result["error"] = str(e)

    return result


