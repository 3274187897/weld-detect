import os
import time
from pathlib import Path
import cv2
from PIL import Image
from ultralytics import YOLO
import numpy as np


# 配置参数
MODEL_PATH = 'F:/Desktop/nbtj-weld/weld_detect/models/area_card_ruler.pt'
DEVICE = 'cuda'
CONF_THRES = 0.6
IOU_THRES = 0.7
AUTO_IMGSZ = True
BASE_IMGSZ = 960

# 全局模型实例
_model_instance = None


def _get_model():
    global _model_instance
    if _model_instance is None:
        _model_instance = YOLO(MODEL_PATH)
    return _model_instance


def _get_optimal_imgsz(image_path, base_imgsz=BASE_IMGSZ):
    """
    根据图片原始尺寸计算最优的输入尺寸
    
    Args:
        image_path: 图片路径
        base_imgsz: 基准尺寸
        
    Returns:
        tuple: (height, width) 最优输入尺寸
    """
    try:
        img = Image.open(image_path)
        orig_width, orig_height = img.size
        aspect_ratio = orig_width / orig_height
        
        # 如果接近正方形(比例在0.9-1.1之间),使用正方形
        if 0.9 <= aspect_ratio <= 1.1:
            return (base_imgsz, base_imgsz)
        
        # 如果是长方形,保持原始比例,但确保能被32整除(YOLO要求)
        if aspect_ratio > 1:  # 宽 > 高
            height = base_imgsz
            width = int(base_imgsz * aspect_ratio)
            width = (width // 32) * 32
            if width > base_imgsz * 1.5:
                width = int(base_imgsz * 1.5 // 32) * 32
                height = int(width / aspect_ratio // 32) * 32
        else:  # 高 > 宽
            width = base_imgsz
            height = int(base_imgsz / aspect_ratio)
            height = (height // 32) * 32
            if height > base_imgsz * 1.5:
                height = int(base_imgsz * 1.5 // 32) * 32
                width = int(height * aspect_ratio // 32) * 32
        
        return (height, width)
    except Exception:
        return (base_imgsz, base_imgsz)


def detect_weld_defect(image_path, conf_thres=CONF_THRES, iou_thres=IOU_THRES, 
                       device=DEVICE, save_result=False, save_dir='./detection_results'):
    """
    检测单张图片中的焊缝缺陷
    
    Args:
        image_path: 图片路径
        conf_thres: 置信度阈值 (0-1)
        iou_thres: NMS的IOU阈值 (0-1)
        device: 运行设备 ('cuda' or 'cpu')
        save_result: 是否保存标注后的结果图片
        save_dir: 结果保存目录
        
    Returns:
        dict: 检测结果，格式如下：
            {
                'success': bool,           # 是否成功
                'image_path': str,         # 图片路径
                'num_detections': int,     # 检测到的目标数量
                'inference_time': float,   # 推理时间(秒)
                'detections': [            # 检测结果列表
                    {
                        'class_id': int,      # 类别ID
                        'class_name': str,    # 类别名称
                        'confidence': float,  # 置信度
                        'bbox': [x1, y1, x2, y2]  # 边界框坐标
                    },
                    ...
                ],
                'result_image': ndarray or None  # 标注后的图片(BGR格式)，仅在save_result=True时返回
            }
    """
    result_info = {
        'success': False,
        'image_path': image_path,
        'num_detections': 0,
        'inference_time': 0,
        'detections': [],
        'result_image': None
    }
    
    # 检查图片是否存在
    if not os.path.exists(image_path):
        print(f"错误: 图片不存在 - {image_path}")
        return result_info
    
    try:
        # 获取模型
        model = _get_model()
        
        # 确定输入尺寸
        if AUTO_IMGSZ:
            imgsz = _get_optimal_imgsz(image_path)
        else:
            imgsz = (BASE_IMGSZ, BASE_IMGSZ)
        
        # 执行推理
        start_time = time.time()
        results = model(
            image_path,
            imgsz=imgsz,
            conf=conf_thres,
            iou=iou_thres,
            device=device,
            verbose=False
        )
        inference_time = time.time() - start_time
        
        result = results[0]
        boxes = result.boxes
        num_detections = len(boxes)
        
        # 解析检测结果
        detections = []
        if num_detections > 0:
            for i in range(num_detections):
                box = boxes[i]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = model.names[class_id]
                
                detections.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                })
        
        # 构建返回结果
        result_info['success'] = True
        result_info['num_detections'] = num_detections
        result_info['inference_time'] = inference_time
        result_info['detections'] = detections
        
        # 保存结果图片
        if save_result:
            os.makedirs(save_dir, exist_ok=True)
            # YOLO的plot()方法返回的已经是BGR格式，直接使用
            result_bgr = result.plot(conf=True, line_width=2, font_size=12)
            
            base_name = Path(image_path).stem
            save_path = os.path.join(save_dir, f"{base_name}_result.jpg")
            cv2.imwrite(save_path, result_bgr)
            result_info['result_image'] = result_bgr
        
        return result_info
        
    except Exception as e:
        print(f"检测失败: {str(e)}")
        return result_info


def detect_from_image(image, conf_thres=CONF_THRES, iou_thres=IOU_THRES, 
                      device=DEVICE, save_result=False, save_dir='./detection_results'):
    """
    从numpy数组或PIL图像检测焊缝缺陷
    
    Args:
        image: numpy数组(BGR或RGB)或PIL Image对象
        conf_thres: 置信度阈值 (0-1)
        iou_thres: NMS的IOU阈值 (0-1)
        device: 运行设备 ('cuda' or 'cpu')
        save_result: 是否保存标注后的结果图片
        save_dir: 结果保存目录
        
    Returns:
        dict: 检测结果（同detect_weld_defect）
    """
    result_info = {
        'success': False,
        'image_path': 'memory',
        'num_detections': 0,
        'inference_time': 0,
        'detections': [],
        'result_image': None
    }
    
    try:
        # 获取模型
        model = _get_model()
        
        # 转换图像格式
        if isinstance(image, np.ndarray):
            # 如果是OpenCV的BGR格式，转换为RGB
            if len(image.shape) == 3 and image.shape[2] == 3:
                image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                pil_image = Image.fromarray(image_rgb)
            else:
                pil_image = Image.fromarray(image)
        elif isinstance(image, Image.Image):
            pil_image = image
        else:
            print("错误: 不支持的图像类型")
            return result_info
        
        # 执行推理
        start_time = time.time()
        results = model(
            pil_image,
            imgsz=BASE_IMGSZ,
            conf=conf_thres,
            iou=iou_thres,
            device=device,
            verbose=False
        )
        inference_time = time.time() - start_time
        
        result = results[0]
        boxes = result.boxes
        num_detections = len(boxes)
        
        # 解析检测结果
        detections = []
        if num_detections > 0:
            for i in range(num_detections):
                box = boxes[i]
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                confidence = float(box.conf[0].cpu().numpy())
                class_id = int(box.cls[0].cpu().numpy())
                class_name = model.names[class_id]
                
                detections.append({
                    'class_id': class_id,
                    'class_name': class_name,
                    'confidence': confidence,
                    'bbox': [float(x1), float(y1), float(x2), float(y2)]
                })
        
        # 构建返回结果
        result_info['success'] = True
        result_info['num_detections'] = num_detections
        result_info['inference_time'] = inference_time
        result_info['detections'] = detections
        
        # 保存结果图片
        if save_result:
            os.makedirs(save_dir, exist_ok=True)
            # YOLO的plot()方法返回的已经是BGR格式，直接使用
            result_bgr = result.plot(conf=True, line_width=2, font_size=12)
            result_info['result_image'] = result_bgr
        
        return result_info
        
    except Exception as e:
        print(f"检测失败: {str(e)}")
        return result_info


