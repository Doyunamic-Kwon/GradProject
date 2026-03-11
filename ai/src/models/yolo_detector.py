import cv2
import torch
from ultralytics import YOLO
import logging

class YoloDetector:
    def __init__(self, model_name="yolov8n.pt", device=None):
        if device is None:
            self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        else:
            self.device = device
            
        logging.info(f"YoloDetector using device: {self.device}")
        self.model = YOLO(model_name)
        
        # allowed classes: person (0), bicycle (1), car (2), motorcycle (3), bus (5), truck (7)
        self.allowed_classes = [0, 1, 2, 3, 5, 7]
        
    def detect(self, frame):
        """
        frame: numpy array (BGR format from cv2)
        returns: list of dicts with bbox, conf, cls_id, cls_name
        """
        # verbose=False로 추론 중 콘솔 출력을 억제합니다.
        results = self.model(frame, classes=self.allowed_classes, verbose=False)[0]
        
        detections = []
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = self.model.names[cls_id]
            
            detections.append({
                "class_name": cls_name,
                "class_id": cls_id,
                "confidence": conf,
                "bbox": [x1, y1, x2 - x1, y2 - y1], # x, y, width, height (For frontend UI)
                "bbox_xyxy": [x1, y1, x2, y2]       # 좌상단, 우하단 좌표 (For backend logic)
            })
            
        return detections
