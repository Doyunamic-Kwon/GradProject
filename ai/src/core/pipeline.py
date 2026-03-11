import numpy as np
from src.models.yolo_detector import YoloDetector
from src.models.depth_estimator import DepthEstimator

class HybridPipeline:
    def __init__(self):
        # 모듈 로드
        self.yolo = YoloDetector()
        self.depth_estimator = DepthEstimator()
        
    def process_frame(self, frame):
        """
        1장의 영상 프레임을 받아 객체 인식과 깊이를 융합한 후 리턴합니다.
        frame: numpy array (BGR)
        """
        # 1. Depth Estimation (전체 프레임 Z-depth 추출)
        depth_array = self.depth_estimator.estimate(frame)
        
        # 2. YOLO Detection (차량, 보행자 박스 추출)
        detections = self.yolo.detect(frame)
        
        # 3. 데이터 융합 및 Selective Gaussian 준비
        results = []
        raw_crops = [] # (타겟 BBox 이미지 크롭 리스트)
        
        for det in detections:
            x1, y1, x2, y2 = det["bbox_xyxy"]
            w, h = det["bbox"][2], det["bbox"][3]
            
            # 박스 중앙 영역 50%의 Depth 평균치(Median) 추출
            cx1, cy1 = max(0, x1 + w//4), max(0, y1 + h//4)
            cx2, cy2 = min(depth_array.shape[1], x2 - w//4), min(depth_array.shape[0], y2 - h//4)
            
            region_depth = depth_array[cy1:cy2, cx1:cx2]
            median_depth = float(np.median(region_depth)) if region_depth.size > 0 else 0.0
            
            det["depth_index"] = median_depth
            
            # [Selective Gaussian 타겟 오려내기 로직]
            # 향후 사고 가능성이 높은 객체(가장 가까운 거리, 특정 프레임 지속)를 타겟팅하여 
            # frame[y1:y2, x1:x2] 크롭 이미지를 LGM/TripoSR용으로 저장할 수 있습니다.
            crop_img = frame[y1:y2, x1:x2]
            raw_crops.append({"class": det["class_name"], "image": crop_img})
            
            results.append(det)
            
        return results, raw_crops
