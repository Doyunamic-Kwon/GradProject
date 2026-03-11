import pytest
import numpy as np
import cv2
from src.core.pipeline import HybridPipeline

@pytest.fixture(scope="module")
def pipeline():
    return HybridPipeline()

@pytest.fixture
def dummy_frame():
    # 640x480 크기의 파란색 더미 이미지 생성 (테스트용)
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    frame[:] = (255, 0, 0)
    
    # 임의로 중앙에 하얀색 자동차 형상의 사각형을 그림 (YOLO가 확률적으로 잡을 수 있도록, 못잡더라도 에러가 안나야함)
    cv2.rectangle(frame, (200, 150), (440, 330), (255, 255, 255), -1)
    return frame

def test_pipeline_output_structure(pipeline, dummy_frame):
    """
    모든 요구사항: Bbox 크기, 깊이 추출, 크롭(Selective Gaussian용) 데이터가 잘 넘어오는지 구조를 테스트합니다.
    """
    results, raw_crops = pipeline.process_frame(dummy_frame)
    
    # results는 리스트여야 함
    assert isinstance(results, list)
    assert isinstance(raw_crops, list)
    
    # 객체가 하나라도 발견되었다면, 요구사항 규격에 맞는지 검증
    if len(results) > 0:
        det = results[0]
        assert "class_name" in det
        assert "confidence" in det
        assert "bbox" in det # 프론트엔드용 (x, y, w, h)
        assert len(det["bbox"]) == 4
        assert "depth_index" in det # Z-depth 융합 데이터
        assert isinstance(det["depth_index"], float)
        
        # Selective Gaussian Splatting 요구사항: 해당 객체에 대한 크롭 이미지 확인
        crop = raw_crops[0]
        assert "class" in crop
        assert "image" in crop
        assert isinstance(crop["image"], np.ndarray)
        assert crop["image"].size > 0 # 가위로 잘라낸 픽셀이 비어있으면 안 됨
