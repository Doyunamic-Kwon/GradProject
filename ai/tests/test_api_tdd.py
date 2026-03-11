import pytest
from fastapi.testclient import TestClient
from src.main import app
import numpy as np
import cv2
import io

client = TestClient(app)

def test_health_check():
    """서버 상태와 모델 로드 상태 검증"""
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "ok"

def test_analyze_frame_endpoint():
    """FastAPI 엔드포인트가 이미지를 받고 규격에 맞는 JSON을 뱉는지 TDD 검증"""
    # 더미 이미지 생성 후 bytes 변환
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    _, encoded_image = cv2.imencode('.jpg', frame)
    image_bytes = encoded_image.tobytes()
    
    # POST 요청 시뮬레이션
    with TestClient(app) as client:
        response = client.post(
            "/analyze/frame", 
            files={"file": ("test.jpg", image_bytes, "image/jpeg")}
        )
        
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "data" in data
        assert isinstance(data["data"], list)
