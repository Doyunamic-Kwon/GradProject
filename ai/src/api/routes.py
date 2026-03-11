from fastapi import APIRouter, File, UploadFile, HTTPException
import cv2
import numpy as np
from src.core.pipeline import HybridPipeline

router = APIRouter()

# 전역 파이프라인 인스턴스 (Lazy Loading 적용 가능하지만 시연용으로 전역 생성)
pipeline = None

@router.on_event("startup")
def load_models():
    global pipeline
    print("[*] Loading models (YOLO & Depth)...")
    pipeline = HybridPipeline()
    print("[*] Models loaded and ready.")

@router.post("/analyze/frame")
async def analyze_frame(file: UploadFile = File(...)):
    global pipeline
    if not pipeline:
        raise HTTPException(status_code=503, detail="Model pipeline not initialized.")
        
    contents = await file.read()
    nparr = np.frombuffer(contents, np.uint8)
    frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    if frame is None:
         raise HTTPException(status_code=400, detail="Invalid image file.")
         
    results, raw_crops = pipeline.process_frame(frame)
    
    # 향후 Selective Gaussian을 위한 이미지 조각(Crop) 데이터 처리 로직도 이 부분에 추가할 수 있습니다.
    
    return {"status": "success", "data": results}

@router.get("/health")
def health_check():
    return {"status": "ok", "models_loaded": pipeline is not None}
