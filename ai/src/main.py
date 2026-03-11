import uvicorn
from fastapi import FastAPI
from src.api.routes import router

app = FastAPI(
    title="Raidar AI Hybrid Pipeline API", 
    description="블랙박스 인식을 위한 YOLO BBox & Depth Extraction 마이크로서비스",
    version="1.0.0"
)

app.include_router(router)

if __name__ == "__main__":
    # uvicorn src.main:app --reload 로 실행합니다.
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
