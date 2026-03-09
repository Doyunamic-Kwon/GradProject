import cv2
import torch
import numpy as np
import time
from ultralytics import YOLO
from transformers import pipeline
from PIL import Image

def main():
    print("=== Blackbox 3D Hybrid Pipeline PoC ===")
    
    # 1. Device 설정 (Mac MPS 지원 확인)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    print(f"[*] Using device: {device}")

    # 2. YOLOv8 객체 인식 모델 로드 (자동 다운로드)
    print("[*] Loading YOLOv8 model...")
    yolo_model = YOLO("yolov8n.pt")  # 가장 가벼운 nano 모델

    # 3. Depth Anything V2 분할/깊이 모델 로드 (HuggingFace)
    # transformers pipeline을 사용하면 가장 편하게 Depth Anything V2를 쓸 수 있습니다.
    print("[*] Loading Depth Anything V2 model...")
    pipe = pipeline(task="depth-estimation", model="depth-anything/Depth-Anything-V2-Small-hf", device=device)

    # 4. 비디오 소스 캡처 (테스트 영상 경로 삽입)
    video_path = "data/parkingLot.MOV"
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"[!] Error: 비디오 원본 '{video_path}'을 열 수 없습니다.")
        return
    
    fps_video = cap.get(cv2.CAP_PROP_FPS)
    if fps_video == 0:
        fps_video = 30.0 # 기본값
    
    max_frames = int(fps_video * 10) # 10초 분량
    frame_count = 0

    print(f"[*] Inference started for video: {video_path} (First 10s, approx {max_frames} frames)... (Press 'q' to stop)")

    # 5. 비디오 저장 객체 생성 (VideoWriter)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    fourcc = cv2.VideoWriter_fourcc(*'mp4v') # Mac 호환성
    out_bbox = cv2.VideoWriter('data/parkingLot10sec-bbox.mp4', fourcc, fps_video, (width, height))
    out_depth = cv2.VideoWriter('data/parkingLot10sec-depth.mp4', fourcc, fps_video, (width, height))

    # 관심 클래스: 사람, 자전거, 자동차, 오토바이, 버스, 트럭 (COCO dataset 기준)
    allowed_classes = [0, 1, 2, 3, 5, 7] 

    while cap.isOpened() and frame_count < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        start_time = time.time()

        # (1) 깊이 추정 (Depth Estimation)
        # BGR -> RGB 포맷 변경 및 PIL Image 변환
        color_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(color_frame)
        
        # 깊이 예측
        depth_map = pipe(pil_img)["depth"]
        depth_array = np.array(depth_map) # (H, W) 크기의 깊이 배열
        
        # 깊이 맵 시각화를 위한 정규화 (0~255)
        depth_viz = cv2.normalize(depth_array, None, 0, 255, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        depth_viz_color = cv2.applyColorMap(depth_viz, cv2.COLORMAP_INFERNO)

        # (2) 객체 인식 (YOLOv8)
        results = yolo_model(frame, classes=allowed_classes, verbose=False)[0]

        # (3) 결과 융합 (Bounding Box + Depth)
        for box in results.boxes:
            # 2D Bounding Box (좌상단 x,y, 우하단 x,y)
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            cls_name = yolo_model.names[cls_id]

            # 바운딩 박스 중심 영역(Center RoI)의 깊이 값 추출
            # 가장자리의 배경 픽셀이 섞이지 않도록 박스 중심부 50% 영역만 샘플링합니다.
            w, h = x2 - x1, y2 - y1
            cx1, cy1 = x1 + w//4, y1 + h//4
            cx2, cy2 = x2 - w//4, y2 - h//4
            
            # 중심 영역 추출 시, 화면 바깥으로 나가지 않도록 방어 코드
            cx1, cy1 = max(0, cx1), max(0, cy1)
            cx2, cy2 = min(depth_array.shape[1], cx2), min(depth_array.shape[0], cy2)
            
            # 중심 영역 픽셀들의 평균 또는 중앙값 Depth 계산 (상대 거리)
            # (값이 클수록 픽셀이 가깝다는 의미이거나 모델에 따라 다름. Depth Anything은 값이 클수록 가까움)
            region_depth = depth_array[cy1:cy2, cx1:cx2]
            if region_depth.size > 0:
                median_depth = np.median(region_depth)
                # 시뮬레이션: 이 Depth 값을 실제 미터(m) 단위로 변환해주는 캘리브레이션 함수가 필요합니다.
                # 여기서는 화면에 보이는 상대적인 Z-Index 값으로만 표현
                
                # 프론트엔드로 보낼 가짜 JSON 포맷 로그 출력 (1초에 30번 쏘는 데이터 형식)
                print(f"JSON Output -> {{'class': '{cls_name}', 'bbox': [{x1},{y1},{w},{h}], 'depth_index': {median_depth:.1f}}}")

                # 시각화 (원본 영상에 그리기)
                color = (0, 255, 0)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{cls_name} (Z:{median_depth:.0f})", (x1, max(10, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # (4) FPS 및 화면 출력
        fps = 1.0 / (time.time() - start_time)
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        # 파일명으로 지정된 Writer에 프레임 저장
        out_bbox.write(frame)
        out_depth.write(depth_viz_color)
        
        cv2.imshow("Original BBox + Z-Depth", frame)
        cv2.imshow("Depth Map", depth_viz_color)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    out_bbox.release()
    out_depth.release()
    cv2.destroyAllWindows()
    print("[*] Stopped. Files successfully saved to: data/parkingLot10sec-bbox.mp4, data/parkingLot10sec-depth.mp4")

if __name__ == "__main__":
    main()
