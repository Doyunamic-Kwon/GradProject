#!/bin/bash
set -e

echo "=== TripoSR 로컬 환경 구축 스크립트 (Mac 지원) ==="

# 1. 가상환경 생성 (이미 존재하는 경우 덮어쓰지 않음)
if [ ! -d "venv_triposr" ]; then
    echo "가상환경(venv_triposr)을 생성합니다..."
    python3 -m venv venv_triposr
else
    echo "가상환경이 이미 존재합니다. 재활용합니다."
fi

# 2. 가상환경 활성화
source venv_triposr/bin/activate

# 3. 필수 기본 패키지 설치
echo "Pip를 업데이트하고 기본 패키지를 설치합니다..."
pip install --upgrade pip

# 4. PyTorch 설치 (Mac MPS 지원)
echo "PyTorch 패키지를 설치합니다 (Mac 최적화)..."
pip install torch torchvision
# Mac에서는 torchvision 설치 시 의존성 문제가 종종 발생하므로 기본을 설치하되,
# 혹시나를 대비해 nightly 버전이나 특정 버전을 안내하는 것이 좋을 수 있으나
# 최근 PyTorch 2.x에서는 pip install torch torchvision만으로도 MPS가 잘 지원됨.

# 5. TripoSR 소스코드 클론 및 설치
if [ ! -d "TripoSR" ]; then
    echo "TripoSR 레포지토리를 클론합니다..."
    git clone https://github.com/VAST-AI-Research/TripoSR.git
else
    echo "TripoSR 폴더가 이미 존재합니다."
fi

cd TripoSR

echo "TripoSR 필수 패키지를 설치합니다..."
pip install -r requirements.txt
pip install gradio  # Web UI 용

echo "=== 설치 완료! ==="
echo "이제 다음 명령어로 가상환경을 활성화하고 데모를 실행해 볼 수 있습니다:"
echo "source venv_triposr/bin/activate"
echo "cd TripoSR"
echo "python app.py"
