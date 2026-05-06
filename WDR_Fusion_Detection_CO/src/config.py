import os
from typing import Optional

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
# 사용자가 `data/` 아래에 두는 기본 레이아웃: images/, labels/ (YOLO txt)
DATA_IMAGES_DIR = os.path.join(DATA_DIR, "images")
DATA_LABELS_DIR = os.path.join(DATA_DIR, "labels")
DATA_PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
CHECKPOINT_DIR = os.path.join(OUTPUT_DIR, "checkpoints")


def find_yolov7_pretrained(filename: str = "yolov7-tiny.pt") -> Optional[str]:
    """
    COCO 사전학습 가중치 경로를 탐색합니다.
    우선순위: 환경변수 YOLO_PRETRAINED_PATH → 프로젝트 루트/weights/ 등.
    """
    env_path = os.environ.get("YOLO_PRETRAINED_PATH", "").strip()
    if env_path and os.path.isfile(env_path):
        return os.path.abspath(env_path)

    search_roots = [BASE_DIR, os.getcwd()]
    subdirs = ("", "weights", "checkpoints")
    for root in search_roots:
        for sub in subdirs:
            candidate = os.path.join(root, sub, filename) if sub else os.path.join(root, filename)
            if os.path.isfile(candidate):
                return os.path.abspath(candidate)
    return None

# Hyperparameters (Paper specific: V-A)
ALPHA = 1.0
BETA = 1.0
GAMMA = 0.5

# Training
BATCH_SIZE = 8  # T4 16GB 기준 OOM 방지를 위해 8 유지
IMAGE_SIZE = (416, 416)
LEARNING_RATE = 0.001
LR_GAMMA = 0.9  # 저자원 안정화를 위해 완만한 감쇠

# Stage schedule (저자원 안정형)
# Stage1 합계 50 = warm-up 10 + gamma ramp 5 + detection-aware(full) 35
WARMUP_EPOCHS = 10
STAGE1_EPOCHS = 50
STAGE2_EPOCHS = 50

# Stage1 안정화: warm-up 후 det loss 가중치 ramp
# - 0이면 step(즉시 GAMMA 적용)
# - 5~10 권장 (저자원 불안정 시)
GAMMA_RAMP_EPOCHS = 5

# Stage2 (YOLO finetune)
YOLO_LEARNING_RATE = 1e-4

# Glare augmentation (train-time)
# 작은 데이터셋에서는 L=2.0이 "정보 소실" 샘플을 과도하게 만들 수 있어 상한을 낮춤
GLARE_L_MAX_WARMUP = 1.0
GLARE_L_MAX_AFTER_WARMUP = 1.5

# Stability toggles
USE_AMP = True
ACCUMULATION_STEPS = 1  # OOM 시 2/4 등으로 조정

# Notebook 기본값 (기존 EPOCHS 사용 코드 호환)
EPOCHS = STAGE1_EPOCHS

# Data Loading Optimization
NUM_WORKERS = 0  # epoch 기반 curriculum(augmentation) 안정화를 위해 기본 0
PIN_MEMORY = True
USE_COMPILE = False  # baseline 안정성을 위해 기본 비활성화

# Threshold logic parameters
TARGET_SATURATION_RATIO = 0.05
OTSU_UPDATE_INTERVAL = 10
