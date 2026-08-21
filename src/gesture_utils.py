"""
gesture_utils.py
-----------------
MediaPipe Hands의 21개 손 랜드마크로부터 손가락 상태(펴짐/구부러짐)와
제스처를 판별하는 순수 기하학 기반 유틸리티.

v1(YOLOv11n) 대비 달라진 점
- v1은 촬영한 이미지 데이터셋으로 YOLO를 학습해 4개 클래스(pause/play/
  volume_up/volume_down)를 "이미지 분류" 방식으로 인식했다.
- v2는 MediaPipe Hands가 제공하는 21개 랜드마크 좌표만으로 손가락이
  펴져 있는지/구부러져 있는지를 계산하고, 그 조합으로 제스처를 판별한다.
  → 별도 데이터셋 촬영이나 모델 학습이 필요 없다는 게 가장 큰 차이.
- 반대급부로 "무슨 모양이 어떤 제스처인지"를 규칙(threshold)으로 직접
  정의해야 하고, 이 threshold는 손 크기/카메라 각도에 따라 오탐이 날 수
  있어 실제 사용 환경에서 튜닝이 필요하다. 아래 상수들은 그 시작값이다.
"""

import math

# MediaPipe Hands 랜드마크 인덱스 (공식 문서 기준)
WRIST = 0
THUMB_TIP = 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

# 손가락별 (MCP, PIP, TIP) 인덱스 — 엄지는 별도 처리(옆으로 펴지는 구조라
# 다른 손가락과 같은 "tip이 wrist에서 더 멀면 펴짐" 판정이 잘 안 맞는다)
_FINGERS = {
    "index": (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    "middle": (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    "ring": (RING_MCP, RING_PIP, RING_TIP),
    "pinky": (PINKY_MCP, PINKY_PIP, PINKY_TIP),
}

# tip이 wrist에서 pip보다 이 배율 이상 멀리 있어야 "펴짐"으로 판정.
# 1.0으로 하면 손을 살짝만 구부려도 흔들리듯 펴짐/구부러짐이 토글되는
# 문제가 있어서(원본 YOLO 프로젝트의 chattering과 비슷한 증상), 1.15
# 정도로 여유(margin)를 둬서 확실히 편 손가락만 인식하도록 함.
EXTEND_MARGIN = 1.15


def _dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def _palm_size(landmarks):
    """손 크기(카메라와의 거리) 정규화 기준 — wrist~middle_mcp 거리.
    핀치 판정처럼 '절대 픽셀 거리'가 아니라 '손 크기 대비 비율'로 봐야
    사용자가 카메라에 가까이/멀리 있어도 threshold가 일관되게 동작한다.
    """
    return _dist(landmarks[WRIST], landmarks[MIDDLE_MCP]) + 1e-6


def finger_states(landmarks):
    """4개 손가락(엄지 제외) 각각의 펴짐 여부를 dict로 반환."""
    states = {}
    for name, (mcp, pip, tip) in _FINGERS.items():
        tip_to_wrist = _dist(landmarks[tip], landmarks[WRIST])
        pip_to_wrist = _dist(landmarks[pip], landmarks[WRIST])
        states[name] = tip_to_wrist > pip_to_wrist * EXTEND_MARGIN
    return states


def is_fist(states):
    """네 손가락 모두 구부러져 있으면 주먹으로 판정 (엄지는 판정에서 제외
    — 주먹을 쥐어도 엄지 위치는 사람마다 편차가 커서 오히려 오탐을 늘림)."""
    return not any(states.values())


def is_v_sign(states):
    """검지+중지만 펴져 있으면 V(브이) 사인."""
    return states["index"] and states["middle"] and not states["ring"] and not states["pinky"]


def index_only_direction(landmarks, states):
    """검지만 펴져 있을 때, 검지가 위/아래 중 어느 쪽을 가리키는지 반환.
    ("up" | "down" | None)

    화면 좌표계는 y가 아래로 갈수록 커지므로, INDEX_TIP.y가 INDEX_MCP.y보다
    "충분히" 작아야 위로 향한 것으로 본다. 여기서도 미세한 흔들림에 매번
    반응하지 않도록 절대적인 위/아래 판정 대신 두 지점의 y차이에 최소
    여유(margin)를 둔다.
    """
    if not (states["index"] and not states["middle"] and not states["ring"] and not states["pinky"]):
        return None

    dy = landmarks[INDEX_TIP].y - landmarks[INDEX_MCP].y
    margin = _palm_size(landmarks) * 0.5
    if dy < -margin:
        return "up"
    if dy > margin:
        return "down"
    return None


def pinch_ratio(landmarks):
    """엄지-검지 끝 사이 거리를 손 크기로 정규화한 값.
    값이 작을수록 두 손가락이 붙어있다(핀치 중) — 클릭 판정에 사용.
    """
    return _dist(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / _palm_size(landmarks)
