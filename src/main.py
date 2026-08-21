#!/usr/bin/env python3
"""
main.py — 손 제스처 기반 미디어 컨트롤러 + 포인터 모드 (v2, MediaPipe Hands)

v1(YOLOv11n, 2025.12 공학설계입문 기말 프로젝트)의 기능(재생/정지, 볼륨
업/다운)은 그대로 유지하면서, MediaPipe Hands 랜드마크 기반으로 인식
방식을 새로 구현했다. 추가로 V(브이) 사인으로 진입하는 '포인터 모드'
(검지 끝으로 마우스 커서 이동 + 핀치로 클릭)를 새로 넣었다 — v1 발표
자료 결론 슬라이드에 적어뒀던 "향후 계획: 가상 마우스 구현" 아이디어를
실제로 구현한 것.

두 모드를 항상 동시에 켜두면 미디어 제스처를 취하려고 손을 움직일
때마다 커서가 같이 튀는 문제가 있어서, 모드 전환 자체도 제스처(V 사인)로
하도록 설계했다.

구현 노트 (MediaPipe API 버전 관련)
-----------------------------------
mediapipe 패키지는 배포 버전에 따라 구버전 `mp.solutions.hands` API와
신버전 `mediapipe.tasks.python.vision.HandLandmarker` API가 섞여 있다.
개발 환경에 `mp.solutions`가 없는 경우가 있어(패키지 빌드에 따라 solutions
서브모듈이 빠지기도 함), 최신 권장 방식인 Tasks API로 구현했다. Tasks API는
`hand_landmarker.task` 모델 파일이 별도로 필요해서, 최초 실행 시
`download_model()`이 자동으로 받아온다(오프라인/방화벽 환경이면 README의
수동 다운로드 안내를 참고).

실행 전 macOS 권한 설정이 필요하다 — 자세한 내용은 README 참고:
  시스템 설정 > 개인정보 보호 및 보안 > 손쉬운 사용 / 카메라
  에 터미널(또는 사용 중인 IDE)을 등록해야 pynput/pyautogui가 동작한다.
"""

import os
import time
import urllib.request

import cv2
import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker,
    HandLandmarkerOptions,
    RunningMode,
)
import pyautogui
from pynput.keyboard import Controller as KeyboardController, Key

from gesture_utils import (
    finger_states,
    is_fist,
    is_v_sign,
    index_only_direction,
    pinch_ratio,
)

# ============================================================
# 튜닝 가능한 상수
# ============================================================

# 동일 제스처 연속 인식으로 인한 중복 명령(chattering) 방지용 쿨다운.
# v1(YOLO, 30fps)에서 검증된 값을 그대로 재사용 — 이 시간 동안 최대 1회만
# 명령이 나가도록 강제한다.
GESTURE_COOLDOWN_SEC = 2.0

# 핀치(클릭) 판정 기준. pinch_ratio()가 이 값보다 작으면 "붙었다"로 본다.
# 카메라 해상도/조명에 따라 0.25~0.45 사이에서 조정 필요.
PINCH_THRESHOLD = 0.35

# 클릭 자체도 쿨다운을 짧게 둬서, 핀치 상태를 계속 유지하고 있을 때
# 클릭이 초당 수십 번씩 발사되는 걸 막는다. 드래그처럼 "누른 채로 이동"은
# 지원하지 않고, 붙였다 떼는 동작 1회를 클릭 1회로 매핑하는 단순한 방식을
# 우선 택함 (필요하면 mouseDown/mouseUp으로 확장 가능 — 아래 TODO 참고).
CLICK_COOLDOWN_SEC = 0.4

# 포인터 모드에서 커서 튐(jitter) 완화용 지수이동평균(EMA) 계수.
# 1.0에 가까울수록 반응은 빠르지만 떨림이 그대로 드러나고, 0에 가까울수록
# 부드럽지만 반응이 느려진다. 0.4 부근이 두 특성의 절충점이었다.
SMOOTHING_ALPHA = 0.4

# 카메라 프레임 중 이 비율만큼의 중앙 영역만 '활성 영역'으로 써서 화면
# 전체 매핑에 사용한다 — 활성 영역이 없으면 손을 프레임 가장자리까지
# 움직여야 커서가 화면 끝에 닿아서 실사용성이 떨어진다.
ACTIVE_REGION_MARGIN = 0.15

# TODO(다음 개선): 핀치를 "누르고 있는 동안"으로 판정해 mouseDown/mouseUp
# 기반 드래그를 지원하면 v1 결론 슬라이드의 "드래그까지 가능한 완전한
# 마우스 대체"에 더 가까워진다. 지금은 클릭만 지원.

MODEL_PATH = os.path.join(os.path.dirname(__file__), "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

# 손 랜드마크 시각화용 연결선 (MediaPipe 공식 HAND_CONNECTIONS와 동일한 21쌍).
# mp.solutions가 없는 빌드에서도 그릴 수 있도록 좌표 인덱스를 직접 하드코딩.
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # 엄지
    (0, 5), (5, 6), (6, 7), (7, 8),          # 검지
    (5, 9), (9, 10), (10, 11), (11, 12),     # 중지
    (9, 13), (13, 14), (14, 15), (15, 16),   # 약지
    (13, 17), (17, 18), (18, 19), (19, 20),  # 소지
    (0, 17),                                  # 손목-소지 (손바닥)
]


def ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print(f"[SETUP] hand_landmarker.task 모델이 없어 다운로드합니다: {MODEL_URL}")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
    except Exception as exc:  # noqa: BLE001 - 네트워크/방화벽 등 다양한 실패를 그대로 안내
        raise RuntimeError(
            "모델 자동 다운로드에 실패했습니다. "
            f"{MODEL_URL} 에서 직접 받아 {MODEL_PATH} 경로에 저장한 뒤 다시 실행하세요."
        ) from exc


class GestureMediaController:
    def __init__(self, camera_index=0):
        ensure_model()

        self.cap = cv2.VideoCapture(camera_index)
        if not self.cap.isOpened():
            raise RuntimeError("웹캠을 열 수 없습니다. camera_index를 확인하세요.")

        options = HandLandmarkerOptions(
            # delegate=CPU를 명시하지 않으면 macOS에서 내부적으로 Metal(GPU) 경로를
            # 타다가 "Check failed: service_ Service is unavailable" 로 죽는 문제가
            # 있었다. MediaPipe 공식 문서에도 "GPU 지원은 현재 Ubuntu 한정"이라고
            # 되어 있어서, macOS/Windows에서는 CPU 델리게이트를 명시적으로 고정한다.
            base_options=BaseOptions(model_asset_path=MODEL_PATH, delegate=BaseOptions.Delegate.CPU),
            running_mode=RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_tracking_confidence=0.5,
        )
        self.landmarker = HandLandmarker.create_from_options(options)
        self._frame_timestamp_ms = 0

        self.keyboard = KeyboardController()
        self.screen_w, self.screen_h = pyautogui.size()
        pyautogui.FAILSAFE = False  # 화면 모서리로 커서가 가도 예외를 던지지 않도록

        self.mode = "MEDIA"  # "MEDIA" | "POINTER"
        self.last_action_time = 0.0
        self.last_click_time = 0.0
        self.was_pinching = False
        self.smoothed_xy = None

    # --------------------------------------------------------
    # 제스처 → 동작
    # --------------------------------------------------------
    def _cooldown_ready(self, now):
        return (now - self.last_action_time) >= GESTURE_COOLDOWN_SEC

    def _fire_media_action(self, action_name, now):
        if action_name == "play_pause":
            self.keyboard.tap(Key.media_play_pause)
        elif action_name == "volume_up":
            self.keyboard.tap(Key.media_volume_up)
        elif action_name == "volume_down":
            self.keyboard.tap(Key.media_volume_down)
        print(f"[MEDIA] {action_name}")
        self.last_action_time = now

    def _toggle_mode(self, now):
        self.mode = "POINTER" if self.mode == "MEDIA" else "MEDIA"
        self.smoothed_xy = None  # 모드 재진입 시 이전 위치로 튀지 않도록 초기화
        print(f"[MODE] -> {self.mode}")
        self.last_action_time = now

    def _map_to_screen(self, x_norm, y_norm):
        """카메라 정규화 좌표(0~1)를 활성 영역 기준으로 화면 좌표에 매핑."""
        lo, hi = ACTIVE_REGION_MARGIN, 1.0 - ACTIVE_REGION_MARGIN
        x_clamped = min(max(x_norm, lo), hi)
        y_clamped = min(max(y_norm, lo), hi)
        x_ratio = (x_clamped - lo) / (hi - lo)
        y_ratio = (y_clamped - lo) / (hi - lo)
        return x_ratio * self.screen_w, y_ratio * self.screen_h

    def _handle_pointer_mode(self, landmarks, now):
        index_tip = landmarks[8]
        target = (index_tip.x, index_tip.y)

        if self.smoothed_xy is None:
            self.smoothed_xy = target
        else:
            sx, sy = self.smoothed_xy
            tx, ty = target
            self.smoothed_xy = (
                sx + SMOOTHING_ALPHA * (tx - sx),
                sy + SMOOTHING_ALPHA * (ty - sy),
            )

        screen_x, screen_y = self._map_to_screen(*self.smoothed_xy)
        pyautogui.moveTo(screen_x, screen_y, _pause=False)

        ratio = pinch_ratio(landmarks)
        pinching = ratio < PINCH_THRESHOLD

        # 핀치 "시작 순간"에만 클릭 1회 — 붙어있는 동안 계속 클릭되는 것 방지
        if pinching and not self.was_pinching and (now - self.last_click_time) >= CLICK_COOLDOWN_SEC:
            pyautogui.click()
            print("[POINTER] click")
            self.last_click_time = now
        self.was_pinching = pinching

    def _draw_landmarks(self, frame, landmarks):
        h, w = frame.shape[:2]
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, points[a], points[b], (0, 200, 0), 2)
        for x, y in points:
            cv2.circle(frame, (x, y), 4, (0, 120, 255), -1)

    # --------------------------------------------------------
    # 메인 루프
    # --------------------------------------------------------
    def run(self):
        print("손 제스처 컨트롤러 시작 (종료: q)")
        print("  MEDIA 모드 — 주먹: 재생/정지 | 검지 위: 볼륨 업 | 검지 아래: 볼륨 다운 | V사인: 포인터 모드 전환")
        print("  POINTER 모드 — 검지 끝: 커서 이동 | 엄지+검지 핀치: 클릭 | V사인: 미디어 모드로 복귀")

        while True:
            ok, frame = self.cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # 셀피뷰(거울 모드) — 좌우가 실제 손 방향과 맞아야 조작이 직관적임
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

            self._frame_timestamp_ms += 33  # 대략 30fps 가정 (VIDEO 모드는 타임스탬프가 단조증가해야 함)
            result = self.landmarker.detect_for_video(mp_image, self._frame_timestamp_ms)

            now = time.time()

            if result.hand_landmarks:
                landmarks = result.hand_landmarks[0]
                self._draw_landmarks(frame, landmarks)
                states = finger_states(landmarks)

                if is_v_sign(states) and self._cooldown_ready(now):
                    self._toggle_mode(now)
                elif self.mode == "POINTER":
                    self._handle_pointer_mode(landmarks, now)
                elif self.mode == "MEDIA" and self._cooldown_ready(now):
                    if is_fist(states):
                        self._fire_media_action("play_pause", now)
                    else:
                        direction = index_only_direction(landmarks, states)
                        if direction == "up":
                            self._fire_media_action("volume_up", now)
                        elif direction == "down":
                            self._fire_media_action("volume_down", now)
            else:
                self.was_pinching = False

            cv2.putText(
                frame, f"MODE: {self.mode}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2,
            )
            cv2.imshow("Hand Gesture Media Controller v2", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    GestureMediaController().run()
