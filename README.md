# YOLOv11 기반 비접촉 손 제스처 미디어 컨트롤러

> 웹캠으로 촬영한 손 제스처를 YOLOv11n으로 실시간 인식해 재생·정지·볼륨 조절 등 PC 미디어 재생을 비접촉으로 제어하는 개인 프로젝트 (공학설계입문 기말 프로젝트, 2025.12.16)

## Key Features

- **커스텀 데이터셋 직접 구축**: Play / Pause / Volume Up / Volume Down 4개 클래스의 손 제스처를 직접 촬영해 원본 180장을 확보하고, Roboflow로 크롭·회전·가우시안 블러 증강을 적용해 데이터셋을 3배로 확장
- **경량 YOLOv11n 학습**: 기존 OpenCV 색상 기반 트래킹의 조명 간섭·낮은 정확도 한계를 극복하기 위해 YOLOv11 Nano 모델을 50 epoch 학습, 맥북 로컬 환경(MPS 가속)에서 지연 없는 실시간 추론 구현
- **디바운싱(Debouncing) 제어 로직**: 30fps 추론 속도로 인해 손을 들고 있는 1초 동안 동일 명령이 30회 중복 전송되는 채터링(Chattering) 문제를 발견하고, 2.0초 Cool-down 타이머로 해결
- **OS 레벨 미디어 제어**: Pynput으로 인식된 제스처를 재생/정지 토글, 단계별 볼륨 조절 명령으로 변환

## Dataset

- 데이터셋 공개: [Roboflow Universe — hand_gesture](https://universe.roboflow.com/jhada/hand_gesture-5kfvg)
- 클래스: `pause`, `play`, `volume_down`, `volume_up`
- 원본 180장 → Roboflow 증강(Crop 0~23%, Rotation ±15°, Gaussian Blur 0~2.5px) 적용

| 라벨링 | 데이터셋 구성 |
|---|---|
| ![라벨링](라벨링%20사진2.png) | ![데이터셋](데이터셋%20완성.png) |

## Tech Stack

| 구분 | 내용 |
|---|---|
| 언어 | Python 3.9 |
| 모델 | Ultralytics YOLOv11 Nano |
| 프레임워크 | PyTorch |
| 입력 | OpenCV (Webcam) |
| 제어 | Pynput (OS 미디어 제어 신호) |
| 가속 | Apple Silicon MPS |
| 데이터셋 관리 | Roboflow |

## 향후 개선 방향 (발표 자료 기준)

- 손의 움직임 벡터를 분석하는 동적 제스처 인식
- 의료 등 비접촉이 요구되는 환경에서의 활용 (예: 멸균 장갑 상태에서 영상 넘김)
- 엄지·검지 맞대는 동작을 클릭/드래그로 인식하는 가상 마우스 확장

## 참고

이 프로젝트의 원본 소스 코드는 보관 기간 만료로 유실되어 이 저장소에는 포함되어 있지 않다. 발표 자료와 학습에 사용한 공개 데이터셋(Roboflow), 데이터셋 구축 과정 스크린샷으로 프로젝트 내용을 기록해 둔다.
