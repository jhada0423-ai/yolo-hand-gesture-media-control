# 손 제스처 기반 미디어 컨트롤러 + 포인터 모드

> v1: YOLOv11n 커스텀 데이터셋 기반 손 제스처 인식으로 미디어(재생/정지/볼륨)를 제어하는 개인 프로젝트 (공학설계입문 기말 프로젝트, 2025.12.16)
> v2: 동일한 기능을 MediaPipe Hands 랜드마크 기반으로 재구현하고, 발표 자료의 "향후 계획"이었던 포인터(가상 마우스) 기능을 추가

> 🚧 **v2는 현재 개발/테스트 중입니다.** 웹캠으로 실제 동작을 확인하며 코드와 기능을 계속 수정하고 있어서, 아래 v2 관련 설명(제스처 매핑, 튜닝 포인트 등)은 실제 검증 상태에 따라 계속 바뀔 수 있습니다. 지금까지 실제 웹캠 테스트로 확인된 것과 아직 남은 작업은 [진행 상황](#진행-상황-v2) 절 참고.

## 왜 다시 만들었나

v1은 직접 촬영한 데이터셋으로 YOLOv11n을 학습해 제스처를 "이미지 분류"로 인식했다. 잘 동작했지만, 발표 때 스스로 남긴 아쉬운 점이 두 가지 있었다.

1. 손 랜드마크 라이브러리(MediaPipe)를 쓰지 않고 바닥부터 데이터셋을 만들어 학습시켰다 — 접근 방식 자체는 의미 있었지만, 기하학적으로 더 정교하게 인식할 여지가 있었다.
2. 발표 결론 슬라이드에 "향후 계획"으로만 적어뒀던 가상 마우스(포인터) 기능을 실제로 구현하지 못했다.

v2는 이 두 가지를 그대로 가져와서, 기존 재생/정지·볼륨 조절 기능은 유지한 채 MediaPipe Hands로 인식 방식을 바꾸고 포인터 모드를 추가했다.

## v1 vs v2 비교

| | v1 (YOLOv11n) | v2 (MediaPipe Hands) |
|---|---|---|
| 인식 방식 | 커스텀 데이터셋(180장 촬영) 학습 → 이미지 분류 | 21개 손 랜드마크 좌표 기반 기하학적 규칙 |
| 데이터셋/학습 | 필요 (Roboflow로 증강) | 불필요 (사전학습 모델 사용) |
| 지원 기능 | 재생/정지, 볼륨 업/다운 | 재생/정지, 볼륨 업/다운 **+ 포인터 모드(커서 이동, 클릭)** |
| 중복 입력 방지 | 디바운싱(2.0초 Cool-down) | 동일하게 유지 |

## 진행 상황 (v2)

실제 웹캠으로 확인한 상태 기준 (2026-08-21).

**확인됨 (동작함)**
- ✊ 주먹 → 재생/정지
- ☝️👇 검지 위/아래 → 볼륨 업/다운
- ✌️ V사인 → MEDIA ↔ POINTER 모드 전환
- POINTER 모드 좌클릭(엄지+검지 핀치) / 우클릭(엄지+중지 핀치)

**진행 중 / 다음 작업**
- 포인터 커서 감도: 지금은 고정 감도라 "빠르게 큰 이동"과 "클릭 직전 미세 조정"을 동시에 만족하기 어려움 → 목표까지 거리(또는 이동 속도)에 따라 감도를 가변으로 조절하는 제스처/로직 필요 (다음 작업 체크포인트)
- 드래그(mouseDown/mouseUp) 미지원 — 핀치 유지 상태 판정 추가 필요

## 제스처 매핑

| 제스처 | 동작 | 모드 |
|---|---|---|
| ✊ 주먹 (모든 손가락 접힘) | 재생/정지 토글 | MEDIA |
| ☝️ 검지만 펴서 위로 | 볼륨 업 | MEDIA |
| 👇 검지만 펴서 아래로 | 볼륨 다운 | MEDIA |
| ✌️ V(브이) 사인 | MEDIA ↔ POINTER 모드 전환 | 공통 |
| (POINTER 모드) 검지 끝 이동 | 마우스 커서 이동 | POINTER |
| (POINTER 모드) 엄지+검지 핀치 | 좌클릭 | POINTER |
| (POINTER 모드) 엄지+중지 핀치 | 우클릭 | POINTER |

두 모드를 동시에 켜두면 미디어 제스처를 취하려는 손 움직임에도 커서가 따라다니는 문제가 있어서, 모드 전환 자체를 V 사인 제스처로 분리했다.

## 실행 방법

```bash
pip install -r requirements.txt
python src/main.py
```

최초 실행 시 `hand_landmarker.task` 모델(수 MB)을 자동으로 다운로드한다. 방화벽 등으로 실패하면 아래 URL에서 받아 `src/hand_landmarker.task`로 저장한다.

```
https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

### macOS 권한 설정 (필수)

pynput(키보드 이벤트)과 pyautogui(마우스 제어)가 동작하려면 실행에 사용하는 터미널(또는 IDE)에 아래 권한을 허용해야 한다.

- **시스템 설정 → 개인정보 보호 및 보안 → 손쉬운 사용(Accessibility)**: 터미널 앱 추가
- **시스템 설정 → 개인정보 보호 및 보안 → 카메라**: 터미널 앱 추가

권한을 허용하지 않으면 커서가 움직이지 않거나 미디어 키 이벤트가 무시된다.

### 트러블슈팅: macOS에서 `Check failed: service_ Service is unavailable` 로 죽는 경우

`TensorsToDetectionsCalculator`/`DrishtiMetalHelper` 관련 스택트레이스와 함께 앱이 죽으면, MediaPipe가 macOS에서 GPU(Metal) 델리게이트를 타려다 실패한 것이다. MediaPipe 공식 문서에도 "GPU 지원은 현재 Ubuntu 한정"이라고 명시돼 있어서, macOS/Windows에서는 CPU 델리게이트를 명시적으로 고정해야 한다. `main.py`의 `BaseOptions(..., delegate=BaseOptions.Delegate.CPU)`가 이 문제를 해결한다 (이미 반영되어 있음 — 만약 이전 버전 코드를 갖고 있다면 이 옵션을 추가하면 된다).

## 코드 구조

| 파일 | 설명 |
|---|---|
| `src/main.py` | 카메라 캡처, MediaPipe HandLandmarker(Tasks API) 추론, 모드 상태머신, pynput/pyautogui 제어 |
| `src/gesture_utils.py` | 랜드마크 좌표만으로 손가락 펴짐/구부러짐·제스처를 판별하는 순수 함수 모음 |

## 아키텍처

카메라 입력부터 실제 OS 제어(미디어 키 / 마우스)까지, 모듈 단위 파이프라인은 다음과 같다.

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'fontFamily': 'Apple SD Gothic Neo, Malgun Gothic, sans-serif', 'fontSize': '15px', 'primaryTextColor': '#1a1a1a', 'lineColor': '#555555'}, 'flowchart': {'curve': 'basis', 'htmlLabels': true}}}%%
flowchart LR
    classDef input fill:#EAF2FB,stroke:#3B6EA5,stroke-width:1.2px,color:#12314F,rx:8,ry:8;
    classDef perceive fill:#EAF7EE,stroke:#3E8E5B,stroke-width:1.2px,color:#154329,rx:8,ry:8;
    classDef logic fill:#F3EEFB,stroke:#7C55B8,stroke-width:1.2px,color:#3A2359,rx:8,ry:8;
    classDef state fill:#FDF4E3,stroke:#C4922B,stroke-width:1.2px,color:#5A3E0B,rx:8,ry:8;
    classDef output fill:#FDECEC,stroke:#C24343,stroke-width:1.2px,color:#611E1E,rx:8,ry:8;
    classDef os fill:#F1F1F1,stroke:#5A5A5A,stroke-width:1.2px,color:#2B2B2B,rx:8,ry:8;

    CAM(["📷 웹캠 카메라"]):::input

    subgraph P[" 🎞️  Perception  ·  main.py "]
        direction TB
        CV["🖼️ OpenCV<br/>VideoCapture · BGR→RGB"]:::perceive
        MP["🖐️ MediaPipe HandLandmarker<br/>Tasks API · CPU delegate<br/>21-pt 손 랜드마크"]:::perceive
        CV --> MP
    end

    subgraph L[" 📐  Gesture Logic  ·  gesture_utils.py "]
        direction TB
        FS["🦴 finger_states()<br/>손가락별 폄/굽힘 판정"]:::logic
        CLASSIFY["🔎 제스처 분류<br/>is_fist · is_v_sign<br/>index_only_direction · pinch_ratio"]:::logic
        FS --> CLASSIFY
    end

    subgraph S[" 🔀  State Machine  ·  GestureMediaController "]
        direction TB
        MODE{{"모드 상태<br/>MEDIA ⇄ POINTER"}}:::state
        COOLDOWN["⏱️ 쿨다운 체크<br/>GESTURE_COOLDOWN_SEC"]:::state
        EMA["📉 One Euro Filter 스무딩<br/>ONE_EURO_MIN_CUTOFF · ONE_EURO_BETA"]:::state
        MODE -->|MEDIA| COOLDOWN
        MODE -->|POINTER| EMA
    end

    subgraph O[" 🎛️  Output Control "]
        direction TB
        PYNPUT["⌨️ pynput<br/>media_play_pause<br/>volume_up / volume_down"]:::output
        PYAUTOGUI["🖱️ pyautogui<br/>moveTo() · click()"]:::output
    end

    subgraph OS_[" 💻  운영체제 "]
        direction TB
        MEDIA_APP["🔊 미디어 앱 / 시스템 볼륨"]:::os
        CURSOR["🖱️ 시스템 마우스 커서"]:::os
    end

    CAM --> P --> L --> S
    COOLDOWN --> PYNPUT --> MEDIA_APP
    EMA --> PYAUTOGUI --> CURSOR
```

핵심은 **인식(MediaPipe)과 판별 로직(gesture_utils.py)이 완전히 분리**돼 있다는 점이다. 좌표 기반 규칙만 담당하는 `gesture_utils.py`는 MediaPipe 랜드마크 포맷만 지키면 카메라 종류·해상도가 바뀌어도 그대로 재사용할 수 있다.

## 동작 플로우 (프레임 단위)

`main.py`의 메인 루프가 매 프레임마다 어떤 순서로 판단을 내리는지를 세 단계로 나눠서 정리했다 — 전체 개요(A), 그 안에서 분기되는 MEDIA 모드 상세(B), POINTER 모드 상세(C).

### A. 전체 루프 개요

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'primaryColor': '#ffffff', 'primaryBorderColor': '#000000', 'primaryTextColor': '#000000', 'lineColor': '#000000', 'edgeLabelBackground':'#ffffff'}, 'flowchart': {'curve': 'linear'}}}%%
flowchart TD
    classDef proc fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000;
    classDef dec fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000;
    classDef term fill:#000000,stroke:#000000,stroke-width:1.4px,color:#ffffff;
    classDef ref fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000,stroke-dasharray: 4 2;

    START(["시작"]):::term
    READ["① 프레임 읽기<br/>cap.read()"]:::proc
    FLIP["② 좌우 반전 (셀피뷰)"]:::proc
    CVT["③ BGR → RGB 변환"]:::proc
    DETECT["④ HandLandmarker 추론<br/>detect_for_video()"]:::proc
    HAND{"⑤ 손이 검출됐는가"}:::dec
    NOHAND["was_pinching = False"]:::proc
    STATES["⑥ finger_states() 계산"]:::proc
    VSIGN{"⑦ V사인이며<br/>쿨다운이 끝났는가"}:::dec
    TOGGLE["⑧ 모드 전환<br/>MEDIA ⇄ POINTER"]:::proc
    MODE{"⑨ 현재 모드는"}:::dec
    MEDIAREF["⑩A MEDIA 로직 실행<br/>(상세 · 플로우 B)"]:::ref
    POINTERREF["⑩B POINTER 로직 실행<br/>(상세 · 플로우 C)"]:::ref
    SHOW["⑪ 랜드마크 · 모드 오버레이<br/>cv2.imshow()"]:::proc
    QUIT{"⑫ 'q' 키 입력됐는가"}:::dec
    END(["종료"]):::term

    START --> READ --> FLIP --> CVT --> DETECT --> HAND
    HAND -- 아니오 --> NOHAND --> SHOW
    HAND -- 예 --> STATES --> VSIGN
    VSIGN -- 예 --> TOGGLE --> SHOW
    VSIGN -- 아니오 --> MODE
    MODE -- MEDIA --> MEDIAREF --> SHOW
    MODE -- POINTER --> POINTERREF --> SHOW
    SHOW --> QUIT
    QUIT -- 아니오 --> READ
    QUIT -- 예 --> END
```

V사인 모드 전환(⑦)을 MEDIA/POINTER 분기(⑨)보다 먼저 체크하는 이유는, 모드 전환 제스처가 항상 최우선권을 가져야 손이 걸쳐 있는 애매한 순간에도 원하는 모드로 정확히 넘어가기 때문이다.

### B. MEDIA 모드 상세

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'primaryColor': '#ffffff', 'primaryBorderColor': '#000000', 'primaryTextColor': '#000000', 'lineColor': '#000000', 'edgeLabelBackground':'#ffffff'}, 'flowchart': {'curve': 'linear'}}}%%
flowchart TD
    classDef proc fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000;
    classDef dec fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000;
    classDef term fill:#000000,stroke:#000000,stroke-width:1.4px,color:#ffffff;
    classDef act fill:#f2f2f2,stroke:#000000,stroke-width:1.4px,color:#000000;

    IN(["플로우 B 진입<br/>(모드 = MEDIA, 쿨다운 종료)"]):::term
    FIST{"① 주먹인가<br/>(4손가락 모두 굽힘)"}:::dec
    PLAYPAUSE["② media_play_pause 전송<br/>last_action_time 갱신"]:::act
    DIR{"③ 검지만 펴져 있고<br/>어느 방향을 가리키는가"}:::dec
    VOLUP["④ media_volume_up 전송"]:::act
    VOLDOWN["④ media_volume_down 전송"]:::act
    NONE["동작 없음<br/>(판정 불가 / 다른 손 모양)"]:::proc
    OUT(["플로우 A로 복귀<br/>화면 표시 단계"]):::term

    IN --> FIST
    FIST -- 예 --> PLAYPAUSE --> OUT
    FIST -- 아니오 --> DIR
    DIR -- 위 --> VOLUP --> OUT
    DIR -- 아래 --> VOLDOWN --> OUT
    DIR -- 판정불가 --> NONE --> OUT
```

### C. POINTER 모드 상세

```mermaid
%%{init: {'theme': 'base', 'themeVariables': {'background': '#ffffff', 'primaryColor': '#ffffff', 'primaryBorderColor': '#000000', 'primaryTextColor': '#000000', 'lineColor': '#000000', 'edgeLabelBackground':'#ffffff'}, 'flowchart': {'curve': 'linear'}}}%%
flowchart TD
    classDef proc fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000;
    classDef dec fill:#ffffff,stroke:#000000,stroke-width:1.4px,color:#000000;
    classDef term fill:#000000,stroke:#000000,stroke-width:1.4px,color:#ffffff;
    classDef act fill:#f2f2f2,stroke:#000000,stroke-width:1.4px,color:#000000;

    IN(["플로우 C 진입<br/>(모드 = POINTER)"]):::term
    TIP["① 검지 끝(INDEX_TIP) 좌표 추출"]:::proc
    EMA["② One Euro Filter 스무딩 적용<br/>(x, y 각각 적응형 필터링)"]:::proc
    CLAMP["③ 활성 영역 기준 클램프<br/>ACTIVE_REGION_MARGIN"]:::proc
    MAP["④ 화면 좌표로 매핑"]:::proc
    MOVE["⑤ pyautogui.moveTo() 호출"]:::act
    RATIO["⑥ pinch_ratio() 계산<br/>엄지-검지(좌클릭) / 엄지-중지(우클릭)"]:::proc
    ISPINCH{"⑦ 둘 중 하나라도<br/>ratio < PINCH_THRESHOLD 인가"}:::dec
    EDGE{"⑧ 직전 프레임엔<br/>비핀치 상태였고<br/>클릭 쿨다운도 끝났는가"}:::dec
    CLICK["⑨ pyautogui.click()<br/>(좌/우 버튼 구분) · 각 last_click_time 갱신"]:::act
    UPDATE["was_pinching / was_right_pinching 갱신"]:::proc
    OUT(["플로우 A로 복귀<br/>화면 표시 단계"]):::term

    IN --> TIP --> EMA --> CLAMP --> MAP --> MOVE --> RATIO --> ISPINCH
    ISPINCH -- 예 --> EDGE
    EDGE -- 예 --> CLICK --> UPDATE --> OUT
    EDGE -- 아니오 --> UPDATE
    ISPINCH -- 아니오 --> UPDATE --> OUT
```

핀치를 "누르고 있는 매 프레임"이 아니라 "붙는 순간(⑧)"에만 클릭 1회로 잡는 이유는, 그렇지 않으면 손을 붙이고 있는 동안 초당 수십 번씩 클릭이 발사되기 때문이다. 좌클릭(엄지+검지)과 우클릭(엄지+중지)은 각각 독립적인 상태(`was_pinching`/`was_right_pinching`)와 쿨다운으로 판정한다.

## 튜닝 포인트 (README 상단 요약)

`main.py` 상단 상수들은 카메라 화질·조명·손 크기에 따라 조정이 필요할 수 있다.

- `GESTURE_COOLDOWN_SEC` — 제스처 중복 인식 방지 쿨다운 (v1의 디바운싱과 동일한 목적)
- `PINCH_THRESHOLD` — 좌/우클릭으로 인식할 손가락 끝 거리 기준 (손 크기로 정규화된 비율)
- `ONE_EURO_MIN_CUTOFF` / `ONE_EURO_BETA` — 커서 스무딩(One Euro Filter) 계수. 저속 구간 부드러움 vs 고속 구간 반응성 트레이드오프
- `ACTIVE_REGION_MARGIN` — 카메라 프레임 중 커서 매핑에 사용할 활성 영역 비율 (클수록 손을 조금만 움직여도 커서가 크게 이동 = 감도↑)

## 향후 개선 방향

- **거리 기반 가변 포인터 감도**: 지금은 감도가 고정값이라, 목표까지 멀리 이동할 땐 빠르게 움직이고 목표 근처에서 클릭하려고 멈출 땐 미세 조정이 되는 두 요구를 동시에 만족하기 어렵다. 손 이동 속도(또는 목표까지 거리)에 따라 감도를 동적으로 낮추는 로직/제스처 추가 필요
- 핀치를 누른 상태를 유지해 드래그(mouseDown/mouseUp)까지 지원
- 손의 움직임 벡터를 분석하는 동적 제스처 인식 (v1 결론 슬라이드에서 제안했던 방향)

## Dataset (v1)

- 공개 데이터셋: [Roboflow Universe — hand_gesture](https://universe.roboflow.com/jhada/hand_gesture-5kfvg)
- 클래스: `pause`, `play`, `volume_down`, `volume_up`

## 참고

v1(YOLOv11n)의 원본 소스 코드는 보관 기간 만료로 유실되어 이 저장소에는 v1 발표 자료와 데이터셋 스크린샷만 남아 있다 (`docs/` 참고). v2는 v1의 기능·설계 의도를 유지하며 새로 작성한 코드다.
