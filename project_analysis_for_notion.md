# 🐟 수산물 자동 계측 및 사물 비례 데이터 마이닝 시스템 분석 보고서

이 보고서는 수조 및 야외 자 환경에서 촬영된 수산물의 체장을 비례식과 YOLOv8-Pose AI 모델을 통해 고정밀로 자동 계측하고, 사물(명함, A4 용지 등)의 상대 비율 데이터셋을 구축하여 학습용 마이닝 파이프라인과 3D 호모그래피 공간 인지 엔진을 개발한 풀스택 웹 애플리케이션에 대한 세부 분석 자료입니다. 

본 문서는 **노션(Notion)에 정리 및 보존할 목적으로 작성**되었습니다.

---

## 📌 1. 프로젝트 개요 및 목표

### 1.1 추진 배경
* **기존 방식의 문제점**: 전통적인 어류 계측은 수조에서 어류를 물 밖으로 꺼내 실측용 눈금 자 위에 올려 수동으로 측정하는 방식이었습니다. 이는 어류에게 극심한 스트레스를 주어 상처를 남기거나 폐사율을 높였으며, 측정 작업자의 피로도 증가와 긴 계측 시간 등의 문제를 야기했습니다.
* **해결 방안**: 스마트폰 또는 고정 수조 카메라로 촬영한 이미지 한 장만으로 물고기를 꺼내지 않고 길이를 식별하는 비전 AI 시스템을 구축합니다.

### 1.2 최종 목표
1. **정밀 자동 계측**: YOLOv8-Pose 기반 7점식 AI 모델을 활용하여 객체의 구부러진 척추 라인을 따라 실제 길이를 유클리드 누적 합산하여 오차범위 `±1mm` 이내로 측정합니다.
2. **다중 스케일링 대응**: 대조군(눈금자, 체커보드, 명함, A4 용지)의 유무와 상관없이 동적 물리 축척 매핑 및 딥러닝 기반 생물학적 비율 역산을 통해 실제 치수(cm/mm)를 동적으로 추정합니다.
3. **사용자 참여형 보정 루프(Human-in-the-Loop)**: 웹 대시보드에서 마우스 드래그를 통해 꼭짓점 좌표를 보정하고, 이를 데이터베이스(Supabase & SQLite) 및 로컬 CSV에 실시간 동기화하여 고품질의 재학습 데이터셋을 자동 마이닝하는 피드백 루프를 구축합니다.

---

## 🏗️ 2. 시스템 아키텍처 및 디렉토리 구조

본 프로젝트는 불필요한 구버전 스크립트를 `project_garbage/`로 격리하여 깔끔한 디렉토리 구조를 유지하고 있습니다.

### 2.1 디렉토리 구성
```text
c:/projects/fish-length-detector/
├── backend/                        # 비동기 FastAPI 웹 백엔드 모듈
│   ├── database.py                 # SQLite 자동 기동 및 Supabase PostgreSQL 연결/폴백 이중화
│   ├── scale_calculator.py         # 사진별 동적 축척 계산, 체커보드 자동 감지, 생물학적 크기 회귀 모델 탑재
│   ├── model_pipeline.py           # YOLOv8-Pose 및 GrabCut 누끼, PCA 수평정렬, Fallback 추론 파이프라인
│   └── main.py                     # FastAPI 라우터 서빙, REST API 정의, 정적 파일 마운트
├── frontend/                       # Vanilla HTML5/JS 정적 웹 자산
│   ├── index.html                  # 화사한 화이트 글래스모피즘 테마 대시보드 마크업
│   ├── style.css                   # 미려한 네온 시각 효과 및 반응형 CSS
│   └── app.js                      # HTML5 Canvas 100% 자석 매핑, 드래그 실시간 SSOT 역산 제어
├── docs/                           # 정돈된 한글 개발/기획 명세 문서 보관소
├── scripts/                        # 3D 입체 원근 데이터셋 증강 및 데이터셋 추출 유틸리티
│   ├── augment_dataset.py          # 3차원 투영 회전/배치 최적화 데이터셋 증강 엔진
│   └── export_supabase_to_yolo.py  # Supabase 적재 데이터를 YOLOv8-Pose 학습셋으로 마이닝/ZIP 압축
├── dataset/                        # 이미지 및 라벨 저장소
├── fish_logs.db                    # 로컬 SQLite DB 파일 (Supabase 오프라인 시 자동 폴백)
├── Dockerfile                      # Hugging Face Spaces 배포용 컨테이너 명세서
├── requirements.txt                # CPU 버전 PyTorch 및 FastAPI 종속성 목록
└── train_colab.ipynb               # 코랩 전용 원클릭 훈련용 주피터 노트북
```

### 2.2 종단간(End-to-End) 데이터 흐름
```mermaid
flowchart TD
    User([사용자]) -->|1. 이미지 파일 업로드| WebFront[HTML5 / Vanilla JS Frontend]
    WebFront -->|2. POST /api/v1/measure| FastAPI[FastAPI Web Server Engine]
    
    subgraph Backend[FastAPI Backend Process]
        FastAPI -->|3. run_inference| AI[model_pipeline.py]
        AI -->|3-1. YOLOv8-Pose| YOLO[doldom_pose_v2.pt 7점식 추론]
        AI -->|3-2. 폴백 기동| OpenCV[OpenCV Contour / PCA 분석 기하 뼈대 검출]
        
        YOLO -->|4. 정규화 좌표 전송| Scale[scale_calculator.py]
        OpenCV -->|4. 폴백 좌표 전송| Scale
        
        Scale -->|3-3. get_pixel_to_cm_ratio| Ratio[동적 축척 매핑 및 생물학적 회귀 추정]
        Ratio -->|체장/체고 실측 수치 계산| Out[정규화 좌표 & 초기 계측 cm 데이터 패키징]
    end
    
    Out -->|4. 비동기 JSON 반환| WebFront
    
    subgraph Frontend[Interactive Canvas System]
        WebFront -->|5. 100% 자석 매핑| Canvas[캔버스 크기 대비 노드 오버레이]
        Canvas -->|6. 마우스 드래그 보정| Drag[원본 해상도 기준 실시간 역산 cm 렌더링]
        Drag -->|스펙 창 & 하단 로그 대기 행| Sync[실시간 SSOT 연동 리렌더링]
    end
    
    Sync -->|7. [최종 계측 기록 DB 저장] 클릭| SaveDB[POST /api/v1/logs]
    SaveDB -->|8. ORM 영구 이력 기록| SQLite[(Supabase PostgreSQL / SQLite)]
```

---

## ⚙️ 3. 핵심 기술 및 기능 구현 상세

### 3.1 7점식 정밀 포즈 계측 모델 (`doldom_pose_v2.pt`)
기존 4점식 직선거리 측정 방식은 물고기가 구부러져 있을 때의 휘어짐(Spine Line) 왜곡을 계산하지 못했습니다. 이를 극복하고자 척추 곡선을 나누어 연산하는 **7점식 시스템**을 구축했습니다.
* **키포인트 정의**:
  * `0`: Snout (입끝)
  * `1`: Eye (눈)
  * `2`: Gill (아가미 상부/등 시작)
  * `3`: Tail_Root (꼬리 관절)
  * `4`: Tail_Tip (꼬리 끝)
  * `5`: Dorsal (등지느러미 수직 최상단)
  * `6`: Ventral (배 최하단)
* **체장(Length) 계산 공식 (Segment Summation)**:
  휘어짐이 있는 객체에 대응하기 위해, 절점별 유클리드 거리를 구간별로 합산합니다.
  $$\text{Length}_{\text{px}} = \sum_{i=0}^{3} \sqrt{(X_{i+1} - X_i)^2 + (Y_{i+1} - Y_i)^2}$$
  $$\text{Length}_{\text{cm}} = \text{Length}_{\text{px}} \times \text{Ratio}_{\text{cm/px}}$$
* **체고(Height) 계산 공식**:
  등끝(5번)과 배끝(6번)의 직선 유클리드 거리로 구합니다.
  $$\text{Height}_{\text{cm}} = \sqrt{(X_6 - X_5)^2 + (Y_6 - Y_5)^2} \times \text{Ratio}_{\text{cm/px}}$$

### 3.2 하이브리드 비전 처리 및 전처리 파이프라인
YOLOv8-Pose에 바로 입력할 때 야외 햇빛, 반사광, 바닥의 쟁반 무늬 등으로 인한 오차를 원천 차단하기 위해 3단계 정규화 전처리를 수행합니다.
1. **Adaptive CLAHE**: 조도 편차가 심한 양식 현장 이미지를 위해 LAB 색상 영역의 L(휘도) 채널에 제한적 대비 적응 히스토그램 이진화를 적용해 물고기의 배경과 명암 경계를 극대화합니다.
2. **OpenCV GrabCut 전경 분리**: YOLO가 탐지한 바운딩 박스(Bbox) 영역을 타이트하게 연동하여 GrabCut 알고리즘을 3회 고속 순환시킵니다. CPU 과부하를 막기 위해 **가로 800px로 다운스케일하여 마스크를 추출한 뒤 원래 해상도로 복원**하는 기법을 사용합니다.
3. **PCA(주성분 분석) 수평 정렬**: 분리된 세그멘테이션 마스크 외곽선에 주성분 분석(PCA)을 수행해 물고기의 머리-꼬리 주요 축을 계산하고, 이미지를 수평 0도로 강제 회전시켜 YOLO 모델의 입력 자세를 표준화합니다.

### 3.3 다이내믹 물리 축척(Scale) 매핑 엔진
이 시스템은 대조 물체가 다양하거나 없을 때를 대비하여 총 6단계의 계층 구조로 픽셀당 cm 비율을 구합니다.

| 단계 | 방식 | 상세 연산 로직 |
| :--- | :--- | :--- |
| **1순위** | **DB 유사성 매칭 (Procrustes)** | 현재 예측된 7개 꼭짓점을 DB 내 저장된 기존 로그와 비교. Centroid 평행이동 후 **Kabsch 회전 알고리즘**을 통해 구조적 유사거리 < 0.08인 최신 객체의 보정값(Scale)을 상속. |
| **2순위** | **사용자 수동 지정 스케일** | 프론트엔드 UI에서 사용자가 수동 캘리브레이션한 비율 적용. |
| **3순위** | **체커보드 자동 인식** | 이미지 내에 노출된 격자(Checkerboard) 패턴을 `cv2.findChessboardCorners`로 자동 탐색하여 픽셀당 cm 도출. |
| **4순위** | **명함/A4 실시간 스케일러** | YOLOv8-Pose가 명함(9x5cm) 혹은 A4 용지(29.7x21cm)를 실시간 감지하여 2D 유클리드 가로 폭 비율로 동적 스케일링. |
| **5순위** | **생물학적 비율 회귀 모델** | 대조군이 전혀 없을 때 활성화. 7개 키포인트의 상대적 거리 비율로부터 거리 무관 10차원 벡터를 추출해 **PyTorch MLP 회귀 신경망 (`fish_size_regressor.pth`)**을 통과시켜 실제 체장/체고 역산. |
| **6순위** | **기본 환경 파일명 분기** | 파일명 키워드를 식별하여 완도 야외 자 패드(`54.5/1280.0` cm/px)와 고정 수조(`47.0/2704.0` cm/px) 비율로 폴백 적용. |

* **유생 배율 연산 가드**: 파일명에 `larva, micro, slide` 등의 키워드가 포함될 경우 **현미경 멀티 스케일 테이블**(40x: 0.00125 mm/px, 20x: 0.0025 mm/px 등)을 적용해 mm 단위로 정합 계측합니다.

### 3.4 1차 방어막: Contour & PCA Fallback
* CPU 전용 환경이거나 PyTorch 가중치가 분실되는 최악의 서버 런타임 오류 환경을 막기 위해 **자율 시뮬레이션 모드(Simulation Mode)**를 제공합니다.
* AI 추론 실패 시 OpenCV Contour 오츠(Otsu) 이진화로 가장 큰 외곽선을 분리한 뒤, **Spine Path Walking(척추선 도보 추적) 알고리즘**을 기동합니다.
* Distance Transform(거리 변환) 맵 상에서 주축에 수직인 방향으로 두께 중심점을 연속 검색하여, 유효한 7대 키포인트 좌표를 자율적으로 생성하고 크래시(Crash)를 원천 방어합니다.

### 3.5 프론트엔드 캔버스 및 양방향 데이터 싱크 (SSOT)
* **자석 매핑 (Magnet-like Overlay)**: 원본 해상도와 상관없이 브라우저 반응형 크기에 맞게 캔버스에 꼭짓점 노드를 정규화 매핑합니다.
* **실시간 온더플라이(On-the-fly) 역산**: 마우스로 7개 노드 중 하나를 드래그하는 즉시, JavaScript 단에서 원본 해상도 기준으로 좌표를 역산한 후 동적 물리 비례를 대입해 실측 cm를 소수점 둘째 자리까지 실시간 계산합니다.
* **SSOT 동기화**: 수치 변화가 발생하면 화면 우측 대형 정보창과 하단 로그 테이블의 `[저장 대기 중]` 임시 행에 즉각 연동 렌더링되며, 최종 저장 버튼 클릭 시 실제 DB에 인서트되는 순간 정식 행으로 교체됩니다.

---

## 💾 4. 데이터베이스 및 ORM 스키마 설계

로컬 단독 환경 및 오프라인 상태에서도 중단되지 않도록 **Supabase 클라우드 PostgreSQL**과 **로컬 SQLite**를 유기적으로 전환(이중화)하는 구조를 구현했습니다.

### 4.1 연결 및 자동 폴백 (DB Switch Guard)
* 서버 기동(`startup`) 시 3초 타임아웃을 설정해 Supabase PostgreSQL 연결 테스트를 수행합니다.
* 클라우드 접속 실패 시 즉시 로컬 `fish_logs.db` 파일로 자동 우회 기동하여 서비스 가용성을 100% 확보합니다.

### 4.2 데이터 모델
1. **`MeasurementLog` (물고기 계측 영구 기록)**
   * `image_name` (String): 측정 파일명
   * `growth_stage` (String): 발달 단계 ('Larva' 유생 / 'Juvenile' 치어)
   * `predicted_length_mm` (Float): 확정된 체장 (mm 단위로 환산 보존)
   * `predicted_height_mm` (Float): 확정된 체고 (mm 단위로 환산 보존)
   * `confidence` (Float): AI 추론 신뢰도
   * `camera_make/model` (String): 촬영 기종 정보 (Outdoor/Aquaculture 분기)
   * `pixel_scale_mm_px` (Float): 실시간 적용된 픽셀당 mm 축척
   * `keypoints_json` (Text): 수동 드래그로 보정 완료된 7대 원본 픽셀 좌표 (JSON 백업)
   * `created_at` (DateTime): 적재 시각

2. **`MeasuredSample` (사물 비례 데이터 마이닝)**
   * `image_name` (String): 업로드된 기준 사물 파일명
   * `object_name` (String): 검출/입력된 사물 명칭 (키보드, 노트 등)
   * `ruler_type` (String): 기준물 형태 ('Business_Card' 명함 / 'A4_Paper' A4지)
   * `card_pixel_dims` (Text): 기준 사물의 픽셀 가로/세로 규격
   * `object_pixel_dims` (Text): 타겟 사물의 픽셀 가로/세로 규격
   * `relative_ratio` (Text): 기준물 대비 타겟 사물의 가로/세로 상대 비율 ($W_{\text{obj}} / W_{\text{ref}}$)
   * `final_cm_dims` (Text): 역산 완료된 사물의 최종 실측 cm

---

## 🔄 5. 3D 호모그래피 증강 및 피드백 루프 (Active Learning)

수동 보정 데이터를 기반으로 AI 모델을 지속 발전시키기 위해 구축한 **데이터 마이닝 및 3D 그래픽 피드백 루프** 구조입니다.

### 5.1 3D 호모그래피 입체 공간 회전 및 투영
양식 현장에서 비스듬하게 촬영(사선 기울임)되어 발생하는 원근 왜곡을 사실적으로 증강하기 위해 3D 기하 변환 행렬을 파이프라인화했습니다.

1. **3차원 합성 회전 행렬 ($R = R_z \cdot R_y \cdot R_x$)**:
   $$\text{Pitch (상하 기울임)}: R_x(\theta_x) = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\theta_x & -\sin\theta_x \\ 0 & \sin\theta_x & \cos\theta_x \end{bmatrix}$$
   $$\text{Yaw (사선 기울임)}: R_y(\theta_y) = \begin{bmatrix} \cos\theta_y & 0 & \sin\theta_y \\ 0 & 1 & 0 \\ -\sin\theta_y & 0 & \cos\theta_y \end{bmatrix}$$
   $$\text{Roll (평면 회전)}: R_z(\theta_z) = \begin{bmatrix} \cos\theta_z & -\sin\theta_z & 0 \\ \sin\theta_z & \cos\theta_z & 0 \\ 0 & 0 & 1 \end{bmatrix}$$
2. **핀홀 카메라 원근 투영 (Perspective Projection)**:
   가상 3D 공간상의 회전점 $P_{\text{rot}} = R \cdot [x - c_x, y - c_y, 0]^T$을 초점거리 $f = \sqrt{w^2 + h^2}$ 기준으로 비대칭 왜곡 투사합니다.
   $$X' = \text{Scale} \cdot f \cdot \frac{X_{\text{rot}}}{f + Z_{\text{rot}}} + c_x,\quad Y' = \text{Scale} \cdot f \cdot \frac{Y_{\text{rot}}}{f + Z_{\text{rot}}} + c_y$$
   이 수식에 의해 카메라와 가까운 면은 확대되고 멀어지는 면은 비대칭 수축하여, 실제 공간 왜곡 데이터 1,500장을 자율 생성합니다.

### 5.2 OOM 방어 및 Windows 한글 인코딩 솔루션 (`scripts/augment_dataset.py`)
* **메모리 최적화**: 4K급 고해상도 이미지 변환 시 발생하는 OOM을 막기 위해 가상 변환 버퍼를 `del M`, `del warped_img`로 즉시 소거하고, 파이썬 가비지 컬렉터(`gc.collect()`)를 매 루프마다 수동 호출해 메모리를 1.2GB 미만의 상수로 제어했습니다.
* **한글 경로 우회**: Windows 환경의 한글 파일 경로 디코딩 버그를 막기 위해 파일 바이너리를 넘파이 배열로 읽어 우회 디코딩을 적용했습니다.
  ```python
  orig_img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
  ```

### 5.3 데이터셋 익스포트 및 미세조정(Fine-Tuning) 순환
1. **마이닝 스크립트 실행**:
   `scripts/export_supabase_to_yolo.py`를 실행하여 Supabase의 정답 보정 좌표와 로컬 이미지 캐시(`uploads/`)를 1대1 매칭하고, 정규화된 YOLO 포맷 라벨 파일로 패키징하여 `supabase_dataset_incremental.zip`을 생성합니다.
2. **전이 학습(Transfer Learning)**:
   구글 코랩 환경에서 기존 학습 가중치(`doldom_pose_v2.pt`)를 백본 삼아 증분 데이터셋에 대해 약 20~30 에폭의 짧은 에포크 미세조정(Fine-tuning)을 수행해, 현장의 특수 예외 상황 및 기형 체형에 대한 식별력을 수렴시킵니다.

---

## 🚀 6. 배포 및 구동 가이드

### 6.1 Docker 기반 컨테이너 배포
서버의 CUDA 드라이버 종속성 문제를 차단하고 어디서나 균일하게 경량 기동하기 위해 **CPU 전용 PyTorch** 버전을 탑재한 Docker 환경으로 배포가 구성되었습니다.

* **Dockerfile 명세**:
  ```dockerfile
  FROM python:3.11-slim
  
  WORKDIR /app
  
  # OpenCV 및 시스템 패키지 설치
  RUN apt-get update && apt-get install -y \
      libgl1 \
      libglib2.0-0 \
      && rm -rf /var/lib/apt/lists/*
  
  COPY requirements.txt .
  RUN pip install --no-cache-dir -r requirements.txt
  
  COPY . .
  
  # Hugging Face Spaces 기본 포트 7860 설정
  CMD ["python", "-m", "uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "7860"]
  ```

* **Hugging Face Spaces 배포**:
  * Hugging Face Spaces의 Docker SDK 환경에 이 코드를 푸시하면 내부에서 포트 `7860`으로 빌드 및 자동 퍼블리싱이 진행되어 별도의 클라우드 서버 비용 없이 상시 구동할 수 있습니다.

### 6.2 로컬 개발 모드 구동 방법
개발 및 테스트 진행 시 로컬 환경에서 구동하는 순서입니다.

1. **가상환경 활성화 및 종속성 설치**:
   ```powershell
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **환경 변수 구성 (`.env`)**:
   프로젝트 루트에 `.env` 파일을 생성하고 Supabase 연결용 URL을 입력합니다.
   ```text
   DATABASE_URL=postgresql://postgres.yourdburl:password@aws-0-ap-northeast-2.pooler.supabase.com:5432/postgres
   ```
3. **FastAPI 서버 구동**:
   ```powershell
   python -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000
   ```
4. **접속**:
   브라우저에서 `http://127.0.0.1:8000/` 또는 `http://localhost:8000/`으로 이동하면 대시보드 UI 화면이 로드됩니다.

---

## 📊 7. 설계 트레이드오프 및 현실성 분석 요약

초기 기획과 실제 비전 구현 간의 격차(Gap) 및 기술적 의사결정 기록입니다.

| 초기 가정 기획 | 실제 기술적 한계 | 도입된 실제 설계 (Trade-off) |
| :--- | :--- | :--- |
| **Depth Anything V2 활용**<br>3D 깊이 지도를 구해 스마트폰 EXIF 화각 연산과 연동하여 스케일 측정. | 3D 깊이 AI 모델의 광원 대비 노이즈, 크롭된 사진의 EXIF 유실 등으로 실측 오차가 30% 이상 날뛰는 유령 스케일 버그 발생. | **하이브리드 축척 매핑 엔진 도입**<br>안정적인 파일명/메타데이터 분기, 체커보드/명함 감지 및 생물학적 비율 PyTorch MLP 회귀 추론을 결합하여 오차 극소화. |
| **분석 즉시 DB 자동 적재**<br>업로드되어 AI가 최초 분석한 좌표와 수치를 테이블에 곧바로 인서트. | 초동 예측 좌표의 미세 불완전함이 수입되어 데이터베이스가 오염되는 현상(Dirty Data) 발생. | **최종 보정본 DB 저장 파이프라인**<br>초동 API는 순수 JSON 서빙만 수행하고, 프론트에서 인간이 최종 보정한 좌표만 DB 및 CSV에 안전하게 영구 적재. |
| **PostgreSQL 고정 사용**<br>클라우드 서버에 PostgreSQL 인프라를 강제 종속화. | 야외 단말기 및 오프라인 선상 구동 시 서버 접속 지연으로 전체 비동기 부팅이 크래시되는 리스크. | **데이터베이스 스위치 가드**<br>우선적으로 Supabase PostgreSQL을 접속하되 실패 시 경량 SQLite 파일 DB로 무중단 우회 기동. |
| **대용량 이미지 단순 루프 증강**<br>4K 원본 데이터당 300장씩 가볍게 2D OpenCV 투영 기동. | 4K 이미지 메모리 독점으로 100장 이상 루프 도중 Out Of Memory(OOM) 강제 종료 발생. | **배치식 수동 가비지 컬렉터 회수**<br>루프 종료 시 `del` 강제 변수 삭제 및 `gc.collect()` 수동 기동을 연동하여 상시 1.2GB로 점유율 관리. |
