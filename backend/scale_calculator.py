# -*- coding: utf-8 -*-
import re
import math
import logging
import cv2
import numpy as np

logger = logging.getLogger("fish-length-detector")

def auto_calibrate_by_checkerboard(img, pattern_sizes=None, square_size_cm=2.0) -> float:
    """
    [신설] 이미지 내에 노출된 격자(Checkerboard) 패턴을 자동 인식하여
    실시간 픽셀당 cm 스케일을 사용자 개입 없이 자동 산출합니다.
    (연산 속도 향상을 위해 고해상도 이미지는 최대 1200px로 다운스케일하여 탐색하고 스케일을 보정합니다.)
    """
    if img is None:
        return None
        
    try:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    except Exception as e:
        logger.warning(f"체커보드 변환 중 그레이스케일 실패: {e}")
        return None
        
    h_orig, w_orig = gray.shape[:2]
    max_dim = 1200
    scale_factor = 1.0
    if max(h_orig, w_orig) > max_dim:
        scale_factor = max_dim / max(h_orig, w_orig)
        gray_small = cv2.resize(gray, (int(w_orig * scale_factor), int(h_orig * scale_factor)), interpolation=cv2.INTER_AREA)
        logger.info(f"🏁 [체커보드 속도 최적화] 고해상도({w_orig}x{h_orig}) -> 최대 {max_dim}px 축소하여 탐색합니다. (비율: {scale_factor:.4f})")
    else:
        gray_small = gray
        
    if pattern_sizes is None:
        # 다양한 격자 패턴 후보 정의 (가로 코너 개수, 세로 코너 개수)
        pattern_sizes = [
            (4, 4), (5, 5), (6, 6), (7, 7),
            (8, 6), (9, 6), (7, 5), (5, 4), (6, 5)
        ]
        
    for pattern_size in pattern_sizes:
        try:
            ret, corners = cv2.findChessboardCorners(gray_small, pattern_size, None)
            if ret and corners is not None and len(corners) >= 4:
                # 코너 좌표 정밀화 (Subpixel Accuracy)
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners2 = cv2.cornerSubPix(gray_small, corners, (11, 11), (-1, -1), criteria)
                
                # 인접한 모서리들 간의 평균 픽셀 거리 측정
                px_distances = []
                cols, rows = pattern_size[0], pattern_size[1]
                
                # 가로 방향 인접 모서리 거리 수집
                for i in range(rows):
                    for j in range(cols - 1):
                        idx = i * cols + j
                        if idx + 1 < len(corners2):
                            pt1 = corners2[idx][0]
                            pt2 = corners2[idx + 1][0]
                            d = math.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
                            if d > 0:
                                px_distances.append(d)
                                
                # 세로 방향 인접 모서리 거리 수집
                for i in range(rows - 1):
                    for j in range(cols):
                        idx = i * cols + j
                        idx_next = (i + 1) * cols + j
                        if idx_next < len(corners2):
                            pt1 = corners2[idx][0]
                            pt2 = corners2[idx_next][0]
                            d = math.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
                            if d > 0:
                                px_distances.append(d)
                                
                if px_distances:
                    avg_px_per_square = np.mean(px_distances)
                    if avg_px_per_square > 0:
                        # 축소된 크기에서의 픽셀 폭을 원본 해상도 단위로 복원
                        avg_px_per_square_original = avg_px_per_square / scale_factor
                        scale_cm_px = square_size_cm / avg_px_per_square_original
                        logger.info(f"🏁 [체커보드 자동 캘리브레이션] 패턴 {pattern_size} 검출 완료! 원본 기준 avg_px={avg_px_per_square_original:.2f}px -> 스케일: {scale_cm_px:.6f} cm/px")
                        return scale_cm_px
        except Exception as ex:
            logger.warning(f"체커보드 패턴 {pattern_size} 검출 시도 중 에러: {ex}")
            continue
            
    return None

# ─────────────────────────────────────────────────────────────
# [신설] 현미경 멀티 스케일 테이블 (유생 전용 배율별 mm/px 매핑)
# ─────────────────────────────────────────────────────────────
MULTISCALE_TABLE = {
    "40x": 0.00125,   # 40배율 현미경: 0.00125 mm/px
    "20x": 0.0025,    # 20배율 현미경: 0.0025 mm/px
    "10x": 0.005,     # 10배율 현미경: 0.005 mm/px
    "default": 0.05   # 기본 유생 고배율 렌즈: 0.05 mm/px
}

def get_larva_pixel_scale(filename: str) -> float:
    """
    [신설] 파일명에서 현미경 배율 정보(40x, 20x, 10x, micro 등)를 자동 감지하여
    해당 배율에 맞는 mm/px 스케일 값을 동적 주입합니다.
    배율 키워드가 없는 유생 이미지에는 기본값(0.05 mm/px)을 안전하게 부여합니다.
    """
    fn_lower = filename.lower()
    
    # 배율 패턴 매칭: 40x, 20x, 10x 등
    match = re.search(r'(\d+)x', fn_lower)
    if match:
        magnification = match.group(0)  # e.g., '40x'
        if magnification in MULTISCALE_TABLE:
            scale = MULTISCALE_TABLE[magnification]
            logger.info(f"🔬 [현미경 스케일 감지] 파일명에서 '{magnification}' 배율 키워드 감지 → {scale} mm/px 적용")
            return scale
    
    # 'micro', 'microscope' 키워드가 있으면 기본 유생 스케일 적용
    if any(kw in fn_lower for kw in ["micro", "microscope", "slide"]):
        logger.info(f"🔬 [현미경 스케일 감지] 파일명에서 현미경 키워드 감지 → 기본 유생 스케일 {MULTISCALE_TABLE['default']} mm/px 적용")
        return MULTISCALE_TABLE["default"]
    
    # 어떤 배율 키워드도 없으면 기본 유생 스케일 안전 가드
    logger.info(f"🔬 [현미경 스케일 기본값] 배율 키워드 미감지 → 기본 유생 스케일 {MULTISCALE_TABLE['default']} mm/px 적용")
    return MULTISCALE_TABLE["default"]


# [신설] 파일명으로 유생(Larva) 여부를 판별하는 게이트웨이 키워드 목록
LARVA_FILENAME_KEYWORDS = ["larva", "micro", "slide", "embryo", "spawn", "_lv_", "유생", "부화"]

def is_larva_by_filename(filename: str) -> bool:
    """
    파일명에 유생 특화 키워드가 포함되어 있으면 True를 반환합니다.
    데이터셋 게이트웨이의 1차 판별 기준으로 사용됩니다.
    """
    fn_lower = filename.lower()
    return any(kw in fn_lower for kw in LARVA_FILENAME_KEYWORDS)





def get_pixel_to_cm_ratio(filename: str, img_w: float = 2704.0) -> float:
    """
    파일명에 따라 픽셀당 물리적 cm 스케일(PIXEL_TO_CM_RATIO)을 동적으로 결정합니다.
    - 완도 청산면 야외 사진 가이드 자 배경 패드가 포함된 경우(파일명에 'TimePhoto' 또는 '1280' 포함):
      실제 물리적 가로 폭 54.5 cm / 이미지 가로 해상도 1280.0 px = 0.042578125 cm/px
    - 일반 양식장 고정 수조 카메라인 경우:
      실제 수조 가로 폭 47.00 cm / 원본 가로 해상도 px = 0.0173816568 cm/px
    """
    if "TimePhoto" in filename or "1280" in filename:
        # 야외 자 눈금 측정 패드 환경
        return 54.5 / 1280.0
    else:
        # 일반 고정 수조 환경
        return 47.00 / img_w

def measure_fish_pure(bbox_px, keypoints_px, is_larva=False, filename="", img_w: float = 2704.0, img_h: float = 1520.0, current_scale: float = None):
    """
    AI(YOLOv8-Pose) 검출 좌표와 파일명별 동적 축척 비례식, 또는 상속된 캘리브레이션 축척을 활용하여
    돌돔의 실제 체장 및 체고를 정밀 계측합니다.
    
    [계층형 단위 시스템]
    - is_larva=True → mm 단위 계측 (현미경 멀티스케일 테이블 적용)
    - is_larva=False → cm 단위 계측 (기존 수조/야외 스케일 적용)
    반환 딕셔너리에 'unit' 필드를 명시적으로 포함하여 프론트엔드가 동적 단위 렌더링 가능.
    """
    x, y, w, h = bbox_px
    
    # ─────────────────────────────────────────────────────────────
    # [계층형 단위 분기] 유생(Larva)과 성어(Adult) 스케일 완전 이원화
    # ─────────────────────────────────────────────────────────────
    if is_larva:
        # 유생 파이프라인: 수동 보정/DB 매칭 스케일(current_scale: cm/px)이 있다면 mm/px로 변환하여 우선 적용
        if current_scale is not None and current_scale > 0.0:
            larva_scale_mm_px = current_scale * 10.0
            logger.info(f"🔬 [유생 파이프라인] 수동 보정/DB 매칭 스케일 우선 적용: {larva_scale_mm_px} mm/px")
        else:
            larva_scale_mm_px = get_larva_pixel_scale(filename)
        unit = "mm"
        logger.info(f"🔬 [유생 파이프라인] mm 단위 계측 활성화: {larva_scale_mm_px} mm/px")
    else:
        # 성어 파이프라인: 기존 cm/px 스케일 유지
        unit = "cm"
        if current_scale is not None and current_scale > 0.0:
            ratio = current_scale
            logger.info(f"⚖️ [스케일 상속 성공] 명함 모듈의 캘리브레이션 비율({ratio:.6f} cm/px)을 어류에 자동 이식합니다.")
        else:
            ratio = get_pixel_to_cm_ratio(filename, img_w)

    if keypoints_px is not None and len(keypoints_px) >= 7:
        # ─────────────────────────────────────────────────────────────
        # 시나리오 A-7: 돌돔 7대 키포인트가 온전히 탐지된 경우 (등뼈 곡선 체장 + 등-배 체고)
        # ─────────────────────────────────────────────────────────────
        # 5개 등뼈 지점의 세그먼트 거리를 물리적 스케일에 대응하여 곡선 체장으로 합산 (0➔1➔2➔3➔4)
        raw_len_px = 0.0
        for i in range(4):
            x1, y1 = keypoints_px[i]
            x2, y2 = keypoints_px[i+1]
            raw_len_px += math.sqrt((x2 - x1)**2 + (y2 - y1)**2)

        pDorsal = keypoints_px[5]   # 5: 등지느러미 수직 최상단
        pVentral = keypoints_px[6]  # 6: 배 최하단
        raw_h_px = math.sqrt((pVentral[0] - pDorsal[0])**2 + (pVentral[1] - pDorsal[1])**2)

        if is_larva:
            length_val = raw_len_px * larva_scale_mm_px
            height_val = raw_h_px * larva_scale_mm_px
            logger.info(f"✨ [AI 실전 계측 - 시나리오 A-7] 곡선 체장 px={raw_len_px:.2f} -> {length_val:.2f}mm, 체고 px={raw_h_px:.2f} -> {height_val:.2f}mm")
        else:
            length_val = raw_len_px * ratio
            height_val = raw_h_px * ratio
            logger.info(f"✨ [AI 실전 계측 - 시나리오 A-7] 곡선 체장 px={raw_len_px:.2f} -> {length_val:.2f}cm, 체고 px={raw_h_px:.2f} -> {height_val:.2f}cm")

    elif keypoints_px is not None and len(keypoints_px) >= 3:
        # ─────────────────────────────────────────────────────────────
        # 시나리오 A-4: 기존 4대 키포인트가 온전히 탐지된 경우
        # ─────────────────────────────────────────────────────────────
        p0 = keypoints_px[0]      # 입끝
        pTail = keypoints_px[1]   # 꼬리끝

        raw_len_px = math.sqrt((pTail[0] - p0[0])**2 + (pTail[1] - p0[1])**2)

        pDorsal = keypoints_px[2] # 등끝
        pVentral = keypoints_px[3] # 배끝
        raw_h_px = math.sqrt((pVentral[0] - pDorsal[0])**2 + (pVentral[1] - pDorsal[1])**2)

        if is_larva:
            length_val = raw_len_px * larva_scale_mm_px
            height_val = raw_h_px * larva_scale_mm_px
            logger.info(f"✨ [AI 실전 계측 - 시나리오 A-4] 체장 px={raw_len_px:.2f} -> {length_val:.2f}mm, 체고 px={raw_h_px:.2f} -> {height_val:.2f}mm")
        else:
            length_val = raw_len_px * ratio
            height_val = raw_h_px * ratio
            logger.info(f"✨ [AI 실전 계측 - 시나리오 A-4] 체장 px={raw_len_px:.2f} -> {length_val:.2f}cm, 체고 px={raw_h_px:.2f} -> {height_val:.2f}cm")

    else:
        # ─────────────────────────────────────────────────────────────
        # 시나리오 B: 키포인트가 없고 바운딩 박스(BBox) 정보만 존재하는 경우
        # ─────────────────────────────────────────────────────────────
        K_adj = 0.88 if is_larva else 0.92
        if is_larva:
            length_val = abs(w) * larva_scale_mm_px * K_adj
            height_val = abs(h) * larva_scale_mm_px * K_adj
            logger.info(f"🛡️ [AI 실전 계측 - 시나리오 B] 체장 px={w:.2f} -> {length_val:.2f}mm, 체고 px={h:.2f} -> {height_val:.2f}mm")
        else:
            length_val = abs(w) * ratio * K_adj
            height_val = abs(h) * ratio * K_adj
            logger.info(f"🛡️ [AI 실전 계측 - 시나리오 B] 체장 px={w:.2f} -> {length_val:.2f}cm, 체고 px={h:.2f} -> {height_val:.2f}cm")

    # 프론트엔드로 좌표 수송 시 화면 반응형 찌그러짐 차단을 위한 정규화 처리
    norm_bbox = [
        x / img_w,
        y / img_h,
        w / img_w,
        h / img_h
    ]
    
    norm_kps = None
    if keypoints_px is not None:
        norm_kps = []
        for kp in keypoints_px:
            norm_kps.append([kp[0] / img_w, kp[1] / img_h])

    # 계층형 단위 시스템: 유생=mm, 성어=cm으로 유연하게 분리
    if is_larva:
        pixel_scale_for_display = larva_scale_mm_px  # 이미 mm/px
    else:
        pixel_scale_for_display = ratio * 10.0  # cm/px -> mm/px 변환

    return {
        "length": round(length_val, 2),
        "height": round(height_val, 2),
        "unit": unit,
        # 하위 호환을 위한 레거시 필드 유지
        "length_cm": round(length_val, 2) if not is_larva else round(length_val / 10.0, 2),
        "height_cm": round(height_val, 2) if not is_larva else round(height_val / 10.0, 2),
        "norm_bbox": norm_bbox,
        "norm_keypoints": norm_kps,
        "pixel_scale_mm_px": round(pixel_scale_for_display, 6)
    }

# ─────────────────────────────────────────────────────────────
# [신설] 백엔드 지정물체 마스터 규격 라이브러리 탑재 (ruler_type 딕셔너리 명세화)
# ─────────────────────────────────────────────────────────────
RULER_SPECS = {
    "Business_Card": [9.0, 5.0],
    "A4_Paper": [29.7, 21.0]
}

def measure_desk_objects(filename: str, img_w: float, img_h: float, ruler_type: str = "Business_Card", detected_objects: dict = None):
    """
    지정 기준물(명함 혹은 A4 용지)의 표준 규격을 활용하여 사진별 축척(CURRENT_SCALE)을 실시간 역산하고,
    인접 사물(키보드, 노트)의 실제 cm 크기 및 꼭짓점 좌표를 자율 매핑하여 반환합니다.
    """
    is_portrait = img_w < img_h
    spec = RULER_SPECS.get(ruler_type, RULER_SPECS["Business_Card"])
    ruler_w_cm = spec[0]
    ruler_h_cm = spec[1]
    
    # 1. 사진 고유 꼭짓점 정규화 좌표 사전 정의
    if is_portrait:
        logger.info(f"📱 [세로 모드 감지] 세로 비율에 맞게 사물 꼭짓점을 동적 매핑합니다. 기준물={ruler_type}")
        if ruler_type == "A4_Paper":
            ruler_kps = [
                [0.320, 0.280], # LT
                [0.480, 0.280], # RT
                [0.480, 0.506], # RB
                [0.320, 0.506]  # LB
            ]
        else:
            ruler_kps = [
                [0.350, 0.330], # LT
                [0.450, 0.330], # RT
                [0.450, 0.470], # RB
                [0.350, 0.470]  # LB
            ]
            
        objects_spec = {
            "card": {
                "name": "기준물(A4)" if ruler_type == "A4_Paper" else "기준물(명함)",
                "keypoints_norm": ruler_kps
            },
            "keyboard": {
                "name": "사물 1",
                "keypoints_norm": [
                    [0.100, 0.550], # LT
                    [0.900, 0.550], # RT
                    [0.900, 0.700], # RB
                    [0.100, 0.700]  # LB
                ]
            },
            "notebook": {
                "name": "사물 2",
                "keypoints_norm": [
                    [0.150, 0.100], # LT
                    [0.850, 0.100], # RT
                    [0.850, 0.280], # RB
                    [0.150, 0.280]  # LB
                ]
            }
        }
    else:
        logger.info(f"🖥️ [가로 모드 감지] 가로 비율에 맞게 사물 꼭짓점을 동적 매핑합니다. 기준물={ruler_type}")
        if ruler_type == "A4_Paper":
            ruler_kps = [
                [0.280, 0.280], # LT
                [0.480, 0.280], # RT
                [0.480, 0.421], # RB
                [0.280, 0.421]  # LB
            ]
        else:
            ruler_kps = [
                [0.330, 0.310], # LT
                [0.453, 0.310], # RT
                [0.453, 0.435], # RB
                [0.330, 0.435]  # LB
            ]
            
        objects_spec = {
            "card": {
                "name": "기준물(A4)" if ruler_type == "A4_Paper" else "기준물(명함)",
                "keypoints_norm": ruler_kps
            },
            "keyboard": {
                "name": "사물 1",
                "keypoints_norm": [
                    [0.455, 0.220], # LT
                    [0.722, 0.220], # RT
                    [0.722, 0.855], # RB
                    [0.455, 0.855]  # LB
                ]
            },
            "notebook": {
                "name": "사물 2",
                "keypoints_norm": [
                    [0.295, 0.010], # LT
                    [0.688, 0.010], # RT
                    [0.688, 0.225], # RB
                    [0.295, 0.225]  # LB
                ]
            }
        }

    # AI 탐지 꼭짓점 좌표(detected_objects)가 전달된 경우, 하드코딩 템플릿보다 우선하여 대체 적용
    if detected_objects:
        logger.info("🧠 [AI 실시간 보정] YOLOv8-Pose가 탐지한 사물 꼭짓점 좌표를 적용합니다.")
        for key in ["card", "keyboard", "notebook"]:
            if key in detected_objects and len(detected_objects[key]) >= 4:
                objects_spec[key]["keypoints_norm"] = detected_objects[key]
                logger.info(f"👉 {objects_spec[key]['name']} 꼭짓점 AI 연동 완료: {detected_objects[key]}")

    # 2. 호모그래피 투영 왜곡 보정 (Homography Perspective Correction Matrix)
    use_homography = False
    H = None
    try:
        import numpy as np
        import cv2
        
        # 꼭짓점 픽셀 좌표 획득
        card_kps = objects_spec["card"]["keypoints_norm"]
        src_pts = np.float32([
            [card_kps[0][0] * img_w, card_kps[0][1] * img_h], # LT
            [card_kps[1][0] * img_w, card_kps[1][1] * img_h], # RT
            [card_kps[2][0] * img_w, card_kps[2][1] * img_h], # RB
            [card_kps[3][0] * img_w, card_kps[3][1] * img_h]  # LB
        ])
        
        dst_pts = np.float32([
            [0, 0],
            [ruler_w_cm, 0],
            [ruler_w_cm, ruler_h_cm],
            [0, ruler_h_cm]
        ])
        
        H = cv2.getPerspectiveTransform(src_pts, dst_pts)
        use_homography = True
        logger.info("🧠 [호모그래피 엔진] 원근 왜곡 보정 변환행렬(Homography Matrix)이 성공적으로 생성되었습니다.")
    except Exception as e:
        logger.warning(f"⚠️ 호모그래피 생성 중 오류 발생 ({e}). 선형 비례식(Linear Scale)으로 폴백합니다.")
        use_homography = False

    # 3. [선형 스케일 기준값 보존] 기존 픽셀 폭/스케일 및 보정 계수 연산
    card_lt = objects_spec["card"]["keypoints_norm"][0]
    card_rt = objects_spec["card"]["keypoints_norm"][1]
    card_lb = objects_spec["card"]["keypoints_norm"][3]

    card_w_px = math.sqrt(((card_rt[0] - card_lt[0]) * img_w)**2 + ((card_rt[1] - card_lt[1]) * img_h)**2)
    card_h_px = math.sqrt(((card_lb[0] - card_lt[0]) * img_w)**2 + ((card_lb[1] - card_lt[1]) * img_h)**2)
    
    # 가로/세로 별도의 독립 스케일(보정 계수) 도출
    scale_w = ruler_w_cm / card_w_px
    scale_h = ruler_h_cm / card_h_px
    current_scale = scale_w
    
    logger.info(f"⚖️ 기준물 감지 ({ruler_type}): card_w_px={card_w_px:.2f}px, card_h_px={card_h_px:.2f}px -> scale_w={scale_w:.6f}, scale_h={scale_h:.6f}")

    # 4. 각 사물의 픽셀 거리 계산 및 cm 변환
    results = {}
    for obj_key, spec_obj in objects_spec.items():
        kps_norm = spec_obj["keypoints_norm"]
        
        # 1) 기존 선형 픽셀 및 cm 연산
        dx_w = (kps_norm[1][0] - kps_norm[0][0]) * img_w
        dy_w = (kps_norm[1][1] - kps_norm[0][1]) * img_h
        w_px = math.sqrt(dx_w**2 + dy_w**2)

        dx_h = (kps_norm[3][0] - kps_norm[0][0]) * img_w
        dy_h = (kps_norm[3][1] - kps_norm[0][1]) * img_h
        h_px = math.sqrt(dx_h**2 + dy_h**2)
        
        # 2) 호모그래피가 가용한 경우 실제 원근 뒤틀림이 정교하게 복원된 치수 도출
        if obj_key == "card":
            # 명함(기준물)은 가로(9.0) 세로(5.0)로 강제 고정
            actual_w_cm = ruler_w_cm
            actual_h_cm = ruler_h_cm
        elif use_homography and H is not None:
            try:
                # 4개 꼭짓점의 픽셀 좌표를 numpy 배열로 구성
                obj_pts = np.float32([[[kp[0] * img_w, kp[1] * img_h]] for kp in kps_norm])
                # 투영 변환 실행
                proj_pts = cv2.perspectiveTransform(obj_pts, H) # (4, 1, 2)
                
                # 정사영 평면(Top-Down Plane)에서의 꼭짓점 cm 좌표 획득
                lt_cm = proj_pts[0][0]
                rt_cm = proj_pts[1][0]
                lb_cm = proj_pts[3][0]
                
                # 왜곡 복원된 유클리드 cm 치수 산출
                actual_w_cm = math.sqrt((rt_cm[0] - lt_cm[0])**2 + (rt_cm[1] - lt_cm[1])**2)
                actual_h_cm = math.sqrt((lb_cm[0] - lt_cm[0])**2 + (lb_cm[1] - lt_cm[1])**2)
                
                logger.info(f"✨ [호모그래피 캘리브레이션] {spec_obj['name']}: 가로 {actual_w_cm:.2f}cm, 세로 {actual_h_cm:.2f}cm (원근 보정됨)")
            except Exception as ex:
                logger.warning(f"⚠️ {spec_obj['name']} 호모그래피 투영 중 에러 발생 ({ex}). 선형 축척으로 폴백합니다.")
                actual_w_cm = w_px * scale_w
                actual_h_cm = h_px * scale_h
        else:
            actual_w_cm = w_px * scale_w
            actual_h_cm = h_px * scale_h

        results[obj_key] = {
            "name": spec_obj["name"],
            "keypoints_norm": kps_norm,
            "width_px": round(w_px, 2),
            "height_px": round(h_px, 2),
            "actual_w_cm": round(actual_w_cm, 2),
            "actual_h_cm": round(actual_h_cm, 2)
        }

    return {
        "current_scale": current_scale,
        "card_px_w": card_w_px,
        "card_px_h": card_h_px,
        "objects": results
    }

# ─────────────────────────────────────────────────────────────
# [신설] 어류 생물학적 비율 기반 실제 크기 자율 추정 신경망 연동
# ─────────────────────────────────────────────────────────────
_torch_available = False
try:
    import torch
    import torch.nn as nn
    _torch_available = True
except BaseException as e:
    logger.error(f"⚠️ PyTorch 로드 실패 (DLL 에러 또는 미설치): {e}")
    class DummyModule:
        def __init__(self, *args, **kwargs):
            pass
    class DummyNN:
        Module = DummyModule
        def Sequential(self, *args): pass
        def Linear(self, *args): pass
        def ReLU(self): pass
    nn = DummyNN()

import os

class FishPhysicalSizeRegressor(nn.Module):
    def __init__(self, input_dim=10):
        super(FishPhysicalSizeRegressor, self).__init__()
        if _torch_available:
            self.net = nn.Sequential(
                nn.Linear(input_dim, 64),
                nn.ReLU(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 16),
                nn.ReLU(),
                nn.Linear(16, 2)
            )
        else:
            self.net = None
        
    def forward(self, x):
        if self.net is not None:
            return self.net(x)
        return None

_biological_regressor_model = None

def get_biological_regressor():
    global _biological_regressor_model
    if not _torch_available:
        return None
    if _biological_regressor_model is not None:
        return _biological_regressor_model
        
    model_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "fish_size_regressor.pth"))
    if os.path.exists(model_path):
        try:
            model = FishPhysicalSizeRegressor()
            # CPU 장치로 명시적 매핑 로드
            state_dict = torch.load(model_path, map_location=torch.device('cpu'))
            model.load_state_dict(state_dict)
            model.eval()
            _biological_regressor_model = model
            logger.info(f"🎉 [회귀 엔진] PyTorch 생물학적 비율 가중치 로드 성공: {model_path}")
            return _biological_regressor_model
        except Exception as e:
            logger.error(f"❌ [회귀 엔진] 가중치 로드 중 에러 발생: {e}")
    else:
        logger.warning(f"⚠️ [회귀 엔진] 가중치 파일 {model_path}를 찾을 수 없어 활성화되지 않습니다.")
    return None

def extract_ratio_features(kps):
    """
    7대 꼭짓점 픽셀 좌표 [[x, y], ...] 리스트로부터 거리에 영향받지 않는 
    10차원 무차원 비율 피처 벡터를 추출합니다.
    """
    if kps is None or len(kps) < 7:
        return None
        
    p0, p1, p2, p3, p4, p5, p6 = kps[:7]
    
    length_straight = math.sqrt((p0[0] - p4[0])**2 + (p0[1] - p4[1])**2)
    height_straight = math.sqrt((p5[0] - p6[0])**2 + (p5[1] - p6[1])**2)
    
    if length_straight < 1e-5:
        return None
        
    head_len = math.sqrt((p0[0] - p2[0])**2 + (p0[1] - p2[1])**2)
    snout_eye = math.sqrt((p0[0] - p1[0])**2 + (p0[1] - p1[1])**2)
    tail_len = math.sqrt((p3[0] - p4[0])**2 + (p3[1] - p4[1])**2)
    
    spine_curve = 0.0
    for i in range(4):
        spine_curve += math.sqrt((kps[i][0] - kps[i+1][0])**2 + (kps[i][1] - kps[i+1][1])**2)
        
    p_mid = [(p5[0] + p6[0])/2.0, (p5[1] + p6[1])/2.0]
    mid_bias = math.sqrt((p0[0] - p_mid[0])**2 + (p0[1] - p_mid[1])**2)
    
    # 등뼈선(P0-P4)과의 수직 거리 도출 함수
    def get_line_dist(pt):
        x0, y0 = pt
        x1, y1 = p0
        x2, y2 = p4
        num = abs((y2 - y1) * x0 - (x2 - x1) * y0 + x2 * y1 - y2 * x1)
        den = math.sqrt((y2 - y1)**2 + (x2 - x1)**2)
        return num / max(1e-5, den)
        
    dist_dorsal_to_spine = get_line_dist(p5)
    dist_ventral_to_spine = get_line_dist(p6)
    
    f1 = height_straight / length_straight  # 체고 체장비
    f2 = head_len / length_straight         # 머리 비율
    f3 = snout_eye / max(1e-5, head_len)    # 눈 위치 비
    f4 = tail_len / length_straight         # 꼬리관절 비율
    f5 = spine_curve / length_straight      # 척추선 굴곡 계수
    f6 = dist_dorsal_to_spine / max(1e-5, dist_ventral_to_spine)  # 상하 비대칭도
    f7 = mid_bias / length_straight         # 체고 무게중심 편향
    f8 = (p4[1] - p3[1]) / max(1e-5, tail_len)
    f9 = (p1[1] - p0[1]) / max(1e-5, snout_eye)
    f10 = abs(p5[1] - p6[1]) / length_straight

    return [f1, f2, f3, f4, f5, f6, f7, f8, f9, f10]

def estimate_size_by_ratio(keypoints_px):
    """
    대조군(명함, 자) 없이 7개 꼭짓점의 픽셀 좌표비율로부터 
    PyTorch MLP 모델을 통과시켜 실제 체장(cm) 및 체고(cm)를 유치합니다.
    """
    model = get_biological_regressor()
    if model is None:
        return None
        
    features = extract_ratio_features(keypoints_px)
    if features is None:
        return None
        
    try:
        input_tensor = torch.tensor([features], dtype=torch.float32)
        with torch.no_grad():
            preds = model(input_tensor)
            preds_np = preds.numpy()[0]
            
        length_cm = float(preds_np[0])
        height_cm = float(preds_np[1])
        
        logger.info(f"🎯 [회귀 엔진 추론 성공] 비율 기반 자율 계측: 체장={length_cm:.2f}cm, 체고={height_cm:.2f}cm")
        return {
            "length_cm": round(length_cm, 2),
            "height_cm": round(height_cm, 2)
        }
    except Exception as e:
        logger.error(f"❌ [회귀 엔진] 추론 연산 실패: {e}")
        
    return None

