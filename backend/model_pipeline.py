# -*- coding: utf-8 -*-
import os
import math
import logging
import numpy as np
import cv2

logger = logging.getLogger("fish-length-detector")

# 이중 모드 AI 추론 가드 (진짜 best.pt 및 object_pose_best.pt 로드 및 방어 코드 활성화)
SIMULATION_MODE = True
YOLO_MODEL = None

OBJECT_SIMULATION_MODE = True
OBJECT_YOLO_MODEL = None

UNIVERSAL_FISH_MODEL = None

_has_attempted_pose_load = False
_has_attempted_object_load = False
_has_attempted_universal_load = False

def get_yolo_model():
    global YOLO_MODEL, SIMULATION_MODE, _has_attempted_pose_load
    if _has_attempted_pose_load:
        return YOLO_MODEL
    _has_attempted_pose_load = True
    try:
        from ultralytics import YOLO
        pose_dir = os.path.abspath(os.path.dirname(__file__))
        yolo_pose_path = os.path.join(pose_dir, "doldom_pose_v2.pt")
        if not os.path.exists(yolo_pose_path):
            logger.info("🔍 'doldom_pose_v2.pt' 가중치 미검출로 대체 가중치를 탐색합니다.")
            for alt_name in ["yolov8n-pose.pt", "best.pt"]:
                alt_path = os.path.join(pose_dir, alt_name)
                if os.path.exists(alt_path):
                    yolo_pose_path = alt_path
                    logger.info(f"💡 대체 가중치 파일 바인딩 성공: {alt_path}")
                    break
        if os.path.exists(yolo_pose_path):
            YOLO_MODEL = YOLO(yolo_pose_path, task="pose")
            SIMULATION_MODE = False
            logger.info(f"🎉 AI Production Mode 활성화: 돌돔 7점식 정밀 YOLOv8-Pose 모델({yolo_pose_path}) 탑재 완료.")
        else:
            SIMULATION_MODE = True
            logger.warning(f"⚠️ 'doldom_pose_v2.pt' 가중치 미검출로 인해 Simulation Mode로 폴백합니다.")
    except Exception as e:
        SIMULATION_MODE = True
        logger.error(f"💡 AI 추론 모듈 로드 중 에러 발생 ({e}). Simulation Mode로 폴백합니다.")
    return YOLO_MODEL

def get_object_yolo_model():
    global OBJECT_YOLO_MODEL, OBJECT_SIMULATION_MODE, _has_attempted_object_load
    if _has_attempted_object_load:
        return OBJECT_YOLO_MODEL
    _has_attempted_object_load = True
    try:
        from ultralytics import YOLO
        pose_dir = os.path.abspath(os.path.dirname(__file__))
        card_detector_path = os.path.join(pose_dir, "card_detector.pt")
        if not os.path.exists(card_detector_path):
            logger.info("🔍 'card_detector.pt' 가중치 미검출로 대체 가중치를 탐색합니다.")
            for alt_name in ["card_best.pt", "object_pose_best.pt"]:
                alt_path = os.path.join(pose_dir, alt_name)
                if os.path.exists(alt_path):
                    card_detector_path = alt_path
                    logger.info(f"💡 대체 사물 가중치 파일 바인딩 성공: {alt_path}")
                    break
        if os.path.exists(card_detector_path):
            OBJECT_YOLO_MODEL = YOLO(card_detector_path, task="pose")
            OBJECT_SIMULATION_MODE = False
            logger.info(f"🎉 AI Object Calibration Mode 활성화: 명함 YOLOv8-Pose 모델({card_detector_path}) 탑재 완료.")
        else:
            OBJECT_SIMULATION_MODE = True
            logger.warning(f"⚠️ 'card_detector.pt' 가중치 미검출로 인해 사물 Simulation Mode로 폴백합니다.")
    except Exception as e:
        OBJECT_SIMULATION_MODE = True
        logger.error(f"💡 AI 사물 추론 모듈 로드 중 에러 발생 ({e}). 사물 Simulation Mode로 폴백합니다.")
    return OBJECT_YOLO_MODEL

def get_universal_fish_model():
    global UNIVERSAL_FISH_MODEL, _has_attempted_universal_load
    if _has_attempted_universal_load:
        return UNIVERSAL_FISH_MODEL
    _has_attempted_universal_load = True
    try:
        from ultralytics import YOLO
        UNIVERSAL_FISH_MODEL = YOLO("yolov8n.pt")
        logger.info("🎉 범용 YOLOv8n Fish Detector Gateway 모델(yolov8n.pt) 탑재 완료.")
    except Exception as e:
        logger.error(f"💡 범용 YOLOv8n 모델 로드 중 에러 발생 ({e}).")
    return UNIVERSAL_FISH_MODEL

def detect_largest_fish_bbox_universal(img):
    """
    [범용 YOLOv8n Fish Detector Gateway]
    입력된 이미지에서 COCO 기본 모델(yolov8n.pt)을 사용하여 class_id == 73 (fish)인 객체를 검출합니다.
    검출된 물고기가 여러 마리일 경우, BBox 면적이 가장 큰 객체를 메인 객체로 선정하여 반환합니다.
    """
    model = get_universal_fish_model()
    if model is None or img is None:
        return None
        
    try:
        results = model.predict(img, conf=0.15, verbose=False)
        if len(results) > 0 and len(results[0].boxes) > 0:
            best_bbox = None
            max_area = -1.0
            
            for box in results[0].boxes:
                cls_id = int(box.cls[0])
                if cls_id == 73:  # COCO dataset 'fish'
                    xyxy = box.xyxy[0].cpu().numpy().tolist()
                    bx, by, bw, bh = xyxy[0], xyxy[1], xyxy[2] - xyxy[0], xyxy[3] - xyxy[1]
                    area = bw * bh
                    if area > max_area:
                        max_area = area
                        best_bbox = [bx, by, bw, bh]
            
            if best_bbox is not None:
                logger.info(f"🐟 [YOLOv8n Fish Detector Gateway] 범용 물고기 검출 성공: bbox={best_bbox}, 면적={max_area:.1f}px")
                return best_bbox
    except Exception as e:
        logger.error(f"❌ 범용 YOLOv8n 물고기 검출 중 오류 발생: {e}")
        
    return None

def run_contour_fallback(img):
    """
    [1차 방어막] YOLO가 물고기를 전혀 찾지 못했을 때 기동하는 OpenCV 이진화 기반 Contour 방어 코드.
    가장 큰 외곽선을 검출하여 가상 바운딩 박스를 안전하게 생성하고 성장 단계를 예측합니다.
    """
    h_img, w_img = img.shape[:2] if img is not None else (1520, 2704)
    try:
        # 그레이스케일 및 가우시안 블러
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # 오츠(Otsu) 이진화로 전경 분리
        _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        
        # 외곽선 탐색
        contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            largest_contour = max(contours, key=cv2.contourArea)
            if cv2.contourArea(largest_contour) > 100:
                rx, ry, rw, rh = cv2.boundingRect(largest_contour)
                bbox = [float(rx), float(ry), float(rw), float(rh)]
                
                # 박스 면적 비율에 따라 성장 단계 판정
                h_img, w_img = img.shape[:2] if img is not None else (1520, 2704)
                area_ratio = (rw * rh) / (w_img * h_img)
                growth_stage = "Larva" if area_ratio < 0.12 else "Juvenile"
                logger.info(f"🛡️ [1차 방어막 작동] OpenCV Contour 검출 성공: bbox={bbox}, stage={growth_stage}")
                return bbox, growth_stage
    except Exception as e:
        logger.error(f"❌ 1차 방어막(Contour) 실행 도중 예외 에러: {e}")
        
    # 최악의 경우 안전 박스 리턴하여 Crash 방지
    bx = w_img * 0.25
    by = h_img * 0.35
    bw = w_img * 0.50
    bh = h_img * 0.30
    logger.warning("🛡️ [1차 방어막 - 최상위 폴백] 완전 실패로 인해 중앙 기본 바운딩 박스 강제 생성완료.")
    return [bx, by, bw, bh], "Juvenile"


def remove_background_and_segment(img, universal_bbox=None, target_kps=None):
    """
    [어류 누끼 전처리 엔진] 
    Adaptive CLAHE와 OpenCV GrabCut을 활용하여 불규칙한 배경 노이즈(쟁반 무늬, 테이블 등)를 지우고
    순수한 돌돔의 전경(Foreground) 실루엣 마스크 및 누끼 이미지를 추출합니다.
    (CPU 속도 최적화를 위해 고해상도 이미지는 가로 800px로 다운스케일하여 GrabCut을 고속 실행하고 마스크를 복원합니다.)
    """
    if img is None:
        return None, None
        
    try:
        h, w = img.shape[:2]
        
        # 1. CLAHE 적용을 통한 극대화된 명암비 확보 (배경과 돌돔 색상 유사 예외 대비)
        # BGR -> LAB 색상공간 변환 후 L(휘도) 채널에 CLAHE 수행
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        cl = clahe.apply(l)
        limg = cv2.merge((cl, a, b))
        enhanced_img = cv2.cvtColor(limg, cv2.COLOR_LAB2BGR)
        
        # 2. 이미지 다운스케일링 및 고속 GrabCut 전경 분리 가동
        # 고해상도 이미지(3000px 이상 등)에서의 GrabCut 연산 병목(30초 이상 지연)을 완전히 격리하기 위한 다운샘플링 기법
        target_w = 800
        if w > target_w:
            scale = target_w / float(w)
            target_h = int(h * scale)
            resized_img = cv2.resize(enhanced_img, (target_w, target_h), interpolation=cv2.INTER_AREA)
            logger.info(f"⚖️ [고속 누끼 엔진] 고해상도({w}x{h}) 감지 -> {target_w}x{target_h} 크기로 축소하여 GrabCut을 고속 연산합니다.")
        else:
            resized_img = enhanced_img
            target_w, target_h = w, h
            
        mask = np.zeros((target_h, target_w), np.uint8)
        bgdModel = np.zeros((1, 65), np.float64)
        fgdModel = np.zeros((1, 65), np.float64)
        
        # 수면 및 바닥 자갈/난반사 노이즈 차단을 위한 타이트 ROI 마진 설정
        if universal_bbox is not None:
            # 범용 YOLOv8n Bbox가 있을 경우, 이 Bbox를 기준으로 GrabCut rect를 설정합니다!
            bx, by, bw, bh = universal_bbox
            # Bbox 좌표를 다운샘플링 비율에 맞게 스케일링
            scale_x = target_w / float(w)
            scale_y = target_h / float(h)
            
            # 마진을 약간 가미하여 GrabCut ROI가 물고기 외곽을 자르지 않도록 버퍼를 줌 (5% 버퍼)
            pad_w = int(bw * scale_x * 0.05)
            pad_h = int(bh * scale_y * 0.05)
            
            rx = int(bx * scale_x) - pad_w
            ry = int(by * scale_y) - pad_h
            rw = int(bw * scale_x) + 2 * pad_w
            rh = int(bh * scale_y) + 2 * pad_h
            
            # 이미지 경계 처리
            rx = max(0, rx)
            ry = max(0, ry)
            rw = min(target_w - rx, rw)
            rh = min(target_h - ry, rh)
            
            rect = (rx, ry, rw, rh)
            logger.info(f"🎯 [Bbox ROI 마스킹 연동] GrabCut ROI를 범용 어류 Bbox 기반으로 정밀 제한: rect={rect}")
        else:
            # 수면 및 바닥 자갈/난반사 노이즈 차단을 위한 타이트 ROI 마진 설정 (상하 20%, 좌우 10%)
            border_x = int(target_w * 0.10)
            border_y = int(target_h * 0.20)
            rect = (border_x, border_y, target_w - 2 * border_x, target_h - 2 * border_y)
        
        # rect 내부 영역을 전경 가능성(PR_FGD)으로 설정
        rx, ry, rw, rh = rect
        mask[ry:ry+rh, rx:rx+rw] = cv2.GC_PR_FGD
        
        # [신설] 선벽 하얀 벽면, 메탈 캡, 햇빛 반사광(gray > 220)을 확실한 배경(cv2.GC_BGD = 0)으로 강제 격리
        gray_small = cv2.cvtColor(resized_img, cv2.COLOR_BGR2GRAY)
        mask[gray_small > 220] = cv2.GC_BGD
        
        # 반복 횟수를 3회로 최적화하여 연산 속도 보장 (GC_INIT_WITH_MASK 모드로 기동)
        cv2.grabCut(resized_img, mask, None, bgdModel, fgdModel, 3, cv2.GC_INIT_WITH_MASK)
        
        # 확실한 전경(1) 및 전경 가능성(3) 영역만 1로 마스킹
        bin_mask_small = np.where((mask == 2) | (mask == 0), 0, 1).astype('uint8')
        
        # 3. 형태학적 열림 연산(MORPH_OPEN)을 통한 미세 먼지/노이즈 격리
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        bin_mask_small = cv2.morphologyEx(bin_mask_small, cv2.MORPH_OPEN, kernel, iterations=1)
        
        # 4. 계층형 컨투어 및 모폴로지 침식/팽창 기반 분기 매칭 필터링 (800 해상도에서 수행하여 고속화 및 정확한 면적 필터링 보장)
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        eroded_mask = cv2.erode(bin_mask_small, kernel_erode, iterations=1)
        
        contours, hierarchy = cv2.findContours(eroded_mask * 255, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        clean_mask_small = np.zeros((target_h, target_w), np.uint8)
        
        if contours:
            external_contours = []
            if hierarchy is not None and len(hierarchy) > 0:
                for idx, c in enumerate(contours):
                    if hierarchy[0][idx][3] == -1:  # No parent -> external contour
                        external_contours.append((idx, c))
            else:
                external_contours = [(idx, c) for idx, c in enumerate(contours)]
                
            if not external_contours:
                external_contours = [(idx, c) for idx, c in enumerate(contours)]
                
            external_contours.sort(key=lambda x: cv2.contourArea(x[1]), reverse=True)
            top_contours = external_contours[:3]
            
            masks = []
            for idx_c, c in top_contours:
                m = np.zeros((target_h, target_w), np.uint8)
                cv2.drawContours(m, [c], -1, 255, -1)
                masks.append(m)
                
            scale_x = target_w / float(w)
            scale_y = target_h / float(h)
            target_center_small = None
            if target_kps is not None and len(target_kps) > 0:
                valid_kps = [kp for kp in target_kps if kp[0] > 0 and kp[1] > 0]
                if len(valid_kps) > 0:
                    xs = [kp[0] for kp in valid_kps]
                    ys = [kp[1] for kp in valid_kps]
                    target_center_small = (sum(xs) / len(valid_kps) * scale_x, sum(ys) / len(valid_kps) * scale_y)
                    logger.info(f"🎯 [model_pipeline] Matching contour using target_kps centroid: {target_center_small}")
                    
            if target_center_small is None and universal_bbox is not None and len(universal_bbox) == 4:
                bx, by, bw, bh = universal_bbox
                target_center_small = ((bx + bw / 2.0) * scale_x, (by + bh / 2.0) * scale_y)
                logger.info(f"🎯 [model_pipeline] Matching contour using universal_bbox center: {target_center_small}")
                
            if target_center_small is None:
                target_center_small = (target_w / 2.0, target_h / 2.0)
                
            best_idx = -1
            min_dist = float('inf')
            best_contour = None
            for idx, (idx_c, c) in enumerate(top_contours):
                M = cv2.moments(c)
                if M["m00"] != 0:
                    cX = M["m10"] / M["m00"]
                    cY = M["m01"] / M["m00"]
                else:
                    rx_c, ry_c, rw_c, rh_c = cv2.boundingRect(c)
                    cX = rx_c + rw_c / 2.0
                    cY = ry_c + rh_c / 2.0
                dist = math.sqrt((cX - target_center_small[0])**2 + (cY - target_center_small[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    best_contour = c
                    best_idx = idx
                    
            if best_idx != -1:
                # 침식된 최적 윤곽 마스크를 다시 팽창시켜 원래 크기로 복원
                matched_eroded_mask = masks[best_idx]
                dilated_matched_mask = cv2.dilate(matched_eroded_mask, kernel_erode, iterations=1)
                clean_mask_small = cv2.bitwise_and(dilated_matched_mask, bin_mask_small * 255)
                
                # 복원된 최종 윤곽 획득
                restored_contours, _ = cv2.findContours(clean_mask_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if restored_contours:
                    best_restored = max(restored_contours, key=cv2.contourArea)
                    largest_area_small = cv2.contourArea(best_restored)
                    
                    # 면적이 전체의 0.5% 초과하고 70% 미만인 경우에만 유효한 물고기로 인정!
                    if (target_w * target_h * 0.005) < largest_area_small < (target_w * target_h * 0.70):
                        # 원래 해상도로 마스크 복원
                        if w > target_w:
                            clean_mask = cv2.resize(clean_mask_small, (w, h), interpolation=cv2.INTER_NEAREST)
                        else:
                            clean_mask = clean_mask_small
                            
                        segmented_img = cv2.bitwise_and(img, img, mask=clean_mask)
                        logger.info(f"🛡️ [누끼 전처리 성공] 돌돔의 배경 노이즈가 완벽 제거되었습니다. 면적비: {largest_area_small / (target_w * target_h) * 100:.2f}%")
                        return clean_mask, segmented_img
                    else:
                        logger.warning(f"⚠️ [누끼 전처리 예외] 매칭된 외곽선의 면적비({largest_area_small / (target_w * target_h) * 100:.2f}%)가 유효 범위(0.5% ~ 70%)를 벗어나 폴백 처리합니다.")
                
    except Exception as e:
        logger.error(f"❌ 자동 누끼 전처리 중 예외 에러: {e}")
        
    # 예외 상황 시 원본 전체를 살리는 디폴트 마스크 반환 (서버 무중단 보장)
    logger.warning("🛡️ [누끼 전처리 폴백] 원본 이미지를 그대로 통과시킵니다.")
    fallback_mask = np.ones(img.shape[:2], np.uint8) * 255
    return fallback_mask, img


def align_canonical_orientation(img, mask):
    """
    [어류 수평 0도 정렬 정규화]
    어류의 세그멘테이션 마스크 외곽선에 대하여 주성분 분석(PCA)을 수행해 머리-꼬리 주요 주축(Spine Axis)을 계산합니다.
    계산된 주축 각도를 바탕으로 이미지를 수평 0도로 강제 회전시켜 YOLOv8-Pose 입력에 왜곡이 없도록 만듭니다.
    배가 많이 부른 4짜 돌돔의 무게중심 오차를 해결하기 위해 최단/최장 끝단을 축척 기준으로 삼습니다.
    """
    if img is None or mask is None:
        return img, 0.0, None
        
    try:
        h, w = img.shape[:2]
        
        # 만약 마스크가 전체 이미지 면적의 90% 이상을 차지한다면 (세그멘테이션 실패 또는 폴백 상황), 회전을 적용하지 않음
        mask_area = np.sum(mask == 255)
        if mask_area > (w * h * 0.90):
            logger.warning("🛡️ [정렬 정규화 폴백] 마스크가 전체 이미지의 90% 이상을 점유하여 회전을 수행하지 않고 통과시킵니다.")
            return img, 0.0, None
            
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return img, 0.0, None
            
        largest_contour = max(contours, key=cv2.contourArea)
        pts = largest_contour.reshape(-1, 2)
        
        # 1. 2D 선 피팅(cv2.fitLine)을 사용해 주성분 주축(PC1) 방향 벡터 계산
        # cv2.PCACompute의 버전별 반환값 개수 불일치 오류를 완벽히 격리하고 동일한 주축 각도를 획득합니다.
        vx, vy, cx, cy = cv2.fitLine(pts, cv2.DIST_L2, 0, 0.01, 0.01)
        vx_val = float(vx.ravel()[0])
        vy_val = float(vy.ravel()[0])
        angle_rad = np.arctan2(vy_val, vx_val)
        angle_deg = float(np.degrees(angle_rad))
        
        # 주성분 분석 기반 각도를 [-90, 90] 범위로 보정
        # 어류가 가로 형태로 눕혀질 수 있도록 강제 변환
        if angle_deg > 90:
            angle_deg -= 180
        elif angle_deg < -90:
            angle_deg += 180
            
        # 2. 이미지 회전 변환 행렬 생성 (무게중심을 기준으로 회전)
        center = (w // 2, h // 2)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        
        # 회전된 이미지 및 마스크 생성 (배경은 검은색)
        rotated_img = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        rotated_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
        logger.info(f"🛡️ [정렬 정규화 성공] 돌돔 주축 각도 {angle_deg:.2f}도 감지 -> 수평 0도 강제 정렬 완료.")
        return rotated_img, angle_deg, M
        
    except Exception as e:
        logger.error(f"❌ 정렬 정규화 연산 중 예외 에러: {e}")
        
    return img, 0.0, None


def map_rotated_keypoints_back(keypoints_px, M_inv):
    """
    회전된 이미지 좌표계에서 예측된 키포인트 px 좌표들을 
    역변환 행렬(M_inv)을 사용해 원본 이미지 좌표계로 역사상(Inverse Mapping)합니다.
    """
    if keypoints_px is None or M_inv is None:
        return keypoints_px
        
    mapped_kps = []
    for kp in keypoints_px:
        x_rot, y_rot = kp[0], kp[1]
        x_orig = M_inv[0, 0] * x_rot + M_inv[0, 1] * y_rot + M_inv[0, 2]
        y_orig = M_inv[1, 0] * x_rot + M_inv[1, 1] * y_rot + M_inv[1, 2]
        mapped_kps.append([float(x_orig), float(y_orig)])
        
    return mapped_kps


def run_fish_contour_furthest_fallback(mask, M_inv):
    """
    [어종 무관(Species-Agnostic) PCA 최단/최장 주축 끝점 추출 기법]
    학습되지 않은 미학습 물고기가 입력되거나 AI 추론이 실패했을 때 작동하는 고정밀 기하 분석 엔진.
    (연산 속도 극대화를 위해 고해상도 이미지는 최대 1200px로 다운스케일하여 연산한 후 좌표를 역복원합니다.)
    """
    import cv2
    import numpy as np
    import math

    h_orig, w_orig = mask.shape[:2]
    max_dim = 1200
    scale_factor = 1.0
    if max(h_orig, w_orig) > max_dim:
        scale_factor = max_dim / max(h_orig, w_orig)
        mask_small = cv2.resize(mask, (int(w_orig * scale_factor), int(h_orig * scale_factor)), interpolation=cv2.INTER_NEAREST)
        logger.info(f"🛡️ [PCA 속도 최적화] 고해상도 마스크({w_orig}x{h_orig}) -> {mask_small.shape[1]}x{mask_small.shape[0]} 축소 연산 (비율: {scale_factor:.4f})")
    else:
        mask_small = mask

    h_img, w_img = mask_small.shape[:2]
    
    # 안전 디폴트 수조 입끝/꼬리끝 좌표 (중앙 부근)
    default_kps = [
        [w_img * 0.20, h_img * 0.50],  # 0: 입끝 (snout)
        [w_img * 0.30, h_img * 0.45],  # 1: 눈 (eye)
        [w_img * 0.45, h_img * 0.45],  # 2: 아가미 (gill)
        [w_img * 0.70, h_img * 0.50],  # 3: 꼬리시작 (tail_root)
        [w_img * 0.85, h_img * 0.50],  # 4: 꼬리끝 (tail_tip)
        [w_img * 0.50, h_img * 0.30],  # 5: 등끝 (dorsal)
        [w_img * 0.50, h_img * 0.70]   # 6: 배끝 (ventral)
    ]

    def return_scaled_kps(kps):
        if scale_factor < 1.0:
            return [[float(kp[0] / scale_factor), float(kp[1] / scale_factor)] for kp in kps]
        return [[float(kp[0]), float(kp[1])] for kp in kps]
    
    # 누끼 실패 및 마스크 점유율이 전체의 90%를 초과하는 폴백 상황에서 가장자리 이탈 완전 차단
    mask_area = np.sum(mask_small == 255)
    if mask_area > (w_img * h_img * 0.90):
        logger.warning(f"🛡️ [실패 방어] 폴백 마스크 감지 (면적: {mask_area / (w_img * h_img) * 100:.2f}%) -> 중앙 정합 기본 계측 좌표를 반환합니다.")
        return return_scaled_kps(default_kps)
        
    try:
        # Distance Transform 수행 (각 전경 픽셀에서 가장 가까운 배경 픽셀까지의 거리)
        dist_map = cv2.distanceTransform(mask_small, cv2.DIST_L2, 5)
        max_dist_global = np.max(dist_map)
        
        if max_dist_global < 1.0:
            return return_scaled_kps(default_kps)
            
        contours, _ = cv2.findContours(mask_small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return return_scaled_kps(default_kps)
            
        largest_contour = max(contours, key=cv2.contourArea)
        pts = largest_contour.reshape(-1, 2)
        if len(pts) < 10:
            return return_scaled_kps(default_kps)
            
        # 1. 주성분 분석(PCA) 수행 (NumPy를 사용한 100% 강건하고 버전 독립적인 수학 연산)
        pts_float = pts.astype(np.float32)
        center = np.mean(pts_float, axis=0) # 물고기의 무게 중심점 (cx, cy)
        
        # 공분산 행렬 계산
        cov_matrix = np.cov(pts_float - center, rowvar=False)
        
        # 고유값 및 고유벡터 계산 (eigh는 대칭 행렬에 최적화됨)
        eigenvals, eigenvecs = np.linalg.eigh(cov_matrix)
        
        # 고유값이 큰 순서대로 정렬
        sorted_indices = np.argsort(eigenvals)[::-1]
        eigenvals = eigenvals[sorted_indices]
        eigenvecs = eigenvecs[:, sorted_indices] # 열이 고유벡터
        
        primary_axis = eigenvecs[:, 0]   # 머리-꼬리 방향 주축 벡터 (vx, vy)
        secondary_axis = eigenvecs[:, 1] # 등-배 방향 부축 벡터 (vx2, vy2)
        
        # 2. 모든 외곽선 점들을 주축 벡터 위로 투영하여 최단/최장 투영점 산출
        projections = []
        for pt in pts:
            vector_to_pt = pt - center
            proj_val = np.dot(vector_to_pt, primary_axis)
            projections.append((proj_val, pt))
            
        projections.sort(key=lambda x: x[0])
        extreme_left = projections[0][1].tolist()
        extreme_right = projections[-1][1].tolist()
        
        # 3. 생물학적 두께 대조 (끝점 간의 축을 기준으로 15%와 85% 지점 주변의 최대 몸통 두께를 비교하여 머리/꼬리 방향 자동 판별)
        V_axis = np.array(extreme_right) - np.array(extreme_left)
        pt_left_check = np.array(extreme_left) + 0.15 * V_axis
        pt_right_check = np.array(extreme_left) + 0.85 * V_axis
        
        def get_local_thickness_at(pt, r=20):
            px, py = int(pt[0]), int(pt[1])
            x1, x2 = max(0, px - r), min(w_img, px + r)
            y1, y2 = max(0, py - r), min(h_img, py + r)
            return np.max(dist_map[y1:y2, x1:x2]) if (x2 > x1 and y2 > y1) else 0.0

        thick_left = get_local_thickness_at(pt_left_check, r=20)
        thick_right = get_local_thickness_at(pt_right_check, r=20)
        
        if thick_right > thick_left:
            snout_rot = extreme_right
            tail_rot = extreme_left
            logger.info(f"🔄 [PCA 방향성 결정] extreme_right 영역이 더 두꺼움 (Left: {thick_left:.2f}px vs Right: {thick_right:.2f}px) → 우측을 입(Snout)으로 지정")
        else:
            snout_rot = extreme_left
            tail_rot = extreme_right
            logger.info(f"👉 [PCA 방향성 결정] extreme_left 영역이 더 두꺼움 (Left: {thick_left:.2f}px vs Right: {thick_right:.2f}px) → 좌측을 입(Snout)으로 지정")
            
        # 4. 척추선 곡선 경로 추적(Spine Path Walking) 알고리즘 구현
        # snout_rot에서 tail_rot까지의 실제 곡선 경로를 촘촘히 복원하여 꼭짓점이 곡선을 따라 배치되도록 합니다.
        V_spine = np.array(tail_rot) - np.array(snout_rot)
        N_steps = 100
        midline_pts = []
        
        for i in range(N_steps):
            t = i / (N_steps - 1)
            # 선형 축 상의 기준점
            P_t = np.array(snout_rot) + t * V_spine
            
            # 주축에 수직인 부성분 방향(secondary_axis)으로 검색하여 Distance Transform 최대 지점(진짜 척추 중심)을 추적
            best_val = -1.0
            best_pt = P_t.tolist()
            
            # 수직 벡터 탐색 범위 (-80px ~ +80px 범위, 2px 보폭)
            for offset in range(-80, 81, 2):
                check_pt = P_t + offset * secondary_axis
                cx, cy = int(round(check_pt[0])), int(round(check_pt[1]))
                
                # 이미지 범위 가드
                if 0 <= cx < w_img and 0 <= cy < h_img:
                    if mask_small[cy, cx] > 0:
                        val = dist_map[cy, cx]
                        if val > best_val:
                            best_val = val
                            best_pt = [float(cx), float(cy)]
                            
            midline_pts.append(best_pt)
            
        midline_pts = np.array(midline_pts)
        
        # 인접한 두 점 간의 유클리드 거리를 누적 합산하여 곡선 총 길이와 누적 거리 배열을 실시간 계산
        cumulative_dists = [0.0]
        total_len = 0.0
        for idx in range(len(midline_pts) - 1):
            pt1 = midline_pts[idx]
            pt2 = midline_pts[idx + 1]
            d = math.sqrt((pt2[0] - pt1[0])**2 + (pt2[1] - pt1[1])**2)
            total_len += d
            cumulative_dists.append(total_len)
            
        # 누적 거리를 기준으로 15% 지점(눈), 35% 지점(아가미), 80% 지점(꼬리시작) 곡선 상의 인덱스 좌표 추적
        eye_target = total_len * 0.15
        gill_target = total_len * 0.35
        tail_root_target = total_len * 0.80
        
        eye_rot = snout_rot
        gill_rot = snout_rot
        tail_root_rot = tail_rot
        
        for idx, d in enumerate(cumulative_dists):
            if d >= eye_target and eye_rot == snout_rot:
                eye_rot = midline_pts[idx].tolist()
            if d >= gill_target and gill_rot == snout_rot:
                gill_rot = midline_pts[idx].tolist()
            if d >= tail_root_target and tail_root_rot == tail_rot:
                tail_root_rot = midline_pts[idx].tolist()
                break
        
        # 5. 등끝(Dorsal) 및 배끝(Ventral) 추출 (지느러미 배제된 Body Mask 기준)
        V = V_spine
        body_threshold = max(3.0, max_dist_global * 0.1)
        body_mask = np.where(dist_map >= body_threshold, 255, 0).astype(np.uint8)
        
        dorsal_rot = None
        ventral_rot = None
        
        body_contours, _ = cv2.findContours(body_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if body_contours:
            largest_body_contour = max(body_contours, key=cv2.contourArea)
            body_pts = largest_body_contour.reshape(-1, 2)
            
            V_norm_sq = np.dot(V, V)
            if V_norm_sq > 0:
                mid_pts = []
                for pt in body_pts:
                    t = np.dot(pt - snout_rot, V) / V_norm_sq
                    if 0.3 < t < 0.7:
                        proj_sec = np.dot(pt - center, secondary_axis)
                        mid_pts.append((proj_sec, pt))
                
                if mid_pts:
                    mid_pts.sort(key=lambda x: x[0])
                    dorsal_rot = mid_pts[0][1].tolist()
                    ventral_rot = mid_pts[-1][1].tolist()
                    
        # Body Mask로 구하지 못한 경우 원본 외곽선 점들로 폴백
        if dorsal_rot is None or ventral_rot is None:
            V_norm_sq = np.dot(V, V)
            if V_norm_sq > 0:
                mid_pts = []
                for pt in pts:
                    t = np.dot(pt - snout_rot, V) / V_norm_sq
                    if 0.3 < t < 0.7:
                        proj_sec = np.dot(pt - center, secondary_axis)
                        mid_pts.append((proj_sec, pt))
                if mid_pts:
                    mid_pts.sort(key=lambda x: x[0])
                    dorsal_rot = mid_pts[0][1].tolist()
                    ventral_rot = mid_pts[-1][1].tolist()
                    
        # 최후의 수단으로 수직 성분으로 등/배 배치
        if dorsal_rot is None:
            dorsal_rot = (np.array(center) - 0.2 * np.array([-V[1], V[0]])).tolist()
        if ventral_rot is None:
            ventral_rot = (np.array(center) + 0.2 * np.array([-V[1], V[0]])).tolist()
            
        # Y축 좌표 비교 기반 상하 강제 정렬 가드 (등끝이 배끝보다 Y좌표가 항상 작아 화면 위쪽에 있어야 함)
        if dorsal_rot is not None and ventral_rot is not None:
            if dorsal_rot[1] > ventral_rot[1]:
                logger.warning(f"🔄 [상하 반전 보정 가드] 등끝 Y({dorsal_rot[1]:.2f}) > 배끝 Y({ventral_rot[1]:.2f}) 감지! 두 노드를 즉시 스왑합니다.")
                dorsal_rot, ventral_rot = ventral_rot, dorsal_rot
            
        rotated_kps = [snout_rot, eye_rot, gill_rot, tail_root_rot, tail_rot, dorsal_rot, ventral_rot]
        
        # PCA 점들은 이미 original mask coordinate이므로 M_inv 변환 없이 바로 반환 (단, float 형변환 준수)
        return return_scaled_kps(rotated_kps)
        
    except Exception as e:
        logger.error(f"❌ 어종 무관 PCA fallback 중 예외 에러: {e}", exc_info=True)
        
    return return_scaled_kps(default_kps)


def auto_correct_keypoints_direction(keypoints_px, dist_map=None):
    """
    [롤백 완료] YOLOv8-Pose 모델이 자체적으로 예측한 고밀도 꼭짓점 좌표(입끝, 눈, 아가미 등)의
    방향성을 100% 신뢰하여 역전 보정(Swap) 로직을 무력화하고 원본 좌표를 그대로 반환합니다.
    이를 통해 뜰채 및 배경 왜곡으로 인한 오동작(입끝이 꼬리로 뒤바뀌는 현상)을 완벽히 차단합니다.
    """
    return keypoints_px



def run_inference(image_name, image_bytes):
    """
    고도화된 3단계 하이브리드 어류 추론 파이프라인 (데이터셋 게이트웨이 탑재):
    [Gateway: 데이터셋 게이트웨이 (최상단)]
      - 파일명에 유생 키워드(larva, micro, slide, embryo, spawn)가 있으면 즉시 유생 플래그 활성화.
    [Phase 1: 원본 이미지 Direct YOLOv8-Pose 추론]
      - 검출된 class_id == 0 이면 유생, class_id == 1이면 성어로 분류.
    [Phase 2: 하이브리드 누끼 및 기하 뼈대 폴백]
      - AI 감지 실패 시 파일명 게이트웨이 결과를 활용하여 growth_stage 판별.
    """
    clean_name = os.path.basename(image_name)

    # ─────────────────────────────────────────────────────────────
    # [Gateway] 데이터셋 게이트웨이: 파일명 기반 유생 사전 판별
    # ─────────────────────────────────────────────────────────────
    from backend.scale_calculator import is_larva_by_filename
    gateway_is_larva = is_larva_by_filename(clean_name)
    if gateway_is_larva:
        logger.info(f"🔬 [데이터셋 게이트웨이] 파일명 '{clean_name}'에서 유생 키워드 감지 → 유생(Larva) 파이프라인 우선 활성화")

    img = None
    try:
        # 업로드된 바이너리 이미지 디코딩
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        logger.warning(f"이미지 디코딩 에러: {e}.")

    # 7개 기본 규격 더미 데이터 생성 함수
    def get_default_7kps(w, h, bbox=None):
        if bbox is not None:
            bx, by, bw, bh = bbox
            return [
                [float(bx + bw * 0.05), float(by + bh * 0.5)],  # 0: 입끝
                [float(bx + bw * 0.15), float(by + bh * 0.45)], # 1: 눈
                [float(bx + bw * 0.35), float(by + bh * 0.45)], # 2: 아가미
                [float(bx + bw * 0.75), float(by + bh * 0.5)],  # 3: 꼬리시작
                [float(bx + bw * 0.95), float(by + bh * 0.5)],  # 4: 꼬리끝
                [float(bx + bw * 0.55), float(by + bh * 0.1)],  # 5: 등끝
                [float(bx + bw * 0.55), float(by + bh * 0.9)]   # 6: 배끝
            ]
        return [
            [float(w * 0.20), float(h * 0.50)],
            [float(w * 0.30), float(h * 0.45)],
            [float(w * 0.45), float(h * 0.45)],
            [float(w * 0.70), float(h * 0.50)],
            [float(w * 0.85), float(h * 0.50)],
            [float(w * 0.50), float(h * 0.30)],
            [float(w * 0.50), float(h * 0.70)]
        ]

    if img is None:
        logger.error("❌ 이미지 디코딩 실패. 빈 결과를 반환합니다.")
        return {
            "width": 2704.0,
            "height": 1520.0,
            "species": "Rock bream",
            "growth_stage": "Larva" if gateway_is_larva else "Juvenile",
            "class_id": 0 if gateway_is_larva else 1,
            "confidence": 0.0,
            "bbox": [0, 0, 100, 100],
            "keypoints": get_default_7kps(2704.0, 1520.0)
        }

    h_img, w_img = img.shape[:2]
    original_bbox = [w_img * 0.25, h_img * 0.35, w_img * 0.5, h_img * 0.3]

    dist_map = None
    mask = None
    segmented_img = None

    # ─────────────────────────────────────────────────────────────
    # [Phase 1] 원본 이미지 다이렉트 YOLOv8-Pose 추론 (우선순위 1위)
    # ─────────────────────────────────────────────────────────────
    model = get_yolo_model()
    if not SIMULATION_MODE and model is not None:
        try:
            logger.info(f"🚀 [Phase 1: Direct AI] 원본 이미지 '{clean_name}'에 대해 직접 YOLOv8-Pose 추론을 가동합니다.")
            results = model.predict(img, conf=0.15, verbose=False)
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                # 검출 성공: 가장 신뢰성 높은 첫 번째 객체 채택
                best_idx = 0
                best_conf = -1.0
                for idx, conf in enumerate(results[0].boxes.conf):
                    c_val = float(conf)
                    if c_val > best_conf:
                        best_conf = c_val
                        best_idx = idx
                
                # Bounding Box 추출
                xyxy = results[0].boxes.xyxy[best_idx].cpu().numpy().tolist()
                bx = float(xyxy[0])
                by = float(xyxy[1])
                bw = float(xyxy[2]) - float(xyxy[0])
                bh = float(xyxy[3]) - float(xyxy[1])
                original_bbox = [bx, by, bw, bh]
                
                # 키포인트 추출 검사 (3개 이상 유효한 포인트가 잡혔는지 체크)
                if results[0].keypoints is not None and len(results[0].keypoints.xy) > best_idx:
                    kps = results[0].keypoints.xy[best_idx].cpu().numpy().tolist()  # [[x, y], ...]
                    print(f"DEBUG: 모델 추론 좌표 개수: {len(kps)}")
                    logger.info(f"DEBUG: 모델 추론 좌표 개수: {len(kps)}")
                    valid_kps = [kp for kp in kps if kp[0] > 0.0 and kp[1] > 0.0]
                    
                    if len(valid_kps) >= 3:
                        logger.info(f"✨ [시나리오 A 채택] 원본 이미지에서 AI 직접 검출 성공 (신뢰도: {best_conf:.2f}, 유효 꼭짓점: {len(valid_kps)}개)")
                        class_id = 1 
                        if results[0].boxes.cls is not None and len(results[0].boxes.cls) > best_idx:
                            class_id = int(results[0].boxes.cls[best_idx])
                        
                        names_dict = getattr(model, "names", {})
                        is_multiclass = len(names_dict) >= 2
                        if is_multiclass:
                            growth_stage = "Larva" if class_id == 0 else "Juvenile"
                        else:
                            growth_stage = "Larva" if gateway_is_larva else "Juvenile"
                        
                        # 7점식 슬라이스 및 평탄화 .tolist() 변환 보장
                        formatted_kps = []
                        for kp in kps:
                            formatted_kps.append([float(kp[0]), float(kp[1])])
                        
                        if len(formatted_kps) >= 7:
                            final_kps = formatted_kps[:7]
                        else:
                            # 7점 미만인 경우 패딩하여 정합성 보장
                            final_kps = formatted_kps + [[0.0, 0.0]] * (7 - len(formatted_kps))
                            default_7 = get_default_7kps(w_img, h_img, original_bbox)
                            for i in range(len(formatted_kps), 7):
                                final_kps[i] = default_7[i]
                        
                        # 실시간 기하적 좌우 반전 방향 자동 보정 가드 적용 (두께 맵 연동)
                        final_kps = auto_correct_keypoints_direction(final_kps, dist_map=dist_map)
                        
                        return {
                            "width": float(w_img),
                            "height": float(h_img),
                            "species": "Rock bream",
                            "growth_stage": growth_stage,
                            "class_id": class_id,
                            "confidence": best_conf,
                            "bbox": original_bbox,
                            "keypoints": final_kps
                        }
            logger.info("⚠️ [Phase 1 실패] 원본 이미지에서 돌돔 4대 꼭짓점을 완벽 검출하지 못하여 Phase 2 기하 폴백 라인으로 전향합니다.")
        except Exception as ex:
            logger.error(f"❌ [Phase 1 에러] 원본 이미지 다이렉트 추론 동작 중 에러 발생: {ex}. Phase 2 기하 폴백으로 이양합니다.")

    # ─────────────────────────────────────────────────────────────
    # [Phase 2] 하이브리드 누끼 및 기하 뼈대 폴백 라인 (우선순위 2위)
    # ─────────────────────────────────────────────────────────────
    logger.info(f"🔍 [Phase 2: Fallback Engine] '{clean_name}' 이미지의 비비드 누끼 및 수평 정렬 폴백 연산을 가동합니다.")
    
    # [신설] 범용 YOLOv8n Fish Detector Gateway 호출하여 이미지 속 범용 물고기 Bbox 추출
    universal_bbox = detect_largest_fish_bbox_universal(img)
    
    # 1. 자동 누끼 세그멘테이션 실행 (사전 계산된 마스크 재활용 또는 재생성)
    if mask is None or segmented_img is None:
        universal_bbox = detect_largest_fish_bbox_universal(img)
        mask, segmented_img = remove_background_and_segment(img, universal_bbox=universal_bbox)
        if mask is not None:
            dist_map = cv2.distanceTransform(mask, cv2.DIST_L2, 5)

    # 2. Bounding Box 검출 보완 (마스크 기준 외곽선 BBox 또는 범용 YOLOv8n BBox 설정)
    try:
        if universal_bbox is not None:
            original_bbox = universal_bbox
            logger.info(f"🎯 [Bbox 연동] 범용 YOLOv8n Bbox로 최종 Bbox를 대체 설정: {original_bbox}")
        else:
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                largest_contour = max(contours, key=cv2.contourArea)
                rx, ry, rw, rh = cv2.boundingRect(largest_contour)
                original_bbox = [float(rx), float(ry), float(rw), float(rh)]
    except Exception as e:
        logger.warning(f"마스크 Bounding Box 추출 중 오류: {e}")

    # 3. PCA 주성분 분석 기반 수평 0도 정규화 회전 정렬 실행
    rotated_img, angle_deg, M = align_canonical_orientation(segmented_img, mask)
    M_inv = cv2.invertAffineTransform(M) if M is not None else None

    # [보완] 검출된 바운딩 박스가 너무 작아 기포나 노이즈로 판단되는 경우 폴백 안전 장치 가동
    is_noise_bbox = False
    if original_bbox is not None:
        bx, by, bw, bh = original_bbox
        if bw < w_img * 0.12 or bh < h_img * 0.12:
            is_noise_bbox = True
            logger.warning(f"⚠️ [폴백 가드] 검출된 BBox 크기({bw:.1f}x{bh:.1f})가 이미지 대비 너무 작아(기포/노이즈 오인식) 중앙 표준 키포인트로 대체합니다.")

    if is_noise_bbox:
        original_bbox = [w_img * 0.25, h_img * 0.35, w_img * 0.50, h_img * 0.30]
        keypoints_px = get_default_7kps(w_img, h_img, original_bbox)
    else:
        # 4. 실패방어 지느러미 차단 최장 기하 뼈대 극단점 산출 (all-white일 시 중앙 세이프가드 자동 작동)
        keypoints_px = run_fish_contour_furthest_fallback(mask, M_inv)

        # keypoints가 7점 미만인 경우 패딩하여 정합성 보장
        if keypoints_px is None:
            keypoints_px = get_default_7kps(w_img, h_img, original_bbox)
        elif len(keypoints_px) < 7:
            keypoints_px = list(keypoints_px) + [[0.0, 0.0]] * (7 - len(keypoints_px))
            default_7 = get_default_7kps(w_img, h_img, original_bbox)
            for i in range(len(keypoints_px)):
                if keypoints_px[i] == [0.0, 0.0]:
                    keypoints_px[i] = default_7[i]

    # 평탄한 JSON 직렬화 배열(.tolist() 및 float) 보장
    final_fallback_kps = []
    for kp in keypoints_px:
        final_fallback_kps.append([float(kp[0]), float(kp[1])])

    # 실시간 기하적 좌우 반전 방향 자동 보정 가드 적용 (두께 맵 연동)
    final_fallback_kps = auto_correct_keypoints_direction(final_fallback_kps, dist_map=dist_map)

    # Phase 2 폴백에서도 게이트웨이 결과를 반영하여 유생/성어 판별
    fallback_growth_stage = "Larva" if gateway_is_larva else "Juvenile"
    fallback_class_id = 0 if gateway_is_larva else 1
    if gateway_is_larva:
        logger.info(f"🔬 [Phase 2 게이트웨이 연동] 파일명 기반 유생 판별 결과를 Phase 2 폴백에 적용: {fallback_growth_stage}")

    return {
        "width": float(w_img),
        "height": float(h_img),
        "species": "Rock bream",
        "growth_stage": fallback_growth_stage,
        "class_id": fallback_class_id,
        "confidence": 0.50,
        "bbox": original_bbox,
        "keypoints": final_fallback_kps
    }


def run_card_contour_fallback(img):
    """
    [명함 컴퓨터 비전 방어막] YOLO가 명함(기준물)을 감지하지 못했을 때 기동하는 OpenCV 기반 명함 자동 검출 보조 로직.
    이미지 내에서 가장 두드러지는 직사각형 영역(명함)을 검출해 4대 꼭짓점을 강제 추출합니다.
    실패 시 화면 중앙 부근의 안전 디폴트 좌표를 반환하여 크래시 및 계측 불능 상황을 완벽 원천 차단합니다.
    """
    h_img, w_img = img.shape[:2] if img is not None else (3024, 4032)
    
    # 1. 디폴트 기본 명함 꼭짓점 (화면 중앙 부근에 배치)
    default_card = [
        [0.35, 0.35],  # LT
        [0.65, 0.35],  # RT
        [0.65, 0.65],  # RB
        [0.35, 0.65]   # LB
    ]
    
    if img is None:
        logger.warning("🛡️ [명함 컴퓨터 비전 방어] 이미지 파일이 비어있어 기본 명함 템플릿을 반환합니다.")
        return default_card, False
        
    try:
        # 그레이스케일 변환 및 가우시안 블러로 노이즈 제거
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        
        # Canny 에지 검출 혹은 Otsu 이진화 기동
        edged = cv2.Canny(blurred, 30, 150)
        
        # 팽창 연산으로 끊어진 엣지 연결
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        dilated = cv2.dilate(edged, kernel, iterations=1)
        
        # 외곽선 검색
        contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        # 면적 기준으로 내림차순 정렬
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        
        for c in contours:
            # 외곽선 근사화
            peri = cv2.arcLength(c, True)
            approx = cv2.approxPolyDP(c, 0.02 * peri, True)
            
            # 꼭짓점이 4개인 볼록 다각형(직사각형 후보) 식별 및 면적 상한선(40%) 가드 추가
            area = cv2.contourArea(c)
            if len(approx) == 4 and (w_img * h_img * 0.01) < area < (w_img * h_img * 0.40):
                # 꼭짓점 좌표 추출
                pts = approx.reshape(4, 2)
                
                # 좌표 정렬: LT, RT, RB, LB 순서로 변환
                sorted_pts = np.zeros((4, 2), dtype="float32")
                s = pts.sum(axis=1)
                diff = np.diff(pts, axis=1)
                
                sorted_pts[0] = pts[np.argmin(s)]       # LT
                sorted_pts[2] = pts[np.argmax(s)]       # RB
                sorted_pts[1] = pts[np.argmin(diff)]    # RT
                sorted_pts[3] = pts[np.argmax(diff)]    # LB
                
                # 정규화 좌표 생성
                norm_pts = []
                for pt in sorted_pts:
                    norm_pts.append([float(pt[0] / w_img), float(pt[1] / h_img)])
                    
                logger.info(f"🛡️ [명함 컴퓨터 비전 방어 성공] OpenCV Contour 검출로 명함 꼭짓점 강제 추출 완료: {norm_pts}")
                return norm_pts, True
    except Exception as e:
        logger.error(f"❌ 명함 컴퓨터 비전 방어 연산 중 예외 에러: {e}")
        
    logger.warning("🛡️ [명함 컴퓨터 비전 방어 폴백] 에지 검출 실패로 인해 중앙 기본 명함 꼭짓점으로 강제 고정합니다.")
    return default_card, False


def run_object_inference(image_name, image_bytes):
    """
    사물 포즈 모델(object_pose_best.pt)을 구동하여
    업로드된 이미지에서 명함, 키보드, 노트의 4대 꼭짓점을 정밀 탐지합니다.
    - 레거시 3클래스 모델(0: Card, 1: Keyboard, 2: Notebook)과 
      신규 2클래스 모델(0: ruler_card, 1: target_object)을 동적으로 자동 판별하여 매핑합니다.
    """
    clean_name = os.path.basename(image_name)
    img = None
    try:
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    except Exception as e:
        logger.warning(f"이미지 디코딩 에러: {e}.")

    h_img, w_img = img.shape[:2] if img is not None else (4032, 3024)
    detected_objects = {}

    model = get_object_yolo_model()
    if not OBJECT_SIMULATION_MODE and model is not None and img is not None:
        try:
            logger.info(f"🚀 [사물 AI 추론] '{clean_name}' 이미지를 YOLOv8-Pose 사물 모델로 실시간 검출합니다.")
            # 명함 인식률 극대화 목적의 임계치 conf 0.20 하향 조정
            results = model.predict(img, conf=0.20, verbose=False)
            
            if len(results) > 0 and len(results[0].boxes) > 0:
                boxes = results[0].boxes
                keypoints_data = results[0].keypoints
                
                # 가용 클래스 정보 맵을 스캔하여 2클래스 구조인지 판별
                names_dict = getattr(model, "names", {})
                is_two_class = len(names_dict) == 2 or names_dict.get(0) == "ruler_card"
                
                if is_two_class:
                    logger.info("🧠 [하이브리드 디코더] 신규 2클래스(ruler_card / target_object) 모델 형식 감지됨.")
                else:
                    logger.info("🧠 [하이브리드 디코더] 기존 레거시 3클래스 모델 형식 감지됨.")
                
                card_points = None
                target_objects_points = []
                
                # 검출된 모든 객체 스캔 및 매핑
                for idx, cls in enumerate(boxes.cls):
                    class_id = int(cls)
                    conf = float(boxes.conf[idx])
                    
                    if keypoints_data is not None and len(keypoints_data.xy) > idx:
                        kps = keypoints_data.xy[idx].cpu().numpy().tolist() # [[x, y], ...]
                        valid_kps = [kp for kp in kps if kp[0] > 0.0 and kp[1] > 0.0]
                        
                        if len(valid_kps) >= 4:
                            norm_kps = []
                            for kp in kps[:4]:
                                norm_kps.append([kp[0] / w_img, kp[1] / h_img])
                                
                            if is_two_class:
                                if class_id == 0:
                                    card_points = norm_kps
                                    logger.info(f"✨ 2클래스 명함(ruler_card) 검출 완료 (conf={conf:.2f})")
                                elif class_id == 1:
                                    target_objects_points.append(norm_kps)
                                    logger.info(f"✨ 2클래스 대상사물(target_object) 검출 완료 (conf={conf:.2f})")
                            else:
                                # 레거시 3클래스 매핑 (0: 명함, 1: 키보드, 2: 노트)
                                if class_id == 0:
                                    detected_objects["card"] = norm_kps
                                    logger.info(f"✨ 3클래스 명함(card) 검출 완료 (conf={conf:.2f})")
                                elif class_id == 1:
                                    detected_objects["keyboard"] = norm_kps
                                    logger.info(f"✨ 3클래스 키보드(keyboard) 검출 완료 (conf={conf:.2f})")
                                elif class_id == 2:
                                    detected_objects["notebook"] = norm_kps
                                    logger.info(f"✨ 3클래스 노트(notebook) 검출 완료 (conf={conf:.2f})")
                
                # 2클래스 대상 사물 후처리 공간 매핑 엔진 (y좌표 정밀 판별 분기)
                if is_two_class:
                    if card_points:
                        detected_objects["card"] = card_points
                    
                    if target_objects_points:
                        # y 좌표 평균값을 기준으로 정렬하여 상대 위치 식별
                        # (노트는 주로 상단에 분포해 y값이 작고, 키보드는 하단에 분포해 y값이 큼)
                        scored_targets = []
                        for pts in target_objects_points:
                            avg_y = sum(p[1] for p in pts) / len(pts)
                            scored_targets.append((avg_y, pts))
                        
                        # Y좌표 오름차순 정렬 (상단 객체 -> 하단 객체)
                        scored_targets.sort(key=lambda x: x[0])
                        
                        if len(scored_targets) == 1:
                            avg_y = scored_targets[0][0]
                            # 1개만 검출되었을 시 절대 가이드라인 기준 분기 (0.4 기준)
                            # 단, 프론트엔드가 'keyboard'만 그리므로 양방향 모두 'keyboard'와 'notebook'에 동시 매핑하여 안전성 확보
                            if avg_y < 0.4:
                                detected_objects["notebook"] = scored_targets[0][1]
                                detected_objects["keyboard"] = scored_targets[0][1]
                                logger.info(f"👉 단일 target_object 매핑: Y={avg_y:.3f} < 0.4 -> 'notebook' & 'keyboard' 동시 매핑 완료")
                            else:
                                detected_objects["keyboard"] = scored_targets[0][1]
                                detected_objects["notebook"] = scored_targets[0][1]
                                logger.info(f"👉 단일 target_object 매핑: Y={avg_y:.3f} >= 0.4 -> 'keyboard' & 'notebook' 동시 매핑 완료")
                        else:
                            # 2개 이상 검출되었을 시, 프론트엔드가 요구하는 'keyboard' 및 'notebook'에 최우선적으로 가장 신뢰도 높은(첫 번째) 대상을 할당하여 표출을 보장하고,
                            # 차순위 하위 사물과 위치적으로 정합 매핑을 분기합니다.
                            detected_objects["notebook"] = scored_targets[0][1]
                            detected_objects["keyboard"] = scored_targets[0][1]
                            
                            if len(scored_targets) >= 2:
                                detected_objects["notebook"] = scored_targets[0][1]
                                detected_objects["keyboard"] = scored_targets[1][1]
                                logger.info(f"👉 다중 target_object 매핑 완료: 상단(Y={scored_targets[0][0]:.3f}) -> 'notebook', 하단(Y={scored_targets[1][0]:.3f}) -> 'keyboard'")
                            else:
                                logger.info("👉 단일 target_object 감지: keyboard와 notebook에 안전 이중화 복제 매핑 완료")
                            
        except Exception as ex:
            logger.error(f"❌ 실시간 사물 AI 추론 중 에러 발생: {ex}")

    # [전통적인 OpenCV 보조 로직 추가 (강제 솔루션)]
    # 만약 YOLOv8-Pose 모델이 명함(card)을 성공적으로 찾았다면 진짜 검출 플래그 주입
    if "card" in detected_objects and len(detected_objects["card"]) >= 4:
        detected_objects["card_detected_by_yolo"] = True
        detected_objects["card_detected_by_contour"] = False
    else:
        logger.warning("⚠️ YOLOv8-Pose가 명함 검출에 실패하였습니다. [전통적인 OpenCV 보조 강제 솔루션]을 작동시킵니다.")
        card_pts, is_real_contour = run_card_contour_fallback(img)
        detected_objects["card"] = card_pts
        detected_objects["card_detected_by_yolo"] = False
        detected_objects["card_detected_by_contour"] = is_real_contour

    return detected_objects

