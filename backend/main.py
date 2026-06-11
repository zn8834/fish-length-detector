# -*- coding: utf-8 -*-
import os
import json
import logging
from fastapi import FastAPI, UploadFile, File, Depends, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from sqlalchemy.orm import Session
from pydantic import BaseModel

# 데이터베이스 및 비전 라이브러리 임포트
from backend.database import init_db, get_db, MeasurementLog, MeasuredSample
from backend.scale_calculator import measure_fish_pure, measure_desk_objects, estimate_size_by_ratio
from backend.model_pipeline import run_inference, run_object_inference
from backend.preprocessing import process_binarization

# 백엔드 핵심 로깅 활성화
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fish-length-detector")

app = FastAPI(
    title="Rock Bream Length Detector API",
    description="수조 비례식 기반 실제 크기 자율 역산 및 마우스 보정본 확정 적재 연동 비동기 웹 서비스",
    version="1.0.0"
)

# 교차 출처 자원 공유(CORS) 전체 허용
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 최종 보정 데이터 확정 DB 적재 요청을 위한 스키마 모델 정의
class LogCreateRequest(BaseModel):
    image_name: str
    growth_stage: str
    predicted_length_cm: float
    predicted_height_cm: float
    confidence: float
    keypoints: list
    original_width: float = 2704.0
    original_height: float = 1520.0
    notes: str = ""

# [신설] 명함 사물 상대 비율 계측 데이터 적재용 스키마 정의 (CSV 저장용)
class MeasuredSampleCreateRequest(BaseModel):
    session_id: str
    image_name: str
    input_name: str
    ruler_type: str = "Business_Card"
    ratio: float
    real_cm_w: float
    real_cm_h: float
    img_w: float
    img_h: float
    # 4개 꼭짓점 정규화 좌표 (LT, RT, RB, LB)
    lt_x: float
    lt_y: float
    rt_x: float
    rt_y: float
    rb_x: float
    rb_y: float
    lb_x: float
    lb_y: float
    notes: str = ""


# 데이터베이스 테이블 자율 기동
@app.on_event("startup")
def startup_event():
    try:
        init_db()
        logger.info("🚀 비동기 FastAPI 백엔드 엔진이 정상적으로 부팅 및 활성화되었습니다.")
        
        # [신설] 테이블 스키마 동적 마이그레이션 (ruler_type 컬럼 추가)
        from sqlalchemy import text
        db = next(get_db())
        try:
            db.execute(text("ALTER TABLE measured_samples ADD COLUMN ruler_type VARCHAR(50) DEFAULT 'Business_Card'"))
            db.commit()
            logger.info("💾 [스키마 자동 보정] 'measured_samples' 테이블에 'ruler_type' 컬럼을 성공적으로 추가했습니다.")
        except Exception as e:
            # 컬럼이 이미 존재하면 예외가 나므로 무시
            db.rollback()
        finally:
            db.close()
    except Exception as e:
        logger.critical(f"❌ 데이터베이스 부팅 시 오류 발생: {e}")

def find_matching_scale_from_db(current_kps, growth_stage: str, db_session: Session):
    """
    현재 예측된 7개 키포인트와 Supabase DB에 적재된 이전 돌돔 로그들의 키포인트를 비교하여,
    Procrustes 분석(Kabsch 알고리즘 포함)을 통해 유사한 노드 분포(거리 < 0.08)를 갖는
    가장 최근의 로그 보정값(Scale Factor)을 찾아서 반환합니다.
    """
    if not current_kps or len(current_kps) != 7:
        return None

    import numpy as np
    
    # DB에서 동일한 성장 단계의 최근 100개 로그 쿼리
    logs = db_session.query(MeasurementLog)\
        .filter(MeasurementLog.growth_stage == growth_stage)\
        .filter(MeasurementLog.pixel_scale_mm_px > 0)\
        .order_by(MeasurementLog.created_at.desc())\
        .limit(100)\
        .all()

    if not logs:
        return None

    current_kps_arr = np.array(current_kps, dtype=np.float32)

    # 1. 현재 키포인트 Centroid 평행이동 및 Scale 정규화
    c_curr = np.mean(current_kps_arr, axis=0)
    kps_curr_centered = current_kps_arr - c_curr
    norm_curr = np.linalg.norm(kps_curr_centered)
    if norm_curr < 1e-5:
        return None
    kps_curr_norm = kps_curr_centered / norm_curr

    best_match_log = None
    min_distance = 999.0

    for log in logs:
        try:
            log_kps = json.loads(log.keypoints_json)
            if not log_kps or len(log_kps) != 7:
                continue

            log_kps_arr = np.array(log_kps, dtype=np.float32)

            # 2. DB 키포인트 Centroid 평행이동 및 Scale 정규화
            c_log = np.mean(log_kps_arr, axis=0)
            kps_log_centered = log_kps_arr - c_log
            norm_log = np.linalg.norm(kps_log_centered)
            if norm_log < 1e-5:
                continue
            kps_log_norm = kps_log_centered / norm_log

            # 3. 회전 매칭 (Kabsch Algorithm)
            H = np.dot(kps_curr_norm.T, kps_log_norm)
            U, S, Vt = np.linalg.svd(H)
            R = np.dot(Vt.T, U.T)

            # 반사(reflection) 방지
            if np.linalg.det(R) < 0:
                Vt[1, :] *= -1
                R = np.dot(Vt.T, U.T)

            kps_curr_rotated = np.dot(kps_curr_norm, R.T)

            # 4. 평균 유클리드 거리 계산
            diff = kps_curr_rotated - kps_log_norm
            dist = float(np.mean(np.sqrt(np.sum(diff**2, axis=1))))

            if dist < min_distance:
                min_distance = dist
                best_match_log = log
        except Exception as e:
            logger.warning(f"유사도 계산 중 예외 발생 (로그 ID {log.id}): {e}")
            continue

    if best_match_log and min_distance < 0.08:
        # pixel_scale_mm_px (mm/px) -> cm/px 변환 (/10.0)
        scale_cm_px = best_match_log.pixel_scale_mm_px / 10.0
        logger.info(f"🎯 [유사도 매칭 성공] 최신 유사 돌돔 발견! 로그 ID={best_match_log.id}, 거리={min_distance:.4f} -> 보정값={scale_cm_px:.6f} cm/px 적용")
        return scale_cm_px, min_distance

    return None

@app.post("/api/v1/measure")
async def measure_fish_endpoint(
    file: UploadFile = File(...),
    mode: str = Form(None),
    ruler_type: str = Form("Business_Card"),
    current_scale: float = Form(None),
    db: Session = Depends(get_db)
):
    """
    단일 이미지에서 돌돔 또는 명함/사물 모드를 판별하여 계측합니다.
    - 파일명에 card, key, note, desk, mouse 등이 섞여있거나, 명시적으로 mode가 card_calibration이면 [명함 기준 사물 계측 모드]로 분기 기동합니다.
    - 그 외 일반 수조/야외 어류 사진은 기존 [돌돔 정밀 계측 모드]를 100% 보존 구동합니다.
    """
    try:
        filename = file.filename
        logger.info(f"📥 신규 자율 계측 의뢰 접수: 파일명={filename}, 요청모드={mode}, 기준물={ruler_type}")
        
        # 1. 파일 데이터 로드
        image_bytes = await file.read()
        
        # [신설] 업로드된 이미지 파일 로컬 저장 (데이터셋 백업용)
        upload_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "uploads"))
        os.makedirs(upload_dir, exist_ok=True)
        with open(os.path.join(upload_dir, filename), "wb") as f_out:
            f_out.write(image_bytes)

        # [신설] 이진화 누끼 엔진 기동 (지연 기동을 위해 변수만 선언)
        binarized_image_base64 = None
        
        # 2. 파일명 및 폼 파라미터를 기준으로 돌돔 모드 vs 명함 모드 동적 분기
        is_card_calibration = (mode == "card_calibration") or any(k in filename.lower() for k in ["card", "key", "note", "desk", "setup", "mouse", "keyboard", "notebook"])
        
        if is_card_calibration:
            logger.info(f"⚖️ [명함/사물 분기 기동] 표준 {ruler_type} 기반 동적 스케일러 연산 라인을 태웁니다.")
            # 이미지 디코딩을 통한 실제 해상도 획득
            import cv2
            import numpy as np
            nparr = np.frombuffer(image_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            h_img, w_img = img.shape[:2] if img is not None else (4032, 3024)
            
            # 실시간 YOLOv8-Pose 사물 추론 기동 (object_pose_best.pt 가중치 작동)
            detected_objs = run_object_inference(filename, image_bytes)
            
            # 명함/A4 용지 스케일러 계산 (AI 탐지 결과 우선 반영)
            desk_res = measure_desk_objects(filename, float(w_img), float(h_img), ruler_type=ruler_type, detected_objects=detected_objs)
            
            # 명함이 실시간 검출되었거나 (YOLO), 컴퓨터 비전으로 유효 검출된 경우
            has_real_card = (
                detected_objs.get("card_detected_by_yolo") is True or
                detected_objs.get("card_detected_by_contour") is True
            )
            
            logger.info(f"✔ 기준물({ruler_type}) 및 데스크 사물 4대 꼭짓점 실시간 AI 매핑 완료 (DB 저장 생략)")
            
            try:
                binarized_image_base64 = process_binarization(image_bytes)
                logger.info("🔮 [이진화 누끼 엔진] 사물 교정용 전처리 분석 이미지 생성 완료")
            except Exception as e:
                logger.warning(f"⚠️ 이진화 누끼 처리 중 예외 발생: {e}")
                
            return {
                "status": "success",
                "mode": "card_calibration",
                "ruler_type": ruler_type,
                "card_detected": has_real_card,
                "binarized_image": binarized_image_base64.get("binarized_image", "") if isinstance(binarized_image_base64, dict) else binarized_image_base64,
                "silhouette_image": binarized_image_base64.get("silhouette_image", "") if isinstance(binarized_image_base64, dict) else "",
                "edge_image": binarized_image_base64.get("edge_image", "") if isinstance(binarized_image_base64, dict) else "",
                "data": {
                    "image_metadata": {
                        "width": w_img,
                        "height": h_img,
                        "camera_make": "Standard Calibrator",
                        "camera_model": "Card-Based Engine"
                    },
                    "current_scale": desk_res["current_scale"],
                    "card_px_w": desk_res["card_px_w"],
                    "objects": desk_res["objects"]
                }
            }
        
        # 3. [기존 돌돔 모드 100% 보존 영역 + 다이내믹 픽셀 스케일 보정]
        # 진짜 AI 실시간 추론 구동 (doldom_pose_v2.pt)
        inf_res = run_inference(filename, image_bytes)
        
        # 파일명별 동적 스케일 및 메타데이터 환경 설정
        is_outdoor = "TimePhoto" in filename or "1280" in filename
        camera_make = "Outdoor" if is_outdoor else "Aquaculture"
        camera_model = "Wando Outdoor Cam" if is_outdoor else "Fixed Sensor v1"
        
        bbox = inf_res["bbox"]
        keypoints = inf_res["keypoints"]
        is_larva = inf_res["growth_stage"] == "Larva"
        
        # [신설] 이진화 누끼 엔진 기동 (YOLO가 찾은 어류 bbox를 연동하여 배경 잡소음 제거 및 정확한 실루엣 추출)
        try:
            binarization_bbox = bbox
            if keypoints and len(keypoints) >= 3:
                valid_kps = [kp for kp in keypoints if kp[0] > 0.0 and kp[1] > 0.0]
                if len(valid_kps) >= 3:
                    xs = [kp[0] for kp in valid_kps]
                    ys = [kp[1] for kp in valid_kps]
                    min_x, max_x = min(xs), max(xs)
                    min_y, max_y = min(ys), max(ys)
                    
                    w_kp = max_x - min_x
                    h_kp = max_y - min_y
                    pad_w = w_kp * 0.15
                    pad_h = h_kp * 0.15
                    
                    img_w = inf_res["width"]
                    img_h = inf_res["height"]
                    bx = max(0.0, min_x - pad_w)
                    by = max(0.0, min_y - pad_h)
                    bw = min(img_w - bx, w_kp + 2 * pad_w)
                    bh = min(img_h - by, h_kp + 2 * pad_h)
                    binarization_bbox = [bx, by, bw, bh]
                    logger.info(f"🎯 [이진화용 타이트 Bbox 적용] keypoints 기반: {binarization_bbox}")
            
            binarized_image_base64 = process_binarization(image_bytes, bbox=binarization_bbox, keypoints=keypoints)
            logger.info("🔮 [이진화 누끼 엔진] 어류 Bbox 연동형 전처리 분석 이미지 생성 완료")
        except Exception as e:
            logger.warning(f"⚠️ 이진화 누끼 처리 중 예외 발생: {e}")
        
        # [신설] 격자 마커 체커보드 자동 캘리브레이션 우선 적용
        checkerboard_scale = None
        try:
            import cv2
            import numpy as np
            from backend.scale_calculator import auto_calibrate_by_checkerboard
            
            # 바이너리 이미지 디코딩
            nparr = np.frombuffer(image_bytes, np.uint8)
            img_cv = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            if img_cv is not None:
                # 2.0 cm 격자를 기본으로 체커보드 모서리 자동 탐색
                checkerboard_scale = auto_calibrate_by_checkerboard(img_cv, square_size_cm=2.0)
                if checkerboard_scale is not None:
                    logger.info(f"🏁 [체커보드 자동 스케일러] 사진 속 체커보드 마커 감지 성공! 실시간 픽셀당 cm 스케일 갱신: {checkerboard_scale:.6f} cm/px")
        except Exception as e:
            logger.warning(f"⚠️ 체커보드 자동 캘리브레이션 검출 중 오류 발생 (무시하고 다른 방법 시도): {e}")

        # [실시간 명함 감시 및 다이내믹 스케일러 연산 신설]
        dynamic_scale = None
        has_real_card = False
        try:
            import math
            detected_objs = run_object_inference(filename, image_bytes)
            has_real_card = (
                detected_objs.get("card_detected_by_yolo") is True or
                detected_objs.get("card_detected_by_contour") is True
            )
            if has_real_card and "card" in detected_objs:
                card_kps = detected_objs["card"]
                if len(card_kps) >= 4:
                    # 4개 꼭짓점 정규화 좌표 (LT, RT, RB, LB)
                    lt_x, lt_y = card_kps[0]
                    rt_x, rt_y = card_kps[1]
                    lb_x, lb_y = card_kps[3]
                    
                    img_w = inf_res["width"]
                    img_h = inf_res["height"]
                    
                    # 2D 유클리드 공식으로 사진 속 실제 명함 픽셀 가로폭 측정
                    card_w_px = math.sqrt(((rt_x - lt_x) * img_w)**2 + ((rt_y - lt_y) * img_h)**2)
                    
                    # 명함 또는 ruler 사물 기준 표준 가로 폭 cm 대입
                    spec_w_cm = 9.0
                    if ruler_type == "A4_Paper":
                        spec_w_cm = 29.7
                        
                    if card_w_px > 0:
                        dynamic_scale = spec_w_cm / card_w_px
                        logger.info(f"🎯 [실시간 다이내믹 스케일러] 사진 속 명함 감지 성공! 실시간 스케일 자동 갱신: {dynamic_scale:.6f} cm/px")
        except Exception as e:
            logger.warning(f"⚠️ 실시간 명함 다이내믹 스케일러 연산 중 오류 발생 (무시하고 기존 스케일 적용): {e}")

        # 1. DB 유사성 매칭 (Priority 1)
        db_matched_scale = None
        db_match_dist = None
        if keypoints is not None and len(keypoints) == 7:
            match_res = find_matching_scale_from_db(keypoints, inf_res["growth_stage"], db)
            if match_res:
                db_matched_scale, db_match_dist = match_res

        # 2. 실시간 다이내믹 스케일 및 체커보드 스케일의 우선순위 결정
        final_scale = None
        scale_method = "default"
        
        if db_matched_scale is not None:
            final_scale = db_matched_scale
            scale_method = "db_similarity_match"
            logger.info(f"✨ [스케일 결정] 1순위 DB 유사성 매칭 스케일 적용: {final_scale:.6f} cm/px (유사 거리={db_match_dist:.4f})")
        elif current_scale is not None and current_scale > 0.0:
            final_scale = current_scale
            scale_method = "user_calibration"
            logger.info(f"✨ [스케일 결정] 2순위 사용자 지정 스케일 적용: {final_scale:.6f} cm/px")
        elif checkerboard_scale is not None:
            final_scale = checkerboard_scale
            scale_method = "checkerboard"
            logger.info(f"✨ [스케일 결정] 3순위 체커보드 스케일 적용: {final_scale:.6f} cm/px")
        elif dynamic_scale is not None:
            final_scale = dynamic_scale
            scale_method = "card"
            logger.info(f"✨ [스케일 결정] 4순위 명함 다이내믹 스케일 적용: {final_scale:.6f} cm/px")
        else:
            # 5순위: 대조군이 없을 때 생물학적 비율 기반 실제 크기 회귀 추정 시도
            biological_res = None
            if not is_larva and keypoints is not None and len(keypoints) >= 7:
                biological_res = estimate_size_by_ratio(keypoints)
                
            if biological_res is not None:
                import math
                p0_x, p0_y = keypoints[0]
                p4_x, p4_y = keypoints[4]
                pixel_len = math.sqrt((p4_x - p0_x)**2 + (p4_y - p0_y)**2)
                
                if pixel_len > 0:
                    # 회귀 모델의 예측 cm를 기준으로 역산된 픽셀 스케일 적용
                    final_scale = biological_res["length_cm"] / pixel_len
                    scale_method = "biological_regression"
                    logger.info(f"✨ [스케일 결정] 5순위 생물학적 회귀 모델 기반 역산 스케일 적용: {final_scale:.6f} cm/px (길이={biological_res['length_cm']}cm)")
                else:
                    final_scale = None
                    scale_method = "default"
            else:
                # 회귀 모델 실패 시 기본 수조/야외 비율 폴백
                final_scale = None
                scale_method = "default"
                logger.info("✨ [스케일 결정] 6순위 기본 수조/야외 비율 폴백 적용 (final_scale=None)")
        
        calc_res = measure_fish_pure(
            bbox_px=bbox,
            keypoints_px=keypoints,
            is_larva=is_larva,
            filename=filename,
            img_w=inf_res["width"],
            img_h=inf_res["height"],
            current_scale=final_scale
        )
        
        # 계층형 단위 시스템: unit 필드를 통해 프론트엔드에 mm/cm 동적 렌더링 지시
        display_unit = calc_res.get("unit", "cm")
        
        # [실루엣 기반 체장 재보정]
        if binarized_image_base64 is not None and isinstance(binarized_image_base64, dict) and "contour_bbox_orig" in binarized_image_base64:
            c_bbox = binarized_image_base64["contour_bbox_orig"]
            if c_bbox and len(c_bbox) == 4:
                rx_orig, ry_orig, rw_orig, rh_orig = c_bbox
                if rw_orig > 0:
                    if is_larva:
                        from backend.scale_calculator import get_larva_pixel_scale
                        scale_val = final_scale * 10.0 if (final_scale is not None and final_scale > 0.0) else get_larva_pixel_scale(filename)
                    else:
                        from backend.scale_calculator import get_pixel_to_cm_ratio
                        scale_val = final_scale if (final_scale is not None and final_scale > 0.0) else get_pixel_to_cm_ratio(filename, inf_res["width"])
                    
                    recalibrated_len = rw_orig * scale_val
                    logger.info(f"📏 [실루엣 체장 재보정] 컨투어 가로 폭({rw_orig:.2f} px) 기반 체장 재산출: {recalibrated_len:.2f} {display_unit}")
                    
                    calc_res["length"] = round(recalibrated_len, 2)
                    calc_res["length_cm"] = round(recalibrated_len, 2) if not is_larva else round(recalibrated_len / 10.0, 2)

        display_length = calc_res["length"]
        display_height = calc_res["height"]
        
        logger.info(f"✔ AI 자율 계측 완료: {filename} -> 체장={display_length}{display_unit} (DB 저장 생략)")

        return {
            "status": "success",
            "card_detected": (checkerboard_scale is not None) or has_real_card,
            "binarized_image": binarized_image_base64.get("binarized_image", "") if isinstance(binarized_image_base64, dict) else binarized_image_base64,
            "silhouette_image": binarized_image_base64.get("silhouette_image", "") if isinstance(binarized_image_base64, dict) else "",
            "edge_image": binarized_image_base64.get("edge_image", "") if isinstance(binarized_image_base64, dict) else "",
            "data": {
                "image_metadata": {
                    "width": inf_res["width"],
                    "height": inf_res["height"],
                    "camera_make": camera_make,
                    "camera_model": camera_model
                },
                "detection": {
                    "species": "수산물",
                    "growth_stage": inf_res["growth_stage"],
                    "class_id": inf_res["class_id"],
                    "confidence": inf_res["confidence"],
                    "bbox": calc_res["norm_bbox"],
                    "keypoints": calc_res["norm_keypoints"]
                },
                "calibration": {
                    "pixel_scale_mm_per_px": calc_res["pixel_scale_mm_px"],
                    "scale_method": scale_method
                },
                "results": {
                    "predicted_length": display_length,
                    "predicted_height": display_height,
                    "unit": display_unit,
                    # 하위 호환 레거시 필드 보존
                    "predicted_length_cm": calc_res["length_cm"],
                    "predicted_height_cm": calc_res["height_cm"],
                    "gd_length_cm": None,
                    "growth_stage": inf_res["growth_stage"]
                }
            }
        }
    except Exception as e:
        logger.error(f"❌ 계측 API 가동 중 예외 에러: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"계측 연산 에러: {str(e)}")


@app.post("/api/v1/logs")
def save_measurement_log(req: LogCreateRequest, db: Session = Depends(get_db)):
    """
    사용자가 마우스 드래그로 완벽하게 수정한 최종 보정 cm 치수와 
    꼭짓점 비율 좌표를 DB에 정합성 있게 영구 적재합니다.
    """
    try:
        logger.info(f"📥 최종 보정 계측 기록 저장 의뢰: 파일명={req.image_name}")
        
        # 1. 정규화 좌표 목록을 원래 픽셀 좌표로 환산하여 텍스트 저장용 준비
        restored_kps = []
        for kp in req.keypoints:
            if isinstance(kp, dict):
                # 딕셔너리 포맷 {'x': ..., 'y': ...} 처리
                x_val = kp.get('x', kp.get('0', 0.0))
                y_val = kp.get('y', kp.get('1', 0.0))
            elif isinstance(kp, (list, tuple)) and len(kp) >= 2:
                # 리스트 포맷 [x, y] 처리
                x_val = kp[0]
                y_val = kp[1]
            else:
                x_val = 0.0
                y_val = 0.0
            
            restored_kps.append([
                x_val * req.original_width,
                y_val * req.original_height
            ])
            
        # 파일명별 동적 카메라 메타데이터 및 픽셀당 mm 스케일 동적 바인딩
        is_outdoor = "TimePhoto" in req.image_name or "1280" in req.image_name
        camera_make = "Outdoor" if is_outdoor else "Aquaculture"
        camera_model = "Wando Outdoor Cam" if is_outdoor else "Fixed Sensor v1"
        
        # 2. MeasurementLog ORM 인스턴스 생성
        # [계층형 단위 분기] 유생(Larva)인 경우: 프론트엔드가 보내는 값이 이미 mm 단위이므로 ×10 변환 생략
        #                   성어인 경우: cm → mm 변환 (×10.0) 적용
        if req.growth_stage == "Larva":
            # 유생: mm 값이 predicted_length_cm 필드에 담겨 옴 (프론트엔드가 mm 단위 전송)
            predicted_len_mm = req.predicted_length_cm  # 이미 mm 단위
            predicted_h_mm = req.predicted_height_cm    # 이미 mm 단위
            logger.info(f"🔬 [유생 DB 적재] mm 값 직접 적재: 체장={predicted_len_mm}mm, 체고={predicted_h_mm}mm (×10 변환 생략)")
        else:
            predicted_len_mm = req.predicted_length_cm * 10.0
            predicted_h_mm = req.predicted_height_cm * 10.0

        # [실시간 수동 캘리브레이션 픽셀 스케일 동적 정합 보정]
        pixel_scale_mm_px = 0.0
        try:
            import math
            total_px = 0.0
            if len(restored_kps) >= 7:
                for i in range(4):
                    x1, y1 = restored_kps[i]
                    x2, y2 = restored_kps[i+1]
                    total_px += math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
            elif len(restored_kps) >= 4:
                x1, y1 = restored_kps[0]
                x2, y2 = restored_kps[1]
                total_px = math.sqrt((x2 - x1)**2 + (y2 - y1)**2)
                
            if total_px > 0:
                pixel_scale_mm_px = predicted_len_mm / total_px
                logger.info(f"⚖️ [DB 적재 스케일 동적 정밀화] 실제 화소거리={total_px:.2f}px, 체장={predicted_len_mm:.2f}mm -> 스케일: {pixel_scale_mm_px:.6f} mm/px")
            else:
                from backend.scale_calculator import get_pixel_to_cm_ratio
                ratio = get_pixel_to_cm_ratio(req.image_name, req.original_width)
                pixel_scale_mm_px = ratio * 10.0
        except Exception as e:
            logger.warning(f"DB 적재 중 화소 스케일 정밀화 실패 (기본값 폴백): {e}")
            from backend.scale_calculator import get_pixel_to_cm_ratio
            ratio = get_pixel_to_cm_ratio(req.image_name, req.original_width)
            pixel_scale_mm_px = ratio * 10.0
        
        log_entry = MeasurementLog(
            image_name=req.image_name,
            growth_stage=req.growth_stage,
            predicted_length_mm=predicted_len_mm,
            predicted_height_mm=predicted_h_mm,
            gd_length_mm=None,
            confidence=req.confidence,
            camera_make=camera_make,
            camera_model=camera_model,
            focal_length_mm=None,
            pixel_scale_mm_px=pixel_scale_mm_px,
            normal_vector="[0, 0, -1]",
            keypoints_json=json.dumps(restored_kps),
            notes=req.notes
        )
        
        db.add(log_entry)
        db.commit()
        
        logger.info(f"💾 최종 보정 계측 기록 영구 적재 완료: 로그 ID={log_entry.id}, 보정 체장={req.predicted_length_cm}{'mm' if req.growth_stage == 'Larva' else 'cm'}")
        return {"status": "success", "message": f"성공적으로 {req.image_name}에 대한 최종 보정 계측 기록이 적재되었습니다."}
        
    except Exception as e:
        db.rollback()
        logger.error(f"❌ 최종 기록 적재 중 데이터베이스 예외 에러: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"DB 적재 실패: {str(e)}")

@app.post("/api/v1/measured_samples")
def save_measured_sample(req: MeasuredSampleCreateRequest, db: Session = Depends(get_db)):
    """
    [신설] 명함/A4 사물 상대 비율 계측 데이터를 데이터베이스(Supabase)와 
    local dataset.csv 파일에 동시에 이중 적재하여 안전하게 데이터셋을 확보합니다.
    """
    try:
        import csv
        import math
        logger.info(f"📥 [사물 상대비율 적재 의뢰] 파일명={req.image_name}, 객체명={req.input_name}, 세션={req.session_id}")
        
        # 1. 로컬 CSV 파일 적재
        csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "dataset.csv"))
        file_exists = os.path.exists(csv_path)
        
        headers = [
            "session_id", "image_name", "input_name",
            "lt_x", "lt_y", "rt_x", "rt_y", "rb_x", "rb_y", "lb_x", "lb_y",
            "ruler_type", "ratio", "real_cm_w", "real_cm_h", "img_w", "img_h"
        ]
        
        with open(csv_path, mode="a", encoding="utf-8", newline="") as f:
            writer = csv.writer(f)
            if not file_exists or os.path.getsize(csv_path) == 0:
                writer.writerow(headers)
            
            writer.writerow([
                req.session_id, req.image_name, req.input_name,
                req.lt_x, req.lt_y, req.rt_x, req.rt_y, req.rb_x, req.rb_y, req.lb_x, req.lb_y,
                req.ruler_type, req.ratio, req.real_cm_w, req.real_cm_h, req.img_w, req.img_h
            ])
            
        logger.info(f"💾 [CSV 적재 완료] 세션={req.session_id}, 객체={req.input_name}, 비율={req.ratio:.4f}")

        # 2. Supabase 원격 PostgreSQL 데이터베이스 적재 (MeasuredSample 매핑)
        # 꼭짓점 2D 직선 픽셀 실측폭 계산
        dx_w = (req.rt_x - req.lt_x) * req.img_w
        dy_w = (req.rt_y - req.lt_y) * req.img_h
        w_px = math.sqrt(dx_w**2 + dy_w**2)

        dx_h = (req.lb_x - req.lt_x) * req.img_w
        dy_h = (req.lb_y - req.lt_y) * req.img_h
        h_px = math.sqrt(dx_h**2 + dy_h**2)

        is_card = "기준물" in req.input_name or "card" in req.input_name.lower() or "ruler" in req.input_name.lower()

        if is_card:
            card_w_px = w_px
            card_h_px = h_px
            ratio_w = 1.0
            ratio_h = 1.0
        else:
            ratio_w = req.ratio
            ratio_h = req.ratio
            card_w_px = w_px / ratio_w if ratio_w > 0 else w_px
            card_h_px = h_px / ratio_h if ratio_h > 0 else h_px

        sample_entry = MeasuredSample(
            image_name=req.image_name,
            object_name=req.input_name,
            ruler_type=req.ruler_type,
            card_pixel_dims=json.dumps([float(card_w_px), float(card_h_px)]),
            object_pixel_dims=json.dumps([float(w_px), float(h_px)]),
            relative_ratio=json.dumps([float(ratio_w), float(ratio_h)]),
            final_cm_dims=json.dumps([float(req.real_cm_w), float(req.real_cm_h)])
        )

        db.add(sample_entry)
        db.commit()

        logger.info(f"💾 [Supabase DB 적재 완료] MeasuredSample ID={sample_entry.id}, 객체={req.input_name}")
        return {"status": "success", "message": f"성공적으로 {req.input_name} 계측 정보가 DB와 CSV에 이중 적재되었습니다."}
        
    except Exception as e:
        db.rollback()
        logger.error(f"❌ 사물 데이터셋 적재 중 예외 에러: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"저장 실패: {str(e)}")



@app.get("/health")
def health_check():
    return {"status": "ok", "message": "FastAPI server is running"}


@app.get("/api/v1/logs")
def get_logs_endpoint(db: Session = Depends(get_db)):
    """
    돌돔의 축적된 계측 분석 기록과 [신설] 사물 계측 마이닝 데이터를 통합하여 
    실시간 역순으로 로드하여 반환합니다. (프론트 UI 자동 연동 싱크)
    """
    try:
        # 1. 기존 돌돔 로그 로드
        logs = db.query(MeasurementLog).order_by(MeasurementLog.created_at.desc()).all()
        result = []
        for log in logs:
            # [계층형 단위 분기] 유생(Larva)이면 mm 단위 보존, 성어이면 cm 변환
            if log.growth_stage == "Larva":
                display_length = round(log.predicted_length_mm, 2)  # mm 그대로
                display_height = round(log.predicted_height_mm, 2)  # mm 그대로
                display_unit = "mm"
            else:
                display_length = round(log.predicted_length_mm / 10.0, 2)  # mm → cm
                display_height = round(log.predicted_height_mm / 10.0, 2)  # mm → cm
                display_unit = "cm"
            
            result.append({
                "id": log.id,
                "type": "fish",
                "image_name": log.image_name,
                "species": log.species,
                "growth_stage": log.growth_stage,
                "predicted_length": display_length,
                "predicted_height": display_height,
                "unit": display_unit,
                # 하위 호환 레거시 필드
                "predicted_length_cm": round(log.predicted_length_mm / 10.0, 2),
                "predicted_height_cm": round(log.predicted_height_mm / 10.0, 2),
                "gd_length_cm": None,
                "confidence": log.confidence,
                "camera_make": log.camera_make,
                "camera_model": log.camera_model,
                "pixel_scale_mm_px": log.pixel_scale_mm_px,
                "normal_vector": log.normal_vector,
                "keypoints": json.loads(log.keypoints_json),
                "notes": log.notes or "",
                "created_at": log.created_at.strftime("%Y-%m-%d %H:%M:%S")
            })
            
        # 2. [신설] 사물 계측 마이닝 로그 로드 및 포맷 통합 (원격 Supabase DB에서 복구)
        samples = db.query(MeasuredSample).order_by(MeasuredSample.created_at.desc()).all()
        for sample in samples:
            try:
                final_cm = json.loads(sample.final_cm_dims)
                real_cm_w = final_cm[0]
                real_cm_h = final_cm[1]
                relative_ratio = json.loads(sample.relative_ratio)
                ratio = relative_ratio[0]
            except Exception:
                ratio = 1.0
                real_cm_w = 0.0
                real_cm_h = 0.0

            ruler_type = sample.ruler_type or "Business_Card"
            ruler_disp = "명함"
            if ruler_type == "A4_Paper":
                ruler_disp = "A4"
            elif ruler_type:
                ruler_disp = ruler_type.replace("_", " ")

            result.append({
                "id": sample.id,
                "type": "object",
                "image_name": sample.image_name,
                "species": sample.object_name,
                "growth_stage": f"사물 ({ruler_disp})",
                "predicted_length_cm": round(real_cm_w, 2),
                "predicted_height_cm": round(real_cm_h, 2),
                "gd_length_cm": None,
                "confidence": 1.0,
                "camera_make": "DB Scaler",
                "camera_model": "Ratio Mining",
                "pixel_scale_mm_px": 0.0,
                "normal_vector": f"비율:{ratio:.2f}",
                "keypoints": [],
                "notes": getattr(sample, "notes", ""),
                "created_at": sample.created_at.strftime("%Y-%m-%d %H:%M:%S")
            })
            
        # 시간 역순 정렬 (DESC)
        result.sort(key=lambda x: x["created_at"], reverse=True)
        return result
    except Exception as e:
        db.rollback()
        logger.error(f"❌ 누적 기록 목록 로드 중 에러: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/api/v1/logs/{log_id}")
def delete_log_endpoint(log_id: int, type: str = "fish", db: Session = Depends(get_db)):
    """
    선택한 계측 기록 이력(돌돔 혹은 사물 데이터셋)을 영구적으로 지웁니다.
    """
    try:
        if type == "object":
            # CSV 삭제 대응: session_id와 input_name의 해시값(log_id)이 매치하지 않는 행들만 필터링하여 재작성
            import csv
            csv_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "dataset.csv"))
            deleted = False
            
            # 기본 헤더값 정의 (파일 복구 및 DictWriter 에러 방지용)
            default_headers = [
                "session_id", "image_name", "input_name",
                "lt_x", "lt_y", "rt_x", "rt_y", "rb_x", "rb_y", "lb_x", "lb_y",
                "ruler_type", "ratio", "real_cm_w", "real_cm_h", "img_w", "img_h"
            ]
            
            if os.path.exists(csv_path) and os.path.getsize(csv_path) > 0:
                rows = []
                fieldnames = default_headers
                with open(csv_path, mode="r", encoding="utf-8") as f:
                    reader = csv.DictReader(f)
                    fieldnames = reader.fieldnames or default_headers
                    for row in reader:
                        if not row or not row.get("session_id"):
                            continue
                        row_id = hash(row.get("session_id", "") + row.get("input_name", "")) & 0xfffffff
                        if row_id == log_id:
                            deleted = True
                        else:
                            rows.append(row)
                
                if deleted:
                    with open(csv_path, mode="w", encoding="utf-8", newline="") as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(rows)
            
            if not deleted:
                # 404 폴백 대신 성공 상태로 보정하여 만약 CSV를 강제 클리어했더라도 프론트 오동작을 원천 방어합니다.
                return {"status": "success", "message": "해당 이력이 없거나 이미 삭제되었습니다."}
            return {"status": "success", "message": f"성공적으로 사물 계측 기록을 CSV 파일에서 완벽히 삭제했습니다."}
        else:
            log_entry = db.query(MeasurementLog).filter(MeasurementLog.id == log_id).first()
            if not log_entry:
                raise HTTPException(status_code=404, detail="해당 ID의 계측 이력을 찾을 수 없습니다.")
            db.delete(log_entry)
            db.commit()
            return {"status": "success", "message": f"성공적으로 {log_id}번의 계측 이력을 완벽히 삭제했습니다."}
    except HTTPException as he:
        raise he
    except Exception as e:
        logger.error(f"❌ 이력 삭제 도중 데이터베이스 에러: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# 프론트엔드 정적 서빙 마운트
FRONTEND_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend"))
if os.path.exists(FRONTEND_DIR):
    app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    logger.info(f"✔ 웹 리소스 연동 완료: {FRONTEND_DIR} 경로를 웹 루트로 서비스합니다.")
else:
    logger.warning(f"⚠️ 경고: 프론트엔드 폴더 {FRONTEND_DIR}가 검출되지 않아 UI 웹페이지를 띄울 수 없습니다.")
