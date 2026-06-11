# -*- coding: utf-8 -*-
"""
YOLOv8-Pose 고정밀 3차원 호모그래피 데이터셋 증강 및 시각적 검증 엔진 (scripts/augment_dataset.py)

사용법:
  - dataset.csv에 수동 정답지가 누적되면 실행하여 1500장의 이미지+라벨로 증강 패키징을 시작합니다.
  - dataset.csv가 비어있어도 샘플 이미지를 기반으로 10장의 3D 투영 왜곡 프리뷰 이미지(dataset_preview/ 폴더)를 자동 생성하여 알고리즘을 실시간 검증합니다.
"""

import os
import csv
import math
import random
import shutil
import cv2
import numpy as np
import gc
from pathlib import Path

# 콘솔 UTF-8 출력 방어막
import sys
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def get_random_perspective_matrix(w, h, distortion_level="slight", min_scale=0.7, max_scale=1.3):
    """
    3차원 공간상의 회전(Roll, Pitch, Yaw)과 투영을 통해
    물고기의 비대칭 왜곡(머리/꼬리 거리 변화)을 정밀 모사하는 사영 변환 행렬을 만듭니다.
    distortion_level: "flat" (수평), "slight" (약간 틸트), "extreme" (완전히 왜곡)
    """
    # 1. 원본 꼭짓점 (LT, RT, RB, LB)
    src_pts = np.float32([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ])
    
    # 2. 3D 공간 회전 각도 결정 (라디안 단위)
    # Roll (Z축 - 평면 회전): 전 모드 공통 ±30도 적용
    roll = random.uniform(-30.0, 30.0) * math.pi / 180.0
    
    if distortion_level == "flat":
        # Pitch (X축 회전), Yaw (Y축 회전) 거의 없음 (수평 유지)
        pitch = random.uniform(-2.0, 2.0) * math.pi / 180.0
        yaw = random.uniform(-2.0, 2.0) * math.pi / 180.0
        scale = random.uniform(0.85, 1.15)
    elif distortion_level == "slight":
        # Pitch, Yaw 중각 왜곡 (±10도 ~ ±15도)
        pitch = random.choice([random.uniform(-15.0, -10.0), random.uniform(10.0, 15.0)]) * math.pi / 180.0
        yaw = random.choice([random.uniform(-15.0, -10.0), random.uniform(10.0, 15.0)]) * math.pi / 180.0
        scale = random.uniform(0.75, 1.25)
    else:  # extreme (완전히 왜곡된 각도)
        # Pitch, Yaw 극단 왜곡 (±20도 ~ ±30도)
        pitch = random.choice([random.uniform(-30.0, -20.0), random.uniform(20.0, 30.0)]) * math.pi / 180.0
        yaw = random.choice([random.uniform(-30.0, -20.0), random.uniform(20.0, 30.0)]) * math.pi / 180.0
        scale = random.uniform(0.65, 1.35)
        
    # 3. 3D 회전 행렬 구성 (Z * Y * X 순서)
    # R_x (Pitch)
    Rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(pitch), -math.sin(pitch)],
        [0.0, math.sin(pitch), math.cos(pitch)]
    ])
    # R_y (Yaw)
    Ry = np.array([
        [math.cos(yaw), 0.0, math.sin(yaw)],
        [0.0, 1.0, 0.0],
        [-math.sin(yaw), 0.0, math.cos(yaw)]
    ])
    # R_z (Roll)
    Rz = np.array([
        [math.cos(roll), -math.sin(roll), 0.0],
        [math.sin(roll), math.cos(roll), 0.0],
        [0.0, 0.0, 1.0]
    ])
    
    # 합성 3D 회전 행렬
    R = np.dot(Rz, np.dot(Ry, Rx))
    
    # 4. 카메라 투영 투사
    # 초점 거리 f (이미지의 대각선 길이 혹은 가로세로 최대값 수준으로 설정)
    f = math.sqrt(w**2 + h**2)
    cx, cy = w / 2.0, h / 2.0
    
    dst_pts = []
    for (x, y) in src_pts:
        # 중심점 기준 3D 공간상의 좌표 (Z=0 평면)
        X = x - cx
        Y = y - cy
        Z = 0.0
        
        # 3D 회전 적용
        X_rot = R[0, 0] * X + R[0, 1] * Y + R[0, 2] * Z
        Y_rot = R[1, 0] * X + R[1, 1] * Y + R[1, 2] * Z
        Z_rot = R[2, 0] * X + R[2, 1] * Y + R[2, 2] * Z
        
        # 스케일 곱
        X_rot *= scale
        Y_rot *= scale
        
        # 3D 카메라 평면 원근 투영 (Perspective projection)
        divisor = f + Z_rot
        if divisor == 0:
            divisor = 1.0
            
        x_proj = (f * X_rot) / divisor + cx
        y_proj = (f * Y_rot) / divisor + cy
        
        dst_pts.append([x_proj, y_proj])
        
    dst_pts = np.float32(dst_pts)
    
    # 투영 변환 행렬 M 도출
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    return M

def transform_keypoints(kps, M):
    """
    투영 행렬 M을 사용하여 꼭짓점(Keypoint) 좌표를 기하 변환하고 정규화합니다.
    """
    transformed = []
    for (x, y) in kps:
        # 동차 좌표계 변환
        pt = np.array([x, y, 1.0]).reshape(3, 1)
        res = np.dot(M, pt)
        w_factor = res[2, 0]
        if w_factor == 0:
            w_factor = 1.0
        
        tx = res[0, 0] / w_factor
        ty = res[1, 0] / w_factor
        transformed.append([tx, ty])
    return transformed

def draw_visual_markers(img, objects, color_map):
    """
    원근 뒤틀림이 일어난 프리뷰 이미지 상에 칼정합 4대 키포인트 링과 외곽 연결선을 그려줍니다.
    """
    overlay = img.copy()
    for obj_name, kps in objects.items():
        color = color_map.get(obj_name, (0, 255, 0)) # BGR
        
        pts = np.array([[int(kp[0]), int(kp[1])] for kp in kps], dtype=np.int32)
        
        # 1. 투명 영역 사각형 칠하기
        cv2.fillPoly(overlay, [pts], color)
        
        # 2. 경계선 그리기
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        
        # 3. 4대 꼭짓점 원 마킹
        for i, pt in enumerate(pts):
            cv2.circle(img, (pt[0], pt[1]), 8, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(img, (pt[0], pt[1]), 8, color, 2, lineType=cv2.LINE_AA)
            cv2.putText(img, str(i), (pt[0] - 4, pt[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1, cv2.LINE_AA)
            
        # 4. 중심 텍스트 레이블
        cx = int(sum(p[0] for p in pts) / 4.0)
        cy = int(sum(p[1] for p in pts) / 4.0)
        cv2.putText(img, obj_name, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(img, obj_name, (cx - 30, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        
    cv2.addWeighted(overlay, 0.25, img, 0.75, 0, dst=img)

# 글로벌 카운터 정의
augmented_count = 0
preview_count = 0

def process_and_save(image_info):
    """
    개별 원본 이미지 배치를 가공하고 증강 이미지를 저장한 뒤,
    변환 행렬(Homography Matrix)과 이미지 버퍼를 gc.collect()로 수동 비워줍니다.
    """
    global augmented_count, preview_count
    
    sess_id = image_info["sess_id"]
    sess_data = image_info["sess_data"]
    images_dir = image_info["images_dir"]
    output_dir = image_info["output_dir"]
    dirs = image_info["dirs"]
    color_map = image_info["color_map"]
    images_per_session = image_info["images_per_session"]
    
    img_name = sess_data["image_name"]
    img_path = os.path.join(images_dir, img_name)
    
    need_rotation = False
    if not os.path.exists(img_path):
        # rotated_ 접두사가 있는데 실제 파일이 없는 경우, 원본 파일명으로 조회
        if img_name.startswith("rotated_"):
            fallback_name = img_name.replace("rotated_", "")
            fallback_path = os.path.join(images_dir, fallback_name)
            if os.path.exists(fallback_path):
                img_path = fallback_path
                need_rotation = True
                print(f"🔄 [Orientation Recovery] {img_name} 실물이 없어 원본 {fallback_name}을 로드 후 90도 실시간 회전 적용합니다.")
        
        if not need_rotation and not os.path.exists(img_path):
            print(f"⚠️ 원본 사진 {img_name}이 final_doldom_images/에 없어 스킵합니다.")
            return
            
    # Windows 한글 경로 대응 imread 우회 처리 (np.fromfile + cv2.imdecode)
    orig_img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if orig_img is None:
        print(f"❌ {img_name} 이미지 디코딩 실패. 스킵합니다.")
        return
        
    # 세로 사진 회전 보정 (프론트엔드와 1:1 싱크 정합)
    if need_rotation:
        orig_img = cv2.rotate(orig_img, cv2.ROTATE_90_CLOCKWISE)
        
    h, w = orig_img.shape[:2]
    
    print(f"📸 원본 이미지 배치를 시작합니다: {img_name} ({w}x{h})")
    
    # 3가지 왜곡 강도 정의 (Flat 100장, Slight 100장, Extreme 100장 균형 분배)
    distortion_modes = ["flat"] * (images_per_session // 3) + \
                       ["slight"] * (images_per_session // 3) + \
                       ["extreme"] * (images_per_session - 2 * (images_per_session // 3))
                       
    for idx, dist_level in enumerate(distortion_modes):
        # 1) 가상 카메라의 3차원 투영 변환 행렬 획득 (공간 회전 및 핀홀 카메라 원근 투영)
        M = get_random_perspective_matrix(w, h, distortion_level=dist_level)
        
        # 2) 이미지 뒤틀기 실행 (Perspective Warping)
        warped_img = cv2.warpPerspective(orig_img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        
        # 3) 꼭짓점 좌표 역산 및 변환
        warped_objects = {}
        yolo_label_lines = []
        
        for obj_name, kps in sess_data["objects"].items():
            # 0~1 정규화를 픽셀 좌표로 환산
            px_kps = [[k[0] * w, k[1] * h] for k in kps]
            
            # 사형 변환 수행
            trans_px_kps = transform_keypoints(px_kps, M)
            
            # 다시 0~1 정규화값으로 환산
            trans_norm_kps = [[k[0] / w, k[1] / h] for k in trans_px_kps]
            
            # 바운딩박스(BBox) 계산
            xs = [k[0] for k in trans_norm_kps]
            ys = [k[1] for k in trans_norm_kps]
            xmin, xmax = max(0.0, min(xs)), min(1.0, max(xs))
            ymin, ymax = max(0.0, min(ys)), min(1.0, max(ys))
            
            bx_center = (xmin + xmax) / 2.0
            by_center = (ymin + ymax) / 2.0
            bw = xmax - xmin
            bh = ymax - ymin
            
            # YOLOv8-pose 라벨 라인 조립
            # 명함 = 0 (ruler_card), 그 외 사물 = 1 (target_object)
            class_id = 0 if "명함" in obj_name else 1
            
            kps_str = []
            for kp in trans_norm_kps:
                kps_str.extend([f"{kp[0]:.6f}", f"{kp[1]:.6f}", "2"]) # v=2 고정 (가시)
                
            line = f"{class_id} {bx_center:.6f} {by_center:.6f} {bw:.6f} {bh:.6f} " + " ".join(kps_str)
            yolo_label_lines.append(line)
            
            # 프리뷰용 픽셀 좌표 바인딩
            warped_objects[obj_name] = trans_px_kps
        
        # 4) Train/Val 분배 저장 (80/20 비율)
        is_train = random.random() < 0.8
        split_dir = "train" if is_train else "val"
        
        save_name = f"aug_{sess_id}_{idx}"
        save_img_path = os.path.join(output_dir, "images", split_dir, f"{save_name}.jpg")
        save_lbl_path = os.path.join(output_dir, "labels", split_dir, f"{save_name}.txt")
        
        cv2.imwrite(save_img_path, warped_img)
        with open(save_lbl_path, "w", encoding="utf-8") as lf:
            lf.write("\n".join(yolo_label_lines) + "\n")
            
        augmented_count += 1
        
        # 5) 시각적 검증 프리뷰 생성 (최대 10개 강제 추출)
        if preview_count < 10:
            preview_img = warped_img.copy()
            draw_visual_markers(preview_img, warped_objects, color_map)
            
            preview_file_path = os.path.join(dirs["preview"], f"preview_{preview_count}.jpg")
            cv2.imwrite(preview_file_path, preview_img)
            preview_count += 1
            del preview_img
            
        # [메모리 최적화] 변환 행렬 M과 이미지 버퍼 warped_img 삭제 및 gc.collect() 수동 호출
        del M
        del warped_img
        gc.collect()

    # 원본 이미지 버퍼 삭제 및 gc.collect()
    del orig_img
    gc.collect()
    print(f"✔ 배치 완료 및 메모리 회수: {img_name} (현재 누적 증강 이미지: {augmented_count}장)")

def run_augmentation():
    workspace = r"C:\projects\fish-length-detector"
    csv_path = os.path.join(workspace, "backend", "dataset.csv")
    images_dir = os.path.join(workspace, "final_doldom_images")
    
    # 출력 경로 정의
    output_dir = os.path.join(workspace, "object_dataset")
    dirs = {
        "train_img": os.path.join(output_dir, "images", "train"),
        "val_img": os.path.join(output_dir, "images", "val"),
        "train_lbl": os.path.join(output_dir, "labels", "train"),
        "val_lbl": os.path.join(output_dir, "labels", "val"),
        "preview": os.path.join(workspace, "dataset_preview")
    }
    
    # 폴더 구조 초기화
    for d in dirs.values():
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)
        
    print("=" * 60)
    print("🌀 3차원 사영 호모그래피 포즈 데이터셋 패키징 & 증강 엔진 기동")
    print("=" * 60)

    # 1. dataset.csv 데이터 수집
    has_csv_data = os.path.exists(csv_path) and os.path.getsize(csv_path) > 0
    sessions = {}
    
    if has_csv_data:
        print("📂 dataset.csv 정답지 수집 개시...")
        with open(csv_path, mode="r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                sess_id = row.get("session_id")
                if not sess_id or not row.get("lt_x"):
                    continue
                
                if sess_id not in sessions:
                    sessions[sess_id] = {
                        "image_name": row.get("image_name"),
                        "ruler_type": row.get("ruler_type", "Business_Card"),
                        "img_w": float(row.get("img_w", 3840)),
                        "img_h": float(row.get("img_h", 2160)),
                        "objects": {}
                    }
                
                # 꼭짓점 4개 파싱
                kps = [
                    [float(row.get("lt_x")), float(row.get("lt_y"))],
                    [float(row.get("rt_x")), float(row.get("rt_y"))],
                    [float(row.get("rb_x")), float(row.get("rb_y"))],
                    [float(row.get("lb_x")), float(row.get("lb_y"))]
                ]
                
                sessions[sess_id]["objects"][row.get("input_name")] = kps
        
        print(f"✔ 총 {len(sessions)}개의 고유 정답 세션(이미지)을 로드 완료했습니다.")
    
    # 데이터가 없으면 시뮬레이션 데모 모드로 기동!
    if not has_csv_data or len(sessions) == 0:
        print("\n💡 [데모 모드 진입] 수동 정답지가 비어 있어 샘플 이미지로 가상 1500장 증강 및 10장 프리뷰를 시연합니다.")
        # 가상 세션 작성
        sample_img_name = "KakaoTalk_20260526_153339948.jpg"
        sample_img_path = os.path.join(images_dir, sample_img_name)
        
        if not os.path.exists(sample_img_path):
            # 파일이 없으면 final_doldom_images의 첫 번째 이미지 자동 채택
            cands = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if cands:
                sample_img_name = cands[0]
                sample_img_path = os.path.join(images_dir, sample_img_name)
            else:
                print("❌ 원본 이미지를 찾을 수 없어 증강을 중단합니다. 이미지를 업로드해 주세요.")
                return
        
        # 샘플 세션 구성
        sessions["sess_demo_default"] = {
            "image_name": sample_img_name,
            "ruler_type": "Business_Card",
            "img_w": 3024.0,
            "img_h": 4032.0,
            "objects": {
                "명함(기준물)": [[0.350, 0.330], [0.450, 0.330], [0.450, 0.470], [0.350, 0.470]],
                "이클립스": [[0.100, 0.550], [0.900, 0.550], [0.900, 0.700], [0.100, 0.700]],
                "립밤": [[0.150, 0.100], [0.850, 0.100], [0.850, 0.280], [0.150, 0.280]]
            }
        }
    
    # 2. 이미지 합성 및 사형 변환 기동
    total_augmented_target = 1500
    images_per_session = int(total_augmented_target / len(sessions))
    if images_per_session == 0:
        images_per_session = 1
        
    print(f"🚀 각 원천 세션당 {images_per_session}장의 다양한 원근/각도/스케일 왜곡 이미지 합성을 수행합니다.")
    
    # 시각화 색상 정의
    color_map = {
        "명함(기준물)": (246, 130, 59), # BGR 파랑
        "이클립스": (247, 85, 168), # BGR 보라
        "립밤": (129, 185, 16), # BGR 초록
        "사물 1": (247, 85, 168),
        "사물 2": (129, 185, 16)
    }
    
    global augmented_count, preview_count
    augmented_count = 0
    preview_count = 0
    
    # 배치 이미지 정보 객체화
    images = []
    for sess_id, sess_data in sessions.items():
        images.append({
            "sess_id": sess_id,
            "sess_data": sess_data,
            "images_dir": images_dir,
            "output_dir": output_dir,
            "dirs": dirs,
            "color_map": color_map,
            "images_per_session": images_per_session
        })
        
    # [실행 재시작] 배치 순회 및 개별 처리
    for image in images:
        process_and_save(image)

    # 3. 고도화된 data.yaml 재작성
    yaml_path = os.path.join(output_dir, "data.yaml")
    data_yaml = {
        "path": ".",
        "train": "images/train",
        "val": "images/val",
        "kpt_shape": [4, 3],
        "names": {
            0: "ruler_card",
            1: "target_object"
        }
    }
    with open(yaml_path, "w", encoding="utf-8") as yf:
        import yaml
        yaml.safe_dump(data_yaml, yf, default_flow_style=False, allow_unicode=True)

    print("\n" + "="*60)
    print("🎉 [3D 호모그래피 증강 및 데이터셋 패킹 완료]")
    print(f"- 생성된 증강 이미지 수: {augmented_count}장 (YOLOv8-Pose 최적화)")
    print(f"- 생성된 시각 프리뷰 수: {preview_count}장")
    print(f"👉 프리뷰 확인 폴더: {dirs['preview']}")
    print(f"👉 1500장 증강 패키지 파일: {output_dir}")
    print("="*60)

if __name__ == "__main__":
    run_augmentation()
