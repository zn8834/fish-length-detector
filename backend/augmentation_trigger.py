# -*- coding: utf-8 -*-
import os
import glob
import random
import math
import shutil
import zipfile
import logging
import cv2
import numpy as np

logger = logging.getLogger("fish-length-detector")

def run_augmentation():
    """
    dataset_v2의 31개 원본 이미지와 YOLOv8-Pose 라벨 데이터를 읽어와서
    다양한 조명 왜곡(명암, 대비), 기하학적 변환(대칭, 회전, 이동)을 종합 적용하여
    총 1,000장 규모(992장 증강 + 원본 31장 = 1,023장)의 고정밀 어류 포즈 데이터셋을 자동 빌드합니다.
    """
    logger.info("🚀 [데이터 증강 시작] 7점식 돌돔 포즈 데이터셋 대량 증강 작업을 실행합니다.")
    
    src_dir = r"C:\projects\fish-length-detector\dataset_v2"
    dst_dir = r"C:\projects\fish-length-detector\dataset_v2_augmented"
    
    # 1. 대상 폴더 초기화
    if os.path.exists(dst_dir):
        shutil.rmtree(dst_dir)
    os.makedirs(os.path.join(dst_dir, "train", "images"), exist_ok=True)
    os.makedirs(os.path.join(dst_dir, "train", "labels"), exist_ok=True)
    
    # 2. 이미지 검색
    img_files = glob.glob(os.path.join(src_dir, "train", "images", "*.jpg"))
    if not img_files:
        logger.error("❌ 증강할 원본 이미지를 dataset_v2에서 찾을 수 없습니다.")
        return False
        
    num_originals = len(img_files)
    logger.info(f"📊 원본 이미지 개수: {num_originals}장")
    
    # 각 원본 이미지당 증강할 장수 (32장 증강하여 약 1,000장 확보)
    augs_per_img = 32
    
    total_images_saved = 0
    
    # 난수 고정으로 결과 재현성 확보
    random.seed(42)
    np.random.seed(42)
    
    for img_idx, img_path in enumerate(img_files):
        img_name = os.path.basename(img_path)
        base_name, _ = os.path.splitext(img_name)
        
        # 라벨 파일 매핑
        label_path = os.path.join(src_dir, "train", "labels", f"{base_name}.txt")
        if not os.path.exists(label_path):
            logger.warning(f"⚠️ 라벨 없음 건너뜀: {label_path}")
            continue
            
        # 1) 원본 이미지 및 라벨 로드
        img = cv2.imread(img_path)
        if img is None:
            logger.warning(f"⚠️ 이미지 로드 실패 건너뜀: {img_path}")
            continue
            
        h_img, w_img = img.shape[:2]
        
        # 라벨 파싱
        with open(label_path, "r", encoding="utf-8") as lf:
            lines = lf.readlines()
            
        parsed_annotations = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            class_id = int(parts[0])
            # Bounding Box (normalized x_center, y_center, width, height)
            bbox = [float(p) for p in parts[1:5]]
            
            # Keypoints (x, y, v) 목록 파싱
            kpts = []
            kpt_parts = parts[5:]
            for i in range(0, len(kpt_parts), 3):
                if i + 2 < len(kpt_parts):
                    kx = float(kpt_parts[i])
                    ky = float(kpt_parts[i+1])
                    kv = int(kpt_parts[i+2])
                    kpts.append([kx, ky, kv])
            parsed_annotations.append((class_id, bbox, kpts))
            
        # 2) 원본 저장 (먼저 복사)
        shutil.copy2(img_path, os.path.join(dst_dir, "train", "images", img_name))
        shutil.copy2(label_path, os.path.join(dst_dir, "train", "labels", f"{base_name}.txt"))
        total_images_saved += 1
        
        # 3) 대량 루프 증강 시작 (어려운 사진의 경우 증강 비율을 64장으로 오버샘플링 적용)
        hard_images = {
            "KakaoTalk_20260529_085107465_jpg.rf.27aed1551a76d0620399ab961019c49d",
            "KakaoTalk_20260529_085107465_02_jpg.rf.f542985a6b5e745003163f802b3d6723",
            "279042_objt_rb_2021-01-16_18-18-33-33_002_JPG.rf.ee927c4c468805732bb613e61bc3db93",
            "KakaoTalk_20260529_085107465_04_jpg.rf.2c2c398dd010019bd5bd8cc95fdfc62e",
            "279057_objt_rb_2021-01-16_18-20-55-66_003_JPG.rf.c7ef477ed945767ac5443b5b9beeb65b",
            "279022_objt_rb_2021-01-16_18-18-32-33_002_JPG.rf.056b6040765bdb69afd3a8747ee716ab"
        }
        current_augs = 64 if base_name in hard_images else augs_per_img
        for aug_i in range(current_augs):
            aug_img_name = f"{base_name}_aug_{aug_i:02d}.jpg"
            aug_label_name = f"{base_name}_aug_{aug_i:02d}.txt"
            
            # 독립적 변형을 위해 복제
            work_img = img.copy()
            
            # 무작위 변형 파라미터 생성
            do_flip = random.choice([True, False])
            angle = random.uniform(-25.0, 25.0)  # -25도 ~ +25도 무작위 회전
            scale = random.uniform(0.85, 1.15)  # 0.85배 ~ 1.15배 무작위 크기
            dx = random.randint(-int(w_img * 0.08), int(w_img * 0.08)) # 평행 이동
            dy = random.randint(-int(h_img * 0.08), int(h_img * 0.08))
            
            # 조명 왜곡 (명암비 및 밝기)
            alpha = random.uniform(0.75, 1.25)
            beta = random.uniform(-25.0, 25.0)
            work_img = cv2.convertScaleAbs(work_img, alpha=alpha, beta=beta)
            
            # 회전 및 크기 벼대 매트릭스 계산
            center = (w_img / 2.0, h_img / 2.0)
            M_rot = cv2.getRotationMatrix2D(center, angle, scale)
            
            # 평행 이동 매트릭스 추가 반영
            M_rot[0, 2] += dx
            M_rot[1, 2] += dy
            
            # 기하학적 어핀 변환 적용
            work_img = cv2.warpAffine(work_img, M_rot, (w_img, h_img), borderMode=cv2.BORDER_REPLICATE)
            
            # 만약 좌우 반전이 채택된 경우 반전 적용
            if do_flip:
                work_img = cv2.flip(work_img, 1)
                
            # 라벨 증강 계산
            new_annotations = []
            for class_id, bbox, kpts in parsed_annotations:
                # 7개 키포인트 증강 변환
                new_kpts = []
                for kx, ky, kv in kpts:
                    if kv == 0:
                        # 검출되지 않은 키포인트는 그대로 유지
                        new_kpts.append([0.0, 0.0, 0])
                        continue
                        
                    # 1) 절대 픽셀 좌표 복구
                    px = kx * w_img
                    py = ky * h_img
                    
                    # 2) 회전, 배율 및 평행이동 행렬 연산
                    rx = M_rot[0, 0] * px + M_rot[0, 1] * py + M_rot[0, 2]
                    ry = M_rot[1, 0] * px + M_rot[1, 1] * py + M_rot[1, 2]
                    
                    # 3) 좌우 대칭(Flip) 처리
                    if do_flip:
                        rx = w_img - rx
                        
                    # 4) 정규화 좌표 재변환 및 클리핑 가드
                    norm_x = min(max(rx / w_img, 0.0), 1.0)
                    norm_y = min(max(ry / h_img, 0.0), 1.0)
                    new_kpts.append([norm_x, norm_y, kv])
                    
                # Bounding Box 증강 변환 (회전 후 새로운 경계 사각형 계산)
                # 원본 바운딩 박스의 4개 꼭짓점 계산
                bx_c, by_c, bw, bh = bbox
                x1 = (bx_c - bw / 2.0) * w_img
                y1 = (by_c - bh / 2.0) * h_img
                x2 = (bx_c + bw / 2.0) * w_img
                y2 = (by_c + bh / 2.0) * h_img
                
                corners = np.array([
                    [x1, y1], [x2, y1], [x2, y2], [x1, y2]
                ], dtype=np.float32)
                
                # 회전 매트릭스 적용
                rot_corners = []
                for pt in corners:
                    rx = M_rot[0, 0] * pt[0] + M_rot[0, 1] * pt[1] + M_rot[0, 2]
                    ry = M_rot[1, 0] * pt[0] + M_rot[1, 1] * pt[1] + M_rot[1, 2]
                    if do_flip:
                        rx = w_img - rx
                    rot_corners.append([rx, ry])
                rot_corners = np.array(rot_corners)
                
                # 왜곡 복원 후의 최소/최대 좌표를 추출하여 수평 정렬 바운딩 박스 생성
                new_x1 = np.min(rot_corners[:, 0])
                new_x2 = np.max(rot_corners[:, 0])
                new_y1 = np.min(rot_corners[:, 1])
                new_y2 = np.max(rot_corners[:, 1])
                
                # 클리핑 및 최종 normalized BBox 역산
                new_x1 = min(max(new_x1, 0.0), w_img)
                new_x2 = min(max(new_x2, 0.0), w_img)
                new_y1 = min(max(new_y1, 0.0), h_img)
                new_y2 = min(max(new_y2, 0.0), h_img)
                
                new_bw = (new_x2 - new_x1) / w_img
                new_bh = (new_y2 - new_y1) / h_img
                new_bx_c = ((new_x1 + new_x2) / 2.0) / w_img
                new_by_c = ((new_y1 + new_y2) / 2.0) / h_img
                
                new_bbox = [new_bx_c, new_by_c, new_bw, new_bh]
                new_annotations.append((class_id, new_bbox, new_kpts))
                
            # 4) 증강된 이미지 및 라벨 물리 파일로 저장
            cv2.imwrite(os.path.join(dst_dir, "train", "images", aug_img_name), work_img)
            
            # 라벨 파일 쓰기
            with open(os.path.join(dst_dir, "train", "labels", aug_label_name), "w", encoding="utf-8") as out_lf:
                for class_id, bbox, kpts in new_annotations:
                    kpts_str = " ".join([f"{kp[0]:.6f} {kp[1]:.6f} {kp[2]}" for kp in kpts])
                    out_lf.write(f"{class_id} {bbox[0]:.6f} {bbox[1]:.6f} {bbox[2]:.6f} {bbox[3]:.6f} {kpts_str}\n")
            total_images_saved += 1
            
    # 4. data.yaml 복사 및 포맷 수정
    yaml_src = os.path.join(src_dir, "data.yaml")
    yaml_dst = os.path.join(dst_dir, "data.yaml")
    if os.path.exists(yaml_src):
        # 학습에 즉시 적합하도록 경로 수정
        with open(yaml_src, "r", encoding="utf-8") as yf:
            yaml_lines = yf.readlines()
        
        with open(yaml_dst, "w", encoding="utf-8") as yf:
            for line in yaml_lines:
                if line.startswith("train:"):
                    yf.write("train: ./train/images\n")
                elif line.startswith("val:"):
                    yf.write("val: ./train/images\n")  # 데이터 적을 시 train을 validation으로 공용 사용
                elif line.startswith("test:"):
                    yf.write("test: ./train/images\n")
                else:
                    yf.write(line)
        logger.info("💾 data.yaml 경로 맞춤 자동 변환 완료")
        
    # 5. 최종 결과물 ZIP 압축 파일 자동 빌드 (코랩 업로드 즉시 지원용)
    zip_path = r"C:\projects\fish-length-detector\dataset_v2_augmented.zip"
    if os.path.exists(zip_path):
        os.remove(zip_path)
        
    logger.info("📦 증강 완료된 데이터셋을 1개의 ZIP 압축 파일로 패키징 중입니다...")
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zip_f:
        for root, dirs, files in os.walk(dst_dir):
            for file in files:
                abs_file_path = os.path.join(root, file)
                rel_path = os.path.relpath(abs_file_path, dst_dir)
                zip_f.write(abs_file_path, rel_path)
                
    logger.info(f"✨ [데이터 증강 최종 완료] 총 {total_images_saved}장의 데이터셋 구축 성공!")
    logger.info(f"📂 저장 경로: {dst_dir}")
    logger.info(f"📦 패키지 파일: {zip_path}")
    return True

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_augmentation()
