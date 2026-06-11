# -*- coding: utf-8 -*-
import os
import json
import zipfile
import cv2
import numpy as np
from sqlalchemy import create_engine, text
from dotenv import load_dotenv

def export_supabase_to_yolo():
    # 1. 환경 변수 로드
    load_dotenv()
    DATABASE_URL = os.getenv("DATABASE_URL")
    if not DATABASE_URL:
        print("❌ DATABASE_URL이 설정되지 않았습니다.")
        return
        
    print(f"🔗 데이터베이스 연결 중: {DATABASE_URL}")
    engine = create_engine(DATABASE_URL)
    
    # 2. Supabase measurement_logs 테이블 조회
    with engine.connect() as conn:
        result = conn.execute(text("SELECT image_name, growth_stage, keypoints_json FROM measurement_logs")).fetchall()
        
    print(f"📊 총 {len(result)}개의 계측 기록을 로드했습니다.")
    
    # 임시 디렉토리 생성
    export_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "supabase_export"))
    images_out_dir = os.path.join(export_dir, "images")
    labels_out_dir = os.path.join(export_dir, "labels")
    os.makedirs(images_out_dir, exist_ok=True)
    os.makedirs(labels_out_dir, exist_ok=True)
    
    # 매칭할 원본 이미지 후보 폴더들
    uploads_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend", "uploads"))
    dataset_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "dataset"))
    
    exported_count = 0
    
    for row in result:
        image_name, growth_stage, keypoints_json = row[0], row[1], row[2]
        
        # 이미지 찾기
        img_path = None
        # 1. uploads 폴더 검색
        path_candidate = os.path.join(uploads_dir, image_name)
        if os.path.exists(path_candidate):
            img_path = path_candidate
        else:
            # 2. dataset 및 하위 폴더 재귀 검색
            for root, dirs, files in os.walk(dataset_dir):
                if image_name in files:
                    img_path = os.path.join(root, image_name)
                    break
                    
        if not img_path:
            print(f"⚠️ 이미지를 찾을 수 없어 건너뜁니다: {image_name}")
            continue
            
        # OpenCV로 이미지 읽어 크기 획득
        # Windows 한글 경로 바이패스
        img = cv2.imdecode(np.fromfile(img_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            print(f"❌ 이미지 로드 실패: {img_path}")
            continue
            
        h_img, w_img = img.shape[:2]
        
        # 키포인트 파싱
        try:
            keypoints = json.loads(keypoints_json)
        except Exception as e:
            print(f"❌ 키포인트 JSON 파싱 실패: {image_name} -> {e}")
            continue
            
        if len(keypoints) < 7:
            print(f"⚠️ 키포인트 개수가 부족합니다 ({len(keypoints)}개): {image_name}")
            continue
            
        # 클래스 ID 설정 (Larva = 0, Juvenile = 1)
        class_id = 0 if growth_stage == "Larva" else 1
        
        # 바운딩 박스 복원 (꼭짓점 최대/최소 기반 10% 마진 적용)
        x_coords = [kp[0] for kp in keypoints]
        y_coords = [kp[1] for kp in keypoints]
        
        x_min, x_max = min(x_coords), max(x_coords)
        y_min, y_max = min(y_coords), max(y_coords)
        
        bw = (x_max - x_min) * 1.1
        bh = (y_max - y_min) * 1.1
        bx_c = (x_min + x_max) / 2.0
        by_c = (y_min + y_max) / 2.0
        
        # 경계선 예외 방어
        bw = min(bw, w_img)
        bh = min(bh, h_img)
        
        # YOLO 규격 정규화 (0~1)
        x_center_norm = bx_c / w_img
        y_center_norm = by_c / h_img
        width_norm = bw / w_img
        height_norm = bh / h_img
        
        # YOLOv8-Pose 라벨 문자열 조합
        # 포맷: class_id x_center y_center width height [kp1_x kp1_y visibility] ...
        label_line = f"{class_id} {x_center_norm:.6f} {y_center_norm:.6f} {width_norm:.6f} {height_norm:.6f}"
        
        for kp in keypoints[:7]:
            kp_x_norm = kp[0] / w_img
            kp_y_norm = kp[1] / h_img
            visibility = 2 # 모든 키포인트는 사람이 마우스로 수동 보정했으므로 확실히 노출됨(2) 처리
            label_line += f" {kp_x_norm:.6f} {kp_y_norm:.6f} {visibility}"
            
        # 이미지 복사 및 라벨 텍스트 생성
        base_name, _ = os.path.splitext(image_name)
        
        # 이미지 저장
        out_img_path = os.path.join(images_out_dir, image_name)
        cv2.imencode(os.path.splitext(image_name)[1], img)[1].tofile(out_img_path)
        
        # 라벨 파일 쓰기
        out_lbl_path = os.path.join(labels_out_dir, f"{base_name}.txt")
        with open(out_lbl_path, "w", encoding="utf-8") as f_lbl:
            f_lbl.write(label_line + "\n")
            
        exported_count += 1
        print(f"   [성공] {image_name} -> {base_name}.txt 변환 완료.")
        
    # ZIP 패키징
    zip_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "supabase_dataset_incremental.zip"))
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
        for root, dirs, files in os.walk(export_dir):
            for file in files:
                file_abs_path = os.path.join(root, file)
                # 상대 경로 계산
                rel_path = os.path.relpath(file_abs_path, export_dir)
                zipf.write(file_abs_path, rel_path)
                
    # 정리
    import shutil
    shutil.rmtree(export_dir, ignore_errors=True)
    
    print("\n" + "="*50)
    print(f"🎉 데이터 마이닝 추출 패키징 완료!")
    print(f"💾 추출된 파일 수: {exported_count}쌍")
    print(f"💾 최종 압축 패키지: {zip_path}")
    print("="*50)

if __name__ == "__main__":
    export_supabase_to_yolo()
