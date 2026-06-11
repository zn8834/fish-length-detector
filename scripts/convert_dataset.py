import os
import json
import random
import sys
from collections import defaultdict

# Windows CP949 인코딩 콘솔에서의 이모지 출력 에러 방지
if sys.stdout.encoding != 'utf-8':
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

def convert_coco_to_yolo_pose(label_dir, output_dir, split_ratio=0.8, seed=42):
    """
    COCO 포맷 분할 JSON 파일들(gbt_fish_dtset1.json ~ dtset4.json)을 스캔하여
    돌돔(category_id == 5) 데이터만 필터링하고, YOLO Pose 표준 정규화 양식으로 변환합니다.
    이미지 파일이 부재한 상태에서도 단독으로 실행되어 라벨 텍스트(.txt)를 생성합니다.
    """
    # 난수 시드 고정 (재현성 보장)
    random.seed(seed)

    # 출력 디렉터리 경로 설정
    train_label_dir = os.path.join(output_dir, "labels", "train")
    val_label_dir = os.path.join(output_dir, "labels", "val")
    
    os.makedirs(train_label_dir, exist_ok=True)
    os.makedirs(val_label_dir, exist_ok=True)

    print("=" * 60)
    print("🐟 돌돔(Rock Bream) 전용 YOLO Pose 라벨 데이터 변환기 구동")
    print(f"입력 경로: {label_dir}")
    print(f"출력 경로 (Train): {train_label_dir}")
    print(f"출력 경로 (Val): {val_label_dir}")
    print("=" * 60)

    # 스캔할 파일 목록 지정 (gbt_fish_dtset1.json ~ gbt_fish_dtset4.json)
    target_files = [f"gbt_fish_dtset{i}.json" for i in range(1, 5)]
    
    all_images_meta = {}
    rock_bream_annotations = defaultdict(list)
    
    total_images_scanned = 0
    total_annotations_scanned = 0
    total_rock_bream_found = 0

    # 1. 모든 JSON 파일 순차 스캔
    for file_name in target_files:
        json_path = os.path.join(label_dir, file_name)
        if not os.path.exists(json_path):
            print(f"[⚠️ 경고] {file_name} 파일이 디렉터리에 존재하지 않아 스킵합니다.")
            continue
        
        print(f"🔍 {file_name} 파싱 중...")
        try:
            with open(json_path, 'r', encoding='utf-8') as f:
                coco_data = json.load(f)
        except Exception as e:
            print(f"[❌ 에러] {file_name} 파싱 중 오류가 발생했습니다: {e}")
            continue

        images = coco_data.get("images", [])
        annotations = coco_data.get("annotations", [])

        total_images_scanned += len(images)
        total_annotations_scanned += len(annotations)

        # 이미지 메타데이터 매핑 (id -> {width, height, file_name})
        for img in images:
            img_id = img["id"]
            # 고유 키 생성을 위해 파일명과 파일 ID 결합하여 중복 방지
            all_images_meta[img_id] = {
                "file_name": os.path.basename(img["file_name"]),
                "width": img["width"],
                "height": img["height"]
            }

        # 돌돔(category_id == 5) 어노테이션 추출 및 이미지 ID별 그룹화
        for ann in annotations:
            if ann.get("category_id") == 5:
                img_id = ann["image_id"]
                rock_bream_annotations[img_id].append(ann)
                total_rock_bream_found += 1

    print("-" * 60)
    print(f"📊 스캔 요약 정보:")
    print(f"- 전체 이미지 수: {total_images_scanned:,}장")
    print(f"- 전체 어노테이션 수: {total_annotations_scanned:,}건")
    print(f"- 검출된 돌돔(Rock bream) 어노테이션 수: {total_rock_bream_found:,}건")
    print(f"- 돌돔이 포함된 이미지 수: {len(rock_bream_annotations):,}장")
    print("-" * 60)

    if not rock_bream_annotations:
        print("[⚠️ 경고] 검출된 돌돔 데이터가 전혀 없습니다. 변환을 종료합니다.")
        return

    # 2. 이미지 수준에서 Train / Validation 분할 결정
    image_ids = list(rock_bream_annotations.keys())
    random.shuffle(image_ids)
    
    split_index = int(len(image_ids) * split_ratio)
    train_ids = set(image_ids[:split_index])
    val_ids = set(image_ids[split_index:])

    print(f"📦 데이터셋 80/20 분할 비율 적용:")
    print(f"- Train 세트 이미지 수: {len(train_ids)}장")
    print(f"- Validation 세트 이미지 수: {len(val_ids)}장")
    print("-" * 60)

    # 3. YOLO Pose 표준 정규화 및 .txt 파일 생성
    # YOLO Pose 형식:
    # [class_id] [x_center] [y_center] [width] [height] [k1_x] [k1_y] [k1_v] ... [k4_x] [k4_y] [k4_v]
    # 돌돔 단일 클래스이므로 class_id는 0으로 지정합니다.
    
    written_train_files = 0
    written_val_files = 0

    for img_id, anns in rock_bream_annotations.items():
        # 이미지 메타데이터 조회
        meta = all_images_meta.get(img_id)
        if not meta:
            # 메타데이터가 존재하지 않는 예외 상황 처리
            continue

        file_name = meta["file_name"]
        img_w = meta["width"]
        img_h = meta["height"]

        # 파일 확장자 제외하고 .txt 파일명 설정
        base_name, _ = os.path.splitext(file_name)
        txt_filename = f"{base_name}.txt"

        # 분할 세트에 따라 출력 경로 결정
        if img_id in train_ids:
            target_dir = train_label_dir
            written_train_files += 1
        else:
            target_dir = val_label_dir
            written_val_files += 1

        txt_path = os.path.join(target_dir, txt_filename)

        yolo_lines = []
        for ann in anns:
            bbox = ann.get("bbox", [])
            keypoints = ann.get("keypoints", [])

            if len(bbox) < 4 or len(keypoints) < 8:
                # 좌표 데이터가 부실한 경우 스킵
                continue

            # Bounding Box 정규화 ([x_min, y_min, w, h] -> [x_center, y_center, w, h] 0~1 비율값)
            x_min, y_min, w, h = bbox
            x_center = (x_min + w / 2.0) / img_w
            y_center = (y_min + h / 2.0) / img_h
            w_norm = w / img_w
            h_norm = h / img_h

            # 키포인트 정규화 ([x1, y1, x2, y2, x3, y3, x4, y4] -> 0~1 비율값, 가시성 v=2 고정)
            normalized_kps = []
            for idx in range(4):
                kp_x = keypoints[idx * 2] / img_w
                kp_y = keypoints[idx * 2 + 1] / img_h
                kp_v = 2 # Labeled & Visible
                normalized_kps.extend([f"{kp_x:.6f}", f"{kp_y:.6f}", str(kp_v)])

            # YOLO Pose 라인 조립 (돌돔 단일 클래스 인덱스 0 사용)
            line = f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f} " + " ".join(normalized_kps)
            yolo_lines.append(line)

        # 텍스트 파일로 저장
        with open(txt_path, 'w', encoding='utf-8') as txt_file:
            txt_file.write("\n".join(yolo_lines) + "\n")

    print("🎉 YOLO Pose 라벨 데이터 정규화 변환 완료!")
    print(f"- 생성된 Train 라벨 텍스트: {written_train_files}개")
    print(f"- 생성된 Validation 라벨 텍스트: {written_val_files}개")
    print("-" * 60)
    print("💡 향후 원천 이미지 파일을 다운로드받으신 뒤, 아래 폴더에 매칭되는 이미지를 넣어주시면 즉시 학습이 가능합니다:")
    print(f"  👉 Train 이미지 경로: {os.path.join(output_dir, 'images', 'train')}")
    print(f"  👉 Val 이미지 경로: {os.path.join(output_dir, 'images', 'val')}")
    print("=" * 60)

if __name__ == "__main__":
    # 데이터셋 경로 정의
    LABEL_DIR = r"c:\projects\fish-length-detector\New_sample\라벨링데이터"
    OUTPUT_DIR = r"c:\projects\fish-length-detector\dataset"
    
    convert_coco_to_yolo_pose(LABEL_DIR, OUTPUT_DIR)
