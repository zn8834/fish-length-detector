# -*- coding: utf-8 -*-
import os
import sys
from ultralytics import YOLO

def main():
    # 프로젝트 루트 및 경로 정밀 탐색
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    model_path = os.path.join(project_root, "backend", "card_best.pt")
    data_yaml_path = os.path.join(project_root, "object_dataset", "data.yaml")
    
    if not os.path.exists(model_path):
        print(f"❌ 오류: 모델 파일({model_path})을 찾을 수 없습니다.")
        sys.exit(1)
        
    if not os.path.exists(data_yaml_path):
        print(f"❌ 오류: 데이터 설정 파일({data_yaml_path})을 찾을 수 없습니다.")
        sys.exit(1)
        
    print(f"🧠 모델 가중치 로드 중: {model_path}")
    model = YOLO(model_path)
    
    print(f"📊 검증 데이터 평가 진행 중 (데이터셋 경로: {data_yaml_path})")
    
    # ultralytics의 val 함수 구동
    # 상대 경로 해결을 위해 object_dataset 디렉토리로 임시 작업 폴더 변경 후 실행
    original_cwd = os.getcwd()
    try:
        os.chdir(os.path.join(project_root, "object_dataset"))
        results = model.val(
            data=data_yaml_path,
            imgsz=640,
            plots=False,
            verbose=True
        )
        
        # 결과 리포트 출력
        print("\n" + "="*60)
        print("🎉 YOLOv8-Pose 사물 꼭짓점 정밀 모델 검증 결과")
        print("="*60)
        
        # Bounding Box 평가 수치
        print("[1] Bounding Box 검출 지표:")
        print(f"  - mAP50:     {results.box.map50:.4f}")
        print(f"  - mAP50-95:  {results.box.map:.4f}")
        
        # Pose (Keypoint) 평가 수치
        print("\n[2] Keypoint 꼭짓점 추론 지표:")
        print(f"  - mAP50:     {results.pose.map50:.4f}")
        print(f"  - mAP50-95:  {results.pose.map:.4f}")
        
        # 클래스별 상세 분석 (0: ruler_card, 1: target_object)
        names = results.names
        print("\n[3] 클래스별 상세 성능 (Box / Keypoint mAP50-95):")
        for idx, name in names.items():
            box_score = results.box.maps[idx] if idx < len(results.box.maps) else 0.0
            pose_score = results.pose.maps[idx] if idx < len(results.pose.maps) else 0.0
            print(f"  - 클래스 {idx} ({name}):")
            print(f"    * Box mAP50-95: {box_score:.4f}")
            print(f"    * Pose mAP50-95: {pose_score:.4f}")
            
        print("="*60)
        
    except Exception as e:
        print(f"❌ 검증 실행 중 에러 발생: {e}")
    finally:
        os.chdir(original_cwd)

if __name__ == '__main__':
    main()
