# -*- coding: utf-8 -*-
import os
import sys

# 프로젝트 루트를 path에 추가하여 모듈 참조 보장
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.abspath(os.path.join(script_dir, ".."))
sys.path.insert(0, project_root)

from backend.model_pipeline import run_object_inference

def main():
    val_images_dir = os.path.join(project_root, "object_dataset", "images", "val")
    if not os.path.exists(val_images_dir):
        print(f"❌ 오류: 검증 이미지 디렉토리({val_images_dir})를 찾을 수 없습니다.")
        sys.exit(1)
        
    image_files = [f for f in os.listdir(val_images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    if not image_files:
        print("❌ 오류: 검증 폴더에 이미지 파일이 없습니다.")
        sys.exit(1)
        
    # 첫 번째 검증 이미지 선택
    test_image_name = image_files[0]
    test_image_path = os.path.join(val_images_dir, test_image_name)
    print(f"📸 테스트 검증 이미지 로드 완료: {test_image_name}")
    
    with open(test_image_path, "rb") as f:
        image_bytes = f.read()
        
    print("🚀 backend.model_pipeline.run_object_inference 호출 중...")
    try:
        detected_objects = run_object_inference(test_image_name, image_bytes)
        
        print("\n" + "="*60)
        print("🔍 사물 실시간 AI 꼭짓점 추론 최종 결과")
        print("="*60)
        
        if not detected_objects:
            print("⚠️ 경고: 검출된 사물이 없습니다. (Simulation Mode 또는 검출 Conf 미만 가능성)")
        else:
            for obj_name, points in detected_objects.items():
                print(f"📦 검출 객체: '{obj_name}'")
                print(f"  - 감지된 꼭짓점 수: {len(points)}개")
                print("  - 정규화 좌표 목록 (LT, RT, RB, LB):")
                for idx, pt in enumerate(points):
                    print(f"    * 꼭짓점 {idx}: [{pt[0]:.4f}, {pt[1]:.4f}]")
                print("-" * 40)
                
        print("="*60)
        print("🎉 추론 파이프라인 무결성 검증 완료!")
        
    except Exception as e:
        print(f"❌ 추론 테스트 중 치명적 예외 발생: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)

if __name__ == '__main__':
    main()
