# -*- coding: utf-8 -*-
import os
import sys
from ultralytics import YOLO

def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.abspath(os.path.join(script_dir, ".."))
    
    model_path = os.path.join(project_root, "backend", "card_best.pt")
    
    if not os.path.exists(model_path):
        print(f"❌ 오류: 모델 파일({model_path})을 찾을 수 없습니다.")
        sys.exit(1)
        
    print(f"🧠 모델 가중치 로드 중: {model_path}")
    model = YOLO(model_path)
    
    print("🚀 ONNX 포맷 경량화 변환을 개시합니다 (imgsz=640)...")
    try:
        # ONNX 형식으로 내보내기 진행 (imgsz=640)
        export_path = model.export(format="onnx", imgsz=640)
        print("\n" + "="*60)
        print("🎉 ONNX 모델 변환이 완벽하게 완료되었습니다!")
        print(f"📁 생성된 ONNX 모델 경로: {export_path}")
        print("="*60)
        
        # 생성된 파일 확인
        onnx_expected = os.path.join(project_root, "backend", "card_best.onnx")
        if os.path.exists(onnx_expected):
            print(f"✔ backend/card_best.onnx 파일이 정상적으로 배치되었습니다. (크기: {os.path.getsize(onnx_expected)} 바이트)")
        else:
            print("⚠️ 경고: 변환은 완료되었으나 backend 디렉토리 아래에 card_best.onnx가 직접 위치하지 않을 수 있습니다. 수동 배치 확인 필요.")
            
    except Exception as e:
        print(f"❌ ONNX 변환 중 치명적 에러 발생: {e}")
        print("💡 변환에 필요한 의존성(onnx)이 누락되었을 수 있습니다. ultralytics에서 자동 설치를 시도했지만 실패한 경우, pip install onnx를 실행하세요.")
        sys.exit(1)

if __name__ == '__main__':
    main()
