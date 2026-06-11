import os
import logging
from sqlalchemy import create_engine, Column, Integer, String, Float, Text, DateTime, func, text
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from dotenv import load_dotenv

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("fish-length-detector")

# .env 파일 로드
load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
if not DATABASE_URL:
    raise RuntimeError("❌ [환경 설정 오류] DATABASE_URL이 환경 변수 또는 .env 파일에 구성되지 않았습니다.")

logger.info("Database connection starting to Supabase PostgreSQL...")

use_sqlite = False
try:
    # 3초 타임아웃을 주어 Supabase 응답 지연 시 빠른 로컬 SQLite 전환 보장
    engine = create_engine(DATABASE_URL, connect_args={"timeout": 3})
    # 실제 연결 테스트 실행
    with engine.connect() as conn:
        conn.execute(text("SELECT 1"))
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info("🎯 [성공] Supabase PostgreSQL 데이터베이스에 정상적으로 연결되었습니다.")
except Exception as e:
    logger.warning(f"⚠️ [Supabase 연결 실패] 클라우드 DB 연결 실패로 인해 로컬 SQLite DB(fish_logs.db)로 자동 폴백합니다. 오류: {e}")
    use_sqlite = True

if use_sqlite:
    sqlite_url = "sqlite:///fish_logs.db"
    engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
    SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    logger.info("💾 [성공] 로컬 SQLite DB 연결이 수립되었습니다.")


Base = declarative_base()

class MeasurementLog(Base):
    __tablename__ = "measurement_logs"

    id = Column(Integer, primary_key=True, index=True)
    image_name = Column(String(255), nullable=False)
    growth_stage = Column(String(20), nullable=False)  # 'Larva' (돌돔유생) 또는 'Juvenile' (돌돔치어)

    @property
    def species(self):
        return "수산물"
    predicted_length_mm = Column(Float, nullable=False)
    predicted_height_mm = Column(Float, nullable=False)
    gd_length_mm = Column(Float, nullable=True)  # 데이터셋 매핑 정답(Ground Truth) 실제 체장
    confidence = Column(Float, nullable=False)
    camera_make = Column(String(100), nullable=True)
    camera_model = Column(String(100), nullable=True)
    focal_length_mm = Column(Float, nullable=True)
    pixel_scale_mm_px = Column(Float, nullable=True)
    normal_vector = Column(String(100), nullable=True)
    keypoints_json = Column(Text, nullable=False)  # 2D/3D 키포인트 좌표 저장 (JSON 텍스트)
    notes = Column(Text, nullable=True)  # 사용자 작성 계측 메모
    created_at = Column(DateTime, default=func.now())

class MeasuredSample(Base):
    __tablename__ = "measured_samples"

    id = Column(Integer, primary_key=True, index=True)
    image_name = Column(String(255), nullable=False)
    object_name = Column(String(100), nullable=False)
    ruler_type = Column(String(50), default="Business_Card") # [신설] 기준물 종류 (Business_Card 또는 A4_Paper)
    card_pixel_dims = Column(Text, nullable=False)    # "[card_w_px, card_h_px]" 형태의 JSON 텍스트
    object_pixel_dims = Column(Text, nullable=False)  # "[obj_w_px, obj_h_px]" 형태의 JSON 텍스트
    relative_ratio = Column(Text, nullable=False)     # "[ratio_w, ratio_h]" 형태의 JSON 텍스트 (사물/명함 비율)
    final_cm_dims = Column(Text, nullable=False)      # "[cm_w, cm_h]" 형태의 JSON 텍스트 (최종cm)
    created_at = Column(DateTime, default=func.now())

def init_db():
    global engine, SessionLocal
    try:
        Base.metadata.create_all(bind=engine)
        logger.info("데이터베이스 테이블 초기화가 완료되었습니다.")
    except Exception as e:
        logger.error(f"❌ 테이블 초기화 실패 (SQLite 폴백 재시도): {e}")
        sqlite_url = "sqlite:///fish_logs.db"
        engine = create_engine(sqlite_url, connect_args={"check_same_thread": False})
        SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
        Base.metadata.create_all(bind=engine)
        logger.info("💾 [폴백] 로컬 SQLite DB 테이블 초기화 완수.")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
