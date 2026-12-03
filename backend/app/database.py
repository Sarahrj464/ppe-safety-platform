from sqlalchemy import create_engine, Column, Integer, String, DateTime, Float
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent   # backend/
DB_PATH = BASE_DIR / "violations.db"

engine = create_engine(f"sqlite:///{DB_PATH}", connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(bind=engine, autoflush=False)
Base = declarative_base()

class Violation(Base):
    __tablename__ = "violations"

    id = Column(Integer, primary_key=True, index=True)
    violation_type = Column(String)      # "no-helmet" ya "no-vest"
    confidence = Column(Float)
    camera_zone = Column(String)         # maslan "Zone A"
    image_path = Column(String)
    video_time = Column(Float, nullable=True)   # video ka second, image ke liye None
    created_at = Column(DateTime, default=datetime.utcnow)
    session_id = Column(String, index=True, nullable=True)   # NAYA

Base.metadata.create_all(bind=engine)

from sqlalchemy import inspect, text

def add_session_column():
    cols = [c["name"] for c in inspect(engine).get_columns("violations")]
    if "session_id" not in cols:
        with engine.begin() as conn:
            conn.execute(text("ALTER TABLE violations ADD COLUMN session_id VARCHAR"))
            conn.execute(text("CREATE INDEX IF NOT EXISTS ix_violations_session_id ON violations (session_id)"))

add_session_column()    