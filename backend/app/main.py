import uuid
from pathlib import Path
from typing import Literal
import cv2

from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func

from .database import SessionLocal, Violation
from .detector import detect_violations
from .live import gen_frames, get_recent_events, clear_events, get_current_session
from .video_processor import process_video

app = FastAPI(title="PPE Safety Platform")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path(__file__).resolve().parent.parent / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
SNAP_DIR = UPLOAD_DIR / "snapshots"
SNAP_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR = UPLOAD_DIR.parent / "test_videos"
app.mount("/snapshots", StaticFiles(directory=SNAP_DIR), name="snapshots")

MAX_UPLOAD_MB = 200
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}
IMAGE_EXT = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_DIRS = [UPLOAD_DIR.resolve(), TEST_DIR.resolve()]


def save_upload(file: UploadFile, prefix: str, allowed: set) -> Path:
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in allowed:
        raise HTTPException(status_code=400, detail="File type not allowed")
    save_path = UPLOAD_DIR / f"{prefix}{uuid.uuid4().hex[:8]}{suffix}"
    size, too_big = 0, False
    with open(save_path, "wb") as f:
        while chunk := file.file.read(1024 * 1024):
            size += len(chunk)
            if size > MAX_UPLOAD_MB * 1024 * 1024:
                too_big = True
                break
            f.write(chunk)
    if too_big:
        save_path.unlink(missing_ok=True)
        raise HTTPException(status_code=413, detail="File too large")
    return save_path


def validate_source(source: str) -> str:
    if source.isdigit():  # webcam index
        return source
    for cand in (Path(source), UPLOAD_DIR / source, TEST_DIR / source):
        p = cand.resolve()
        if p.is_file() and any(p.is_relative_to(d) for d in ALLOWED_VIDEO_DIRS):
            return str(p)
    raise HTTPException(status_code=400, detail="Invalid video source")


@app.get("/")
def home():
    return {"status": "running"}


@app.post("/detect")
def detect(file: UploadFile = File(...), camera_zone: str = Form("Zone A")):
    save_path = save_upload(file, "img_", IMAGE_EXT)
    violations = detect_violations(str(save_path))
    with SessionLocal() as db:
        for v in violations:
            db.add(Violation(
                violation_type=v["violation_type"],
                confidence=v["confidence"],
                camera_zone=camera_zone,
                image_path=str(save_path),
            ))
        db.commit()
    return {"violations_found": len(violations), "violations": violations,
            "image": save_path.name}


@app.post("/violations")
def add_violation(violation_type: str, confidence: float, camera_zone: str):
    with SessionLocal() as db:
        v = Violation(violation_type=violation_type,
                      confidence=confidence, camera_zone=camera_zone)
        db.add(v)
        db.commit()
        db.refresh(v)
        return {"id": v.id, "message": "saved"}


@app.get("/violations")
def list_violations():
    with SessionLocal() as db:
        return db.query(Violation).order_by(Violation.created_at.desc()).limit(200).all()


@app.get("/stats")
def get_stats(scope: Literal["all", "session"] = "all", session_id: str | None = None):
    if scope == "session" and not session_id:
        return {"total": 0, "by_type": {}, "by_zone": {}}

    with SessionLocal() as db:
        def base(*cols):
            q = db.query(*cols)
            if scope == "session":
                q = q.filter(Violation.session_id == session_id)
            return q

        by_type = base(Violation.violation_type, func.count(Violation.id)) \
            .group_by(Violation.violation_type).all()
        by_zone = base(Violation.camera_zone, func.count(Violation.id)) \
            .group_by(Violation.camera_zone).all()
        total = base(func.count(Violation.id)).scalar()

    return {
        "total": total,
        "by_type": {t: c for t, c in by_type},
        "by_zone": {z: c for z, c in by_zone},
    }


@app.post("/detect-video")
def detect_video(file: UploadFile = File(...), camera_zone: str = Form("Zone A")):
    save_path = save_upload(file, "", VIDEO_EXT)
    video_id = save_path.stem
    events = process_video(str(save_path), video_id)
    with SessionLocal() as db:
        for e in events:
            db.add(Violation(
                violation_type=e["violation_type"],
                confidence=e["confidence"],
                camera_zone=camera_zone,
                image_path=e["snapshot"],
                video_time=e["video_time"],
                session_id=video_id,
            ))
        db.commit()
    return {"events_found": len(events), "events": events}


def shrink_for_live(path, max_w=960, target_fps=15):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    step = max(1, round(fps / target_fps))
    out_path = path.with_name(path.stem + "_small.mp4")
    out, size, i = None, None, 0
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if not ok:
                break
            if out is None:
                h, w = frame.shape[:2]
                scale = min(1.0, max_w / w)
                size = (int(w * scale) // 2 * 2, int(h * scale) // 2 * 2)
                out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                      fps / step, size)
            out.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        i += 1
    cap.release()
    if out is None:
        return path          # video parhi nahi gayi, original hi rehne dein
    out.release()
    return out_path


@app.post("/live/upload")
def live_upload(file: UploadFile = File(...)):
    save_path = save_upload(file, "live_", VIDEO_EXT)
    small_path = shrink_for_live(save_path)
    for old in UPLOAD_DIR.glob("live_*"):   # purani copies delete
        if old != small_path:
            try:
                old.unlink()
            except OSError:
                pass
    clear_events()
    return {"source": str(small_path)}


@app.get("/live")
def live(source: str = "0", zone: str = "Zone A", loop: bool = False):
    source = validate_source(source)
    return StreamingResponse(
    gen_frames(source, zone, loop),
    media_type="multipart/x-mixed-replace; boundary=frame",
    headers={"Cache-Control": "no-cache, no-transform",
             "X-Accel-Buffering": "no"},
)


@app.get("/live/events")
def live_events():
    return get_recent_events()


@app.get("/api/session")
def api_session():
    return {"session_id": get_current_session()}