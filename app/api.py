# -*- coding: utf-8 -*-
"""事件查询 + 实时推流接口（FastAPI）。

启动（在仓库根目录）：

    python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

页面：
    /            事件中心（轮询、可标记已处理/误报）
    /live.html   实时页（视频流 + 新事件）
    /stats.html  统计页

接口：
    GET  /api/events?status=&camera=&limit=&offset=
    GET  /api/events/{id}
    POST /api/events/{id}/status  {"status": "handled|false_positive|open"}
    GET  /api/stats?day=YYYY-MM-DD
    GET  /api/stream            MJPEG 实时流
    GET  /api/live/status       实时线程状态
    GET  /captures/{name}

环境变量：P2_DB、P2_CAPTURES、P2_LIVE_VIDEO
"""

from __future__ import annotations

import csv
import io
import json
import os
import shutil
import sqlite3
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db, roi, settings
from .live import LiveWorker
from .paths import resolve_det_weights, resolve_person_weights

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("P2_DB", ROOT / "demo" / "p2_demo" / "app.db"))
CAPTURES = Path(os.environ.get("P2_CAPTURES", ROOT / "demo" / "p2_demo" / "captures"))
SAMPLE_VIDEO = ROOT / "demo" / "sample" / "moira_8s_540p.mp4"


def _pick_live_video() -> tuple[Path, float, float]:
    """选实时视频：环境变量优先；没有就用仓库里的样例；再没有才用本机路径。"""
    env = os.environ.get("P2_LIVE_VIDEO")
    if env and Path(env).is_file():
        return Path(env), float(os.environ.get("P2_LIVE_START", "505")), float(os.environ.get("P2_LIVE_LEN", "45"))
    if SAMPLE_VIDEO.is_file():
        return SAMPLE_VIDEO, 0.0, 0.0          # 样例本身就是 505 秒起截的片段
    return (Path(os.environ.get("P2_LIVE_VIDEO", r"F:\qq\public_stock\Commons_Moira_Close_construction_workers_720p_CC-BY-SA-4.0.webm")),
            float(os.environ.get("P2_LIVE_START", "505")), float(os.environ.get("P2_LIVE_LEN", "45")))


LIVE_VIDEO, LIVE_START, LIVE_LEN = _pick_live_video()
DET_WEIGHTS = resolve_det_weights()          # 缺权重时这里就报错，并提示 git lfs pull
PERSON_WEIGHTS = resolve_person_weights()    # 仓库没有 yolo11s.pt 时交给 ultralytics 自动下载
STATIC = ROOT / "app" / "static"

app = FastAPI(title="筑安慧眼 · 事件服务", version="0.2.0")
_conn = db.connect(DB_PATH)
CAPTURES.mkdir(parents=True, exist_ok=True)

ROI_PATH = Path(os.environ.get("P2_ROIS", ROOT / "demo" / "p2_demo" / "rois.json"))
ROI_DATA = roi.load(ROI_PATH)

SETTINGS_PATH = Path(os.environ.get("P2_SETTINGS", ROOT / "demo" / "p2_demo" / "settings.json"))
SETTINGS = settings.load(SETTINGS_PATH)

CLIPS_DIR = CAPTURES / "clips"          # 事件回放动图
FEEDBACK_DIR = ROOT / "datasets" / "feedback"   # 误报回流
CLIPS_DIR.mkdir(parents=True, exist_ok=True)

_worker: LiveWorker | None = None


class StatusBody(BaseModel):
    status: str


class CameraBody(BaseModel):
    name: str
    source: str = ""
    enabled: bool = True


class CameraPatch(BaseModel):
    enabled: bool


class SettingsBody(BaseModel):
    conf: float | None = None
    person_conf: float | None = None
    window: int | None = None
    violation_ratio: float | None = None
    cooldown_sec: float | None = None
    min_person_h: float | None = None


class RoiBody(BaseModel):
    points: list[list[float]]
    enabled: bool = True


def _on_event(ev: dict, crop) -> None:
    """实时事件回调：存抓拍 + 写库。"""
    import cv2

    name = f"live_{int(time.time() * 1000)}.jpg"
    if crop is not None and getattr(crop, "size", 0):
        cv2.imwrite(str(CAPTURES / name), crop)
        ev = dict(ev, capture=f"captures/{name}")
    db.insert_events(_conn, [ev])


def _make_clip_gif(t_sec: float, out: Path, span: float = 2.0, sample_fps: float = 4.0) -> bool:
    """截取 t_sec 前后各 span 秒，存成 GIF（浏览器可直接播放）。"""
    import cv2
    from PIL import Image

    if not LIVE_VIDEO.is_file():
        return False
    cap = cv2.VideoCapture(str(LIVE_VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total <= 0:
        cap.release()
        return False
    duration = total / fps
    start = max(0.0, min(t_sec, duration) - span)
    end = min(duration, start + span * 2)
    if end - start < 0.5:
        cap.release()
        return False

    frames = []
    step = max(1, int(fps / sample_fps))
    idx = int(start * fps)
    while idx < int(end * fps):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        frames.append(cv2.cvtColor(cv2.resize(frame, (360, int(360 * h / w))), cv2.COLOR_BGR2RGB))
        idx += step
    cap.release()
    if len(frames) < 2:
        return False
    ims = [Image.fromarray(f) for f in frames]
    out.parent.mkdir(parents=True, exist_ok=True)
    ims[0].save(out, save_all=True, append_images=ims[1:],
                duration=int(1000 / sample_fps), loop=0)
    return True


def _save_feedback(event_id: int) -> None:
    """标成误报时，把抓拍和元信息存进 datasets/feedback/，供后续训练使用。"""
    ev = db.get_event(_conn, event_id)
    if not ev:
        return
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    src = CAPTURES / Path(ev.get("capture") or "").name
    dst = FEEDBACK_DIR / f"fp_{event_id:05d}.jpg"
    if src.is_file() and not dst.is_file():
        shutil.copy2(src, dst)
    meta = FEEDBACK_DIR / "feedback.jsonl"
    with meta.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "event_id": event_id, "camera": ev.get("camera"), "track_id": ev.get("track_id"),
            "start_sec": ev.get("start_sec"), "ratio": ev.get("ratio"),
            "capture": dst.name if dst.is_file() else None,
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }, ensure_ascii=False) + "\n")


def _get_worker() -> LiveWorker:
    global _worker
    if _worker is None:
        if not LIVE_VIDEO.is_file():
            raise HTTPException(503, f"实时视频不存在：{LIVE_VIDEO}")
        _worker = LiveWorker(LIVE_VIDEO, DET_WEIGHTS, PERSON_WEIGHTS, camera="live", on_event=_on_event,
                             start_sec=LIVE_START, seg_len=LIVE_LEN)
        _worker.set_roi(ROI_DATA)
        _worker.start()
    return _worker


@app.get("/api/health")
def health():
    return {"ok": True, "db": str(DB_PATH), "events": len(db.list_events(_conn, limit=1)),
            "live_video": LIVE_VIDEO.name, "live_running": bool(_worker and _worker.is_alive())}


@app.get("/api/events")
def list_events(status: str | None = None, camera: str | None = None,
                limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0),
                date_from: str | None = None, date_to: str | None = None):
    """date_from / date_to 形如 2026-12-07（含当天）。"""
    items = db.list_events(_conn, status=status, camera=camera, limit=limit, offset=offset,
                           date_from=date_from, date_to=date_to)
    return {"count": len(items), "items": items}


@app.get("/api/events/export.csv")
def export_events(status: str | None = None, camera: str | None = None,
                  date_from: str | None = None, date_to: str | None = None):
    """导出事件表（Excel 可直接打开）。"""
    items = db.list_events(_conn, status=status, camera=camera, limit=100000, offset=0,
                           date_from=date_from, date_to=date_to)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["id", "时间", "摄像头", "轨迹", "开始秒", "结束秒", "判定比例", "状态", "抓拍"])
    for e in items:
        writer.writerow([e["id"], e["created_at"], e["camera"], e["track_id"],
                         e["start_sec"], e["end_sec"], e["ratio"], e["status"], e["capture"]])
    data = ("\ufeff" + buf.getvalue()).encode("utf-8")   # BOM：Excel 打开不乱码
    return StreamingResponse(io.BytesIO(data), media_type="text/csv; charset=utf-8",
                             headers={"Content-Disposition": 'attachment; filename="events.csv"'})


@app.get("/api/events/{event_id}/clip")
def get_event_clip(event_id: int):
    """事件前后约 3 秒的动图（GIF），用于确认「这人到底戴没戴」。"""
    ev = db.get_event(_conn, event_id)
    if ev is None:
        raise HTTPException(404, "事件不存在")
    gif = CLIPS_DIR / f"{event_id}.gif"
    if not gif.is_file():
        ok = _make_clip_gif(float(ev.get("start_sec") or 0), gif)
        if not ok:
            raise HTTPException(404, "无法生成片段（源视频不可用或超出范围）")
    return FileResponse(gif, media_type="image/gif")


@app.get("/api/events/{event_id}")
def get_event(event_id: int):
    ev = db.get_event(_conn, event_id)
    if ev is None:
        raise HTTPException(404, "事件不存在")
    return ev


@app.post("/api/events/{event_id}/status")
def set_status(event_id: int, body: StatusBody):
    try:
        ok = db.set_status(_conn, event_id, body.status)
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    if not ok:
        raise HTTPException(404, "事件不存在")
    if body.status == "false_positive":
        _save_feedback(event_id)
    return {"ok": True, "id": event_id, "status": body.status}


@app.get("/api/stats")
def get_stats(day: str | None = None):
    return {"items": db.stats(_conn, day=day)}


# ---------------- ROI（工地范围） ----------------

@app.get("/api/rois")
def get_rois():
    return ROI_DATA


@app.put("/api/rois/{camera}")
def put_roi(camera: str, body: RoiBody):
    pts = body.points
    if len(pts) < 3:
        raise HTTPException(400, "多边形至少需要 3 个点")
    for p in pts:
        if len(p) != 2 or not all(0.0 <= float(v) <= 1.0 for v in p):
            raise HTTPException(400, "坐标必须是 0—1 归一化的 [x, y]")
    ROI_DATA.setdefault("cameras", {})[camera] = {
        "enabled": bool(body.enabled),
        "points": [[float(x), float(y)] for x, y in pts],
    }
    roi.save(ROI_DATA, ROI_PATH)
    if _worker is not None:
        _worker.set_roi(ROI_DATA)
    return {"ok": True, "camera": camera, "points": len(pts), "enabled": body.enabled}


@app.delete("/api/rois/{camera}")
def delete_roi(camera: str):
    if camera not in ROI_DATA.get("cameras", {}):
        raise HTTPException(404, "该摄像头没有配置 ROI")
    del ROI_DATA["cameras"][camera]
    roi.save(ROI_DATA, ROI_PATH)
    if _worker is not None:
        _worker.set_roi(ROI_DATA)
    return {"ok": True, "camera": camera}


@app.get("/api/live/status")
def live_status():
    w = _worker
    return {"running": bool(w and w.is_alive()),
            "fps": round(w.fps_real, 1) if w else 0,
            "events_emitted": w.events_emitted if w else 0}


def _placeholder_jpeg() -> bytes:
    """预热期间先给一张提示图，避免页面一片黑还以为是坏了。"""
    import cv2
    import numpy as np

    img = np.full((360, 640, 3), 24, dtype=np.uint8)
    cv2.putText(img, "warming up ...", (180, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (200, 200, 200), 2)
    ok, jpg = cv2.imencode(".jpg", img)
    return jpg.tobytes() if ok else b""


def _mjpeg():
    w = _get_worker()
    last_id = -1
    placeholder = _placeholder_jpeg()
    while True:
        with w._lock:
            jpg = w.latest
            fid = w.latest_id
        if jpg is not None and fid != last_id:
            last_id = fid
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        elif jpg is None and placeholder:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + placeholder + b"\r\n"
            time.sleep(1.0)
        else:
            time.sleep(0.005)


@app.get("/api/stream")
def stream():
    return StreamingResponse(_mjpeg(), media_type="multipart/x-mixed-replace; boundary=frame")


# ---------------- 摄像头管理 ----------------

@app.get("/api/cameras")
def list_cameras():
    return {"items": db.list_cameras(_conn)}


@app.post("/api/cameras")
def add_camera(body: CameraBody):
    name = body.name.strip()
    if not name:
        raise HTTPException(400, "摄像头名不能为空")
    try:
        return db.add_camera(_conn, name, body.source, body.enabled)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(400, f"摄像头「{name}」已存在") from exc


@app.patch("/api/cameras/{camera_id}")
def patch_camera(camera_id: int, body: CameraPatch):
    if not db.set_camera_enabled(_conn, camera_id, body.enabled):
        raise HTTPException(404, "摄像头不存在")
    return db.get_camera(_conn, camera_id)


@app.delete("/api/cameras/{camera_id}")
def remove_camera(camera_id: int):
    if not db.delete_camera(_conn, camera_id):
        raise HTTPException(404, "摄像头不存在")
    return {"ok": True, "id": camera_id}


# ---------------- 设置 ----------------

@app.get("/api/settings")
def get_settings():
    return SETTINGS


@app.put("/api/settings")
def put_settings(body: SettingsBody):
    patch = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        clean = settings.save(SETTINGS_PATH, {**SETTINGS, **patch})
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from exc
    SETTINGS.update(clean)
    if _worker is not None:
        _worker.apply_settings(clean)
    return clean


# ---------------- 误报回流 ----------------

@app.get("/api/feedback")
def feedback_summary():
    files = sorted(FEEDBACK_DIR.glob("fp_*.jpg"))
    return {"count": len(files), "dir": str(FEEDBACK_DIR),
            "recent": [f.name for f in files[-10:]]}


@app.get("/captures/{name}")
def get_capture(name: str):
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "非法文件名")
    path = CAPTURES / name
    if not path.is_file():
        raise HTTPException(404, "抓拍图不存在")
    return FileResponse(path)


if STATIC.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")


