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

import os
import time
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db, roi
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

_worker: LiveWorker | None = None


class StatusBody(BaseModel):
    status: str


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
                limit: int = Query(100, ge=1, le=1000), offset: int = Query(0, ge=0)):
    items = db.list_events(_conn, status=status, camera=camera, limit=limit, offset=offset)
    return {"count": len(items), "items": items}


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
