# -*- coding: utf-8 -*-
"""事件查询接口（FastAPI）。

启动（在仓库根目录）：

    python -m uvicorn app.api:app --host 127.0.0.1 --port 8000

接口：

    GET  /api/events?status=&camera=&limit=&offset=   事件列表（新的在前）
    GET  /api/events/{id}                             单条事件
    POST /api/events/{id}/status  {"status": "..."}   标记已处理 / 误报
    GET  /api/stats?day=YYYY-MM-DD                    按天+摄像头统计
    GET  /captures/{name}                             抓拍图
    GET  /                                            事件页面（动态轮询）

数据位置可用环境变量覆盖：P2_DB、P2_CAPTURES。
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import db

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = Path(os.environ.get("P2_DB", ROOT / "demo" / "p2_demo" / "app.db"))
CAPTURES = Path(os.environ.get("P2_CAPTURES", ROOT / "demo" / "p2_demo" / "captures"))
STATIC = ROOT / "app" / "static"

app = FastAPI(title="筑安慧眼 · 事件服务", version="0.1.0")
_conn = db.connect(DB_PATH)


class StatusBody(BaseModel):
    status: str


@app.get("/api/health")
def health():
    return {"ok": True, "db": str(DB_PATH), "captures": str(CAPTURES), "events": len(db.list_events(_conn, limit=1))}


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


@app.get("/captures/{name}")
def get_capture(name: str):
    if "/" in name or "\\" in name or name.startswith("."):
        raise HTTPException(400, "非法文件名")
    path = CAPTURES / name
    if not path.is_file():
        raise HTTPException(404, "抓拍图不存在")
    return FileResponse(path)


@app.exception_handler(Exception)
def _unhandled(_, exc):  # pragma: no cover - 兜底
    return JSONResponse({"error": str(exc)}, status_code=500)


if STATIC.is_dir():
    app.mount("/", StaticFiles(directory=str(STATIC), html=True), name="static")
