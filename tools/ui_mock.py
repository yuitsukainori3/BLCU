# -*- coding: utf-8 -*-
"""前端预览服务器（只用标准库，不需要装任何东西）。

两种用法，自动识别：

1) 仓库里（改 app/static 的人用）：
       python tools/ui_mock.py
   服务 app/static/，假数据来自 demo/p2_demo/（events.json + captures + frame.jpg）。

2) UI 开发包里（只拿到 zip 的人用）：
       python mock_server.py
   服务 ui/，假数据来自 data/。

接口：/api/events、/api/events/{id}/status、/api/stats、/api/live/status、
      /api/rois（GET/PUT/DELETE）、/api/stream、/captures/{name}
"""

from __future__ import annotations

import io
import json
import mimetypes
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
if (HERE / "ui").is_dir():                       # 包内模式
    UI = HERE / "ui"
    DATA = HERE / "data"
    MODE = "uikit"
else:                                             # 仓库模式
    REPO = HERE.parent
    UI = REPO / "app" / "static"
    DATA = REPO / "demo" / "p2_demo"
    MODE = "repo"

EVENTS_FILE = DATA / "events.json"
CAPTURES_DIR = DATA / "captures"
FRAME = DATA / "frame.jpg"
def _load_events(path: Path) -> list:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    items = list(raw.get("items", [])) if isinstance(raw, dict) else list(raw)
    # events.json 用 event_id，接口统一用 id
    for e in items:
        if "id" not in e and "event_id" in e:
            e["id"] = e["event_id"]
    return items


EVENTS = _load_events(EVENTS_FILE)
CAPTURES = sorted(CAPTURES_DIR.glob("*.jpg")) if CAPTURES_DIR.is_dir() else []
ROIS: dict = {}
CAMERAS: list = []
SETTINGS = {"conf": 0.25, "person_conf": 0.3, "window": 15,
            "violation_ratio": 0.6, "cooldown_sec": 30.0, "min_person_h": 0.08}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def _send(self, code, body=b"", ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _file(self, path: Path):
        if not path.is_file():
            return self._send(404, b"not found", "text/plain; charset=utf-8")
        ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        if ctype.startswith("text/") or ctype in ("application/javascript", "application/json"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path

        if p == "/api/events":
            items = list(EVENTS)
            if q.get("status"):
                items = [e for e in items if e.get("status") == q["status"][0]]
            if q.get("camera"):
                items = [e for e in items if e.get("camera") == q["camera"][0]]
            if q.get("date_from"):
                items = [e for e in items if str(e.get("created_at", ""))[:10] >= q["date_from"][0]]
            if q.get("date_to"):
                items = [e for e in items if str(e.get("created_at", ""))[:10] <= q["date_to"][0]]
            limit = int(q.get("limit", ["100"])[0])
            return self._json({"count": len(items), "items": list(reversed(items))[:limit]})

        if p == "/api/events/export.csv":
            return self._export_csv()

        if p.startswith("/api/events/") and p.endswith("/clip"):
            parts = [x for x in p.split("/") if x]
            if len(parts) != 4 or not parts[2].isdigit():
                return self._json({"detail": "事件 id 不合法"}, 400)
            return self._clip(int(parts[2]))

        if p == "/api/cameras":
            return self._json({"items": CAMERAS})

        if p == "/api/settings":
            return self._json(SETTINGS)

        if p == "/api/feedback":
            n = sum(1 for e in EVENTS if e.get("status") == "false_positive")
            return self._json({"count": n, "dir": "(mock)", "recent": []})

        if p == "/api/stats":
            groups = {}
            for e in EVENTS:
                key = (str(e.get("created_at", ""))[:10], e.get("camera", ""))
                g = groups.setdefault(key, {"day": key[0], "camera": key[1], "total": 0,
                                            "handled": 0, "false_positive": 0})
                g["total"] += 1
                if e.get("status") == "handled":
                    g["handled"] += 1
                elif e.get("status") == "false_positive":
                    g["false_positive"] += 1
            return self._json({"items": list(groups.values())})

        if p == "/api/live/status":
            return self._json({"running": True, "fps": 15.2, "events_emitted": 3})

        if p == "/api/rois":
            return self._json({"cameras": ROIS})

        if p == "/api/stream":
            return self._stream()

        if p.startswith("/captures/"):
            return self._file(CAPTURES_DIR / Path(p).name)

        rel = "index.html" if p == "/" else p.lstrip("/")
        return self._file(UI / rel)

    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")

        if parts == ["api", "cameras"]:
            name = (body.get("name") or "").strip()
            if not name:
                return self._json({"detail": "摄像头名不能为空"}, 400)
            if any(c["name"] == name for c in CAMERAS):
                return self._json({"detail": f"摄像头「{name}」已存在"}, 400)
            cam = {"id": len(CAMERAS) + 1, "name": name, "source": body.get("source", ""),
                   "enabled": 1 if body.get("enabled", True) else 0, "created_at": "2026-12-07 12:00:00"}
            CAMERAS.append(cam)
            return self._json(cam)

        if len(parts) == 4 and parts[:2] == ["api", "events"] and parts[3] == "status":
            eid = int(parts[2])
            for e in EVENTS:
                if e.get("id") == eid:
                    e["status"] = body.get("status", e.get("status"))
                    return self._json({"ok": True, "id": eid, "status": e["status"]})
            return self._json({"detail": "事件不存在"}, 404)
        return self._json({"detail": "not found"}, 404)

    def do_PATCH(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")
        if len(parts) == 3 and parts[:2] == ["api", "cameras"]:
            cid = int(parts[2])
            for c in CAMERAS:
                if c["id"] == cid:
                    c["enabled"] = 1 if body.get("enabled", True) else 0
                    return self._json(c)
            return self._json({"detail": "摄像头不存在"}, 404)
        return self._json({"detail": "not found"}, 404)

    def do_PUT(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length) or b"{}")

        if len(parts) == 3 and parts[:2] == ["api", "rois"]:
            cam = urllib.parse.unquote(parts[2])
            pts = body.get("points") or []
            if len(pts) < 3:
                return self._json({"detail": "多边形至少需要 3 个点"}, 400)
            ROIS[cam] = {"enabled": bool(body.get("enabled", True)), "points": pts}
            return self._json({"ok": True, "camera": cam, "points": len(pts),
                               "enabled": ROIS[cam]["enabled"]})

        if parts == ["api", "settings"]:
            for k, v in body.items():
                if k in SETTINGS and isinstance(v, (int, float)):
                    SETTINGS[k] = v
            return self._json(SETTINGS)
        return self._json({"detail": "not found"}, 404)

    def _export_csv(self):
        import csv

        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(["id", "时间", "摄像头", "轨迹", "开始秒", "结束秒", "判定比例", "状态", "抓拍"])
        for e in EVENTS:
            w.writerow([e.get("id"), e.get("created_at"), e.get("camera"), e.get("track_id"),
                        e.get("start_sec"), e.get("end_sec"), e.get("ratio"), e.get("status"), e.get("capture")])
        data = ("\ufeff" + buf.getvalue()).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/csv; charset=utf-8")
        self.send_header("Content-Disposition", 'attachment; filename="events.csv"')
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _clip(self, eid: int):
        from PIL import Image

        ev = next((e for e in EVENTS if e.get("id") == eid), None)
        if not ev:
            return self._json({"detail": "事件不存在"}, 404)
        src = CAPTURES_DIR / Path(str(ev.get("capture", ""))).name
        if not src.is_file():
            return self._json({"detail": "抓拍图不存在"}, 404)
        buf = io.BytesIO()
        im = Image.open(src).convert("RGB")
        im.thumbnail((360, 360))
        im.save(buf, format="GIF", duration=1500, loop=0)
        self._send(200, buf.getvalue(), "image/gif")

    def do_DELETE(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "rois"]:
            cam = urllib.parse.unquote(parts[2])
            if cam in ROIS:
                del ROIS[cam]
                return self._json({"ok": True, "camera": cam})
            return self._json({"detail": "该摄像头没有配置 ROI"}, 404)
        return self._json({"detail": "not found"}, 404)

    def _stream(self):
        if not FRAME.exists() and not CAPTURES:
            return self._send(503, b"no frames", "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            i = 0
            while True:
                jpg = FRAME.read_bytes() if FRAME.exists() else CAPTURES[i % len(CAPTURES)].read_bytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
                i += 1
                time.sleep(0.12)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    print(f"模式：{MODE}   前端目录：{UI}")
    print(f"假数据：{DATA}")
    print(f"预览：http://127.0.0.1:{port}   （Ctrl+C 停止）", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()

