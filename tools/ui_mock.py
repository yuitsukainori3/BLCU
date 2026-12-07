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
    if isinstance(raw, dict):
        return list(raw.get("items", []))
    return list(raw)


EVENTS = _load_events(EVENTS_FILE)
CAPTURES = sorted(CAPTURES_DIR.glob("*.jpg")) if CAPTURES_DIR.is_dir() else []
ROIS: dict = {}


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
            limit = int(q.get("limit", ["100"])[0])
            return self._json({"count": len(items), "items": list(reversed(items))[:limit]})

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
        if len(parts) == 4 and parts[:2] == ["api", "events"] and parts[3] == "status":
            eid = int(parts[2])
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            for e in EVENTS:
                if e.get("id") == eid:
                    e["status"] = body.get("status", e.get("status"))
                    return self._json({"ok": True, "id": eid, "status": e["status"]})
            return self._json({"detail": "事件不存在"}, 404)
        return self._json({"detail": "not found"}, 404)

    def do_PUT(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "rois"]:
            cam = urllib.parse.unquote(parts[2])
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            pts = body.get("points") or []
            if len(pts) < 3:
                return self._json({"detail": "多边形至少需要 3 个点"}, 400)
            ROIS[cam] = {"enabled": bool(body.get("enabled", True)), "points": pts}
            return self._json({"ok": True, "camera": cam, "points": len(pts),
                               "enabled": ROIS[cam]["enabled"]})
        return self._json({"detail": "not found"}, 404)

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
