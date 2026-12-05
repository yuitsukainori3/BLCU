# -*- coding: utf-8 -*-
"""打包「前端 UI 优化包」：把 app/static 复制一份，配一个零依赖的 mock 服务器和假数据。

    python scripts/make_uikit.py --out demo/uikit --zip F:/qq/UI优化包.zip

组员拿到后：解压 → `python mock_server.py` → 浏览器打开 → 改 ui/ 里的文件 → 发回 ui/ 目录。
不需要 conda、不需要 torch、不需要模型权重。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import db  # noqa: E402

MOCK = r'''# -*- coding: utf-8 -*-
"""UI 开发用的假数据服务器（只用 Python 标准库，不用装任何东西）。

    python mock_server.py
    浏览器打开 http://127.0.0.1:8000

它做的事：
- 把 ui/ 目录当成网站根目录（改完刷新即可看到）；
- /api/events、/api/stats、/api/live/status 返回 data/ 里的假数据；
- 标记"已处理/误报"只改内存，重启恢复；
- /api/stream 用 data/captures 里的图片循环播放，模拟实时画面。
"""

import json
import mimetypes
import os
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent
UI = ROOT / "ui"
DATA = ROOT / "data"
EVENTS = json.loads((DATA / "events.json").read_text(encoding="utf-8"))
CAPTURES = sorted((DATA / "captures").glob("*.jpg"))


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

    # ---------- GET ----------
    def do_GET(self):
        u = urllib.parse.urlparse(self.path)
        q = urllib.parse.parse_qs(u.query)
        p = u.path

        if p == "/api/events":
            items = list(EVENTS)
            if q.get("status"):
                items = [e for e in items if e["status"] == q["status"][0]]
            if q.get("camera"):
                items = [e for e in items if e["camera"] == q["camera"][0]]
            limit = int(q.get("limit", ["100"])[0])
            items = list(reversed(items))[:limit]
            return self._json({"count": len(items), "items": items})

        if p == "/api/stats":
            groups = {}
            for e in EVENTS:
                key = (e["created_at"][:10], e["camera"])
                g = groups.setdefault(key, {"day": key[0], "camera": key[1], "total": 0,
                                            "handled": 0, "false_positive": 0})
                g["total"] += 1
                if e["status"] == "handled":
                    g["handled"] += 1
                elif e["status"] == "false_positive":
                    g["false_positive"] += 1
            return self._json({"items": list(groups.values())})

        if p == "/api/live/status":
            return self._json({"running": True, "fps": 15.2, "events_emitted": 3})

        if p == "/api/stream":
            return self._stream()

        if p.startswith("/captures/"):
            return self._file(DATA / "captures" / Path(p).name)

        rel = "index.html" if p == "/" else p.lstrip("/")
        return self._file(UI / rel)

    # ---------- POST ----------
    def do_POST(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "events"] and parts[3] == "status":
            eid = int(parts[2])
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length) or b"{}")
            for e in EVENTS:
                if e["id"] == eid:
                    e["status"] = body.get("status", e["status"])
                    return self._json({"ok": True, "id": eid, "status": e["status"]})
            return self._json({"error": "not found"}, 404)
        return self._json({"error": "not found"}, 404)

    # ---------- 假视频流：循环播放抓拍图 ----------
    def _stream(self):
        if not CAPTURES:
            return self._send(503, b"no captures", "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            i = 0
            while True:
                jpg = CAPTURES[i % len(CAPTURES)].read_bytes()
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
                self.wfile.flush()
                i += 1
                time.sleep(0.12)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "8000"))
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"UI 预览：http://127.0.0.1:{port}   （Ctrl+C 停止；换端口：PORT=8001 python mock_server.py）", flush=True)
    srv.serve_forever()
'''

README = """# UI 优化包（给组员）

## 这是什么

一套**可以随便改**的前端 + 一个假数据服务器。不需要装 Python 库、不需要模型、不需要显卡。

```
uikit/
├─ mock_server.py   假数据服务器（Python 自带的库，直接跑）
├─ ui/              你要改的就是这里
│  ├─ index.html    事件中心
│  ├─ live.html     实时监控（含颜色图例）
│  ├─ stats.html    统计
│  ├─ theme.css     白天/黑夜两套配色（改色值就改这里）
│  └─ nav.js        三个页面共用的顶栏
└─ data/            假数据：events.json + 12 张抓拍图
```

## 怎么跑

```bash
cd uikit
python mock_server.py
```

浏览器打开 <http://127.0.0.1:8000>

- 改 `ui/` 里的文件，**刷新浏览器就能看到**，不用重启；
- 假视频流会循环播放那 12 张抓拍图，看起来像在实时跑；
- 点"已处理/误报"会变，但重启后恢复（只是演示）。

## 可以改什么

| 位置 | 建议 |
|---|---|
| `theme.css` 顶部的变量 | 配色、圆角、字号——改一处三个页面一起变 |
| `live.html` 的布局 | 视频与事件列表的比例、图例样式 |
| `index.html` 的卡片 | 抓拍图比例、信息密度、状态标签 |
| `stats.html` | 表格改成图表也行（自己写 CSS 柱状图即可，别引外部库） |
| `nav.js` | 顶栏的排版（**别改导航顺序和文字**） |

## 不能改什么（改了后端会不认）

1. **接口地址和字段**：`/api/events`、`/api/events/{id}/status`、`/api/stats`、`/api/live/status`、`/captures/{文件名}`；
2. 事件对象的字段名：`id / camera / track_id / start_sec / end_sec / ratio / capture / status`；
3. 文件名（`index.html`、`live.html`、`stats.html`、`theme.css`、`nav.js`）——后端按这些名字提供。

## 交付方式

见下方 **《UI 修改交回说明》**：交什么、汇报模板、红线、验收清单都在那里。
"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=ROOT / "demo" / "uikit")
    p.add_argument("--zip", type=Path, default=None)
    p.add_argument("--db", type=Path, default=ROOT / "demo" / "p2_demo" / "app.db")
    p.add_argument("--captures", type=Path, default=ROOT / "demo" / "p2_demo" / "captures")
    p.add_argument("--max-events", type=int, default=40)
    p.add_argument("--max-captures", type=int, default=12)
    args = p.parse_args(argv)

    out = args.out.expanduser().resolve()
    if out.exists():
        shutil.rmtree(out)
    (out / "ui").mkdir(parents=True)
    (out / "data" / "captures").mkdir(parents=True)

    # 1) 前端文件
    for f in (ROOT / "app" / "static").iterdir():
        if f.is_file():
            shutil.copy2(f, out / "ui" / f.name)

    # 2) 假数据：只导出「抓拍图确实存在」的事件，避免页面上出现裂图
    conn = db.connect(args.db)
    raw = db.list_events(conn, limit=2000)          # 新的在前
    picked, used = [], set()
    for e in raw:
        name = Path(e.get("capture") or "").name
        src = args.captures / name
        if not name or not src.is_file():
            continue
        if name in used:
            continue
        used.add(name)
        picked.append(e)
        if len(picked) >= args.max_events:
            break
    items = list(reversed(picked))
    (out / "data" / "events.json").write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")

    copied = 0
    for e in items:
        name = Path(e["capture"]).name
        shutil.copy2(args.captures / name, out / "data" / "captures" / name)
        copied += 1

    # 3) 服务器与说明（README = 使用说明 + 交接说明，后者直接引用 docs/，避免两处维护）
    (out / "mock_server.py").write_text(MOCK, encoding="utf-8")
    readme = README
    handoff = ROOT / "docs" / "UI交接说明.md"
    if handoff.is_file():
        readme += "\n\n---\n\n" + handoff.read_text(encoding="utf-8").strip() + "\n"
    (out / "README.md").write_text(readme, encoding="utf-8")

    print(f"UI 包已生成：{out}")
    print(f"  前端 {len(list((out / 'ui').iterdir()))} 个文件；事件 {len(items)} 条；抓拍 {copied} 张")

    if args.zip:
        z = args.zip.expanduser()
        z.parent.mkdir(parents=True, exist_ok=True)
        if z.exists():
            z.unlink()
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for f in out.rglob("*"):
                if f.is_file():
                    zf.write(f, f.relative_to(out))
        print(f"  已打包：{z}（{z.stat().st_size / 1024:.0f} KB）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
