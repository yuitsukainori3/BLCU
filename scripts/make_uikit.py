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
- /api/events、/api/stats、/api/live/status、/api/rois 返回假数据；
- 标记"已处理/误报"只改内存，重启恢复；
- /api/stream 播放 data/frame.jpg（整帧画面），没有就循环播放抓拍图。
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
FRAME = DATA / "frame.jpg"     # 整帧画面（给 ROI 页面画多边形用）
ROIS = {}                      # 假数据：内存里的 ROI 配置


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

        if p == "/api/rois":
            return self._json({"cameras": ROIS})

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

    # ---------- PUT：保存 ROI ----------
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
        return self._json({"error": "not found"}, 404)

    # ---------- DELETE：关闭 ROI ----------
    def do_DELETE(self):
        u = urllib.parse.urlparse(self.path)
        parts = u.path.strip("/").split("/")
        if len(parts) == 3 and parts[:2] == ["api", "rois"]:
            cam = urllib.parse.unquote(parts[2])
            if cam in ROIS:
                del ROIS[cam]
                return self._json({"ok": True, "camera": cam})
            return self._json({"error": "该摄像头没有配置 ROI"}, 404)
        return self._json({"error": "not found"}, 404)

    # ---------- 假视频流 ----------
    def _stream(self):
        if not CAPTURES and not FRAME.exists():
            return self._send(503, b"no frames", "text/plain")
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            i = 0
            while True:
                if FRAME.exists():          # 有整帧就播整帧，ROI 页面画多边形更自然
                    jpg = FRAME.read_bytes()
                else:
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

CHECK_UI = r'''# -*- coding: utf-8 -*-
"""UI 自检：文件清单、页面依赖、外链、导航一致性、主题变量。

只用 Python 标准库，任何 Python 3.8+ 都能跑。

    python check_ui.py ui
    python check_ui.py ui --json result.json

退出码：0 = 通过；1 = 有问题。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ALLOWED = {"index.html", "live.html", "stats.html", "roi.html", "theme.css", "nav.js"}
PAGES = ["index.html", "live.html", "stats.html", "roi.html"]
NAV_LABELS = ["事件中心", "实时监控", "统计"]
CSS_VARS = ["--bg", "--panel", "--line", "--ink", "--muted", "--red", "--green"]
EXTERNAL = re.compile(r"(?:src|href)\s*=\s*[\"'](https?:)?//", re.I)


def run(ui_dir: Path) -> dict:
    rep = {"dir": str(ui_dir), "errors": [], "warnings": [], "files": []}
    if not ui_dir.is_dir():
        rep["errors"].append(f"目录不存在：{ui_dir}")
        return rep

    files = {p.name for p in ui_dir.iterdir() if p.is_file()}
    rep["files"] = sorted(files)
    extra = sorted(files - ALLOWED)
    missing = sorted(ALLOWED - files)
    if extra:
        rep["errors"].append(f"多出不允许的文件：{extra}（只允许 {sorted(ALLOWED)}）")
    if missing:
        rep["errors"].append(f"缺少文件：{missing}")

    for name in PAGES:
        p = ui_dir / name
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        if "theme.css" not in text:
            rep["errors"].append(f"{name} 没有引用 theme.css（三页必须共用主题）")
        if "nav.js" not in text:
            rep["errors"].append(f"{name} 没有引用 nav.js（导航必须由它统一渲染）")
        if 'id="topbar"' not in text:
            rep["errors"].append(f"{name} 缺少 <header id=\"topbar\">")
        if EXTERNAL.search(text):
            rep["errors"].append(f"{name} 引用了外部链接（答辩机器可能断网，禁止 CDN）")
        if name != "stats.html" and "/api/" not in text:
            rep["warnings"].append(f"{name} 里没有出现 /api/ 接口调用")

    nav = ui_dir / "nav.js"
    if nav.is_file():
        ntext = nav.read_text(encoding="utf-8")
        for lbl in NAV_LABELS:
            if lbl not in ntext:
                rep["errors"].append(f"nav.js 缺少导航项「{lbl}」")
        if "localStorage" not in ntext:
            rep["warnings"].append("nav.js 里没看到主题记忆（localStorage）")

    css = ui_dir / "theme.css"
    if css.is_file():
        ctext = css.read_text(encoding="utf-8")
        for v in CSS_VARS:
            if v not in ctext:
                rep["errors"].append(f"theme.css 缺少变量 {v}")
        if 'data-theme="dark"' not in ctext and "data-theme='dark'" not in ctext:
            rep["errors"].append("theme.css 没有夜间主题（[data-theme=\"dark\"]）")
        if ":root[data-theme=\"light\"]" not in ctext:
            rep["warnings"].append("theme.css 没找到白天主题块")

    if not rep["errors"]:
        pass
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="UI 自检")
    ap.add_argument("dir", type=Path, help="ui 目录")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    rep = run(args.dir.expanduser().resolve())
    print(f"目录：{rep['dir']}")
    print(f"文件 {len(rep['files'])} 个：{', '.join(rep['files']) or '（空）'}")
    print()
    if rep["errors"]:
        print("❌ 不通过：")
        for e in rep["errors"]:
            print("  -", e)
    else:
        print("✅ 自检通过")
    for w in rep["warnings"]:
        print("  ⚠️ ", w)

    if args.json:
        args.json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

AI_DOC = """# 给 AI 助手的说明（UI 优化包）

> 你在协助一组大学生优化「工地安全帽检测系统」的网页界面。
> 他们不是前端专业，改动要**稳、小、能验证**。

## 0. 背景

- 三个页面：事件中心（`index.html`）、实时监控（`live.html`）、统计（`stats.html`）；
- 后端 FastAPI 已跑通，接口契约见 `docs/API.md`；
- 你的任务是**改界面**，不是改接口。

## 1. 包结构

```
uikit/
├─ mock_server.py   假数据服务器（标准库，无需装依赖）
├─ check_ui.py      自检脚本（交回前必须跑）
├─ ui/              要改的文件
│  ├─ index.html    事件中心
│  ├─ live.html     实时监控
│  ├─ stats.html    统计
│  ├─ roi.html      工地范围（画多边形）
│  ├─ theme.css     白天/黑夜两套变量
│  └─ nav.js        三页共用顶栏 + 主题切换
└─ data/            40 条假事件 + 40 张抓拍
```

## 2. 命令契约

| 命令 | 作用 | 退出码 |
|---|---|---|
| `python mock_server.py` | 起预览服务，默认 8000；`PORT=8001 python mock_server.py` 换端口 | Ctrl+C 结束 |
| `python check_ui.py ui` | 自检：文件清单、页面依赖、外链、导航、主题变量 | 0 通过 / 1 有问题 |

**预览地址**：<http://127.0.0.1:8000/>、`/live.html`、`/stats.html`。
改完 `ui/` 里的文件**刷新浏览器即可**，不用重启服务。

## 3. 必须遵守的约束

1. **只允许 6 个文件**：`index.html`、`live.html`、`stats.html`、`roi.html`、`theme.css`、`nav.js`；
2. **不许改接口**：`/api/events`、`/api/events/{id}/status`、`/api/stats`、`/api/live/status`、`/api/stream`、`/captures/`；
3. **不许改字段名**：`id / camera / track_id / start_sec / end_sec / ratio / capture / status`；
4. **不许引外部资源**（CDN、字体库、图表库）——答辩机器可能断网；
5. **三页必须共用** `theme.css` 与 `nav.js`，不许各自写一套顶栏；
6. **导航文字与顺序固定**：事件中心 / 实时监控 / 统计。

## 4. 设计要点

- 主题靠 CSS 变量：改 `theme.css` 顶部变量，三页一起变；
- 顶栏由 `nav.js` 渲染，页面里只留 `<header id="topbar"></header>`；
- 目标分辨率 **1366×768 不出现横向滚动**；
- 抓拍图用 `object-fit: contain` 或 `cover`，不能拉伸变形；
- 状态标签三种：`open`（待处理，红）/ `handled`（已处理，绿）/ `false_positive`（误报，灰）。

## 5. 标准工作流程

1. 起预览：`python mock_server.py`；
2. 读要改的页面，确认改动点（一次只动 2—3 处）；
3. 改 `ui/` 里的文件；
4. 刷新页面看效果，**同时看浏览器控制台有没有报错**；
5. 跑 `python check_ui.py ui`，必须 `✅ 自检通过`；
6. 输出改动说明（见第 7 节）。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| 页面打不开 | 端口被占：`PORT=8001 python mock_server.py` |
| 改了没变化 | 浏览器缓存：Ctrl+F5；或确认改的是 `ui/` 不是别的副本 |
| 抓拍图裂开 | `data/captures/` 里的文件名与 `events.json` 的 `capture` 对不上 |
| 顶栏不显示 | 页面缺 `<header id="topbar"></header>` 或没引 `nav.js` |
| 主题切换无效 | `theme.css` 缺 `[data-theme="dark"]` 变量块 |

## 7. 交付说明（必须包含）

```
1. 改了哪些文件
2. 想解决的问题（一句话）
3. 具体改动（≤3 条，每条写"原来 → 现在"）
4. 截图：before / after（带浏览器窗口）
5. check_ui.py 的完整输出与退出码
6. 没想好 / 需要讨论的地方
```

## 8. 不要做的事

- 不要引入框架（Vue/React）或构建工具；
- 不要为了好看牺牲可读性（字号不要小于 12px，对比度要够）；
- 不要改文件名、不要新增文件；
- 不要把 `data/` 或 `mock_server.py` 一起交回。
"""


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
│  ├─ roi.html      工地范围（画多边形）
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
    p.add_argument("--frame", type=Path, default=None, help="整帧画面（默认从 demo/sample 抽第一帧）")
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

    # 2.5) 整帧画面：给 ROI 页面画多边形用（有 --frame 就用它，否则从样例视频抽第一帧）
    frame_out = out / "data" / "frame.jpg"
    try:
        if args.frame and args.frame.is_file():
            shutil.copy2(args.frame, frame_out)
        else:
            sample = ROOT / "demo" / "sample" / "moira_8s_540p.mp4"
            if sample.is_file():
                import cv2
                cap = cv2.VideoCapture(str(sample))
                ok, first = cap.read()
                cap.release()
                if ok:
                    cv2.imwrite(str(frame_out), first)
        if frame_out.exists():
            print(f"  整帧画面：{frame_out.name}（ROI 页面用）")
    except Exception as exc:      # 没有 cv2 也不影响生成 UI 包
        print(f"  [提示] 没生成整帧画面：{exc}")

    # 3) 服务器、自检与说明（README = 使用说明 + 交接说明，后者直接引用 docs/，避免两处维护）
    (out / "mock_server.py").write_text(MOCK, encoding="utf-8")
    (out / "check_ui.py").write_text(CHECK_UI, encoding="utf-8")
    (out / "AI说明.md").write_text(AI_DOC, encoding="utf-8")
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
