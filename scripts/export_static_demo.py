# -*- coding: utf-8 -*-
"""把事件库导出成「离线演示包」：一个 HTML + 抓拍图，双击即可看，不需要服务器。

    python scripts/export_static_demo.py --db demo/p2_demo/app.db \
        --captures demo/p2_demo/captures --out demo/offline
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import db  # noqa: E402

HTML = """<!doctype html>
<html lang="zh"><head><meta charset="utf-8">
<title>筑安慧眼 · 离线演示</title>
<style>
:root { --bg:#f6f7f9; --panel:#fff; --line:#e3e6ea; --ink:#1f2933; --muted:#66727e;
        --red:#c0392b; --red-bg:#ffece8; --green:#1e8449; --green-bg:#e8f6ee; --gray-bg:#eef0f3; --gray-ink:#5b6770; }
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font-family:system-ui,"Microsoft YaHei",sans-serif; font-size:14px; }
header { padding:14px 24px; background:var(--panel); border-bottom:1px solid var(--line); display:flex; gap:16px; align-items:baseline; }
h1 { font-size:16px; margin:0; }
.sub { color:var(--muted); font-size:13px; }
.bar { padding:14px 24px 6px; display:flex; gap:12px; align-items:center; }
select { font:inherit; padding:6px 10px; border:1px solid var(--line); border-radius:8px; background:var(--panel); color:var(--ink); }
.grid { padding:10px 24px 32px; display:grid; grid-template-columns:repeat(auto-fill,minmax(300px,1fr)); gap:14px; }
.card { background:var(--panel); border:1px solid var(--line); border-radius:12px; overflow:hidden; }
.card img { width:100%; max-height:240px; object-fit:contain; background:var(--gray-bg); }
.meta { padding:10px 12px; font-size:13px; line-height:1.7; }
.tag { display:inline-block; padding:1px 8px; border-radius:10px; font-size:12px; background:var(--red-bg); color:var(--red); }
.tag.handled { background:var(--green-bg); color:var(--green); }
.tag.false_positive { background:var(--gray-bg); color:var(--gray-ink); }
.muted { color:var(--muted); }
</style></head><body>
<header><h1>= 筑安慧眼 · 离线演示</h1><span class="sub">共 __N__ 条事件 · 导出时间 __TIME__</span></header>
<div class="bar"><label class="muted">状态
<select id="f"><option value="">全部</option><option value="open">待处理</option>
<option value="handled">已处理</option><option value="false_positive">误报</option></select></label>
<span class="muted" id="cnt"></span></div>
<div class="grid" id="grid"></div>
<script>
const EVENTS = __EVENTS__;
const LABEL = {open:'待处理', handled:'已处理', false_positive:'误报'};
function cls(s) { return s === 'handled' ? 'handled' : (s === 'false_positive' ? 'false_positive' : ''); }
function render() {
  const s = document.getElementById('f').value;
  const list = s ? EVENTS.filter(e => e.status === s) : EVENTS;
  document.getElementById('cnt').textContent = '显示 ' + list.length + ' 条';
  document.getElementById('grid').innerHTML = list.map(e => `
    <div class="card"><img src="captures/${e.capture.split('/').pop()}" loading="lazy" alt="event ${e.id}">
    <div class="meta"><b>#${e.id}</b> <span class="tag ${cls(e.status)}">${LABEL[e.status] || e.status}</span><br>
    <span class="muted">摄像头 ${e.camera} · 轨迹 ${e.track_id}</span><br>
    <span class="muted">${Number(e.start_sec).toFixed(2)}s — ${Number(e.end_sec).toFixed(2)}s · 判定比例 ${(e.ratio * 100).toFixed(0)}%</span>
    </div></div>`).join('') || '<div class="muted" style="padding:20px">没有事件</div>';
}
document.getElementById('f').onchange = render;
render();
</script></body></html>"""


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--db", type=Path, default=ROOT / "demo" / "p2_demo" / "app.db")
    p.add_argument("--captures", type=Path, default=ROOT / "demo" / "p2_demo" / "captures")
    p.add_argument("--out", type=Path, default=ROOT / "demo" / "offline")
    args = p.parse_args(argv)

    if not args.db.is_file():
        raise SystemExit(f"数据库不存在：{args.db}")
    conn = db.connect(args.db)
    items = db.list_events(conn, limit=100000)
    items.reverse()

    out = args.out
    (out / "captures").mkdir(parents=True, exist_ok=True)
    copied = 0
    for e in items:
        name = Path(e.get("capture") or "").name
        src = args.captures / name
        if name and src.is_file():
            shutil.copy2(src, out / "captures" / name)
            copied += 1
        e["status"] = e.get("status") or "open"

    html = (HTML
            .replace("__N__", str(len(items)))
            .replace("__TIME__", datetime.now().strftime("%Y-%m-%d %H:%M"))
            .replace("__EVENTS__", json.dumps(items, ensure_ascii=False)))
    (out / "index.html").write_text(html, encoding="utf-8")
    print(f"导出 {len(items)} 条事件、{copied} 张抓拍 → {out}")
    print(f"双击打开：{out / 'index.html'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
