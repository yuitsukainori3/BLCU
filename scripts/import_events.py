# -*- coding: utf-8 -*-
"""把 demo 产出的 events.json 导入 SQLite，供接口和网页使用。

    python scripts/import_events.py --json demo/p2_demo/events.json --db demo/p2_demo/app.db
    python scripts/import_events.py --json demo/p2_demo/events.json --reset   # 清空后重导
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import db  # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="events.json → SQLite")
    p.add_argument("--json", type=Path, default=ROOT / "demo" / "p2_demo" / "events.json")
    p.add_argument("--db", type=Path, default=ROOT / "demo" / "p2_demo" / "app.db")
    p.add_argument("--reset", action="store_true", help="先清空 events 表")
    args = p.parse_args(argv)

    src = args.json.expanduser().resolve()
    if not src.is_file():
        raise SystemExit(f"找不到 {src}，先跑 scripts/p2_events.py")
    data = json.loads(src.read_text(encoding="utf-8"))
    items = data.get("items", data if isinstance(data, list) else [])
    if not items:
        raise SystemExit("events.json 里没有事件")

    conn = db.connect(args.db)
    if args.reset:
        with conn:
            conn.execute("DELETE FROM events")
        print("已清空 events 表")
    n = db.insert_events(conn, items)
    total = len(db.list_events(conn, limit=10000))
    print(f"导入 {n} 条；当前库内共 {total} 条 → {args.db}")
    print(f"来源视频：{data.get('video')}  摄像头：{data.get('camera')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
