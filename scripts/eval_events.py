#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""事件级评测：把系统报的事件和人工真值对齐，算召回 / 误报率 / 响应时间。

为什么不用帧级指标
------------------
部署验收（以及行业指南）看的是**事件**：一次违规 = 一条告警，不是一帧。
一个人站 5 秒会产生 150 帧检测，但只应该算 1 个事件。

两种真值输入（可只给一种）
--------------------------
1) 真违规清单 `--gt gt.csv`（用来算**召回**）
       start_sec,end_sec,note
       505.0,506.2,橙色工装毛线帽
       529.6,531.0,荧光背心弯腰

2) 逐条核对 `--marks marks.csv`（用来算**准确率/误报率**）
       event_id,verdict,note
       1,real,
       7,false,白色安全帽
       verdict 只能是 real / false

用法
----
    # 先生成核对模板（把系统事件导成 CSV，人填最后一列）
    python scripts/eval_events.py --events demo/eval_clip/events.json --export-marks marks.csv

    # 只核对系统事件（算误报率）
    python scripts/eval_events.py --events demo/eval_clip/events.json --marks marks.csv

    # 真值清单 + 核对（同时算召回和误报率）
    python scripts/eval_events.py --events demo/eval_clip/events.json --gt gt.csv --marks marks.csv

    # 结果写成 JSON
    python scripts/eval_events.py --events ... --gt ... --json out.json
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

# ==================== 可调参数 ====================
MATCH_TOL = 1.0       # 系统事件与真值区间的容差（秒）
# ==================================================


def load_events(path: Path) -> tuple[list[dict], float]:
    """读 p2_events.py 产出的 events.json，返回 (事件列表, 片段时长秒)。"""
    data = json.loads(path.read_text(encoding="utf-8"))
    items = data.get("items", data if isinstance(data, list) else [])
    # 片段时长：优先用 frames/fps，没有就按事件最大结束时间估
    dur = 0.0
    if data.get("frames") and data.get("fps"):
        dur = float(data["frames"]) / float(data["fps"])
    if not dur and items:
        dur = max(float(e.get("end_sec", 0)) for e in items)
    return items, dur


def load_gt(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                a = float(r["start_sec"]); b = float(r["end_sec"])
            except (KeyError, TypeError, ValueError):
                continue
            rows.append({"start": min(a, b), "end": max(a, b), "note": (r.get("note") or "").strip()})
    rows.sort(key=lambda x: x["start"])
    return rows


def load_marks(path: Path) -> dict[int, str]:
    marks = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            try:
                eid = int(r["event_id"])
            except (KeyError, TypeError, ValueError):
                continue
            v = (r.get("verdict") or "").strip().lower()
            if v in {"real", "false", "真", "假", "1", "0"}:
                marks[eid] = "real" if v in {"real", "真", "1"} else "false"
    return marks


def export_marks(events: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["event_id", "start_sec", "track_id", "capture", "verdict", "note"])
        for e in events:
            wr.writerow([e["event_id"], f"{float(e['start_sec']):.2f}", e.get("track_id", ""),
                         Path(e.get("capture", "")).name, "", ""])
    print(f"核对模板已生成：{path}")
    print("  填 verdict 列：real（真违规）/ false（误报），note 写原因")


def evaluate(events: list[dict], gt: list[dict], marks: dict[int, str], dur: float) -> dict:
    ev = sorted(events, key=lambda e: float(e["start_sec"]))
    used = set()

    # ---------- 召回：每条真值至少被一条系统事件命中 ----------
    hit_rows, gt_hit = [], 0
    for g in gt:
        matched = None
        for e in ev:
            if e["event_id"] in used:
                continue
            s = float(e["start_sec"])
            if g["start"] - MATCH_TOL <= s <= g["end"] + MATCH_TOL:
                matched = e
                break
        if matched:
            used.add(matched["event_id"])
            gt_hit += 1
            hit_rows.append({
                "gt": g, "event": matched,
                "delay": round(float(matched["start_sec"]) - g["start"], 2),
            })
        else:
            hit_rows.append({"gt": g, "event": None, "delay": None})

    # ---------- 误报：没对上任何真值的系统事件 ----------
    matched_ids = {r["event"]["event_id"] for r in hit_rows if r["event"]}
    fp_ids = [e["event_id"] for e in ev if e["event_id"] not in matched_ids]

    # 若有逐条核对，以其为准（人能判断"这条真违规但真值清单没收"）
    if marks:
        real_ids = {i for i, v in marks.items() if v == "real"}
        false_ids = {i for i, v in marks.items() if v == "false"}
        # 核对过的为准，没核对的沿用自动判断
        for e in ev:
            i = e["event_id"]
            if i in real_ids:
                matched_ids.add(i)
                fp_ids = [x for x in fp_ids if x != i]
            elif i in false_ids:
                matched_ids.discard(i)
                if i not in fp_ids:
                    fp_ids.append(i)

    n_gt = len(gt)
    n_ev = len(ev)
    n_hit = len(matched_ids)
    delays = [r["delay"] for r in hit_rows if r["delay"] is not None]
    hours = dur / 3600 if dur else 0

    rep = {
        "duration_s": round(dur, 1),
        "system_events": n_ev,
        "gt_events": n_gt,
        "matched_events": n_hit,
        "false_events": len(fp_ids),
        "recall": round(gt_hit / n_gt, 4) if n_gt else None,
        "precision": round(n_hit / n_ev, 4) if n_ev else None,
        "false_rate": round(len(fp_ids) / n_ev, 4) if n_ev else None,
        "fp_per_hour": round(len(fp_ids) / hours, 2) if hours else None,
        "delay_mean_s": round(sum(delays) / len(delays), 2) if delays else None,
        "delay_max_s": round(max(delays), 2) if delays else None,
        "missed_gt": [r["gt"] for r in hit_rows if r["event"] is None],
        "false_event_ids": sorted(fp_ids),
        "rows": hit_rows,
    }
    return rep


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="事件级评测", formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--events", type=Path, required=True, help="p2_events.py 产出的 events.json")
    p.add_argument("--gt", type=Path, default=None, help="真违规清单 CSV")
    p.add_argument("--marks", type=Path, default=None, help="逐条核对 CSV")
    p.add_argument("--export-marks", type=Path, default=None, help="导出核对模板")
    p.add_argument("--json", type=Path, default=None, help="结果写成 JSON")
    args = p.parse_args(argv)

    ev_path = args.events.expanduser().resolve()
    if not ev_path.is_file():
        print(f"[错误] 找不到 {ev_path}")
        return 1
    events, dur = load_events(ev_path)

    if args.export_marks:
        export_marks(events, args.export_marks.expanduser().resolve())
        if not args.gt and not args.marks:
            return 0

    gt = load_gt(args.gt.expanduser().resolve()) if args.gt else []
    marks = load_marks(args.marks.expanduser().resolve()) if args.marks else {}

    if not gt and not marks:
        print("没有真值：请给 --gt（算召回）或 --marks（算误报率），或先 --export-marks 导出模板")
        print(f"系统事件共 {len(events)} 条，片段时长 {dur:.1f} 秒")
        return 1

    rep = evaluate(events, gt, marks, dur)

    print(f"片段时长 {rep['duration_s']} 秒；系统报 {rep['system_events']} 条")
    if rep["gt_events"]:
        print(f"真值 {rep['gt_events']} 起，命中 {rep['gt_events'] - len(rep['missed_gt'])} 起")
    print()
    print("| 指标 | 数值 |")
    print("|---|---:|")
    if rep["recall"] is not None:
        print(f"| 事件级召回 | {rep['recall']:.1%}（{rep['gt_events'] - len(rep['missed_gt'])}/{rep['gt_events']}） |")
    if rep["precision"] is not None:
        print(f"| 事件级准确率 | {rep['precision']:.1%} |")
    if rep["false_rate"] is not None:
        print(f"| 误报率 | {rep['false_rate']:.1%}（{rep['false_events']}/{rep['system_events']}） |")
    if rep["fp_per_hour"] is not None:
        print(f"| 误报密度 | {rep['fp_per_hour']:.1f} 条/小时 |")
    if rep["delay_mean_s"] is not None:
        print(f"| 响应时间 | 均值 {rep['delay_mean_s']}s，最大 {rep['delay_max_s']}s |")

    if rep["false_event_ids"]:
        print(f"\n误报事件：{', '.join(f'#{i}' for i in rep['false_event_ids'][:20])}")
    if rep["missed_gt"]:
        print("\n漏掉的违规：")
        for g in rep["missed_gt"]:
            print(f"  {g['start']:.1f}—{g['end']:.1f}s  {g['note']}")

    if args.json:
        out = args.json.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        slim = {k: v for k, v in rep.items() if k != "rows"}
        out.write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
