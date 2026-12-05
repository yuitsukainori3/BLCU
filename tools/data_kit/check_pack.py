# -*- coding: utf-8 -*-
"""标注包自检：格式、配对、互斥、重复、数量。

只用 Python 标准库，任何 Python 3.8+ 都能跑，不需要装 torch。

    python check_pack.py <标注包目录>
    python check_pack.py <标注包目录> --json result.json

退出码：0 = 通过；1 = 有问题（会逐条列出）。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    a1 = (ax - aw / 2, ay - ah / 2, ax + aw / 2, ay + ah / 2)
    b1 = (bx - bw / 2, by - bh / 2, bx + bw / 2, by + bh / 2)
    x1, y1 = max(a1[0], b1[0]), max(a1[1], b1[1])
    x2, y2 = min(a1[2], b1[2]), min(a1[3], b1[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a1[2] - a1[0]) * (a1[3] - a1[1]) + (b1[2] - b1[0]) * (b1[3] - b1[1]) - inter
    return inter / union if union > 0 else 0.0


def check(root: Path) -> dict:
    img_dir, lbl_dir = root / "images", root / "labels"
    report = {"root": str(root), "errors": [], "warnings": [], "stats": {}}
    if not img_dir.is_dir():
        report["errors"].append(f"找不到 images/ 目录：{img_dir}")
        return report
    if not lbl_dir.is_dir():
        report["errors"].append(f"找不到 labels/ 目录：{lbl_dir}")
        return report

    imgs = {p.stem: p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXT}
    lbls = {p.stem: p for p in lbl_dir.glob("*.txt") if p.stem != "classes"}
    report["stats"]["images"] = len(imgs)
    report["stats"]["labels"] = len(lbls)

    only_img = sorted(set(imgs) - set(lbls))
    only_lbl = sorted(set(lbls) - set(imgs))
    if only_img:
        report["errors"].append(f"有图没有标签 {len(only_img)} 个：{only_img[:5]}")
    if only_lbl:
        report["errors"].append(f"有标签没有图 {len(only_lbl)} 个：{only_lbl[:5]}")

    n0 = n1 = empty = 0
    bad = []
    conflicts = dups = 0
    for stem, lp in sorted(lbls.items()):
        rows = []
        for ln, line in enumerate(lp.read_text(encoding="utf-8").splitlines(), 1):
            q = line.split()
            if not q:
                continue
            if len(q) != 5:
                bad.append(f"{lp.name}:{ln} 列数={len(q)}")
                continue
            try:
                c = int(q[0]); x, y, w, h = map(float, q[1:5])
            except ValueError:
                bad.append(f"{lp.name}:{ln} 含非数字")
                continue
            if c not in (0, 1):
                bad.append(f"{lp.name}:{ln} 类别={c}（只能 0/1）")
                continue
            if not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                bad.append(f"{lp.name}:{ln} 坐标越界或宽高为 0")
                continue
            rows.append((c, (x, y, w, h)))
        if not rows:
            empty += 1
        b0 = [b for c, b in rows if c == 0]
        b1 = [b for c, b in rows if c == 1]
        n0 += len(b0); n1 += len(b1)
        for a in b0:
            for b in b1:
                if iou(a, b) > 0.7:
                    conflicts += 1
        for grp in (b0, b1):
            for i in range(len(grp)):
                for j in range(i + 1, len(grp)):
                    if iou(grp[i], grp[j]) > 0.7:
                        dups += 1

    report["stats"].update({"head": n0, "helmet": n1, "empty_frames": empty})
    if bad:
        report["errors"].append(f"格式问题 {len(bad)} 条：{bad[:8]}")
    if conflicts:
        report["errors"].append(f"同一颗头同时标了两类 {conflicts} 处（必须二选一）")
    if dups:
        report["errors"].append(f"同类重复框 {dups} 处（同一个目标两个框）")
    if n0 == 0:
        report["warnings"].append("一个 head 框都没有，这段可能全是戴帽的人，训不出召回")
    elif n1 == 0:
        report["warnings"].append("一个 helmet 框都没有，缺反面样本")
    elif n0 / max(1, n1) < 0.1:
        report["warnings"].append(f"head 只占 {n0 / (n0 + n1):.1%}，类别很不平衡")
    if empty:
        report["warnings"].append(f"{empty} 帧是空标签（如果画面里确实没人，正常）")
    return report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="标注包自检")
    p.add_argument("root", type=Path, help="标注包目录（含 images/ 和 labels/）")
    p.add_argument("--json", type=Path, default=None, help="把结果另存为 JSON")
    args = p.parse_args(argv)

    root = args.root.expanduser().resolve()
    if not root.is_dir():
        print(f"[错误] 目录不存在：{root}")
        return 1
    rep = check(root)

    s = rep["stats"]
    print(f"目录：{rep['root']}")
    print(f"图片 {s.get('images', 0)} 张 / 标签 {s.get('labels', 0)} 个")
    if s.get("labels"):
        print(f"框数：head {s.get('head', 0)} / helmet {s.get('helmet', 0)}；空标签 {s.get('empty_frames', 0)} 帧")
    print()
    if rep["errors"]:
        print("❌ 不通过：")
        for e in rep["errors"]:
            print("  -", e)
    else:
        print("✅ 格式检查通过")
    for w in rep["warnings"]:
        print("  ⚠️ ", w)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
