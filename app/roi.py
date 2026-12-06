# -*- coding: utf-8 -*-
"""ROI（工地范围）：只报落在多边形内的人，挡掉马路上的路人。

存储格式（JSON）：
    {"cameras": {"live": {"enabled": true, "points": [[x, y], ...]}}}

坐标是**归一化**的（0—1），与分辨率无关。按顺序连成多边形。
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PATH = ROOT / "demo" / "p2_demo" / "rois.json"


def load(path: Path | None = None) -> dict:
    p = Path(path) if path else DEFAULT_PATH
    if not p.is_file():
        return {"cameras": {}}
    try:
        # utf-8-sig：兼容记事本/PowerShell 写出的 BOM
        data = json.loads(p.read_text(encoding="utf-8-sig"))
    except (json.JSONDecodeError, OSError) as exc:
        print(f"[警告] ROI 文件解析失败，已按「不过滤」处理：{p}（{exc}）")
        return {"cameras": {}}
    if not isinstance(data, dict):
        return {"cameras": {}}
    data.setdefault("cameras", {})
    return data


def save(data: dict, path: Path | None = None) -> None:
    p = Path(path) if path else DEFAULT_PATH
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def inside(points: list[list[float]], x: float, y: float) -> bool:
    """射线法判断点是否在多边形内；points 少于 3 个视为不启用。"""
    if len(points) < 3:
        return True
    n = len(points)
    j = n - 1
    hit = False
    for i in range(n):
        xi, yi = points[i]
        xj, yj = points[j]
        if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi + 1e-12) + xi):
            hit = not hit
        j = i
    return hit


def allowed(data: dict, camera: str, x: float, y: float) -> bool:
    """这个点（归一化）是否允许产生事件。没配 ROI 或没启用时一律允许。"""
    cam = data.get("cameras", {}).get(camera) or {}
    if not cam.get("enabled", False):
        return True
    pts = cam.get("points") or []
    return inside(pts, x, y)
