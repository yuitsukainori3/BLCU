# -*- coding: utf-8 -*-
"""运行参数（阈值等）：存成 JSON，网页可改。

只放"调了能立刻看到效果"的参数，不放训练相关的东西。
"""

from __future__ import annotations

import json
from pathlib import Path

DEFAULTS = {
    "conf": 0.25,             # 头/帽检测置信度
    "person_conf": 0.30,      # 人体检测置信度
    "window": 15,             # 判定窗口（帧）
    "violation_ratio": 0.60,  # 窗口内「没戴」比例
    "cooldown_sec": 30.0,     # 同一人冷却（秒）
    "min_person_h": 0.08,     # 人体框最小高度（占画面比例）
}

LIMITS = {
    "conf": (0.05, 0.95),
    "person_conf": (0.05, 0.95),
    "window": (5, 60),
    "violation_ratio": (0.3, 1.0),
    "cooldown_sec": (0.0, 600.0),
    "min_person_h": (0.01, 0.5),
}


def load(path: Path | str) -> dict:
    p = Path(path)
    data = dict(DEFAULTS)
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
            if isinstance(raw, dict):
                for k in DEFAULTS:
                    if k in raw:
                        data[k] = raw[k]
        except (json.JSONDecodeError, OSError):
            pass
    return data


def validate(data: dict) -> dict:
    out = dict(DEFAULTS)
    for k, (lo, hi) in LIMITS.items():
        if k not in data:
            continue
        try:
            v = float(data[k]) if k != "window" else int(data[k])
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{k} 必须是数字") from exc
        if not (lo <= v <= hi):
            raise ValueError(f"{k} 必须在 {lo}—{hi} 之间")
        out[k] = v
    return out


def save(path: Path | str, data: dict) -> dict:
    clean = validate(data)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return clean
