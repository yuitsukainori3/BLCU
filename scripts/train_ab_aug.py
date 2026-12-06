#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""A/B 实验：只改数据增强参数，看「小尺寸深色安全帽」能否提升。

    python scripts/train_ab_aug.py --tag a   # 对照（默认增强）
    python scripts/train_ab_aug.py --tag b   # 强增强（亮度/饱和/尺度）

两次都从同一个基线权重、同一份 SHWD、同一 seed 出发，只有增强参数不同。
结果：datasets/aug_ab/runs/<tag>/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from _ui import echo_config, require_torch  # noqa: E402

# ==================== 可调参数 ====================
BASE_WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
DATA_YAML = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "datasets" / "shwd" / "data.yaml"
OUT_DIR = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "datasets" / "aug_ab" / "runs"

EPOCHS = 10
IMGSZ = 960
BATCH = 8
LR0 = 0.0005
SEED = 0
DEVICE = "0"
WORKERS = 4

AUGS = {
    "a": dict(hsv_h=0.015, hsv_s=0.7, hsv_v=0.4, scale=0.5),
    "b": dict(hsv_h=0.015, hsv_s=0.8, hsv_v=0.6, scale=0.9),
}
COMMON = dict(mosaic=1.0, close_mosaic=3, fliplr=0.5)
# ==================================================


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--tag", choices=["a", "b"], required=True)
    args = p.parse_args(argv)

    if not BASE_WEIGHTS.is_file():
        raise SystemExit(f"基线权重不存在：{BASE_WEIGHTS}")
    if not DATA_YAML.is_file():
        raise SystemExit(f"数据配置不存在：{DATA_YAML}")

    aug = AUGS[args.tag]
    echo_config(f"A/B 增强实验 · {args.tag.upper()}", [
        ("基线", BASE_WEIGHTS.name),
        ("数据", "SHWD train（2274）"),
        ("训练", f"{EPOCHS} 轮 / imgsz {IMGSZ} / batch {BATCH} / lr0 {LR0} / seed {SEED}"),
        ("增强", ", ".join(f"{k}={v}" for k, v in aug.items())),
        ("输出", str(OUT_DIR / args.tag)),
    ])

    require_torch("A/B 增强实验")
    from ultralytics import YOLO

    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(DATA_YAML), epochs=EPOCHS, imgsz=IMGSZ, batch=BATCH, lr0=LR0, seed=SEED,
        device=DEVICE, workers=WORKERS, patience=0,
        project=str(OUT_DIR), name=args.tag, exist_ok=True, pretrained=True,
        **aug, **COMMON,
    )
    best = OUT_DIR / args.tag / "weights" / "best.pt"
    print(f"\n完成：{best}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
