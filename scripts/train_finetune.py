#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""域内微调：SHWD 原数据 + Moira 人工标注 141 帧，从现役权重微调。

思路
----
- 只用 141 帧微调会「灾难性遗忘」，所以混入 SHWD 全部训练图（2274 张）；
- Moira 样本重复 MOIRA_REPEAT 次，避免被 2274 张淹没；
- 学习率比从头训低一个量级，轮次少，防止把原能力训坏；
- 验证集用 SHWD val（监控有没有遗忘），真正的判据是回归集 R-Moira150。

用法
----
    python scripts/train_finetune.py --dry-run    # 只看配置与数据量
    python scripts/train_finetune.py              # 开始训练
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
from _ui import echo_config, progress, require_torch  # noqa: E402

# ==================== 可调参数（只改这里） ====================
BASE_WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
SHWD_DIR = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "datasets" / "shwd"
MOIRA_DIR = ROOT / "0make_dataset" / "moira_train_150"
WORK_DIR = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "datasets" / "finetune_moira_v1"

IMGSZ = 960
EPOCHS = 20
BATCH = 8
LR0 = 0.0015          # 从头训一般是 0.01，微调用 1/7 左右
PATIENCE = 8
WORKERS = 4
DEVICE = "0"
SEED = 0
MOIRA_REPEAT = 2      # 141 帧 × 2 = 282，占总量约 11%
# ============================================================


def build_lists() -> tuple[Path, Path, dict]:
    """生成 train.txt / val.txt / data.yaml（用文件清单，不复制图片）。"""
    shwd_train = sorted((SHWD_DIR / "images" / "train").glob("*.jpg"))
    shwd_val = sorted((SHWD_DIR / "images" / "val").glob("*.jpg"))
    moira_imgs = sorted((MOIRA_DIR / "images").glob("*.jpg"))
    # 只保留有同名标签的
    moira = [p for p in moira_imgs if (MOIRA_DIR / "labels" / f"{p.stem}.txt").is_file()]

    if not shwd_train or not shwd_val:
        raise SystemExit(f"SHWD 数据不全：train {len(shwd_train)} / val {len(shwd_val)}")
    if len(moira) < 100:
        raise SystemExit(f"Moira 标注太少：{len(moira)} 张，至少 100 张再训")

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    train_lines = [str(p) for p in shwd_train] + [str(p) for _ in range(MOIRA_REPEAT) for p in moira]
    random.Random(SEED).shuffle(train_lines)
    val_lines = [str(p) for p in shwd_val]

    train_txt = WORK_DIR / "train.txt"
    val_txt = WORK_DIR / "val.txt"
    train_txt.write_text("\n".join(train_lines) + "\n", encoding="utf-8")
    val_txt.write_text("\n".join(val_lines) + "\n", encoding="utf-8")

    yaml_path = WORK_DIR / "data.yaml"
    yaml_path.write_text(
        f"path: {WORK_DIR.as_posix()}\ntrain: train.txt\nval: val.txt\n\nnc: 2\nnames: ['head', 'helmet']\n",
        encoding="utf-8")

    stats = {
        "shwd_train": len(shwd_train), "moira": len(moira), "moira_repeat": MOIRA_REPEAT,
        "train_total": len(train_lines), "val": len(val_lines),
        "moira_share": len(moira) * MOIRA_REPEAT / len(train_lines),
    }
    return train_txt, val_txt, stats


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="SHWD + Moira 微调")
    p.add_argument("--dry-run", action="store_true", help="只打印配置和数据量")
    p.add_argument("--name", default="finetune_moira_v1")
    p.add_argument("--epochs", type=int, default=EPOCHS)
    args = p.parse_args(argv)

    if not BASE_WEIGHTS.is_file():
        raise SystemExit(f"基础权重不存在：{BASE_WEIGHTS}")
    _, _, stats = build_lists()

    echo_config("域内微调", [
        ("基础权重", f"{BASE_WEIGHTS.name}（{BASE_WEIGHTS.stat().st_size / 1e6:.1f} MB）"),
        ("数据", f"SHWD {stats['shwd_train']} + Moira {stats['moira']}×{stats['moira_repeat']}"
                 f" = {stats['train_total']} 张（Moira 占 {stats['moira_share']:.1%}）"),
        ("验证集", f"SHWD val {stats['val']} 张"),
        ("训练", f"imgsz {IMGSZ} / epochs {args.epochs} / batch {BATCH} / lr0 {LR0} / seed {SEED}"),
        ("输出", str(WORK_DIR / "runs" / args.name)),
    ])

    if args.dry_run:
        print("\n[dry-run] 配置已写入：")
        print(f"  {WORK_DIR / 'train.txt'}")
        print(f"  {WORK_DIR / 'val.txt'}")
        print(f"  {WORK_DIR / 'data.yaml'}")
        print("\n去掉 --dry-run 即开始训练。")
        return 0

    require_torch("微调训练")
    from ultralytics import YOLO

    model = YOLO(str(BASE_WEIGHTS))
    print("\n开始训练……（日志见下方进度条，结果保存到 runs/）")
    results = model.train(
        data=str(WORK_DIR / "data.yaml"),
        epochs=args.epochs, imgsz=IMGSZ, batch=BATCH, lr0=LR0, patience=PATIENCE,
        device=DEVICE, workers=WORKERS, seed=SEED,
        project=str(WORK_DIR / "runs"), name=args.name, exist_ok=True,
        pretrained=True, cos_lr=True, close_mosaic=5, verbose=True,
    )
    save_dir = Path(results.save_dir)
    best = save_dir / "weights" / "best.pt"
    print(f"\n训练完成：{save_dir}")
    print(f"  best.pt：{best}")
    print(f"  下一步：python scripts\\eval_frames.py --weights \"{best}\"")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
