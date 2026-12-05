# -*- coding: utf-8 -*-
"""权重与素材路径解析：优先用仓库里的文件，缺失时给出可执行的提示。"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

DET_WEIGHTS = ROOT / "artifacts" / "weights" / "helmet_v0.1.0.pt"
PERSON_WEIGHTS = ROOT / "ultralytics-8.3.163" / "ultralytics-8.3.163" / "yolo11s.pt"
SAMPLE_VIDEO = ROOT / "demo" / "sample" / "moira_8s_540p.mp4"


def resolve_det_weights(path: Path | str = DET_WEIGHTS) -> Path:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(
            f"找不到检测权重：{p}\n"
            "  仓库用 Git LFS 存权重，先执行：git lfs install && git lfs pull\n"
            "  如果文件只有约 130 字节，说明还是 LFS 指针。"
        )
    if p.stat().st_size < 1024 * 1024:
        raise FileNotFoundError(f"{p} 只有 {p.stat().st_size} 字节，像是 LFS 指针而不是模型，请 git lfs pull")
    return p


def resolve_person_weights(path: Path | str = PERSON_WEIGHTS) -> str:
    """人体检测用 COCO 预训练的 yolo11s；仓库里没有就交给 ultralytics 自动下载。"""
    p = Path(path)
    return str(p) if p.is_file() else "yolo11s.pt"
