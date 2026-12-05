# -*- coding: utf-8 -*-
r"""从一段视频生成标注包：均匀抽帧 + 模型预标注 + 自动写 README。

用法：
    python build_pack.py --video "D:\素材\xxx.mp4" --start 0 --end 60 --num 150 \
        --out "D:\标注\x_150" --title "xx工地 0-60s"

生成后让标注同学改 labels/ 里的框（那是模型预标注，必须人工修正）。
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def find_root() -> Path:
    env = os.environ.get("COMP_ROOT")
    candidates = [Path(env)] if env else []
    here = Path(__file__).resolve()
    candidates += [here.parent, *here.parents]
    for p in candidates:
        if (p / "scripts" / "build_annotation_pack.py").is_file():
            return p
    raise SystemExit(
        "找不到项目根目录。请设置 COMP_ROOT 指向仓库根目录，例如：\n"
        "  set COMP_ROOT=F:\\Competition"
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="生成标注包")
    p.add_argument("--video", type=Path, required=True)
    p.add_argument("--start", type=float, default=0.0, help="起始秒")
    p.add_argument("--end", type=float, default=60.0, help="结束秒")
    p.add_argument("--num", type=int, default=150, help="抽多少帧")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--title", default="")
    p.add_argument("--no-prelabel", action="store_true", help="不做模型预标注（全手工）")
    args = p.parse_args(argv)

    video = args.video.expanduser().resolve()
    if not video.is_file():
        print(f"❌ 视频不存在：{video}")
        return 1
    root = find_root()
    script = root / "scripts" / "build_annotation_pack.py"
    if not script.is_file():
        print(f"❌ 找不到 {script}")
        return 1

    cmd = [sys.executable, str(script),
           "--video", str(video),
           "--start", str(args.start),
           "--end", str(args.end),
           "--num", str(args.num),
           "--out", str(args.out.expanduser().resolve())]
    if args.title:
        cmd += ["--title", args.title]
    if args.no_prelabel:
        cmd += ["--no-prelabel"]

    print("执行：", " ".join(cmd))
    rc = subprocess.call(cmd)
    if rc != 0:
        print(f"❌ 生成失败（退出码 {rc}）")
        return rc
    print(f"\n✅ 标注包已生成：{args.out}")
    print("   下一步：让标注同学用 LabelImg 打开 images/，逐个修正 labels/ 里的框")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
