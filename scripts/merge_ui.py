#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""合并组员交回的 UI 改动：对比 app/static，列出变化，可选写入。

    # 只看差异（不动文件）
    python scripts/merge_ui.py --src F:/qq/uikit_张三/ui

    # 确认无误后写入（会先备份）
    python scripts/merge_ui.py --src F:/qq/uikit_张三/ui --apply

    # 也可以直接给 zip
    python scripts/merge_ui.py --src F:/qq/UI_张三_20261208.zip --apply

规则：
- 只接受 app/static 里已有的文件名（index.html / live.html / stats.html / theme.css / nav.js）；
- 出现未知文件会报错并拒绝写入（防止误带别的东西）；
- 写入前把原有文件备份到 .tmp/ui_backup_<时间>/。
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tempfile
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "app" / "static"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:12]


def collect(src: Path, workdir: Path) -> tuple[Path, Path]:
    """支持目录或 zip；zip 解压到临时目录。返回 (ui_dir, 临时目录)。"""
    if src.is_dir():
        # 允许直接给 ui/ 或给它的上级
        if (src / "index.html").is_file():
            return src, src
        for child in src.iterdir():
            if child.is_dir() and (child / "index.html").is_file():
                return child, child
        raise SystemExit(f"{src} 里没找到 index.html，确认是不是 ui/ 目录")
    if src.suffix.lower() == ".zip":
        tmp = Path(tempfile.mkdtemp(prefix="ui_merge_", dir=str(workdir)))
        with zipfile.ZipFile(src) as zf:
            zf.extractall(tmp)
        for child in [tmp] + list(tmp.rglob("*")):
            if child.is_dir() and (child / "index.html").is_file():
                return child, tmp
        raise SystemExit("zip 里没找到 index.html")
    raise SystemExit(f"不支持的输入：{src}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", type=Path, required=True, help="组员交回的 ui/ 目录或 zip")
    p.add_argument("--apply", action="store_true", help="确认无误后写入 app/static")
    args = p.parse_args(argv)

    src = args.src.expanduser().resolve()
    if not src.exists():
        raise SystemExit(f"路径不存在：{src}")
    if not STATIC.is_dir():
        raise SystemExit(f"找不到 {STATIC}")

    tmp_holder = Path(tempfile.mkdtemp(prefix="ui_merge_root_", dir=str(ROOT / ".tmp")))
    ui_dir, _ = collect(src, tmp_holder)

    allowed = {f.name for f in STATIC.iterdir() if f.is_file()}
    incoming = {f.name: f for f in ui_dir.iterdir() if f.is_file()}

    unknown = sorted(set(incoming) - allowed)
    missing = sorted(allowed - set(incoming))

    print(f"源目录：{ui_dir}")
    print(f"目标目录：{STATIC}")
    print(f"交回文件 {len(incoming)} 个；允许 {len(allowed)} 个\n")

    if unknown:
        print("❌ 出现了不允许的文件：", ", ".join(unknown))
        print("   只允许改：", ", ".join(sorted(allowed)))
        print("   请让组员删掉多余文件后重新提交。")
        return 2
    if missing:
        print("⚠️  以下文件没有交回，将保持原样：", ", ".join(missing))
        print()

    changed, same = [], []
    for name, f in sorted(incoming.items()):
        dst = STATIC / name
        if dst.exists() and sha(dst) == sha(f):
            same.append(name)
        else:
            changed.append(name)
            old_lines = len(dst.read_text(encoding="utf-8").splitlines()) if dst.exists() else 0
            new_lines = len(f.read_text(encoding="utf-8").splitlines())
            print(f"  ✏️  {name:<12} {old_lines:>4} 行 -> {new_lines:>4} 行"
                  f"   {dst.stat().st_size if dst.exists() else 0:>6} B -> {f.stat().st_size:>6} B")
    print(f"\n改动 {len(changed)} 个，未变 {len(same)} 个")

    # 接口契约粗检：页面里引用的 /api/ 路径必须还在
    endpoints = ["/api/events", "/api/stats", "/api/live/status", "/api/stream", "/captures/"]
    for name in ("index.html", "live.html", "stats.html"):
        if name not in incoming:
            continue
        text = incoming[name].read_text(encoding="utf-8")
        lost = [e for e in endpoints if e in (STATIC / name).read_text(encoding="utf-8") and e not in text]
        if lost:
            print(f"  ⚠️  {name} 少了接口引用：{', '.join(lost)}（确认是不是有意去掉）")

    if not args.apply:
        print("\n这是预演，没有改动任何文件。确认后加 --apply 写入。")
        return 0

    if not changed:
        print("\n没有差异，无需写入。")
        return 0

    stamp = time.strftime("%Y%m%d_%H%M%S")
    backup = ROOT / ".tmp" / f"ui_backup_{stamp}"
    backup.mkdir(parents=True, exist_ok=True)
    for name in changed:
        if (STATIC / name).exists():
            shutil.copy2(STATIC / name, backup / name)
    for name in changed:
        shutil.copy2(incoming[name], STATIC / name)

    print(f"\n✅ 已写入 {len(changed)} 个文件；原文件备份在 {backup}")
    print("   刷新 http://127.0.0.1:8011/ 检查（静态文件不需要重启服务）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
