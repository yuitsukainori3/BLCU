# -*- coding: utf-8 -*-
"""UI 自检：文件清单、页面依赖、外链、导航一致性、主题变量。

只用 Python 标准库，任何 Python 3.8+ 都能跑。

    python check_ui.py ui
    python check_ui.py ui --json result.json

退出码：0 = 通过；1 = 有问题。
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ALLOWED = {"index.html", "live.html", "stats.html", "roi.html", "theme.css", "nav.js"}
PAGES = ["index.html", "live.html", "stats.html", "roi.html"]
NAV_LABELS = ["事件中心", "实时监控", "统计"]
CSS_VARS = ["--bg", "--panel", "--line", "--ink", "--muted", "--red", "--green"]
EXTERNAL = re.compile(r"(?:src|href)\s*=\s*[\"'](https?:)?//", re.I)


def run(ui_dir: Path) -> dict:
    rep = {"dir": str(ui_dir), "errors": [], "warnings": [], "files": []}
    if not ui_dir.is_dir():
        rep["errors"].append(f"目录不存在：{ui_dir}")
        return rep

    files = {p.name for p in ui_dir.iterdir() if p.is_file()}
    rep["files"] = sorted(files)
    extra = sorted(files - ALLOWED)
    missing = sorted(ALLOWED - files)
    if extra:
        rep["errors"].append(f"多出不允许的文件：{extra}（只允许 {sorted(ALLOWED)}）")
    if missing:
        rep["errors"].append(f"缺少文件：{missing}")

    for name in PAGES:
        p = ui_dir / name
        if not p.is_file():
            continue
        text = p.read_text(encoding="utf-8")
        if "theme.css" not in text:
            rep["errors"].append(f"{name} 没有引用 theme.css（三页必须共用主题）")
        if "nav.js" not in text:
            rep["errors"].append(f"{name} 没有引用 nav.js（导航必须由它统一渲染）")
        if 'id="topbar"' not in text:
            rep["errors"].append(f"{name} 缺少 <header id=\"topbar\">")
        if EXTERNAL.search(text):
            rep["errors"].append(f"{name} 引用了外部链接（答辩机器可能断网，禁止 CDN）")
        if name != "stats.html" and "/api/" not in text:
            rep["warnings"].append(f"{name} 里没有出现 /api/ 接口调用")

    nav = ui_dir / "nav.js"
    if nav.is_file():
        ntext = nav.read_text(encoding="utf-8")
        for lbl in NAV_LABELS:
            if lbl not in ntext:
                rep["errors"].append(f"nav.js 缺少导航项「{lbl}」")
        if "localStorage" not in ntext:
            rep["warnings"].append("nav.js 里没看到主题记忆（localStorage）")

    css = ui_dir / "theme.css"
    if css.is_file():
        ctext = css.read_text(encoding="utf-8")
        for v in CSS_VARS:
            if v not in ctext:
                rep["errors"].append(f"theme.css 缺少变量 {v}")
        if 'data-theme="dark"' not in ctext and "data-theme='dark'" not in ctext:
            rep["errors"].append("theme.css 没有夜间主题（[data-theme=\"dark\"]）")
        if ":root[data-theme=\"light\"]" not in ctext:
            rep["warnings"].append("theme.css 没找到白天主题块")

    if not rep["errors"]:
        pass
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="UI 自检")
    ap.add_argument("dir", type=Path, help="ui 目录")
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)

    rep = run(args.dir.expanduser().resolve())
    print(f"目录：{rep['dir']}")
    print(f"文件 {len(rep['files'])} 个：{', '.join(rep['files']) or '（空）'}")
    print()
    if rep["errors"]:
        print("❌ 不通过：")
        for e in rep["errors"]:
            print("  -", e)
    else:
        print("✅ 自检通过")
    for w in rep["warnings"]:
        print("  ⚠️ ", w)

    if args.json:
        args.json.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n结果已写入 {args.json}")
    return 1 if rep["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
