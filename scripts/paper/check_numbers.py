#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""数字审计：正文与表格里出现的四位小数，是否都能在 results/ 的 json 里找到。

用途：论文正文的数字是手写的，表格是脚本生成的。这个脚本把两边的数字集合对上，
把「只在 tex 里出现、json 里没有」的数字列出来，人工确认是笔误还是合理的近似。

用法：
    python scripts/paper/check_numbers.py
退出码：0 表示全部找到；1 表示有可疑数字。
"""
import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, "results")
P = os.path.join(ROOT, "paper")


def walk_floats(obj, out):
    if isinstance(obj, dict):
        for v in obj.values():
            walk_floats(v, out)
    elif isinstance(obj, list):
        for v in obj:
            walk_floats(v, out)
    elif isinstance(obj, float):
        out.add("%.4f" % abs(obj))
    elif isinstance(obj, str):
        for m in re.findall(r"\d+\.\d{3,4}", obj):
            out.add("%.4f" % abs(float(m)) if m.count(".") else m)


def collect_json_raw():
    out = []
    for f in glob.glob(os.path.join(R, "**", "*.json"), recursive=True):
        try:
            vals = []

            def w(o):
                if isinstance(o, dict):
                    for v in o.values():
                        w(v)
                elif isinstance(o, list):
                    for v in o:
                        w(v)
                elif isinstance(o, float):
                    vals.append(abs(o))
            w(json.load(open(f, encoding="utf-8")))
            out.extend(vals)
        except Exception:
            pass
    return out


def is_difference(x, vals, tol=5e-5):
    """x 是否是 json 里两个数相减的结果（表格里的 Δ 列就是这样来的）。"""
    target = float(x)
    s = set(round(v, 4) for v in vals)
    for a in s:
        if round(a + target, 4) in s:
            return True
    return False


def collect_json():
    out = set()
    for f in glob.glob(os.path.join(R, "**", "*.json"), recursive=True):
        try:
            walk_floats(json.load(open(f, encoding="utf-8")), out)
        except Exception:
            pass
    return out


def tex_numbers():
    found = {}
    for f in [os.path.join(P, "main.tex")] + sorted(glob.glob(os.path.join(P, "tables", "*.tex"))):
        txt = open(f, encoding="utf-8").read()
        for m in re.findall(r"\d+\.\d{4}", txt):
            found.setdefault("%.4f" % float(m), set()).add(os.path.basename(f))
    return found


def main():
    js = collect_json()
    tx = tex_numbers()
    raw = collect_json_raw()
    miss = {k: v for k, v in tx.items() if k not in js}
    derived, bad = {}, {}
    for k, v in miss.items():
        if is_difference(k, raw):
            derived[k] = v
        else:
            bad[k] = v
    print("json 里的四位小数：%d 个" % len(js))
    print("tex 里的四位小数：%d 个" % len(tx))
    print("派生值（两个 json 数相减）：%d 个" % len(derived))
    print("找不到来源：%d 个" % len(bad))
    for k in sorted(bad):
        print("  %s  出现在 %s" % (k, ", ".join(sorted(bad[k]))))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
