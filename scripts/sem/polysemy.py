# -*- coding: utf-8 -*-
"""数每个成分词在 Wiktionary 里有几个义项，看义项数和人工组合性评分有没有关系。

义项数是「这个词现在有多少个意思」的直接计数，不需要向量、不需要 API，
kaikki 的 JSONL 里 senses 字段就是义项列表，长度即义项数。

一个词可能有多行（每个词性一行），全部累加；同一词性里若按词源分条
（etymology_number），也各自算，因为不同词源的义项对使用者是分开的。

用法：
    python scripts/sem/polysemy.py
"""
import csv
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from drift_corr import analyze, boot, load, rankdata, pearson   # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
KAIKKI = os.path.join(ROOT, "data", "etym", "kaikki")

SETS = [
    ("en-nn", "sem_drift_en_1900_2000.csv", ("Mod", "Head")),
    ("en-pv", "sem_drift_en_1900_2000.csv", ("Base", "Particle")),
    ("de-nn", "sem_drift_de_1900_1990.csv", ("Mod", "Head")),
    ("de-pv", "sem_drift_de_1900_1990.csv", ("Base", "Particle")),
]


def build():
    """返回 {词: (义项总数, 词性数)}，词形小写、空格归一。"""
    out = {}
    for p in glob.glob(os.path.join(KAIKKI, "*.jsonl")):
        stem = os.path.basename(p)[:-6].replace("_", " ").lower().strip()
        n_sense = 0
        n_pos = 0
        for line in open(p, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except ValueError:
                continue
            s = d.get("senses") or []
            n_sense += len(s)
            if s:
                n_pos += 1
        if n_sense:
            out[stem] = (n_sense, n_pos)
    return out


def main():
    lex = build()
    print("kaikki 词条数 %d，平均义项数 %.2f" % (
        len(lex), np.mean([v[0] for v in lex.values()])))

    print()
    print("%-8s %-10s %4s %4s %8s %20s %8s %10s" % (
        "单元", "角色", "n", "覆盖", "原始ρ", "原始95%CI", "控频ρ", "义项中位"))
    print("-" * 84)
    out = []
    for unit, fn, roles in SETS:
        p = os.path.join(ROOT, "results", fn)
        if not os.path.exists(p):
            continue
        rows = load(p)
        for role in roles:
            sub = [r for r in rows if r["role"] == role and int(r["n_rows"]) > 0]
            if len(sub) < 8:
                continue
            xs, ys, zs = [], [], []
            for r in sub:
                key = r["word"].strip().lower()
                if key not in lex:
                    continue
                xs.append(lex[key][0])
                ys.append(float(r["gold_mean"]))
                zs.append(np.log10((float(r["rank"]) if int(r["rank"]) > 0 else 1e9) + 1.0))
            if len(xs) < 8:
                print("%-8s %-10s 覆盖不足（%d）" % (unit, role, len(xs)))
                continue
            x = np.array(xs, dtype=float)
            y = np.array(ys)
            z = np.array(zs)
            raw, part = analyze(x, y, z)
            ci_raw, ci_part = boot(x, y, z)
            print("%-8s %-10s %4d %4d %8.4f [%+7.4f,%+7.4f] %8.4f %10.1f" % (
                unit, role, len(xs), len(sub), raw, ci_raw[0], ci_raw[1], part,
                float(np.median(x))))
            out.append(dict(unit=unit, role=role, n=len(xs), n_all=len(sub),
                            rho_raw=round(raw, 4), raw_lo=round(float(ci_raw[0]), 4),
                            raw_hi=round(float(ci_raw[1]), 4), rho_partial=round(part, 4),
                            part_lo=round(float(ci_part[0]), 4), part_hi=round(float(ci_part[1]), 4),
                            median_senses=float(np.median(x))))
    # 义项数和漂移的关系：两者都在描述「这个词有多不确定」，可能高度共线
    print()
    print("义项数 vs 漂移（同一批词）：")
    for unit, fn, roles in SETS:
        p = os.path.join(ROOT, "results", fn)
        if not os.path.exists(p):
            continue
        for role in roles:
            sub = [r for r in load(p) if r["role"] == role and int(r["n_rows"]) > 0]
            xs, ys = [], []
            for r in sub:
                key = r["word"].strip().lower()
                if key in lex:
                    xs.append(lex[key][0])
                    ys.append(float(r["drift"]))
            if len(xs) >= 8:
                print("  %-8s %-9s ρ=%.4f  (n=%d)" % (
                    unit, role, pearson(rankdata(xs), rankdata(ys)), len(xs)))
    if out:
        op = os.path.join(ROOT, "results", "sem_polysemy_corr.csv")
        with open(op, "w", encoding="utf-8-sig", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
            wr.writeheader()
            wr.writerows(out)
        print("\n已写出 %s" % op)


if __name__ == "__main__":
    main()
