#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""锚定版的官方三指标：alpha 网格 × 三个指标，看有没有指标会崩。

三个指标（与官方一致）：
  1) rho          预测分与人工分的 Spearman（主）
  2) ctxvar_rho   每组的预测分标准差 vs 人工分标准差，再算 Spearman（次）
  3) rmse         预测分与人工分的均方根误差（辅）

关键点：alpha 为常数时，sd(anchored) = (1-alpha)*sd(prompt)，组间排序不变，
所以 ctxvar_rho 理论上不动；RMSE 会随 alpha 变，需要实测。

用法：
    python scripts/diag/anchor_metrics.py
"""
import collections
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gain_decomp import mean, spearman  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", 0, "results/en-nn-dev-v6dec-full.csv"),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", 1, "results/en-nn-dev-v6dec-full.csv"),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", 0, "results/en-pv-dev-v4-full.csv"),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", 0, "results/de-nn-dev-v5dec-full.csv"),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", 1, "results/de-nn-dev-v5dec-full.csv"),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", 0, "results/de-pv-dev-v4-full.csv"),
]
# 留出验证选出的中位数 alpha。2026-11-28 订正：原值 en-pv .05、de-nn Head .80、
# de-pv .35 是早期口径；现与统一出口 scripts/diag/unified.py 的 CFG 保持一致。
BEST = {"en-nn Mod": 0.70, "en-nn Head": 0.75, "en-pv": 0.20,
        "de-nn Mod": 0.85, "de-nn Head": 0.75, "de-pv": 0.30}


def read_gold(tag, key, col):
    out, comp = {}, {}
    with open(os.path.join(DATA, "%s-train-dev.tsv" % tag), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                out[r["ContextID"]] = float(r[col])
            except (ValueError, KeyError):
                continue
            comp[r["ContextID"]] = r[key]
    return out, comp


def read_csv(path, j):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd, None)
        for r in rd:
            if len(r) > j + 1:
                try:
                    out[r[0]] = float(r[j + 1])
                except ValueError:
                    pass
    return out


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def metrics(rows, alpha):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["g"]].append(r)
    mu = {k: mean([x["p"] for x in v]) for k, v in g.items()}
    pred = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
    hum = [r["h"] for r in rows]

    rho = spearman(hum, pred)
    rmse = math.sqrt(sum((a - b) ** 2 for a, b in zip(hum, pred)) / len(hum))

    # ctxvar：组内预测 SD vs 组内人工 SD，组层面 Spearman
    ks = sorted(g)
    psd = [sd([alpha * mu[k] + (1 - alpha) * x["p"] for x in g[k]]) for k in ks]
    hsd = [sd([x["h"] for x in g[k]]) for k in ks]
    ctx = spearman(hsd, psd)
    return rho, ctx, rmse, mean(psd), mean(hsd)


def main():
    print("%-12s %6s %7s %8s %8s %8s %9s %9s" %
          ("单元", "alpha", "rho", "ctxvar", "rmse", "组内SD预", "组内SD人", "rho差"))
    print("-" * 80)
    out = []
    for label, tag, keycol, goldcol, j, prom_f in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        prom = read_csv(prom_f, j)
        ids = [i for i in gold if i in prom]
        rows = [{"g": comp[i], "h": gold[i], "p": prom[i]} for i in ids]
        base = metrics(rows, 0.0)
        for al in (0.0, 0.35, 0.5, 0.7, BEST[label], 1.0):
            m = metrics(rows, al)
            print("%-12s %6.2f %7.4f %8.4f %8.4f %8.4f %9.4f %+9.4f"
                  % (label, al, m[0], m[1], m[2], m[3], m[4], m[0] - base[0]))
        b = metrics(rows, BEST[label])
        out.append(dict(unit=label, alpha=BEST[label],
                        rho_base=base[0], rho_anchor=b[0], d_rho=b[0] - base[0],
                        ctx_base=base[1], ctx_anchor=b[1], d_ctx=b[1] - base[1],
                        rmse_base=base[2], rmse_anchor=b[2], d_rmse=b[2] - base[2]))
        print()

    print("=== 选定 alpha 下的三指标变化 ===")
    print("%-12s %6s %9s %9s %10s %9s" %
          ("单元", "alpha", "d_rho", "d_ctxvar", "d_rmse", "rmse绝对"))
    for r in out:
        print("%-12s %6.2f %+9.4f %+9.4f %+10.4f %9.4f"
              % (r["unit"], r["alpha"], r["d_rho"], r["d_ctx"], r["d_rmse"], r["rmse_anchor"]))
    json.dump(out, open(os.path.join(ROOT, "results/diag/anchor_metrics.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/anchor_metrics.json")


if __name__ == "__main__":
    main()
