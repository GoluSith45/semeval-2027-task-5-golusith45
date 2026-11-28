#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""词级锚定：把逐句预测往「按词取均值」拉，看能不能提升。

动机（来自 word_prior.py 的实测）：
  名词复合词四列，词级上界 .664–.868，而逐句 prompt 只有 .339–.598；
  把 prompt 自己按词取均值，ρ 反而高于逐句（en-nn Mod .5345 对 .4894）。
  说明逐句预测里的句内变异，噪声多于信号。

做法（全部只用预测分，不需要人工分）：
  pred_i = alpha * mean_group(pred) + (1 - alpha) * pred_i
  alpha = 0 是原样，alpha = 1 是全取组均值。

验证：按词组二分留出。一半词组上选 alpha（最大化 ρ），另一半上报 ρ。
      重复 5 次不同切分，看选中的 alpha 稳不稳、留出集上是否真涨。

用法：
    python scripts/diag/anchor.py
    python scripts/diag/anchor.py --reps 9
"""
import argparse
import collections
import csv
import json
import os
import random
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
ALPHAS = [i / 20.0 for i in range(21)]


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


def anchored(rows, alpha):
    """rows: [{g, h, p}]，返回 alpha 锚定后的预测列表。"""
    gm = collections.defaultdict(list)
    for r in rows:
        gm[r["g"]].append(r["p"])
    mu = {k: mean(v) for k, v in gm.items()}
    return [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]


def rho_at(rows, alpha):
    return spearman([r["h"] for r in rows], anchored(rows, alpha))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()

    print("=== 全量 dev 上的 alpha 曲线（仅看形状，不当结论）===")
    print("%-12s %6s %6s %6s %6s %6s %6s %6s"
          % ("单元", "a=0", "a=.2", "a=.4", "a=.6", "a=.8", "a=1", "最优a"))
    results = []
    for label, tag, keycol, goldcol, j, prom_f in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        prom = read_csv(prom_f, j)
        ids = [i for i in gold if i in prom]
        rows = [{"g": comp[i], "h": gold[i], "p": prom[i]} for i in ids]
        groups = sorted(set(r["g"] for r in rows))
        r0 = rho_at(rows, 0.0)
        r1 = rho_at(rows, 1.0)
        curve = [rho_at(rows, al) for al in ALPHAS]
        best_i = max(range(len(curve)), key=lambda k: curve[k])
        print("%-12s %6.4f %6.4f %6.4f %6.4f %6.4f %6.4f %6.2f"
              % (label, r0, rho_at(rows, .2), rho_at(rows, .4),
                 rho_at(rows, .6), rho_at(rows, .8), r1, ALPHAS[best_i]))
        results.append(dict(unit=label, rows=rows, groups=groups,
                            r0=r0, r1=r1, best_a=ALPHAS[best_i], best=curve[best_i]))

    print()
    print("=== 留出验证：一半词组选 alpha，另一半报 rho ===")
    print("%-12s %8s %10s %10s %9s %8s" %
          ("单元", "选中a中位", "留出a=0", "留出最优a", "提升", "优于a=0次数"))
    rnd = random.Random(a.seed)
    for r in results:
        gs = list(r["groups"])
        d_a0, d_ab, wins = [], [], 0
        for _ in range(a.reps):
            rnd.shuffle(gs)
            half = len(gs) // 2
            sel, hold = set(gs[:half]), set(gs[half:])
            rs = [x for x in r["rows"] if x["g"] in sel]
            rh = [x for x in r["rows"] if x["g"] in hold]
            if len(rs) < 30 or len(rh) < 30:
                continue
            curves = [rho_at(rs, al) for al in ALPHAS]
            ka = ALPHAS[max(range(len(curves)), key=lambda k: curves[k])]
            v0 = rho_at(rh, 0.0)
            va = rho_at(rh, ka)
            d_a0.append(ka)
            d_ab.append(va - v0)
            if va > v0:
                wins += 1
        if not d_ab:
            continue
        print("%-12s %10.2f %10.4f %10.4f %+9.4f %6d/%d"
              % (r["unit"], sorted(d_a0)[len(d_a0) // 2],
                 r["r0"], r["r0"] + mean(d_ab), mean(d_ab), wins, len(d_ab)))

    print()
    print("=== 对照：直接用组均值（a=1）在留出集上 ===")
    print("%-12s %12s %12s %10s" % ("单元", "留出 a=0", "留出 a=1", "差"))
    for r in results:
        gs = list(r["groups"])
        d = []
        for _ in range(a.reps):
            rnd.shuffle(gs)
            half = len(gs) // 2
            hold = set(gs[half:])
            rh = [x for x in r["rows"] if x["g"] in hold]
            if len(rh) < 30:
                continue
            d.append(rho_at(rh, 1.0) - rho_at(rh, 0.0))
        if d:
            print("%-12s %12.4f %12.4f %+10.4f"
                  % (r["unit"], r["r0"], r["r0"] + mean(d), mean(d)))

    json.dump([{k: v for k, v in r.items() if k != "rows"} for r in results],
              open(os.path.join(ROOT, "results/diag/anchor.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n写入 results/diag/anchor.json")


if __name__ == "__main__":
    main()
