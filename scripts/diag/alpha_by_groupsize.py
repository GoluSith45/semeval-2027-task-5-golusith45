#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""一个 alpha 用在所有组上，代价是多少？

背景：每个评分单元只有一个收缩系数 alpha。若 test 的组大小分布与开发集不同，
单个 alpha 可能失配。这个脚本回答两件事：

  1. 按组大小分层（按组数的三分位切），每层单独扫 alpha，看最优值是否随组大小单调变化
  2. 把「按层取 alpha」真的应用到整个集合上，得到全集合 rho，再与单一 alpha 比

第 2 步是关键：子集上的 rho 不能加权平均成全集合 rho（取值范围不同），
必须在全集合上重算。差额为正说明分层有收益，接近 0 或为负说明单 alpha 够用。

只看锚定本身，不含名次融合——问的是 alpha，不是融合权重。
"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402

from unified import CASES, CFG, read_gold, read_pred  # noqa: E402

ALPHAS = [round(i * 0.1, 1) for i in range(11)]


def rho_full(ids, gold, prom, comp, mu, alpha_of):
    pred = [alpha_of[comp[i]] * mu[comp[i]] + (1 - alpha_of[comp[i]]) * prom[i] for i in ids]
    return spearman([gold[i] for i in ids], pred)


def main():
    rows = []
    for label, tag, keycol, goldcol, j, base_f, bj, prom_f, pj, bert_f, bcol, layer in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        base = read_pred(base_f, bj)
        prom = read_pred(prom_f, pj)
        ids = [i for i in gold if i in base and i in prom]
        if not ids:
            continue
        g_all = collections.defaultdict(list)
        for i in ids:
            g_all[comp[i]].append(i)
        sizes = sorted(len(v) for v in g_all.values())
        if len(sizes) < 12:
            continue
        q1, q2 = sizes[len(sizes) // 3], sizes[2 * len(sizes) // 3]
        strata = {
            "small": [k for k, v in g_all.items() if len(v) <= q1],
            "mid": [k for k, v in g_all.items() if q1 < len(v) <= q2],
            "large": [k for k, v in g_all.items() if len(v) > q2],
        }
        alpha0 = CFG[label][0]
        mu = {k: mean([prom[i] for i in v]) for k, v in g_all.items()}
        flat = {k: alpha0 for k in g_all}

        rec = {"unit": label, "n": len(ids), "G": len(g_all), "alpha_cfg": alpha0,
               "rho_cfg": rho_full(ids, gold, prom, comp, mu, flat), "strata": {}}

        # 分层扫 alpha（子集 rho 只用来挑每层的 alpha，不参与比较）
        alpha_of = {}
        for name, keys in strata.items():
            sub = [i for k in keys for i in g_all[k]]
            if not sub:
                continue
            c = [(a, rho_full(sub, gold, prom, comp, mu, {k: a for k in g_all})) for a in ALPHAS]
            b = max(c, key=lambda x: x[1])
            for k in keys:
                alpha_of[k] = b[0]
            rec["strata"][name] = {"groups": len(keys), "n": len(sub),
                                   "alpha_best": b[0], "rho_sub_best": b[1]}

        rec["rho_piecewise"] = rho_full(ids, gold, prom, comp, mu, alpha_of or flat)
        rec["gap"] = rec["rho_piecewise"] - rec["rho_cfg"]
        rows.append(rec)

    print("%-12s %5s %4s %6s %9s %10s %8s" %
          ("unit", "n", "G", "cfg", "rho(cfg)", "rho(piece)", "gap"))
    print("-" * 62)
    for r in rows:
        print("%-12s %5d %4d %6.2f %9.4f %10.4f %+8.4f" %
              (r["unit"], r["n"], r["G"], r["alpha_cfg"], r["rho_cfg"],
               r["rho_piecewise"], r["gap"]))

    print("\nper-stratum best alpha (n sentences)")
    for r in rows:
        parts = ["%s a=%.1f(%d)" % (k, v["alpha_best"], v["n"]) for k, v in r["strata"].items()]
        print("  %-12s %s" % (r["unit"], "; ".join(parts)))

    out = os.path.join(ROOT, "results/diag/alpha_groupsize.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\nwrote results/diag/alpha_groupsize.json")


if __name__ == "__main__":
    main()
