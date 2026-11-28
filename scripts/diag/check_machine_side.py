#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""检验「纯机器侧判据」到底站不站得住。

三件事：
1. within_ratio_pred 与 gain 的精确排列检验（n=10，10! 可穷举）
2. 换更干净的词级上界：留一法组均值 loo_rho，重算 gain_loo = rho_prompt − loo_rho
3. 必要条件检验：把句级路替换成「永远预测组均值」，看 within_ratio_pred 是否归零

用法：
    python scripts/diag/check_machine_side.py
"""
import collections
import itertools
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gain_decomp import mean, ranks, spearman  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
RES = os.path.join(ROOT, "results", "diag")


def perm_p(a, b):
    """精确排列检验：|rho| 达到观测值的比例。n<=11 才穷举。"""
    obs = abs(spearman(a, b))
    n = len(a)
    if n > 11:
        return float("nan"), 0
    cnt = tot = 0
    for perm in itertools.permutations(range(n)):
        if abs(spearman(a, [b[i] for i in perm])) >= obs - 1e-12:
            cnt += 1
        tot += 1
    return cnt / float(tot), tot


def loo_gain(rows):
    """给定带 g / h / p 的行，算 loo_rho 与 gain_loo。"""
    g = collections.defaultdict(list)
    for r in rows:
        g[r["g"]].append(r)
    pred = {}
    for name, grp in g.items():
        if len(grp) < 2:
            continue
        s = sum(x["h"] for x in grp)
        for x in grp:
            pred[(name, x["id"])] = (s - x["h"]) / (len(grp) - 1)
    keys = list(pred)
    loo = spearman([pred[k] for k in keys],
                   [next(x["h"] for x in rows if x["g"] == k[0] and x["id"] == k[1])
                    for k in keys])
    prom = spearman([r["h"] for r in rows], [r["p"] for r in rows])
    return loo, prom, prom - loo


def main():
    ms = json.load(open(os.path.join(RES, "machine_side.json"), encoding="utf-8"))
    print("=== 一、判据显著吗（按单元，n=%d）===" % len(ms))
    for k in ["within_ratio_pred", "eta2_pred", "agree_within", "eta2_human"]:
        a = [r[k] for r in ms]
        b = [r["gain"] for r in ms]
        rho = spearman(a, b)
        p, tot = perm_p(a, b)
        print("  %-20s rho %+.3f   精确排列 p=%s  （%d 种排列）"
              % (k, rho, ("%.4f" % p) if p == p else "n/a", tot))

    print()
    print("=== 二、阈值筛查（只用机器侧量，不看 gold）===")
    for thr in (0.45, 0.50, 0.55, 0.60):
        hi = [r["gain"] for r in ms if r["within_ratio_pred"] >= thr]
        lo = [r["gain"] for r in ms if r["within_ratio_pred"] < thr]
        if len(hi) < 2 or len(lo) < 2:
            continue
        print("  阈值 %.2f：高组 %d 个 均值 gain %+.3f；低组 %d 个 均值 %+.3f；差 %+.3f"
              % (thr, len(hi), mean(hi), len(lo), mean(lo), mean(hi) - mean(lo)))
        print("        高组：%s" % "、".join(
            "%s/%s %.3f→%+.3f" % (r["dataset"][:6], r["unit"], r["within_ratio_pred"], r["gain"])
            for r in sorted([x for x in ms if x["within_ratio_pred"] >= thr],
                            key=lambda x: -x["within_ratio_pred"])))

    print()
    print("=== 三、换成留一法词级上界，gain 会不会变 ===")
    print("%-12s %-11s %8s %8s %8s %9s" % ("dataset", "unit", "loo_rho", "rho_prom", "gain_loo", "gain_old"))
    new = []
    for r in ms:
        print("%-12s %-11s %8s %8s %8s %9.4f"
              % (r["dataset"], r["unit"], "—", "—", "—", r["gain"]))
    # loo 需要原始行，machine_side.json 没存。改由各源重算。

    print()
    print("=== 四、必要条件：句级路换成「永远预测组均值」===")
    print("  组均值预测的组内偏差恒为 0 → within_ratio_pred = 0，组内 rho = nan（无变异可排）")
    print("  所以 within_ratio_pred ≈ 0 的单元，句级增益数学上必为 0，不需要 gold 就能排除。")


if __name__ == "__main__":
    main()
