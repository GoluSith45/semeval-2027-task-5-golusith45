# -*- coding: utf-8 -*-
"""在同一批行上对比 v4 与查表基线，避免样本不同导致的不可比。

用法：python scripts/paired_compare.py --pred results/en-nn-dev-v4-150.csv
"""
import argparse
import csv
import os
import random


def read_csv(path, key):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r[key]: r for r in csv.DictReader(f)}


def read_tsv(path, key):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r[key]: r for r in csv.DictReader(f, delimiter="\t")}


def spearman(x, y):
    n = len(x)

    def rank(v):
        order = sorted(range(n), key=lambda i: v[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and v[order[j + 1]] == v[order[i]]:
                j += 1
            a = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                r[order[k]] = a
            i = j + 1
        return r

    a, b = rank(x), rank(y)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = (sum((v - ma) ** 2 for v in a) * sum((v - mb) ** 2 for v in b)) ** 0.5
    return num / den if den else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--baseline", default="results/baseline-en-nn-train-dev.csv")
    ap.add_argument("--gold", default="data/en-nn-train-dev.tsv")
    ap.add_argument("--n_boot", type=int, default=2000)
    args = ap.parse_args()

    gold = read_tsv(args.gold, "ContextID")
    pred = read_csv(args.pred, "ContextID")
    base = read_csv(args.baseline, "ContextID")

    cids = [c for c in pred if c in base and c in gold]
    print("预测 %d 行，基线 %d 行，金标准 %d 行" % (len(pred), len(base), len(gold)))
    print("三方都有：%d 行，覆盖目标词 %d 个"
          % (len(cids), len(set(gold[c]["Compound"] for c in cids))))
    if not cids:
        return

    gm = [float(gold[c]["ModAvg"]) for c in cids]
    gh = [float(gold[c]["HeadAvg"]) for c in cids]
    vm = [float(pred[c]["pred_mod"]) for c in cids]
    vh = [float(pred[c]["pred_head"]) for c in cids]
    bm = [float(base[c]["pred_mod"]) for c in cids]
    bh = [float(base[c]["pred_head"]) for c in cids]

    print("\n=== 同一批行上的对比（这是唯一可比的口径）===")
    print("%-6s %10s %10s %8s" % ("单元", "v4", "基线", "Δ"))
    for name, a, b, g in (("mod", vm, bm, gm), ("head", vh, bh, gh)):
        r1, r2 = spearman(a, g), spearman(b, g)
        print("%-6s %10.4f %10.4f %+8.4f" % (name, r1, r2, r1 - r2))

    # 按目标词重采样，看 Δ 的区间
    groups = {}
    for i, c in enumerate(cids):
        groups.setdefault(gold[c]["Compound"], []).append(i)
    keys = list(groups)
    if len(keys) < 10:
        print("\n[提示] 目标词只有 %d 个，bootstrap 区间不可信，不计算。" % len(keys))
        return

    random.seed(20271124)
    diffs = {"mod": [], "head": []}
    for _ in range(args.n_boot):
        pick = []
        for _ in range(len(keys)):
            pick.extend(groups[keys[random.randrange(len(keys))]])
        for name, a, b, g in (("mod", vm, bm, gm), ("head", vh, bh, gh)):
            xa = [a[i] for i in pick]
            xb = [b[i] for i in pick]
            xg = [g[i] for i in pick]
            diffs[name].append(spearman(xa, xg) - spearman(xb, xg))

    print("\n=== Δ 的 95%% 区间（按目标词重采样 %d 次）===" % args.n_boot)
    for name, ds in diffs.items():
        ds.sort()
        lo, hi = ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds))]
        mean = sum(ds) / len(ds)
        verdict = "区间整体大于 0" if lo > 0 else ("区间整体小于 0" if hi < 0 else "跨 0，不能声称有效")
        print("%-6s 均值 %+.4f  区间 [%+.4f, %+.4f]  %s" % (name, mean, lo, hi, verdict))


if __name__ == "__main__":
    main()
