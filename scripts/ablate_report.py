# -*- coding: utf-8 -*-
r"""
ablate_report.py —— 汇总 E-A/B/C/D 四组结果并给出配对比较。

【口径】
    所有组都限制在「四组都有预测的 ContextID」上计算，缺一行的组不参与，
    避免样本不同导致 ρ 不可比。
    Δ 一律是「B 减去对方」，因为 B 是待检验的真辞源条件。
    Δ 的区间按目标词重采样（同一条复合词的多个句子彼此相关，不能按句子独立重采样）。

【用法】
    python scripts\ablate_report.py
    python scripts\ablate_report.py --n_boot 2000
"""

import os
import csv
import sys
import random
import argparse

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")

# 组的顺序固定：A 基准，B 真辞源，C 打乱，D 伪造
GROUPS = [
    ("E-A 无辞源", os.path.join(RES, "en-nn-dev-v4-full.csv")),
    ("E-B 真辞源", os.path.join(RES, "ab-en-nn-B-real.csv")),
    ("E-C 打乱",   os.path.join(RES, "ab-en-nn-C-shuffle.csv")),
    ("E-D 伪造",   os.path.join(RES, "ab-en-nn-D-fake.csv")),
]


def rank(v):
    n = len(v)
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


def spearman(x, y):
    n = len(x)
    if n < 3:
        return float("nan")
    if len(set(x)) == 1 or len(set(y)) == 1:
        return 0.0
    a, b = rank(x), rank(y)
    ma, mb = sum(a) / n, sum(b) / n
    num = sum((a[i] - ma) * (b[i] - mb) for i in range(n))
    den = (sum((v - ma) ** 2 for v in a) * sum((v - mb) ** 2 for v in b)) ** 0.5
    return num / den if den else 0.0


def read_pred(path):
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("ContextID")
            if not cid:
                continue
            try:
                m = float(r["pred_mod"]) if r.get("pred_mod") not in ("", None) else None
            except ValueError:
                m = None
            try:
                h = float(r["pred_head"]) if r.get("pred_head") not in ("", None) else None
            except ValueError:
                h = None
            out[cid] = (m, h)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", default=os.path.join(DATA, "_ab_en_nn_B.tsv"))
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=20271125)
    args = ap.parse_args()

    with open(args.gold, encoding="utf-8-sig", newline="") as f:
        gold = {r["ContextID"]: r for r in csv.DictReader(f, delimiter="\t")}

    preds = [(name, read_pred(p)) for name, p in GROUPS]
    common = set(gold)
    for _, d in preds:
        common &= set(d)
    cids = sorted(common)
    print("四组与金标准都有预测的行：%d（目标词 %d 个）"
          % (len(cids), len(set(gold[c]["Compound"] for c in cids))))
    for name, d in preds:
        print("  %-10s 有预测 %d 行" % (name, len(d)))
    if len(cids) < 20:
        print("[中止] 共同行太少，先等 D 组跑完。")
        return

    gm = [float(gold[c]["ModAvg"]) for c in cids]
    gh = [float(gold[c]["HeadAvg"]) for c in cids]

    print("\n=== 各组在共同行上的 ρ ===")
    print("%-12s %10s %10s" % ("条件", "modifier", "head"))
    vals = {}
    for name, d in preds:
        vm = [d[c][0] for c in cids]
        vh = [d[c][1] for c in cids]
        rm, rh = spearman(vm, gm), spearman(vh, gh)
        vals[name] = (vm, vh)
        print("%-12s %10.4f %10.4f" % (name, rm, rh))

    base_name = preds[0][0]
    bm, bh = vals[preds[1][0]]
    am, ah = vals[base_name]
    print("\n=== 配对 Δ（B 减去对方，同一批行）===")
    print("%-12s %9s %9s" % ("对照", "modifier", "head"))
    for name, _ in ((preds[0][0], 0), (preds[2][0], 0), (preds[3][0], 0)):
        xm, xh = vals[name]
        print("%-12s %+9.4f %+9.4f"
              % ("B − " + name.split()[0], spearman(bm, gm) - spearman(xm, gm),
                 spearman(bh, gh) - spearman(xh, gh)))

    # 按目标词重采样
    groups = {}
    for i, c in enumerate(cids):
        groups.setdefault(gold[c]["Compound"], []).append(i)
    keys = list(groups)
    if len(keys) < 10:
        print("\n[提示] 目标词只有 %d 个，bootstrap 不可信，跳过。" % len(keys))
        return

    rnd = random.Random(args.seed)
    pairs = [(preds[0][0], "vs A"), (preds[2][0], "vs C"), (preds[3][0], "vs D")]
    diffs = {k: {"mod": [], "head": []} for k in ("vs A", "vs C", "vs D")}
    for _ in range(args.n_boot):
        pick = []
        for _ in range(len(keys)):
            pick.extend(groups[keys[rnd.randrange(len(keys))]])
        xa = [bm[i] for i in pick]
        xb = [bh[i] for i in pick]
        xg_m = [gm[i] for i in pick]
        xg_h = [gh[i] for i in pick]
        rb_m, rb_h = spearman(xa, xg_m), spearman(xb, xg_h)
        for name, tag in pairs:
            ym, yh = vals[name]
            diffs[tag]["mod"].append(rb_m - spearman([ym[i] for i in pick], xg_m))
            diffs[tag]["head"].append(rb_h - spearman([yh[i] for i in pick], xg_h))

    print("\n=== Δ 的 95%% 区间（按目标词重采样 %d 次，%d 个词）===" % (args.n_boot, len(keys)))
    for tag in ("vs A", "vs C", "vs D"):
        for col in ("mod", "head"):
            ds = sorted(diffs[tag][col])
            lo, hi = ds[int(0.025 * len(ds))], ds[int(0.975 * len(ds))]
            mean = sum(ds) / len(ds)
            verdict = ("区间整体大于 0" if lo > 0 else
                       ("区间整体小于 0" if hi < 0 else "跨 0"))
            print("B %-5s %-5s 均值 %+.4f  区间 [%+.4f, %+.4f]  %s"
                  % (tag, col, mean, lo, hi, verdict))


if __name__ == "__main__":
    main()
