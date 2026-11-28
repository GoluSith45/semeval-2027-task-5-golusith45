# -*- coding: utf-8 -*-
"""88 词复现的区间与两版问法之差。

重抽单位是词（88 个词各自独立），不是行；同一词在 tsv 里只出现一次，
所以按行重抽与按词重抽在这里等价，仍然写清楚是为了和句子级的做法对齐。
"""
import csv
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "sem"))
from drift_corr import pearson, rankdata  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))


def load_tsv(p):
    with open(p, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def load_pred(p):
    out = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[r["ContextID"]] = (float(r["pred_mod"]), float(r["pred_head"]))
    return out


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


gold = load_tsv(os.path.join(ROOT, "data/_word88_reddy.tsv"))
ids = [r["ContextID"] for r in gold]
gm = np.array([float(r["ModAvg"]) for r in gold])
gh = np.array([float(r["HeadAvg"]) for r in gold])
P = {t: load_pred(os.path.join(ROOT, "results/word88_v7_%s.csv" % t)) for t in ("05", "sim")}
M = {t: np.array([P[t][i][0] for i in ids]) for t in P}
H = {t: np.array([P[t][i][1] for i in ids]) for t in P}

rng = random.Random(20261125)
draws = [[rng.randrange(len(ids)) for _ in ids] for _ in range(2000)]

print("88 词，词级 bootstrap 2000 次")
for t in ("05", "sim"):
    for name, pred, g in (("Mod", M[t], gm), ("Head", H[t], gh)):
        b = np.array([rho(pred[d], g[d]) for d in draws])
        print("  v7_%-3s %-4s ρ=%+.4f  95%%CI [%+.4f, %+.4f]"
              % (t, name, rho(pred, g), np.percentile(b, 2.5), np.percentile(b, 97.5)))

print("\n两版之差（05 减 sim）")
for name, a, b_, g in (("Mod", M["05"], M["sim"], gm), ("Head", H["05"], H["sim"], gh)):
    d = np.array([rho(a[x], g[x]) - rho(b_[x], g[x]) for x in draws])
    print("  %-4s %+.4f [%+.4f, %+.4f] 跨0=%s"
          % (name, rho(a, g) - rho(b_, g), np.percentile(d, 2.5), np.percentile(d, 97.5),
             "是" if np.percentile(d, 2.5) * np.percentile(d, 97.5) < 0 else "否"))
