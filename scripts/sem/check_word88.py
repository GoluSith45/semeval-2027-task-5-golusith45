# -*- coding: utf-8 -*-
"""88 词复现的分布体检：取值唯一数、众数占比、并列率。

ρ 只看名次，分数塌缩（大量同值）会把区间压扁，所以除了相关系数还要看这三项。
"""
import collections
import csv
import os
import statistics as st
import sys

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
            try:
                out[r["ContextID"]] = (float(r["pred_mod"]), float(r["pred_head"]))
            except (ValueError, KeyError):
                pass
    return out


gold = load_tsv(os.path.join(ROOT, "data/_word88_reddy.tsv"))
print("金标 %d 行，列：%s" % (len(gold), list(gold[0].keys())))

for tag in ("05", "sim"):
    pred = load_pred(os.path.join(ROOT, "results/word88_v7_%s.csv" % tag))
    ids = [r["ContextID"] for r in gold if r["ContextID"] in pred]
    print("=" * 66)
    print("v7_%s：覆盖 %d / %d" % (tag, len(ids), len(gold)))
    for j, (name, gk) in enumerate((("Mod", "ModAvg"), ("Head", "HeadAvg"))):
        vals = [pred[i][j] for i in ids]
        g = [float(r[gk]) for r in gold if r["ContextID"] in pred]
        c = collections.Counter(vals)
        ties = len(vals) - len(set(vals))
        print("  %-4s ρ=%+.4f  唯一值 %2d  众数 %s 占比 %.1f%%  并列 %d 行  mean %.2f sd %.2f"
              % (name, pearson(rankdata(vals), rankdata(g)), len(c),
                 c.most_common(1)[0][0], 100.0 * c.most_common(1)[0][1] / len(vals),
                 ties, st.mean(vals), st.pstdev(vals)))
