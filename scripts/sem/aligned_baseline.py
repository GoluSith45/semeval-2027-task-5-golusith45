# -*- coding: utf-8 -*-
"""把规则基线、prompt 基线统一到「BERT 对齐成功」的那部分句子上重算。

为什么要重算：融合只能在 BERT 有行的句子上做，德语 647 句里只有 609 句对齐成功。
如果基线仍报 647 句的 ρ，融合前后就不是同一个集合，Δ 会被集合差异污染。

用法：
    python scripts/sem/aligned_baseline.py
"""
import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drift_corr import pearson, rankdata  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))

CASES = [
    ("de-nn", "data/de-nn-train-dev.tsv", "results/baseline-de-nn-train-dev.csv",
     "results/de-nn-dev-v5dec-full.csv", "results/bert_base_de_nn.csv", ["ModAvg", "HeadAvg"]),
    ("en-nn", "data/en-nn-train-dev.tsv", "results/baseline-en-nn-train-dev.csv",
     "results/en-nn-dev-v6dec-full.csv", "results/bert_base_en_nn.csv", ["ModAvg", "HeadAvg"]),
]


def read_tsv(path, keys):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["ContextID"]] = tuple(float(r[k]) for k in keys)
    return out


def read_pred(path, n):
    """两列预测（Mod/Head）或一列（PV）。返回 {id: tuple}"""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) < 1 + n:
                continue
            try:
                out[r[0]] = tuple(float(x) for x in r[1:1 + n])
            except ValueError:
                pass
    return out


def rho(x, y):
    return pearson(rankdata(np.asarray(x)), rankdata(np.asarray(y)))


for tag, gold_p, base_p, prompt_p, bert_p, keys in CASES:
    gold = read_tsv(os.path.join(ROOT, gold_p), keys)
    idx, seen = [], set()
    with open(os.path.join(ROOT, bert_p), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            i = r["ContextID"]
            if i not in seen:
                seen.add(i)
                idx.append(i)
    aligned = [i for i in idx if i in gold]
    base = read_pred(os.path.join(ROOT, base_p), 2)
    prom = read_pred(os.path.join(ROOT, prompt_p), 2)
    print("=" * 70)
    print("%s  gold %d  BERT 对齐 %d  百分比 %.1f%%"
          % (tag, len(gold), len(aligned), 100.0 * len(aligned) / len(gold)))
    for j, name in enumerate(("Mod", "Head")):
        g = [gold[i][j] for i in aligned]
        b = [base[i][j] for i in aligned if i in base]
        p = [prom[i][j] for i in aligned if i in prom]
        ids_b = [i for i in aligned if i in base]
        ids_p = [i for i in aligned if i in prom]
        rb = rho([base[i][j] for i in ids_b], [gold[i][j] for i in ids_b])
        rp = rho([prom[i][j] for i in ids_p], [gold[i][j] for i in ids_p])
        print("  %-4s 规则基线 %+.4f (n=%d)   prompt %+.4f (n=%d)  差 %+.4f"
              % (name, rb, len(ids_b), rp, len(ids_p), rp - rb))
