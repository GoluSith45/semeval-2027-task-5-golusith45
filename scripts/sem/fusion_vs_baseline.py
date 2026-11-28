# -*- coding: utf-8 -*-
"""论文表要的四行数：规则基线 / 单 prompt / 融合 / 融合作差。

三个数据源必须在同一批句子上对齐，否则 Δ 里混进了集合差异。
德语 647 句里 609 句能与 BERT 结果对上，英语 728 句里 722 句，所以两种语言
的对照都只在各自的对齐子集上算，并在输出里打印子集大小。

bootstrap 按复合词整组重抽 2000 次（同组句子不独立）。

用法：
    python scripts/sem/fusion_vs_baseline.py
"""
import collections
import csv
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drift_corr import pearson, rankdata  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))

CASES = [
    dict(tag="de-nn", gold="data/de-nn-train-dev.tsv", base="results/baseline-de-nn-train-dev.csv",
         prompt="results/de-nn-dev-v5dec-full.csv", bert="results/bert_base_de_nn.csv",
         layer={"Mod": 11, "Head": 5}, w={"Mod": 0.1, "Head": 0.4}),
    dict(tag="en-nn", gold="data/en-nn-train-dev.tsv", base="results/baseline-en-nn-train-dev.csv",
         prompt="results/en-nn-dev-v6dec-full.csv", bert="results/bert_base_en_nn.csv",
         layer={"Mod": 10, "Head": 10}, w={"Mod": 0.1, "Head": 0.4}),
]


def pr(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


def read_gold(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["ContextID"]] = (r["Compound"], float(r["ModAvg"]), float(r["HeadAvg"]))
    return out


def read_two(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) >= 3:
                try:
                    out[r[0]] = (float(r[1]), float(r[2]))
                except ValueError:
                    pass
    return out


def read_bert(path, layers):
    out = collections.defaultdict(dict)
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            l = int(r["layer"])
            if l not in layers:
                continue
            out[l][r["ContextID"]] = (float(r["shift_mod"]), float(r["shift_head"]))
    return out


def run(c):
    gold = read_gold(os.path.join(ROOT, c["gold"]))
    base = read_two(os.path.join(ROOT, c["base"]))
    prom = read_two(os.path.join(ROOT, c["prompt"]))
    bert = read_bert(os.path.join(ROOT, c["bert"]), set(c["layer"].values()))
    need = set(c["layer"].values())
    ids = [i for i in gold
           if i in base and i in prom and all(i in bert[l] for l in need)]
    comp = {i: gold[i][0] for i in ids}
    by = collections.defaultdict(list)
    for k, i in enumerate(ids):
        by[comp[i]].append(k)
    keys = sorted(by)
    rng = random.Random(20261125)
    draws = []
    for _ in range(2000):
        pick = [k for x in (rng.choice(keys) for _ in keys) for k in by[x]]
        draws.append(pick)

    print("=" * 78)
    print("%s  对齐 %d 句 / %d 个复合词" % (c["tag"], len(ids), len(keys)))
    for j, name in enumerate(("Mod", "Head")):
        l = c["layer"][name]
        g = np.array([gold[i][1 + j] for i in ids])
        bl = np.array([base[i][j] for i in ids])
        p = pr(np.array([prom[i][j] for i in ids]))
        b = pr(np.array([-bert[l][i][j] for i in ids]))
        s = (1 - c["w"][name]) * p + c["w"][name] * b
        f1 = np.array([rho(s[k], g[k]) for k in draws])
        b0 = np.array([rho(bl[k], g[k]) for k in draws])
        b1 = np.array([rho(p[k], g[k]) for k in draws])
        d0, d1 = f1 - b0, f1 - b1
        print("  %-4s L%d w=%.1f | 基线 %+.4f | prompt %+.4f | 融合 %+.4f" %
              (name, l, c["w"][name], rho(bl, g), rho(p, g), rho(s, g)))
        print("        Δ(融合-基线) %+.4f [%+.4f, %+.4f] 跨0=%s" %
              (rho(s, g) - rho(bl, g), np.percentile(d0, 2.5), np.percentile(d0, 97.5),
               "是" if np.percentile(d0, 2.5) * np.percentile(d0, 97.5) < 0 else "否"))
        print("        Δ(融合-prompt) %+.4f [%+.4f, %+.4f] 跨0=%s" %
              (rho(s, g) - rho(p, g), np.percentile(d1, 2.5), np.percentile(d1, 97.5),
               "是" if np.percentile(d1, 2.5) * np.percentile(d1, 97.5) < 0 else "否"))


if __name__ == "__main__":
    for c in CASES:
        run(c)
