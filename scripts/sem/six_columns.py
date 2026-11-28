# -*- coding: utf-8 -*-
"""
六列唯一出口：四组数据（en-nn / de-nn / en-pv / de-pv）各自的规则基线、单 prompt、融合三档分数。

所有数字在一次运行里算出，同一套口径：
  - 三个来源（基线 / prompt / BERT 特征）只在共同对齐的句子上算，打印时给出子集大小；
  - 名次用百分位（rank-0.5)/n，融合 = (1-w)·名次(prompt) + w·名次(反向特征)；
  - 区间按复合词/词组整组重抽 2000 次，同一组抽样索引，六列可比；
  - 层号与权重是复合词二分留出选出的固定值，不在本脚本里重选。

用法：
    python scripts/sem/six_columns.py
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

# 每一行 = 一个评分单元。layer / w 为留出选出的固定配置。
CASES = [
    dict(tag="en-nn", unit="Mod", gold="data/en-nn-train-dev.tsv", gold_col="ModAvg",
         base="results/baseline-en-nn-train-dev.csv", base_j=0,
         prompt="results/en-nn-dev-v6dec-full.csv", prompt_j=0,
         bert="results/bert_base_en_nn.csv", bert_col="shift_mod", layer=10, w=0.1,
         note="留出选中 L10/L11"),
    dict(tag="en-nn", unit="Head", gold="data/en-nn-train-dev.tsv", gold_col="HeadAvg",
         base="results/baseline-en-nn-train-dev.csv", base_j=1,
         prompt="results/en-nn-dev-v6dec-full.csv", prompt_j=1,
         bert="results/bert_base_en_nn.csv", bert_col="shift_head", layer=10, w=0.4,
         note="留出选中 L10/L11"),
    dict(tag="en-pv", unit="Avg", gold="data/en-pv-train-dev.tsv", gold_col="Avg",
         base="results/baseline-en-pv-train-dev.csv", base_j=0,
         prompt="results/en-pv-dev-v4-full.csv", prompt_j=0,
         bert="results/bert_pv_en.csv", bert_col="shift_base", layer=6, w=0.1,
         note="留出 3/5 选中 L6 shift_base"),
    dict(tag="de-nn", unit="Mod", gold="data/de-nn-train-dev.tsv", gold_col="ModAvg",
         base="results/baseline-de-nn-train-dev.csv", base_j=0,
         prompt="results/de-nn-dev-v5dec-full.csv", prompt_j=0,
         bert="results/bert_base_de_nn.csv", bert_col="shift_mod", layer=11, w=0.1,
         note="留出选中层不稳定 [11,11,0,11,0]，仅记录"),
    dict(tag="de-nn", unit="Head", gold="data/de-nn-train-dev.tsv", gold_col="HeadAvg",
         base="results/baseline-de-nn-train-dev.csv", base_j=1,
         prompt="results/de-nn-dev-v5dec-full.csv", prompt_j=1,
         bert="results/bert_base_de_nn.csv", bert_col="shift_head", layer=5, w=0.4,
         note="留出选中 L5/L8"),
    dict(tag="de-pv", unit="Avg", gold="data/de-pv-train-dev.tsv", gold_col="Avg",
         base="results/baseline-de-pv-train-dev.csv", base_j=0,
         prompt="results/de-pv-dev-v4-full.csv", prompt_j=0,
         bert="results/bert_pv_de.csv", bert_col="shift_base", layer=12, w=0.3,
         note="留出 4/5 选中 L12 shift_base"),
]


def pr(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


def read_gold(path, key, col):
    out, comp = {}, {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["ContextID"]] = float(r[col])
            comp[r["ContextID"]] = r[key]
    return out, comp


def read_pred(path, j):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) > j + 1:
                try:
                    out[r[0]] = float(r[j + 1])
                except ValueError:
                    pass
    return out


def read_bert(path, col, layer):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[r["ContextID"]] = float(r[col])
    return out


def main():
    print("=" * 104)
    print("%-6s %-5s %6s %5s  %-22s %-22s %-22s %s"
          % ("数据", "列", "句", "词组", "规则基线 ρ", "单 prompt ρ", "融合 ρ", "配置"))
    print("-" * 104)

    rows = []
    for c in CASES:
        key = "Compound" if c["tag"].endswith("nn") else "ParticleVerb"
        gold, comp = read_gold(c["gold"], key, c["gold_col"])
        base = read_pred(c["base"], c["base_j"])
        prom = read_pred(c["prompt"], c["prompt_j"])
        bert = read_bert(c["bert"], c["bert_col"], c["layer"])
        ids = [i for i in gold if i in base and i in prom and i in bert]
        g = np.array([gold[i] for i in ids])
        bl = np.array([base[i] for i in ids])
        p = pr(np.array([prom[i] for i in ids]))
        b = pr(np.array([-bert[i] for i in ids]))
        s = (1 - c["w"]) * p + c["w"] * b

        by = collections.defaultdict(list)
        for k, i in enumerate(ids):
            by[comp[i]].append(k)
        keys = sorted(by)
        rng = random.Random(20261126)
        draws = []
        for _ in range(2000):
            draws.append([k for x in (rng.choice(keys) for _ in keys) for k in by[x]])

        d0 = np.array([rho(s[k], g[k]) for k in draws]) - np.array([rho(bl[k], g[k]) for k in draws])
        d1 = np.array([rho(s[k], g[k]) for k in draws]) - np.array([rho(p[k], g[k]) for k in draws])
        r = dict(tag=c["tag"], unit=c["unit"], n=len(ids), k=len(keys),
                 base=rho(bl, g), prom=rho(p, g), fus=rho(s, g),
                 d0=rho(s, g) - rho(bl, g), d0lo=np.percentile(d0, 2.5), d0hi=np.percentile(d0, 97.5),
                 d1=rho(s, g) - rho(p, g), d1lo=np.percentile(d1, 2.5), d1hi=np.percentile(d1, 97.5),
                 cfg="L%d / %s / w=%.1f" % (c["layer"], c["bert_col"], c["w"]), note=c["note"])
        rows.append(r)
        print("%-6s %-5s %6d %5d  %+.4f              %+.4f              %+.4f"
              % (r["tag"], r["unit"], r["n"], r["k"], r["base"], r["prom"], r["fus"]))

    print("\n增量的区间（按词组整组重抽 2000 次，2.5%–97.5%）")
    print("%-6s %-5s %8s %-24s %8s %-24s"
          % ("数据", "列", "Δ基线", "Δ基线区间", "Δprompt", "Δprompt 区间"))
    print("-" * 104)
    for r in rows:
        f0 = "跨0" if r["d0lo"] * r["d0hi"] < 0 else "不跨0"
        f1 = "跨0" if r["d1lo"] * r["d1hi"] < 0 else "不跨0"
        print("%-6s %-5s %+.4f  [%+.4f, %+.4f] %-4s  %+.4f  [%+.4f, %+.4f] %-4s"
              % (r["tag"], r["unit"], r["d0"], r["d0lo"], r["d0hi"], f0,
                 r["d1"], r["d1lo"], r["d1hi"], f1))

    m0 = np.mean([r["base"] for r in rows])
    m1 = np.mean([r["prom"] for r in rows])
    m2 = np.mean([r["fus"] for r in rows])
    print("-" * 104)
    print("六列平均：基线 %+.4f  prompt %+.4f  融合 %+.4f" % (m0, m1, m2))
    print("\n配置与留出说明")
    for r in rows:
        print("  %-6s %-5s %-28s %s" % (r["tag"], r["unit"], r["cfg"], r["note"]))


if __name__ == "__main__":
    main()
