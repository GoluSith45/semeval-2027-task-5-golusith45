# -*- coding: utf-8 -*-
"""
六列的「读句子还是认词」检验。

问题：特征与人工分的相关里，有多少只是因为「同一个词组的句子分数本来就接近」？
做法两层：
  1) 方差分解 η²：按词组分组，组均值能解释人工分多少方差。
     η² 越高，说明分数越由「是哪个词组」决定，句子内部差异越小。
  2) 组内相关：把分数与特征各自减去组均值后算名次相关，词身份被完全消掉，
     剩下的只有同一词组不同句子之间的差异。区间不跨 0 才算特征真的在读句子。

第三层：把 prompt 与融合也按同样办法算一遍。这样能回答一个具体问题——
融合的增益是在组内把句子排得更准（真读句子），还是在组间把词组排得更准
（仍然是认词）。两者的区别决定论文能写什么。

用法：
    python scripts/sem/within_group.py
"""
import collections
import csv
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
from drift_corr import pearson, rankdata  # noqa: E402
from make_fusion_submission import to_scores  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))

CASES = [
    dict(tag="en-nn", unit="Mod", key="Compound", gold="data/en-nn-train-dev.tsv",
         gold_col="ModAvg", bert="results/bert_base_en_nn.csv", col="shift_mod", layer=10,
         prompt="results/en-nn-dev-v6dec-full.csv", pj=0, w=0.1),
    dict(tag="en-nn", unit="Head", key="Compound", gold="data/en-nn-train-dev.tsv",
         gold_col="HeadAvg", bert="results/bert_base_en_nn.csv", col="shift_head", layer=10,
         prompt="results/en-nn-dev-v6dec-full.csv", pj=1, w=0.4),
    dict(tag="en-pv", unit="Avg", key="ParticleVerb", gold="data/en-pv-train-dev.tsv",
         gold_col="Avg", bert="results/bert_pv_en.csv", col="shift_base", layer=6,
         prompt="results/en-pv-dev-v4-full.csv", pj=0, w=0.1),
    dict(tag="de-nn", unit="Mod", key="Compound", gold="data/de-nn-train-dev.tsv",
         gold_col="ModAvg", bert="results/bert_base_de_nn.csv", col="shift_mod", layer=11,
         prompt="results/de-nn-dev-v5dec-full.csv", pj=0, w=0.1),
    dict(tag="de-nn", unit="Head", key="Compound", gold="data/de-nn-train-dev.tsv",
         gold_col="HeadAvg", bert="results/bert_base_de_nn.csv", col="shift_head", layer=5,
         prompt="results/de-nn-dev-v5dec-full.csv", pj=1, w=0.4),
    dict(tag="de-pv", unit="Avg", key="ParticleVerb", gold="data/de-pv-train-dev.tsv",
         gold_col="Avg", bert="results/bert_pv_de.csv", col="shift_base", layer=12,
         prompt="results/de-pv-dev-v4-full.csv", pj=0, w=0.3),
]


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


def read_gold(path, key, col):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["ContextID"]] = (r[key], float(r[col]))
    return out


def read_bert(path, col, layer):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[r["ContextID"]] = float(r[col])
    return out


def demean(v, groups):
    out = np.array(v, dtype=float)
    for gs in groups.values():
        out[gs] -= out[gs].mean()
    return out


def eta2(v, groups):
    total = ((v - v.mean()) ** 2).sum()
    within = sum(((v[gs] - v[gs].mean()) ** 2).sum() for gs in groups.values())
    return 1 - within / total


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


def main():
    print("=" * 104)
    print("%-6s %-5s %6s %5s %9s %9s %10s %-22s"
          % ("数据", "列", "句", "词组", "总体ρ", "η²人工", "组内ρ", "组内ρ区间"))
    print("-" * 104)
    store = {}
    for c in CASES:
        gold = read_gold(c["gold"], c["key"], c["gold_col"])
        bert = read_bert(c["bert"], c["col"], c["layer"])
        ids = [i for i in gold if i in bert]
        g = np.array([gold[i][1] for i in ids])
        s = np.array([-bert[i] for i in ids])
        comp = [gold[i][0] for i in ids]

        by = collections.defaultdict(list)
        for k, name in enumerate(comp):
            by[name].append(k)
        by = {k: np.array(v) for k, v in by.items()}
        keys = sorted(by)

        gd, sd = demean(g, by), demean(s, by)
        r = rho(sd, gd)
        rng = random.Random(20261126)
        draws = []
        for _ in range(2000):
            draws.append([k for x in (rng.choice(keys) for _ in keys) for k in by[x]])
        b = np.array([rho(sd[k], gd[k]) for k in draws])
        lo, hi = np.percentile(b, 2.5), np.percentile(b, 97.5)
        flag = "跨0" if lo * hi < 0 else "不跨0"
        # 不依赖减均值的第二种检验：每组单独算 ρ，看符号一致的组占多少
        per = np.array([rho(s[gs], g[gs]) for _, gs in sorted(by.items()) if len(gs) >= 4])
        print("%-6s %-5s %6d %5d %+9.4f %9.3f %+10.4f [%+.4f, %+.4f] %-5s 组内ρ>0 %2d/%2d 中位 %+.3f"
              % (c["tag"], c["unit"], len(ids), len(keys), rho(s, g), eta2(g, by), r, lo, hi, flag,
                 int((per > 0).sum()), len(per), np.median(per)))
        store[c["tag"] + c["unit"]] = (g, s, by, keys, gd, sd)
    print("-" * 104)
    print("η²人工 = 只用「哪个词组」这一个信息能解释的人工分方差比例；组内ρ = 双方各减组均值后的名次相关")
    print("最后两列 = 每组单独算 ρ（组内至少 4 句）时为正的组数与中位数，不依赖减均值")

    print()
    print("=" * 104)
    print("第二块：prompt 与融合在组内的表现（同一批句子，同一分组）")
    print("-" * 104)
    print("%-6s %-5s %10s %11s %10s %10s %-24s"
          % ("数据", "列", "组内ρ偏移", "组内ρprompt", "组内ρ融合", "Δ融合−prompt", "95% 区间"))
    print("-" * 104)
    for c in CASES:
        g, s, by, keys, gd, sd = store[c["tag"] + c["unit"]]
        prom = read_pred(c["prompt"], c["pj"])
        gold = read_gold(c["gold"], c["key"], c["gold_col"])
        bert = read_bert(c["bert"], c["col"], c["layer"])
        ids = [i for i in gold if i in bert and i in prom]
        g2 = np.array([gold[i][1] for i in ids])
        comp = [gold[i][0] for i in ids]
        by2 = collections.defaultdict(list)
        for k, name in enumerate(comp):
            by2[name].append(k)
        by2 = {k: np.array(v) for k, v in by2.items()}
        s2 = np.array([-bert[i] for i in ids])
        p2 = np.array([prom[i] for i in ids])
        n = len(p2)
        rank = (1 - c["w"]) * (rankdata(p2) - 0.5) / n + c["w"] * (rankdata(s2) - 0.5) / n
        fus, _ = to_scores(p2, rank)

        gd2, pd2, fd2 = demean(g2, by2), demean(p2, by2), demean(fus, by2)
        rp, rf = rho(pd2, gd2), rho(fd2, gd2)
        keys2 = sorted(by2)
        rng = random.Random(20261126)
        dd = []
        for _ in range(2000):
            k = [x for y in (rng.choice(keys2) for _ in keys2) for x in by2[y]]
            dd.append(rho(fd2[k], gd2[k]) - rho(pd2[k], gd2[k]))
        dd = np.array(dd)
        lo, hi = np.percentile(dd, 2.5), np.percentile(dd, 97.5)
        print("%-6s %-5s %+10.4f %+11.4f %+10.4f %+10.4f [%+.4f, %+.4f] %-5s"
              % (c["tag"], c["unit"], rho(sd, gd), rp, rf, rf - rp, lo, hi,
                 "跨0" if lo * hi < 0 else "不跨0"))
    print("-" * 104)
    print("组内ρ = 双方各减组均值后的名次相关；三列都用同一个分组、同一批句子")
    print("Δ 不跨 0 表示融合在「同一词组的句子之间」排得更准；跨 0 表示融合的增益只在组间")


if __name__ == "__main__":
    main()
