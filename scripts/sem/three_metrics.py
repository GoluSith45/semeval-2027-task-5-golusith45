# -*- coding: utf-8 -*-
"""
官方三指标：六列 × 三种预测（规则基线 / 单 prompt / 融合）。

1) compositionality correlation（主指标）：预测分与人工分的 Spearman ρ。
2) context variance correlation（次要指标）：对每个词组，先算它在所有例句上预测分的
   标准差，再与人工分对应的标准差算 Spearman ρ。它衡量「系统是否感知到同一个词组在
   不同句子里组合性会变」，是词级相关，样本量等于词组数。
3) RMSE（辅助指标）：预测分与人工分的均方根误差，看绝对误差幅度。

融合值的生成方式与提交文件完全一致：调用 make_fusion_submission.to_scores，
把融合名次严格单调映射到 prompt 的均值与受限标准差上。
  不用「保分布重排」：那个做法会重新引入并列，ρ 比提交版低 0.03–0.05。
  因此这里每一列的 ρ 必须与 results/six_columns_*.txt 逐位相同；
  RMSE 与 context variance 也在同一份提交值上算。

用法：
    python scripts/sem/three_metrics.py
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
    dict(tag="en-nn", unit="Mod", key="Compound", gold="data/en-nn-train-dev.tsv", gold_col="ModAvg",
         base="results/baseline-en-nn-train-dev.csv", base_j=0,
         prompt="results/en-nn-dev-v6dec-full.csv", prompt_j=0,
         bert="results/bert_base_en_nn.csv", bert_col="shift_mod", layer=10, w=0.1),
    dict(tag="en-nn", unit="Head", key="Compound", gold="data/en-nn-train-dev.tsv", gold_col="HeadAvg",
         base="results/baseline-en-nn-train-dev.csv", base_j=1,
         prompt="results/en-nn-dev-v6dec-full.csv", prompt_j=1,
         bert="results/bert_base_en_nn.csv", bert_col="shift_head", layer=10, w=0.4),
    dict(tag="en-pv", unit="Avg", key="ParticleVerb", gold="data/en-pv-train-dev.tsv", gold_col="Avg",
         base="results/baseline-en-pv-train-dev.csv", base_j=0,
         prompt="results/en-pv-dev-v4-full.csv", prompt_j=0,
         bert="results/bert_pv_en.csv", bert_col="shift_base", layer=6, w=0.1),
    dict(tag="de-nn", unit="Mod", key="Compound", gold="data/de-nn-train-dev.tsv", gold_col="ModAvg",
         base="results/baseline-de-nn-train-dev.csv", base_j=0,
         prompt="results/de-nn-dev-v5dec-full.csv", prompt_j=0,
         bert="results/bert_base_de_nn.csv", bert_col="shift_mod", layer=11, w=0.1),
    dict(tag="de-nn", unit="Head", key="Compound", gold="data/de-nn-train-dev.tsv", gold_col="HeadAvg",
         base="results/baseline-de-nn-train-dev.csv", base_j=1,
         prompt="results/de-nn-dev-v5dec-full.csv", prompt_j=1,
         bert="results/bert_base_de_nn.csv", bert_col="shift_head", layer=5, w=0.4),
    dict(tag="de-pv", unit="Avg", key="ParticleVerb", gold="data/de-pv-train-dev.tsv", gold_col="Avg",
         base="results/baseline-de-pv-train-dev.csv", base_j=0,
         prompt="results/de-pv-dev-v4-full.csv", prompt_j=0,
         bert="results/bert_pv_de.csv", bert_col="shift_base", layer=12, w=0.3),
]


def pr(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


def read_gold(path, key, col):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["ContextID"]] = (r[key], float(r[col]))
    return out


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


def ctx_var_rho(pred, gold, groups):
    """每组一个标准差，再与人工分同组标准差算 ρ"""
    ps, gs = [], []
    for _, idx in groups.items():
        if len(idx) < 2:
            continue
        ps.append(pred[idx].std(ddof=0))
        gs.append(gold[idx].std(ddof=0))
    return rho(np.array(ps), np.array(gs))


def rmse(pred, gold):
    return float(np.sqrt(((pred - gold) ** 2).mean()))


def reallocate(prompt_scores, fusion_rank):
    """旧做法（保分布重排），保留仅供对照；提交链路不用它。"""
    order = np.argsort(np.argsort(fusion_rank))
    return np.sort(prompt_scores)[order]


def main():
    print("=" * 92)
    print("%-6s %-5s %-7s %8s %10s %8s" % ("数据", "列", "预测", "ρ", "ctxvarρ", "RMSE"))
    print("-" * 92)
    for c in CASES:
        gold_map = read_gold(c["gold"], c["key"], c["gold_col"])
        base = read_pred(c["base"], c["base_j"])
        prom = read_pred(c["prompt"], c["prompt_j"])
        bert = read_bert(c["bert"], c["bert_col"], c["layer"])
        ids = [i for i in gold_map if i in base and i in prom and i in bert]
        g = np.array([gold_map[i][1] for i in ids])
        bl = np.array([base[i] for i in ids])
        p = np.array([prom[i] for i in ids])
        s_rank = (1 - c["w"]) * pr(p) + c["w"] * pr(np.array([-bert[i] for i in ids]))
        fus, b = to_scores(p, s_rank)

        groups = collections.defaultdict(list)
        for k, i in enumerate(ids):
            groups[gold_map[i][0]].append(k)
        groups = {kk: np.array(v) for kk, v in groups.items()}

        print()
        for name, v in (("基线", bl), ("prompt", p), ("融合", fus)):
            print("%-6s %-5s %-7s %+8.4f %+10.4f %8.4f"
                  % (c["tag"], c["unit"], name, rho(v, g), ctx_var_rho(v, g, groups), rmse(v, g)))

        # 融合 vs prompt 的 ctxvar 差值区间（按词组整组重抽）
        keys = sorted(groups)
        rng = random.Random(20261126)
        dd = []
        for _ in range(2000):
            k = [idx for x in (rng.choice(keys) for _ in keys) for idx in groups[x]]
            pos = collections.defaultdict(list)
            for j, idx in enumerate(k):
                pos[idx].append(j)
            sub = {}
            for kk, idx in groups.items():
                sel = [j for i in idx for j in pos[i]]
                if len(sel) >= 2:
                    sub[kk] = np.array(sel)
            dd.append(ctx_var_rho(fus[k], g[k], sub) - ctx_var_rho(p[k], g[k], sub))
        dd = np.array(dd)
        lo, hi = np.percentile(dd, 2.5), np.percentile(dd, 97.5)
        print("   Δctxvar(融合-prompt) %+.4f [%+.4f, %+.4f] 跨0=%s"
              % (ctx_var_rho(fus, g, groups) - ctx_var_rho(p, g, groups), lo, hi,
                 "是" if lo * hi < 0 else "否"))
        print("   ΔRMSE(融合-prompt)   %+.4f" % (rmse(fus, g) - rmse(p, g)))


if __name__ == "__main__":
    main()
