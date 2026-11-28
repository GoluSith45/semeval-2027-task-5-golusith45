#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""锚定实验的统一口径：所有量在同一个集合上算，只输出一份表。

集合 = gold ∩ baseline ∩ prompt ∩ bert，与 scripts/sem/six_columns.py 完全一致。
六个评分单元，每个单元输出：

    loo_rho        词级上界（留一法组均值）
    rho_prompt     逐句 prompt
    rho_anchor     prompt 按词锚定，alpha 取留出中位数
    rho_fuse       锚定后再与 BERT 偏移做名次融合（仅 use_fuse 的单元）
    d_anchor       rho_anchor - rho_prompt
    d_fuse         rho_fuse - rho_anchor
    ctx_*          三个官方指标里的 context variance 与 RMSE

用法：
    python scripts/diag/unified.py
"""
import collections
import csv
import json
import math
import os
import random
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402
from drift_corr import rankdata  # noqa: E402
from make_fusion_submission import to_scores  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")

# alpha = 留出选出的中位数；w 仅在有 BERT 增量的两列启用
CFG = {
    "en-nn Mod": (0.70, None),
    "en-nn Head": (0.75, 0.40),
    "en-pv": (0.20, None),
    "de-nn Mod": (0.85, None),
    "de-nn Head": (0.75, 0.40),
    "de-pv": (0.30, None),
}

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", 0,
     "results/baseline-en-nn-train-dev.csv", 0,
     "results/en-nn-dev-v6dec-full.csv", 0,
     "results/bert_base_en_nn.csv", "shift_mod", 10),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", 1,
     "results/baseline-en-nn-train-dev.csv", 1,
     "results/en-nn-dev-v6dec-full.csv", 1,
     "results/bert_base_en_nn.csv", "shift_head", 10),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", 0,
     "results/baseline-en-pv-train-dev.csv", 0,
     "results/en-pv-dev-v4-full.csv", 0,
     "results/bert_pv_en.csv", "shift_base", 6),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", 0,
     "results/baseline-de-nn-train-dev.csv", 0,
     "results/de-nn-dev-v5dec-full.csv", 0,
     "results/bert_base_de_nn.csv", "shift_mod", 11),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", 1,
     "results/baseline-de-nn-train-dev.csv", 1,
     "results/de-nn-dev-v5dec-full.csv", 1,
     "results/bert_base_de_nn.csv", "shift_head", 5),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", 0,
     "results/baseline-de-pv-train-dev.csv", 0,
     "results/de-pv-dev-v4-full.csv", 0,
     "results/bert_pv_de.csv", "shift_base", 12),
]


def read_gold(tag, key, col):
    out, comp = {}, {}
    with open(os.path.join(DATA, "%s-train-dev.tsv" % tag), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                out[r["ContextID"]] = float(r[col])
            except (ValueError, KeyError):
                continue
            comp[r["ContextID"]] = r[key]
    return out, comp


def read_pred(path, j):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd, None)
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


def pr(x):
    r = rankdata(np.asarray(x, dtype=float))
    return (r - 0.5) / len(r)


def sd(xs):
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def main():
    print("%-12s %5s %4s %8s %9s %9s %9s %9s"
          % ("单元", "句", "组", "loo上界", "prompt", "锚定", "锚定+融合", "Δvs词级上界"))
    print("-" * 88)
    out = []
    for label, tag, keycol, goldcol, j, base_f, bj, prom_f, pj, bert_f, bcol, layer in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        base = read_pred(base_f, bj)
        prom = read_pred(prom_f, pj)
        bert = read_bert(bert_f, bcol, layer)
        ids = [i for i in gold if i in base and i in prom and i in bert]
        if not ids:
            print("跳过 %s：集合为空" % label)
            continue

        alpha, w = CFG[label]
        # mu 必须覆盖全部句子（含单句组），否则锚定会漏键；单句组锚定后等于原值，无副作用
        g_all = collections.defaultdict(list)
        for i in ids:
            g_all[comp[i]].append(i)
        g = {k: v for k, v in g_all.items() if len(v) >= 2}

        # 词级上界：留一法组均值
        loo_p, loo_h = [], []
        for name, grp in g.items():
            s = sum(gold[i] for i in grp)
            for i in grp:
                loo_p.append((s - gold[i]) / (len(grp) - 1))
                loo_h.append(gold[i])
        loo = spearman(loo_p, loo_h)

        h = [gold[i] for i in ids]
        p_raw = [prom[i] for i in ids]
        mu = {k: mean([prom[i] for i in v]) for k, v in g_all.items()}
        p_anch = [alpha * mu[comp[i]] + (1 - alpha) * prom[i] for i in ids]

        r_p = spearman(h, p_raw)
        r_a = spearman(h, p_anch)

        if w is None:
            r_f = r_a
            pred_final = p_anch
        else:
            pa = pr(p_anch)
            pb = pr([-bert[i] for i in ids])
            s = (1 - w) * pa + w * pb
            r_f = spearman(h, list(s))
            # 名次映射回 prompt 的分数分布，否则 RMSE/ctxvar 不可比
            pred_final = list(to_scores(np.asarray(p_raw), np.asarray(s))[0])

        # 三指标（在最终预测上）
        psd = []
        hsd = []
        for name, grp in g.items():
            idx = [k for k, i in enumerate(ids) if comp[i] == name]
            psd.append(sd([pred_final[k] for k in idx]))
            hsd.append(sd([gold[ids[k]] for k in idx]))
        ctx_final = spearman(hsd, psd)
        ctx_prompt = spearman(hsd, [sd([p_raw[k] for k in range(len(ids)) if comp[ids[k]] == name])
                                    for name in g])
        rmse_final = math.sqrt(sum((a - b) ** 2 for a, b in zip(h, pred_final)) / len(h))
        rmse_prompt = math.sqrt(sum((a - b) ** 2 for a, b in zip(h, p_raw)) / len(h))

        print("%-12s %5d %4d %8.4f %9.4f %9.4f %9.4f %+9.4f"
              % (label, len(ids), len(g), loo, r_p, r_a, r_f, r_f - loo))
        out.append(dict(unit=label, n=len(ids), G=len(g), loo=loo, alpha=alpha, w=w,
                        rho_prompt=r_p, rho_anchor=r_a, rho_final=r_f,
                        d_anchor=r_a - r_p, d_fuse=r_f - r_a,
                        ctx_prompt=ctx_prompt, ctx_final=ctx_final,
                        rmse_prompt=rmse_prompt, rmse_final=rmse_final))

    print()
    m0 = mean([r["rho_prompt"] for r in out])
    m1 = mean([r["rho_anchor"] for r in out])
    m2 = mean([r["rho_final"] for r in out])
    print("六列平均：prompt %.4f  锚定 %.4f  最终 %.4f  （最终相对 prompt %+.4f）"
          % (m0, m1, m2, m2 - m0))
    print()
    print("%-12s %10s %10s %10s %10s" %
          ("单元", "Δctx(prompt)", "Δctx(final)", "rmse(prompt)", "rmse(final)"))
    for r in out:
        print("%-12s %+10.4f %+10.4f %10.4f %10.4f"
              % (r["unit"], 0.0, r["ctx_final"] - r["ctx_prompt"],
                 r["rmse_prompt"], r["rmse_final"]))

    json.dump(out, open(os.path.join(ROOT, "results/diag/unified.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/unified.json")


if __name__ == "__main__":
    main()
