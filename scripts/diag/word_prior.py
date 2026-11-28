#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""词级先验的上界：完全不知道当前句子，只知道「是哪个词」，能到多少 ρ。

三个上界，逐级放宽：
  loo_rho     留一法组均值：用同组**其他句子**的人工分均值预测本句。这是数据侧上界，
              不需要任何模型，但用到了人工分。
  type_rho    组内**全部**句子的预测分均值（含本句），与人工分算 ρ。
              衡量「模型给出的词级信号」有多准，用预测分，不用人工分。
  oracle_rho  组内全部句子的人工分均值，与人工分算 ρ。衡量「知道词的真实水平」的天花板。

用法：
    python scripts/diag/word_prior.py
"""
import collections
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gain_decomp import mean, spearman  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", 0),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", 1),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", 0),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", 0),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", 1),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", 0),
]

PROMPT = {
    "en-nn": "results/en-nn-dev-v6dec-full.csv",
    "en-pv": "results/en-pv-dev-v4-full.csv",
    "de-nn": "results/de-nn-dev-v5dec-full.csv",
    "de-pv": "results/de-pv-dev-v4-full.csv",
}
BASE = {
    "en-nn": "results/baseline-en-nn-train-dev.csv",
    "en-pv": "results/baseline-en-pv-train-dev.csv",
    "de-nn": "results/baseline-de-nn-train-dev.csv",
    "de-pv": "results/baseline-de-pv-train-dev.csv",
}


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


def read_csv(path, j):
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


def main():
    print("%-12s %6s %4s %9s %9s %9s %9s %9s" %
          ("单元", "句数", "词组", "loo_rho", "type_rho", "prompt", "base", "oracle"))
    print("-" * 82)
    allrows = []
    for label, tag, keycol, goldcol, j in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        prom = read_csv(PROMPT[tag], j)
        base = read_csv(BASE[tag], j)
        ids = [i for i in gold if i in prom and i in base]
        g = collections.defaultdict(list)
        for i in ids:
            g[comp[i]].append(i)
        g = {k: v for k, v in g.items() if len(v) >= 2}

        # loo
        loo_p, loo_h = [], []
        for name, ids_g in g.items():
            s = sum(gold[i] for i in ids_g)
            for i in ids_g:
                loo_p.append((s - gold[i]) / (len(ids_g) - 1))
                loo_h.append(gold[i])
        # type: 组内预测分均值
        t_p, t_h = [], []
        for name, ids_g in g.items():
            m = mean([prom[i] for i in ids_g])
            for i in ids_g:
                t_p.append(m)
                t_h.append(gold[i])
        # oracle: 组内人工分均值
        o_p = []
        for name, ids_g in g.items():
            m = mean([gold[i] for i in ids_g])
            for i in ids_g:
                o_p.append(m)
        flat = [i for name in g for i in g[name]]
        r_loo = spearman(loo_p, loo_h)
        r_type = spearman(t_p, t_h)
        r_prom = spearman([gold[i] for i in flat], [prom[i] for i in flat])
        r_base = spearman([gold[i] for i in flat], [base[i] for i in flat])
        r_orac = spearman(o_p, [gold[i] for i in flat])
        print("%-12s %6d %4d %9.4f %9.4f %9.4f %9.4f %9.4f"
              % (label, len(flat), len(g), r_loo, r_type, r_prom, r_base, r_orac))
        allrows.append(dict(unit=label, n=len(flat), G=len(g), loo=r_loo,
                            type_rho=r_type, prompt=r_prom, base=r_base, oracle=r_orac))

    print()
    print("读法：")
    print("  loo_rho   用同组其他句子的人工分均值预测——不知道句子，只知道词，数据侧能到多少")
    print("  type_rho  用模型给的组内均值预测——同样是只知道词，但用的是模型输出")
    print("  oracle    用组内真实均值——词级知识的理论上限（仍受组内变异限制，达不到 1）")
    print()
    print("关键比值 type_rho / oracle = 模型把词级知识兑现了多少；")
    print("prompt − loo = 句内信息带来的增量（若为负，说明 prompt 反而不如只用词均值）。")
    out = os.path.join(RES, "diag/word_prior.json")
    json.dump(allrows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 %s" % out)


if __name__ == "__main__":
    main()
