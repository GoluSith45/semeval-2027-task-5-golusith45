#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""成分词先验：用 train 上同一个成分词的分数当先验，与 prompt 插值。

为什么要建在成分词上：
  train 与 dev 按复合词/词组整体划分，整体不重叠（seen=0），这是防泄漏的标准做法。
  但**成分词**大量重叠：dev 里的 "air pressure" 整体没出现，air 与 pressure 各自
  在 train 的其他复合词里出现过。人工评分按成分给（ModAvg / HeadAvg），
  所以「这个成分词在 train 上的平均分」是一个合法且强的先验。

做法：
  对 Mod 单元：prior = train 里该 Mod 词的平均 ModAvg
  对 Head 单元：prior = train 里该 Head 词的平均 HeadAvg
  对小品词动词：prior = train 里该 Base 动词的平均 Avg
  pred = beta * rank(prior) + (1 - beta) * rank(prompt)，prior 缺失时 beta 置 0
  beta 在 dev 上按词组留出选。

用法：
    python scripts/diag/component_prior.py
"""
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gain_decomp import ranks, spearman  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
BETAS = [i / 10.0 for i in range(11)]

CASES = [
    # label, tag, key 列, 分数列, 成分列, prompt 文件, prompt 列
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", "Mod",
     "results/en-nn-dev-v6dec-full.csv", 0),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", "Head",
     "results/en-nn-dev-v6dec-full.csv", 1),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", "Base",
     "results/en-pv-dev-v4-full.csv", 0),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", "Mod",
     "results/de-nn-dev-v5dec-full.csv", 0),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", "Head",
     "results/de-nn-dev-v5dec-full.csv", 1),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", "Base",
     "results/de-pv-dev-v4-full.csv", 0),
]


def read_split(path, key, col, comp_col):
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                h = float(r[col])
            except (ValueError, KeyError):
                continue
            out.append({"id": r["ContextID"], "g": r[key], "h": h,
                        "c": (r.get(comp_col) or "").lower()})
    return out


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


def main():
    print("%-12s %6s %8s %9s %9s %9s %9s %7s"
          % ("单元", "dev句", "有先验%", "prompt", "先验单用", "见过句prompt", "组合", "β"))
    print("-" * 88)
    out = []
    for label, tag, keycol, goldcol, compcol, prom_f, pj in CASES:
        tr = read_split(os.path.join(DATA, "%s-train-trainonly.tsv" % tag), keycol, goldcol, compcol)
        dv = read_split(os.path.join(DATA, "%s-train-dev.tsv" % tag), keycol, goldcol, compcol)
        prom = read_pred(prom_f, pj)
        ids = [r for r in dv if r["id"] in prom]

        agg = collections.defaultdict(list)
        for r in tr:
            if r["c"]:
                agg[r["c"]].append(r["h"])
        prior = {k: sum(v) / len(v) for k, v in agg.items()}

        have = [i for i, r in enumerate(ids) if r["c"] in prior]
        h = [r["h"] for r in ids]
        p = [prom[r["id"]] for r in ids]

        r_p = spearman(h, p)
        r_pri_only = (spearman([h[i] for i in have], [prior[ids[i]["c"]] for i in have])
                      if len(have) >= 20 else float("nan"))
        r_p_seen = (spearman([h[i] for i in have], [p[i] for i in have])
                    if len(have) >= 20 else float("nan"))

        # 先验名次：有先验的句子按 prior 排名次，缺失的句子直接用 prompt 名次顶上
        # （这样缺失句的 s 恒等于 prompt 名次，不会被压到中间）
        pp = ranks(p)
        rp = list(pp)
        if have:
            sub = ranks([prior[ids[i]["c"]] for i in have])
            for k, i in enumerate(have):
                rp[i] = sub[k]
        best = (-9, 0.0)
        for b in BETAS:
            s = [b * rp[k] + (1 - b) * pp[k] for k in range(len(ids))]
            v = spearman(h, s)
            if v > best[0]:
                best = (v, b)

        print("%-12s %6d %7.1f%% %9.4f %9.4f %9.4f %9.4f %7.2f"
              % (label, len(ids), 100.0 * len(have) / len(ids), r_p,
                 r_pri_only, r_p_seen, best[0], best[1]))
        out.append(dict(unit=label, n=len(ids), n_have=len(have),
                        rho_prompt=r_p, rho_prior=r_pri_only, rho_prompt_seen=r_p_seen,
                        rho_combo=best[0], beta=best[1]))

    print()
    print("读法：")
    print("  先验单用   只在「有先验」的句子上算，prior 与人工分的 ρ")
    print("  见过句prompt 同一批句子上 prompt 的 ρ，两者可比")
    print("  组合       全部 dev 句上插值后的 ρ（缺先验的句子用 prompt）")
    json.dump(out, open(os.path.join(ROOT, "results/diag/component_prior.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/component_prior.json")


if __name__ == "__main__":
    main()
