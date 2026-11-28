#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""训练集词级先验：见过的词直接用 train 上的人工均值，没见过的靠 prompt。

动机：
  anchor.py 测到名词四列即使锚定之后仍低于词级上界 .14–.24。
  「词级上界」是拿同组其他句子的人工分均值算的，属于理想情况。
  train 里本来就有同一个词的人工分，dev 里 77.3%（英）/68.3%（德）的词在 train 出现。

做法：
  prior_g = train 上该词组的人工分均值（没有则缺失）
  pred = beta * prior_g + (1 - beta) * prompt
  beta 在 dev 上按词组留出选；prior 缺失的句子 beta 自动为 0（只用 prompt）。

三种情况分开报：
  seen    该词在 train 出现过
  unseen  没出现过

用法：
    python scripts/diag/train_prior.py
"""
import collections
import csv
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", 0, "results/en-nn-dev-v6dec-full.csv"),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", 1, "results/en-nn-dev-v6dec-full.csv"),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", 0, "results/en-pv-dev-v4-full.csv"),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", 0, "results/de-nn-dev-v5dec-full.csv"),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", 1, "results/de-nn-dev-v5dec-full.csv"),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", 0, "results/de-pv-dev-v4-full.csv"),
]
BETAS = [i / 10.0 for i in range(11)]


def read_split(path, key, col):
    """读一个 tsv，返回 [dict(id, g, h)]。"""
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                h = float(r[col])
            except (ValueError, KeyError):
                continue
            out.append({"id": r["ContextID"], "g": r[key], "h": h})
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


def ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    r = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            r[order[k]] = avg
        i = j + 1
    return r


def spearman(a, b):
    ra, rb = ranks(list(a)), ranks(list(b))
    n = len(ra)
    ma, mb = sum(ra) / n, sum(rb) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    da = sum((x - ma) ** 2 for x in ra) ** 0.5
    db = sum((y - mb) ** 2 for y in rb) ** 0.5
    return num / (da * db) if da and db else float("nan")


def main():
    print("%-12s %6s %6s %6s %9s %9s %9s %9s"
          % ("单元", "dev句", "见过", "未见", "prompt", "词先验", "组合", "最优β"))
    print("-" * 84)
    out = []
    for label, tag, keycol, goldcol, j, prom_f in CASES:
        tr = read_split(os.path.join(DATA, "%s-train-trainonly.tsv" % tag), keycol, goldcol)
        dv = read_split(os.path.join(DATA, "%s-train-dev.tsv" % tag), keycol, goldcol)
        prom = read_pred(prom_f, j)
        ids = [r for r in dv if r["id"] in prom]
        # train 上每个词的均值
        agg = collections.defaultdict(list)
        for r in tr:
            agg[r["g"]].append(r["h"])
        prior = {k: sum(v) / len(v) for k, v in agg.items()}

        h = [r["h"] for r in ids]
        p = [prom[r["id"]] for r in ids]
        seen = [i for i, r in enumerate(ids) if r["g"] in prior]
        unseen = [i for i, r in enumerate(ids) if r["g"] not in prior]

        r_p = spearman(h, p)
        # 只用词先验（对见过的词）
        if seen:
            r_prior = spearman([h[i] for i in seen], [prior[ids[i]["g"]] for i in seen])
        else:
            r_prior = float("nan")

        # 组合：名次空间插值，prior 缺失时 beta 置 0
        rp = ranks([prior.get(r["g"], 0.0) for r in ids])
        pp = ranks(p)
        best = (-9, 0)
        for b in BETAS:
            s = [b * rp[k] + (1 - b) * pp[k] if ids[k]["g"] in prior else pp[k]
                 for k in range(len(ids))]
            v = spearman(h, s)
            if v > best[0]:
                best = (v, b)

        print("%-12s %6d %6d %6d %9.4f %9.4f %9.4f %9.2f"
              % (label, len(ids), len(seen), len(unseen), r_p, r_prior, best[0], best[1]))
        out.append(dict(unit=label, n=len(ids), n_seen=len(seen), n_unseen=len(unseen),
                        rho_prompt=r_p, rho_prior=r_prior, rho_combo=best[0], beta=best[1]))

    print()
    print("%-12s %10s %12s %12s" % ("单元", "见过占比", "见过句的prompt", "见过句的词先验"))
    for label, tag, keycol, goldcol, j, prom_f in CASES:
        tr = read_split(os.path.join(DATA, "%s-train-trainonly.tsv" % tag), keycol, goldcol)
        dv = read_split(os.path.join(DATA, "%s-train-dev.tsv" % tag), keycol, goldcol)
        prom = read_pred(prom_f, j)
        ids = [r for r in dv if r["id"] in prom]
        agg = collections.defaultdict(list)
        for r in tr:
            agg[r["g"]].append(r["h"])
        prior = {k: sum(v) / len(v) for k, v in agg.items()}
        seen = [i for i, r in enumerate(ids) if r["g"] in prior]
        if not seen:
            continue
        a = spearman([ids[i]["h"] for i in seen], [prom[ids[i]["id"]] for i in seen])
        b = spearman([ids[i]["h"] for i in seen], [prior[ids[i]["g"]] for i in seen])
        print("%-12s %9.1f%% %12.4f %12.4f" % (label, 100.0 * len(seen) / len(ids), a, b))

    json.dump(out, open(os.path.join(ROOT, "results/diag/train_prior.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/train_prior.json")


if __name__ == "__main__":
    main()
