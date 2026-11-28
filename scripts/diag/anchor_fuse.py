#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""锚定 + 融合：两层能不能叠加。

流程（每一层都不使用人工分，只有最后一层选参数时用到 dev 的 gold）：
  1. 锚定    p_anch = alpha * mean_group(prompt) + (1-alpha) * prompt
              alpha 由留出一半词组选出，另一半上报
  2. 转名次  在**上报的那一半**上把 p_anch 转成百分位名次
  3. 融合    s = (1-w) * rank(p_anch) + w * rank(-bert_shift)
              w 同样留出选，与 alpha 用同一套切分

要回答的问题：锚定把组内噪声压掉之后，BERT 偏移还有没有增量。

用法：
    python scripts/diag/anchor_fuse.py
    python scripts/diag/anchor_fuse.py --reps 9
"""
import argparse
import collections
import csv
import json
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

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", 0,
     "results/en-nn-dev-v6dec-full.csv", "results/bert_base_en_nn.csv", "shift_mod", 10),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", 1,
     "results/en-nn-dev-v6dec-full.csv", "results/bert_base_en_nn.csv", "shift_head", 10),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", 0,
     "results/en-pv-dev-v4-full.csv", "results/bert_pv_en.csv", "shift_base", 6),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", 0,
     "results/de-nn-dev-v5dec-full.csv", "results/bert_base_de_nn.csv", "shift_mod", 11),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", 1,
     "results/de-nn-dev-v5dec-full.csv", "results/bert_base_de_nn.csv", "shift_head", 5),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", 0,
     "results/de-pv-dev-v4-full.csv", "results/bert_pv_de.csv", "shift_base", 12),
]
ALPHAS = [i / 10.0 for i in range(11)]
WS = [i / 20.0 for i in range(21)]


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


def build(rows, alpha, w=None, brank=None):
    """rows: [{g,h,p,b}]。返回锚定名次，或锚定名次与 b 的融合名次。"""
    g = collections.defaultdict(list)
    for r in rows:
        g[r["g"]].append(r["p"])
    mu = {k: mean(v) for k, v in g.items()}
    anch = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
    pa = pr(anch)
    if w is None:
        return pa
    return (1 - w) * pa + w * brank


def rho_of(rows, pred):
    return spearman([r["h"] for r in rows], list(pred))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=9)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()

    print("=== 全量 dev：四个阶段的 rho（只看形状）===")
    print("%-12s %7s %7s %10s %10s %8s %8s"
          % ("单元", "prompt", "锚定", "锚定+融合", "融合原w", "选a", "选w"))
    store = []
    for label, tag, keycol, goldcol, j, prom_f, bert_f, bcol, layer in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        prom = read_csv(prom_f, j)
        bert = read_bert(bert_f, bcol, layer)
        ids = [i for i in gold if i in prom and i in bert]
        brank = pr([-bert[i] for i in ids])
        rows = [{"g": comp[i], "h": gold[i], "p": prom[i]} for i in ids]
        for k, i in enumerate(ids):
            rows[k]["b"] = brank[k]

        r0 = rho_of(rows, pr([r["p"] for r in rows]))
        # 全量最优 alpha
        ca = [rho_of(rows, build(rows, al)) for al in ALPHAS]
        ba = ALPHAS[max(range(len(ca)), key=lambda k: ca[k])]
        ra = ca[ALPHAS.index(ba)]
        # 全量最优 (alpha, w)
        best = (-9, None, None)
        for al in ALPHAS:
            pa = build(rows, al)
            for w in WS:
                s = (1 - w) * pa + w * np.asarray(brank)
                v = rho_of(rows, s)
                if v > best[0]:
                    best = (v, al, w)
        # 原 w（不看 alpha）
        store.append(dict(unit=label, rows=rows, r0=r0, ra=ra, best=best))
        print("%-12s %7.4f %7.4f %10.4f %10s %8.2f %8.2f"
              % (label, r0, ra, best[0], "—", best[1], best[2]))

    print()
    print("=== 留出：外层一半报 rho，内层同半选 alpha 与 w ===")
    print("%-12s %8s %8s %9s %9s %9s %9s %7s" %
          ("单元", "prompt", "锚定", "锚定+融合", "提升(锚)", "提升(锚+融)", "超BEST次数", ""))
    rnd = random.Random(a.seed)
    summary = []
    for s in store:
        gs = sorted(set(r["g"] for r in s["rows"]))
        d_a, d_f, wins_f = [], [], 0
        for _ in range(a.reps):
            rnd.shuffle(gs)
            half = len(gs) // 2
            sel, hold = set(gs[:half]), set(gs[half:])
            rs = [x for x in s["rows"] if x["g"] in sel]
            rh = [x for x in s["rows"] if x["g"] in hold]
            if len(rs) < 40 or len(rh) < 40:
                continue
            # 在 sel 上选 alpha：按 sel 的 rho
            ca = [rho_of(rs, build(rs, al)) for al in ALPHAS]
            ba = ALPHAS[max(range(len(ca)), key=lambda k: ca[k])]
            # 在 sel 上选 w（固定上面选出的 alpha）
            pas = build(rs, ba)
            bestw, bestv = 0.0, -9
            for w in WS:
                v = rho_of(rs, (1 - w) * pas + w * np.asarray([x["b"] for x in rs]))
                if v > bestv:
                    bestv, bestw = v, w
            v0 = rho_of(rh, pr([x["p"] for x in rh]))
            va = rho_of(rh, build(rh, ba))
            pa_h = build(rh, ba)
            vf = rho_of(rh, (1 - bestw) * pa_h + bestw * np.asarray([x["b"] for x in rh]))
            d_a.append(va - v0)
            d_f.append(vf - v0)
            if vf > v0:
                wins_f += 1
        if not d_a:
            continue
        print("%-12s %8.4f %8.4f %9.4f %+9.4f %+9.4f %6d/%d"
              % (s["unit"], s["r0"], s["r0"] + mean(d_a), s["r0"] + mean(d_f),
                 mean(d_a), mean(d_f), wins_f, len(d_f)))
        summary.append(dict(unit=s["unit"], r0=s["r0"], d_anchor=mean(d_a),
                            d_fuse=mean(d_f), wins=wins_f, n=len(d_f)))

    json.dump(summary, open(os.path.join(ROOT, "results/diag/anchor_fuse.json"), "w",
                            encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/anchor_fuse.json")


if __name__ == "__main__":
    main()
