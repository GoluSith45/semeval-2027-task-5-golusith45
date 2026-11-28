# -*- coding: utf-8 -*-
"""
把要进论文的几组数一次算齐：单特征区间、融合增益区间、与义项数/漂移的横向对照。
bootstrap 一律按复合词整组重抽（句级观测不独立）。
"""
import collections
import csv
import os
import random
import sys

import numpy as np

sys.path.insert(0, "scripts/sem")
from drift_corr import pearson, rankdata  # noqa: E402

LAYER = 10
PROMPT = "results/en-nn-dev-v6dec-full.csv"
BERT = "results/bert_base_en_nn.csv"


def pr(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


def main():
    bert = {}
    for r in csv.DictReader(open(BERT, encoding="utf-8-sig", newline="")):
        if int(r["layer"]) == LAYER:
            bert[r["ContextID"]] = r
    prompt = {}
    rd = csv.reader(open(PROMPT, encoding="utf-8-sig", newline=""))
    next(rd)
    for r in rd:
        if len(r) >= 3:
            try:
                prompt[r[0]] = (float(r[1]), float(r[2]))
            except ValueError:
                pass
    ids = [i for i in bert if i in prompt]
    comp = {i: bert[i]["Compound"] for i in ids}
    by = collections.defaultdict(list)
    for k, i in enumerate(ids):
        by[comp[i]].append(k)
    keys = sorted(by)
    print("配对 %d 行 / %d 复合词" % (len(ids), len(keys)))

    gm = np.array([float(bert[i]["ModAvg"]) for i in ids])
    gh = np.array([float(bert[i]["HeadAvg"]) for i in ids])
    pm = pr(np.array([prompt[i][0] for i in ids]))
    ph = pr(np.array([prompt[i][1] for i in ids]))
    bm = pr(np.array([-float(bert[i]["shift_mod"]) for i in ids]))
    bh = pr(np.array([-float(bert[i]["shift_head"]) for i in ids]))

    rng = random.Random(20261125)
    draws = []
    for _ in range(2000):
        pick = [i for k in (rng.choice(keys) for _ in keys) for i in by[k]]
        if len(set(pick)) > 30:
            draws.append(pick)

    def boot(sig, gold, n=2000):
        return np.array([rho(sig[p], gold[p]) for p in draws[:n]])

    print("\n表1 单特征（层 %d，bootstrap 按复合词重抽 2000 次）" % LAYER)
    for name, sig, gold in (("prompt Mod", pm, gm), ("BERT shift_mod", bm, gm),
                            ("prompt Head", ph, gh), ("BERT shift_head", bh, gh)):
        b = boot(sig, gold)
        print("  %-15s ρ=%+.4f  95%%CI [%+.4f, %+.4f]  跨0=%s"
              % (name, rho(sig, gold), np.percentile(b, 2.5), np.percentile(b, 97.5),
                 "是" if np.percentile(b, 2.5) * np.percentile(b, 97.5) < 0 else "否"))

    print("\n表2 融合（名次平均，w 给 BERT 特征）")
    for name, a, b_, gold, w in (("Mod", pm, bm, gm, 0.1), ("Mod", pm, bm, gm, 0.2),
                                 ("Head", ph, bh, gh, 0.4), ("Head", ph, bh, gh, 0.5)):
        s = (1 - w) * a + w * b_
        bs = boot(s, gold)
        bb = boot(a, gold)
        d = bs - bb
        print("  %-4s w=%.1f  ρ=%+.4f [%+.4f, %+.4f]   单prompt %+.4f  Δ=%+.4f [%+.4f, %+.4f] 跨0=%s"
              % (name, w, rho(s, gold), np.percentile(bs, 2.5), np.percentile(bs, 97.5),
                 rho(a, gold), rho(s, gold) - rho(a, gold),
                 np.percentile(d, 2.5), np.percentile(d, 97.5),
                 "是" if np.percentile(d, 2.5) * np.percentile(d, 97.5) < 0 else "否"))

    print("\n表3 与既有零成本特征横向对照（同一批行）")
    poly = {}
    p = "results/sem_polysemy_corr.csv"
    if os.path.exists(p):
        rows = list(csv.DictReader(open(p, encoding="utf-8-sig")))
        print("  义项数表列：", list(rows[0].keys()) if rows else "空")
        for r in rows:
            poly[(r.get("unit"), r.get("role"))] = r
    for k, v in poly.items():
        print("   ", k, v)


if __name__ == "__main__":
    main()
