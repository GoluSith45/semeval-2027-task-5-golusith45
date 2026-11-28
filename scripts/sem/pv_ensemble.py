# -*- coding: utf-8 -*-
"""
小品词动词两列（en-pv / de-pv）的选层、选权重与融合报数。

与 fusion_vs_baseline.py 同一套口径：
  三个来源在同一个对齐子集上重算；bootstrap 按词组整组重抽 2000 次；
  选参数用复合词二分留出（一半选、一半报），避免在同一批句子上又挑又报。

PV 只有一列人工分（Avg），因此三个候选指标都是单一数值：
  shift_base / shift_particle / shift_pv，机理上都是「越偏移分数越低」，取负号。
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
    dict(tag="en-pv", gold="data/en-pv-train-dev.tsv",
         base="results/baseline-en-pv-train-dev.csv",
         prompt="results/en-pv-dev-v4-full.csv",
         bert="results/bert_pv_en.csv"),
    dict(tag="de-pv", gold="data/de-pv-train-dev.tsv",
         base="results/baseline-de-pv-train-dev.csv",
         prompt="results/de-pv-dev-v4-full.csv",
         bert="results/bert_pv_de.csv"),
]
METRICS = ["shift_base", "shift_particle", "shift_pv"]
WEIGHTS = [round(0.1 * i, 1) for i in range(11)]


def pr(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def rho(a, b):
    return pearson(rankdata(a), rankdata(b))


def read_gold(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            out[r["ContextID"]] = (r["ParticleVerb"], float(r["Avg"]))
    return out


def read_pred(path):
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) >= 2:
                try:
                    out[r[0]] = float(r[1])
                except ValueError:
                    pass
    return out


def read_bert(path):
    """返回 {layer: {cid: {metric: value}}}"""
    out = collections.defaultdict(lambda: collections.defaultdict(dict))
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            l = int(r["layer"])
            for m in METRICS:
                out[l][r["ContextID"]][m] = float(r[m])
    return out


def run(c):
    gold = read_gold(os.path.join(ROOT, c["gold"]))
    base = read_pred(os.path.join(ROOT, c["base"]))
    prom = read_pred(os.path.join(ROOT, c["prompt"]))
    bert = read_bert(os.path.join(ROOT, c["bert"]))
    layers = sorted(bert)
    ids = [i for i in gold if i in base and i in prom and all(i in bert[l] for l in layers)]
    comp = {i: gold[i][0] for i in ids}
    g = np.array([gold[i][1] for i in ids])
    by = collections.defaultdict(list)
    for k, i in enumerate(ids):
        by[comp[i]].append(k)
    keys = sorted(by)

    print("=" * 84)
    print("%s  对齐 %d 句 / %d 个词组" % (c["tag"], len(ids), len(keys)))

    # 预计算：每个 (layer, metric) 的反向百分位名次
    feat = {}
    for l in layers:
        for m in METRICS:
            feat[(l, m)] = pr(np.array([-bert[l][i][m] for i in ids]))
    p_r = pr(np.array([prom[i] for i in ids]))

    # 单特征：全 dev 上最优 4 个（乐观，仅作参考）
    print("\n-- 单特征 vs Avg（全 dev，含选择偏差，仅参考）")
    solo = []
    for (l, m), v in feat.items():
        solo.append((rho(v, g), l, m))
    for s, l, m in sorted(solo, reverse=True)[:4]:
        print("   L%-2d %-15s ρ=%+.4f" % (l, m, s))

    # 复合词二分留出
    print("\n-- 复合词二分：一半选 (层, 指标, 权重)，另一半报 ρ（5 个种子）")
    picks = []
    half_rows = []
    for seed in range(5):
        rng = random.Random(2000 + seed)
        ks = keys[:]
        rng.shuffle(ks)
        h = len(ks) // 2
        A = [k for x in ks[:h] for k in by[x]]
        B = [k for x in ks[h:] for k in by[x]]
        best = None
        for (l, m), v in feat.items():
            for w in WEIGHTS:
                s = (1 - w) * p_r + w * v
                val = rho(s[A], g[A])
                if best is None or val > best[0]:
                    best = (val, l, m, w)
        _, l, m, w = best
        s = (1 - w) * p_r + w * feat[(l, m)]
        half_rows.append((rho(s, g), rho(s[B], g[B]), l, m, w))
        picks.append((l, m, w))
    arr = np.array([r[1] for r in half_rows])
    print("   留出半 ρ 均值 %+.4f  范围 [%+.4f, %+.4f]" % (arr.mean(), arr.min(), arr.max()))
    cnt = collections.Counter((r[2], r[3]) for r in half_rows)
    print("   被选中的 (层, 指标) 分布：%s" % dict(cnt))
    print("   各权重：%s" % [r[4] for r in half_rows])

    # 固定多数配置 + 众数权重，在全对齐子集上报数
    (l0, m0), n0 = cnt.most_common(1)[0]
    w0 = collections.Counter(r[4] for r in half_rows if (r[2], r[3]) == (l0, m0)).most_common(1)[0][0]
    print("\n-- 固定 L%d / %s / w=%.1f（留出出现 %d/5 次）在全对齐子集上的结果" % (l0, m0, w0, n0))

    rng = random.Random(20261126)
    draws = []
    for _ in range(2000):
        pick = [k for x in (rng.choice(keys) for _ in keys) for k in by[x]]
        draws.append(pick)

    s = (1 - w0) * p_r + w0 * feat[(l0, m0)]
    bl = np.array([base[i] for i in ids])
    print("   基线 %+.4f | prompt %+.4f | 融合 %+.4f" % (rho(bl, g), rho(p_r, g), rho(s, g)))
    for name, ref in (("基线", bl), ("prompt", p_r)):
        b1 = np.array([rho(s[k], g[k]) for k in draws])
        b0 = np.array([rho(ref[k], g[k]) for k in draws])
        d = b1 - b0
        lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
        print("   Δ(融合-%s) %+.4f [%+.4f, %+.4f] 跨0=%s"
              % (name, rho(s, g) - rho(ref, g), lo, hi, "是" if lo * hi < 0 else "否"))

    # 单特征自己的区间
    print("\n-- 单特征 %s / L%d 的相关与区间" % (m0, l0))
    v = feat[(l0, m0)]
    b1 = np.array([rho(v[k], g[k]) for k in draws])
    print("   ρ=%+.4f [%+.4f, %+.4f]" % (rho(v, g), np.percentile(b1, 2.5), np.percentile(b1, 97.5)))


if __name__ == "__main__":
    for c in CASES:
        run(c)
