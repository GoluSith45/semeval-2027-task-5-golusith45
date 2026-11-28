#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""锚定提升的区间。按词组整组重抽 2000 次，alpha 固定为留出选出的中位数。

做法：alpha 与 w 固定（不随重抽变化），只重抽词组，看 Δρ 的分布。
      固定超参是保守做法——区间反映「这套固定配置换一批词组还能不能保住提升」。

三种对照，每列分开报：
  d_anchor = rho(锚定) − rho(prompt)
  d_fuse   = rho(锚定+融合) − rho(锚定)      仅在有 BERT 路的单元
  d_best   = rho(锚定+融合或锚定, 取留出更优) − rho(prompt)

用法：
    python scripts/diag/anchor_boot.py
"""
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

# alpha / w 为留出选出的中位数；use_fuse 由留出是否稳定决定
CFG = {
    "en-nn Mod": (0.70, 0.30, False),
    "en-nn Head": (0.75, 0.40, True),
    "en-pv": (0.20, 0.10, False),
    "de-nn Mod": (0.85, 0.20, False),
    "de-nn Head": (0.75, 0.40, True),
    "de-pv": (0.30, 0.20, False),
}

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


def preds(rows, alpha, w, use_fuse):
    g = collections.defaultdict(list)
    for r in rows:
        g[r["g"]].append(r["p"])
    mu = {k: mean(v) for k, v in g.items()}
    anch = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
    pa = pr(anch)
    if not use_fuse:
        return list(pa)
    return list((1 - w) * pa + w * np.asarray([r["b"] for r in rows]))


def pct(xs, p):
    return float(np.percentile(xs, p)) if len(xs) else float("nan")


def main():
    rnd = random.Random(20261126)
    out = []
    print("%-12s %6s %6s %8s %22s %8s" %
          ("单元", "alpha", "w", "提升", "95%区间", "跨0"))
    print("-" * 78)
    for label, tag, keycol, goldcol, j, prom_f, bert_f, bcol, layer in CASES:
        alpha, w, use_fuse = CFG[label]
        gold, comp = read_gold(tag, keycol, goldcol)
        prom = read_csv(prom_f, j)
        bert = read_bert(bert_f, bcol, layer)
        ids = [i for i in gold if i in prom and i in bert]
        brank = pr([-bert[i] for i in ids])
        rows = [{"g": comp[i], "h": gold[i], "p": prom[i]} for i in ids]
        for k, i in enumerate(ids):
            rows[k]["b"] = brank[k]

        by = collections.defaultdict(list)
        for k, r in enumerate(rows):
            by[r["g"]].append(k)
        keys = sorted(by)
        draws = []
        for _ in range(2000):
            draws.append([k for x in (rnd.choice(keys) for _ in keys) for k in by[x]])

        h = np.array([r["h"] for r in rows])
        p0 = np.asarray(pr([r["p"] for r in rows]))
        p1 = np.asarray(preds(rows, alpha, w, use_fuse))
        r0 = spearman(h, p0)
        r1 = spearman(h, p1)
        d = np.array([spearman(h[k], p1[k]) for k in draws]) - np.array([spearman(h[k], p0[k]) for k in draws])
        lo, hi = pct(d, 2.5), pct(d, 97.5)
        flag = "跨0" if lo * hi < 0 else "不跨0"
        print("%-12s %6.2f %6.2f %8.4f  [%+.4f, %+.4f] %8s"
              % (label, alpha, w if use_fuse else 0.0, r1 - r0, lo, hi, flag))
        out.append(dict(unit=label, alpha=alpha, w=w if use_fuse else None,
                        use_fuse=use_fuse, rho_prompt=r0, rho_new=r1, d=r1 - r0,
                        lo=lo, hi=hi, crosses=bool(lo * hi < 0), n=len(rows), G=len(keys)))

    print()
    mp = np.mean([r["rho_prompt"] for r in out])
    mn = np.mean([r["rho_new"] for r in out])
    print("六列平均：prompt %.4f → 新配置 %.4f  （%+.4f）" % (mp, mn, mn - mp))
    print("显著提升（区间不跨 0）：%d / %d" %
          (sum(1 for r in out if not r["crosses"]), len(out)))
    json.dump(out, open(os.path.join(ROOT, "results/diag/anchor_boot.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/anchor_boot.json")


if __name__ == "__main__":
    main()
