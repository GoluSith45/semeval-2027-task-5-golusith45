# -*- coding: utf-8 -*-
"""错误切片：把残差按三个与语言学无关的维度切开，看误差集中在哪。

三个维度：
    1. 方向：高估（预测 − 人工 > 0.5）/ 准确（|差| ≤ 0.5）/ 低估
    2. 人工分区间：< 2（习语化强）/ 2–4 / ≥ 4（透明）
    3. 词组在训练集里的出现次数：低频 / 高频（按中位数切）

这三刀不需要人工判语义关系，能立刻给出「系统在哪类句子上错得多」。

用法：
    python scripts/diag/error_slices.py
"""
import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402
from drift_corr import rankdata  # noqa: E402
from make_fusion_submission import to_scores  # noqa: E402

CFG = {
    "en-nn Mod": (0.70, None, "ModAvg"),
    "en-nn Head": (0.75, 0.40, "HeadAvg"),
    "en-pv": (0.20, None, "Avg"),
    "de-nn Mod": (0.85, None, "ModAvg"),
    "de-nn Head": (0.75, 0.40, "HeadAvg"),
    "de-pv": (0.30, None, "Avg"),
}
CASES = [
    ("en-nn Mod", "en-nn", "Compound", "results/en-nn-dev-v6dec-full.csv", 0,
     "results/bert_base_en_nn.csv", "shift_mod", 10),
    ("en-nn Head", "en-nn", "Compound", "results/en-nn-dev-v6dec-full.csv", 1,
     "results/bert_base_en_nn.csv", "shift_head", 10),
    ("en-pv", "en-pv", "ParticleVerb", "results/en-pv-dev-v4-full.csv", 0,
     "results/bert_pv_en.csv", "shift_base", 6),
    ("de-nn Mod", "de-nn", "Compound", "results/de-nn-dev-v5dec-full.csv", 0,
     "results/bert_base_de_nn.csv", "shift_mod", 11),
    ("de-nn Head", "de-nn", "Compound", "results/de-nn-dev-v5dec-full.csv", 1,
     "results/bert_base_de_nn.csv", "shift_head", 5),
    ("de-pv", "de-pv", "ParticleVerb", "results/de-pv-dev-v4-full.csv", 0,
     "results/bert_pv_de.csv", "shift_base", 12),
]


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


def main():
    # 词组本身的出现次数在 dev 里几乎恒定（切不开），改用成分词在训练集里的频次
    wfreq = {}
    for tag in ("en-nn", "de-nn", "en-pv", "de-pv"):
        c = collections.Counter()
        with open(os.path.join(DATA, "%s-train.tsv" % tag), encoding="utf-8-sig",
                  newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                for col in ("Mod", "Head", "Base"):
                    v = r.get(col)
                    if v:
                        c[v] += 1
        wfreq[tag] = c

    out = []
    for label, tag, key, pf, pj, bf, bc, layer in CASES:
        tab = {}
        with open(os.path.join(DATA, "%s-train-dev.tsv" % tag), encoding="utf-8-sig",
                  newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                tab[r["ContextID"]] = r
        prom = read_pred(pf, pj)
        bert = read_bert(bf, bc, layer)
        ids = [i for i in tab if i in prom and i in bert]
        alpha, w, gcol = CFG[label]

        g = collections.defaultdict(list)
        for i in ids:
            g[tab[i][key]].append(i)
        mu = {k: mean([prom[i] for i in v]) for k, v in g.items()}
        pa = np.asarray([alpha * mu[tab[i][key]] + (1 - alpha) * prom[i] for i in ids])
        if w is None:
            final = pa
        else:
            ra = rankdata(list(pa))
            rb = rankdata([-bert[i] for i in ids])
            ra = [(x - .5) / len(ra) for x in ra]
            rb = [(x - .5) / len(rb) for x in rb]
            s = [(1 - w) * x + w * y for x, y in zip(ra, rb)]
            final = to_scores(np.asarray([prom[i] for i in ids]), np.asarray(s))[0]

        recs = []
        for k, i in enumerate(ids):
            h = float(tab[i][gcol])
            recs.append(dict(id=i, g=tab[i][key], h=h, p=float(final[k])))

        n = len(recs)
        over = sum(1 for r in recs if r["p"] - r["h"] > 0.5)
        near = sum(1 for r in recs if abs(r["p"] - r["h"]) <= 0.5)
        under = sum(1 for r in recs if r["p"] - r["h"] < -0.5)

        bins = []
        for lo, hi, name in [(-9, 2, "<2"), (2, 4, "2–4"), (4, 9, "≥4")]:
            sub = [r for r in recs if lo <= r["h"] < hi]
            bins.append(dict(name=name, n=len(sub),
                             mae=mean([abs(r["p"] - r["h"]) for r in sub]) if sub else None,
                             bias=mean([r["p"] - r["h"] for r in sub]) if sub else None))

        def wf(rec):
            t = tab[rec["id"]]
            if key == "Compound":
                return wfreq[tag][t["Mod"]] + wfreq[tag][t["Head"]]
            return wfreq[tag][t["Base"]]

        vals = sorted(wf(r) for r in recs)
        med = vals[n // 2]
        low = [r for r in recs if wf(r) <= med]
        high = [r for r in recs if wf(r) > med]
        fq = dict(med=med,
                  low_n=len(low), low_mae=mean([abs(r["p"] - r["h"]) for r in low]),
                  high_n=len(high), high_mae=mean([abs(r["p"] - r["h"]) for r in high]))

        out.append(dict(unit=label, n=n, over=over / n, near=near / n, under=under / n,
                        gold_bins=bins, freq=fq))
        print("%-12s n=%d  高估 %.0f%% / 准确 %.0f%% / 低估 %.0f%%"
              % (label, n, 100 * over / n, 100 * near / n, 100 * under / n))
        print("   人工分箱：" + "；".join(
            "%s n=%d MAE %.3f 偏差 %+.3f" % (b["name"], b["n"], b["mae"], b["bias"])
            for b in bins if b["n"]))
        print("   成分词频：低频 n=%d MAE %.3f / 高频 n=%d MAE %.3f"
              % (fq["low_n"], fq["low_mae"], fq["high_n"], fq["high_mae"]))

    import json
    json.dump(out, open(os.path.join(ROOT, "results/diag/error_slices.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/error_slices.json")


if __name__ == "__main__":
    main()
