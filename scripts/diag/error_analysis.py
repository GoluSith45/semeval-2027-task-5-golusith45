#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""错误分析：哪些句子错得最多，错在哪里，是否集中在高分歧样本上。

三类输出：
1. 按标注者分歧度（Std 列）分箱，看平均绝对误差怎么变。
   若高分歧样本的误差显著更大，说明一部分误差不可消除（金标准本身不稳）。
2. 残差最大的前 20% 里，高分歧样本占比与全体占比的对比。
3. 每列列出残差最大的 8 条，附原句，供人工归类。

用法：
    python scripts/diag/error_analysis.py
    python scripts/diag/error_analysis.py --top 8
"""
import argparse
import collections
import csv
import json
import math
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
    "en-nn Mod": (0.70, None, "ModAvg", "ModStd"),
    "en-nn Head": (0.75, 0.40, "HeadAvg", "HeadStd"),
    "en-pv": (0.20, None, "Avg", "Std"),
    "de-nn Mod": (0.85, None, "ModAvg", "ModStd"),
    "de-nn Head": (0.75, 0.40, "HeadAvg", "HeadStd"),
    "de-pv": (0.30, None, "Avg", "Std"),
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


def read_table(tag, key):
    rows = {}
    with open(os.path.join(DATA, "%s-train-dev.tsv" % tag), encoding="utf-8-sig",
              newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            rows[r["ContextID"]] = r
    return rows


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--top", type=int, default=8)
    a = ap.parse_args()

    out = []
    md = ["# 错误分析", "",
          "生成：`scripts/diag/error_analysis.py`　·　预测值是最终提交口径（锚定 + 融合 + 分位映射）", ""]
    for label, tag, keycol, prom_f, pj, bert_f, bcol, layer in CASES:
        tab = read_table(tag, keycol)
        prom = read_pred(prom_f, pj)
        bert = read_bert(bert_f, bcol, layer)
        ids = [i for i in tab if i in prom and i in bert]
        alpha, w, gcol, scol = CFG[label]

        g = collections.defaultdict(list)
        for i in ids:
            g[tab[i][keycol]].append(i)
        mu = {k: mean([prom[i] for i in v]) for k, v in g.items()}
        pa = np.asarray([alpha * mu[tab[i][keycol]] + (1 - alpha) * prom[i] for i in ids])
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
            sd = float(tab[i][scol])
            recs.append(dict(id=i, target=tab[i][keycol], sent=tab[i]["Context"],
                             h=h, p=float(final[k]), sd=sd,
                             err=abs(float(final[k]) - h)))
        n = len(recs)
        mae = mean([r["err"] for r in recs])

        # 按分歧度分箱
        bins = [(0, 0.8), (0.8, 1.2), (1.2, 1.6), (1.6, 99)]
        bin_stat = []
        for lo, hi in bins:
            sub = [r for r in recs if lo <= r["sd"] < hi]
            bin_stat.append(dict(bin="%.1f-%.1f" % (lo, hi) if hi < 99 else "%.1f+" % lo,
                                 n=len(sub), mae=mean([r["err"] for r in sub]) if sub else None,
                                 rho=None))
            if len(sub) >= 30:
                bin_stat[-1]["rho"] = spearman([r["h"] for r in sub], [r["p"] for r in sub])

        # 高分歧样本在最大残差 20% 里的占比
        recs_sorted = sorted(recs, key=lambda r: -r["err"])
        k20 = max(1, n // 5)
        top20 = recs_sorted[:k20]
        share_top = sum(1 for r in top20 if r["sd"] >= 1.2) / float(k20)
        share_all = sum(1 for r in recs if r["sd"] >= 1.2) / float(n)

        out.append(dict(unit=label, n=n, mae=mae, bins=bin_stat,
                        share_top=share_top, share_all=share_all,
                        top=[{kk: r[kk] for kk in ("id", "target", "h", "p", "sd", "err", "sent")}
                             for r in recs_sorted[:a.top]]))

        print("=== %s  n=%d  MAE=%.4f  高分歧占比：全体 %.1f%% / 最大残差20%% 内 %.1f%%"
              % (label, n, mae, 100 * share_all, 100 * share_top))
        for b in bin_stat:
            if b["n"]:
                print("   Std %-7s n=%-4d MAE=%s ρ=%s"
                      % (b["bin"], b["n"],
                         "%.4f" % b["mae"] if b["mae"] is not None else "—",
                         "%.4f" % b["rho"] if b["rho"] is not None else "—"))
        print("   最大残差前 5：")
        for r in recs_sorted[:5]:
            print("     %-22s gold %.2f pred %.2f std %.2f | %s"
                  % (r["target"], r["h"], r["p"], r["sd"], r["sent"][:90].replace("\n", " ")))
        print()

        md.append("## %s" % label)
        md.append("")
        md.append("n=%d，平均绝对误差 %.4f。高分歧（Std ≥ 1.2）样本占全体 %.1f%%，"
                  "在残差最大的 20%% 里占 %.1f%%。" % (n, mae, 100 * share_all, 100 * share_top))
        md.append("")
        md.append("| 分歧度 Std | 句数 | MAE | ρ |")
        md.append("|---|---|---|---|")
        for b in bin_stat:
            md.append("| %s | %d | %s | %s |"
                      % (b["bin"], b["n"],
                         "%.4f" % b["mae"] if b["mae"] is not None else "—",
                         "%.4f" % b["rho"] if b["rho"] is not None else "—"))
        md.append("")
        md.append("残差最大的 %d 条：" % a.top)
        md.append("")
        md.append("| 词组 | 人工 | 预测 | Std | 句子 |")
        md.append("|---|---|---|---|---|")
        for r in recs_sorted[:a.top]:
            s = r["sent"].replace("|", "/").replace("\n", " ")
            md.append("| %s | %.2f | %.2f | %.2f | %s |"
                      % (r["target"], r["h"], r["p"], r["sd"], s[:200]))
        md.append("")

    json.dump(out, open(os.path.join(ROOT, "results/diag/error_analysis.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    open(os.path.join(ROOT, "results/diag/错误分析.md"), "w", encoding="utf-8").write(
        "\n".join(md) + "\n")
    print("写入 results/diag/错误分析.md")


if __name__ == "__main__":
    main()
