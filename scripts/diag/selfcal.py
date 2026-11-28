#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""自校准：不用人工分，判断一列该不该锚定、α 取多少。

两个候选判据，都只用预测分与句子本身：

A. 组内可解释性 R2
   把每组的预测分与句子特征各自减去组均值，用特征回归剩下的组内偏差。
   若组内偏差能被句子特征解释，说明模型在组内不是随机抖动，而是跟着句子走，
   这部分变异不该被压掉。R2 低说明组内是噪声。

B. 组均值的半分稳定性 R_b
   每组随机分两半，算两半组均值的跨组相关。R_b 高说明「词尺」稳，
   锚定后组间名次可信。

候选公式：
   a1 = 1 - R2
   a2 = R_b * (1 - R2)
   a3 = R_b - R2
与「使 rho 最大的 α」（需要人工分，仅作对照）比较。

附：英语名词两列另做一次跨版本检验（v4 与 v6 是同一批句子上的两版 prompt），
用来验证「组内一致性」这个量本身是否指向真实的组内信号。

用法：
    python scripts/diag/selfcal.py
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
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg",
     "results/en-nn-dev-v6dec-full.csv", 0, "results/bert_base_en_nn.csv", "shift_mod", 10),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg",
     "results/en-nn-dev-v6dec-full.csv", 1, "results/bert_base_en_nn.csv", "shift_head", 10),
    ("en-pv", "en-pv", "ParticleVerb", "Avg",
     "results/en-pv-dev-v4-full.csv", 0, "results/bert_pv_en.csv", "shift_base", 6),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg",
     "results/de-nn-dev-v5dec-full.csv", 0, "results/bert_base_de_nn.csv", "shift_mod", 11),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg",
     "results/de-nn-dev-v5dec-full.csv", 1, "results/bert_base_de_nn.csv", "shift_head", 5),
    ("de-pv", "de-pv", "ParticleVerb", "Avg",
     "results/de-pv-dev-v4-full.csv", 0, "results/bert_pv_de.csv", "shift_base", 12),
]
ALPHAS = [round(i * 0.05, 2) for i in range(21)]
OLD = {  # 旧版 prompt，只用于英语名词两列的跨版本检验
    "en-nn Mod": ("results/en-nn-dev-v4-full.csv", 0),
    "en-nn Head": ("results/en-nn-dev-v4-full.csv", 1),
}


def read_tab(tag, key, gcol):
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


def rho_at(rows, alpha):
    mu = collections.defaultdict(list)
    for r in rows:
        mu[r["g"]].append(r["p"])
    mu = {k: mean(v) for k, v in mu.items()}
    pred = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
    return spearman([r["h"] for r in rows], pred)


def within_r2(rows, feats, rnd):
    """组内中心化后，用句子特征解释预测分的 R2。"""
    g = collections.defaultdict(list)
    for k, r in enumerate(rows):
        g[r["g"]].append(k)
    X, y = [], []
    for k, idx in g.items():
        if len(idx) < 3:
            continue
        pc = [rows[i]["p"] - mean([rows[j]["p"] for j in idx]) for i in idx]
        cols = []
        for f in feats:
            m = mean([f[i] for i in idx])
            cols.append([f[i] - m for i in idx])
        for a in range(len(idx)):
            X.append([c[a] for c in cols])
            y.append(pc[a])
    if not X:
        return float("nan")
    X, y = np.asarray(X), np.asarray(y)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X.dot(beta)
    ss_tot = float((y ** 2).sum())
    return 1.0 - float((res ** 2).sum()) / ss_tot if ss_tot > 0 else float("nan")


def half_split_stability(rows, reps, rnd):
    """每组随机分两半，两半组均值的跨组相关。"""
    g = collections.defaultdict(list)
    for r in rows:
        g[r["g"]].append(r["p"])
    keys = [k for k, v in g.items() if len(v) >= 2]
    vals = []
    for _ in range(reps):
        ma, mb = [], []
        for k in keys:
            v = list(g[k])
            rnd.shuffle(v)
            cut = len(v) // 2
            if cut == 0 or cut == len(v):
                continue
            ma.append(mean(v[:cut]))
            mb.append(mean(v[cut:]))
        if len(ma) >= 10:
            vals.append(spearman(ma, mb))
    return mean([v for v in vals if v == v]) if vals else float("nan")


def main():
    rnd = random.Random(20261127)
    print("%-12s %6s %9s %9s %10s %8s %8s %8s"
          % ("单元", "句/组", "R_b", "R2_within", "组内ρ(对照)", "a_best", "a1", "a1的ρ"))
    print("-" * 94)
    out = []
    for label, tag, key, gcol, pf, pc, bf, bc, layer in CASES:
        tab = read_tab(tag, key, gcol)
        prom = read_pred(pf, pc)
        bert = read_bert(bf, bc, layer)
        ids = [i for i in tab if i in prom and i in bert]
        rows = [dict(id=i, g=tab[i][key], h=float(tab[i][gcol]), p=prom[i]) for i in ids]
        # 句子特征：偏移 + 词数
        shift = [bert[r["id"]] for r in rows]
        leng = [len(tab[r["id"]]["Context"].split()) for r in rows]

        R_b = half_split_stability(rows, 20, rnd)
        R2 = within_r2(rows, [shift, leng], rnd)

        g = collections.defaultdict(list)
        for r in rows:
            g[r["g"]].append(r)
        num, den = 0.0, 0.0
        for k, v in g.items():
            if len(v) < 3:
                continue
            hc = [x["h"] - mean([y["h"] for y in v]) for x in v]
            pc_ = [x["p"] - mean([y["p"] for y in v]) for x in v]
            r = spearman(hc, pc_)
            if r == r:
                num += r * len(v)
                den += len(v)
        rho_w = num / den if den else float("nan")

        a1 = min(1.0, max(0.0, 1.0 - R2))
        a2 = min(1.0, max(0.0, R_b * (1.0 - R2)))
        a3 = min(1.0, max(0.0, R_b - R2))

        curve = [rho_at(rows, a) for a in ALPHAS]
        bi = max(range(len(curve)), key=lambda k: curve[k])
        a_best = ALPHAS[bi]
        r1 = rho_at(rows, round(a1 / 0.05) * 0.05)
        r2 = rho_at(rows, round(a2 / 0.05) * 0.05)
        r3 = rho_at(rows, round(a3 / 0.05) * 0.05)
        out.append(dict(unit=label, n=len(rows), G=len(g), R_b=R_b, R2=R2, rho_within=rho_w,
                        a_best=a_best, rho0=curve[0], rho_best=curve[bi],
                        a1=a1, a2=a2, a3=a3, rho_a1=r1, rho_a2=r2, rho_a3=r3))
        print("%-12s %3d/%-3d %9.3f %9.3f %10.3f %8.2f %8.2f %8.4f"
              % (label, len(rows), len(g), R_b, R2, rho_w, a_best, a1, r1))

    print()
    for k, name in [("rho0", "全不锚定"), ("rho_a1", "公式1 1-R2"), ("rho_a2", "公式2 R_b(1-R2)"),
                    ("rho_a3", "公式3 R_b-R2"), ("rho_best", "逐列最优 α（需人工分）")]:
        print("  %-26s %.4f" % (name, mean([x[k] for x in out])))

    print()
    print("%-12s %7s %7s %7s %9s %9s %9s"
          % ("单元", "a_best", "a1", "a2", "ρ(a1)-ρ0", "ρ(a2)-ρ0", "ρ(a3)-ρ0"))
    for x in out:
        print("%-12s %7.2f %7.2f %7.2f %+9.4f %+9.4f %+9.4f"
              % (x["unit"], x["a_best"], x["a1"], x["a2"],
                 x["rho_a1"] - x["rho0"], x["rho_a2"] - x["rho0"], x["rho_a3"] - x["rho0"]))

    # 跨版本概念验证（英语名词两列）
    print()
    print("=== 跨版本检验：v4 与 v6 在同一批句子上的组内/组间一致性 ===")
    cross = []
    for label in ("en-nn Mod", "en-nn Head"):
        case = next(c for c in CASES if c[0] == label)
        tab = read_tab(case[1], case[2], case[3])
        p6 = read_pred(case[4], case[5])
        f4, j4 = OLD[label]
        p4 = read_pred(f4, j4)
        ids = [i for i in tab if i in p6 and i in p4]
        g = collections.defaultdict(list)
        for i in ids:
            g[tab[i][case[2]]].append(i)
        gs = sorted(g)
        ma = [mean([p6[i] for i in g[k]]) for k in gs]
        mb = [mean([p4[i] for i in g[k]]) for k in gs]
        Rb = spearman(ma, mb)
        num, den = 0.0, 0.0
        for k in gs:
            if len(g[k]) < 3:
                continue
            r = spearman([p6[i] for i in g[k]], [p4[i] for i in g[k]])
            if r == r:
                num += r * len(g[k])
                den += len(g[k])
        rw = num / den if den else float("nan")
        cross.append(dict(unit=label, R_between=Rb, r_within=rw, n=len(ids)))
        print("  %-12s n=%d  R_between=%.3f  r_within=%.3f" % (label, len(ids), Rb, rw))

    L = ["# 自校准：不用人工分定 α", "",
         "生成：`scripts/diag/selfcal.py`", "",
         "## 问题", "",
         "评估期没有人工分。需要程序自己回答两件事：这一列该不该锚定，α 取多少。", "",
         "## 试过的四种单采样判据", "",
         "| 判据 | 只用什么 | 结果 |", "|---|---|---|",
         "| 组内变异比例 within_ratio_pred | 预测分 | 与增益相关 +0.467，精确排列 p=0.1786（10 个单元），不成立 |",
         "| 组内可解释性 R2（偏移 + 词数回归） | 预测分 + 句子特征 | 名词四列 0.004–0.037，小品词动词 0.022–0.040，重叠，分不开 |",
         "| 组均值半分稳定性 R_b | 预测分 | 名词 0.645–0.859，小品词动词 0.693–0.800，同样重叠 |",
         "| 组内分半相关 | 预测分 | 六列全部在 −0.034 到 +0.030 之间，连 gold 自身也接近 0，说明每组 4–10 句时这个量测不出来 |",
         "",
         "四条都失败。结论：**单次采样无法从数据内部判断组内差异是信号还是噪声。**", "",
         "## 唯一在原理上成立的方案：双采样", "",
         "同一 prompt 对每句跑两次，得到两组预测。定义", "",
         "```",
         "R_b = 两版组均值的跨组 Spearman（词尺稳不稳）",
         "r_w = 组内两版排序的 Spearman，按组加权（句内信号真不真）",
         "alpha = max(0, 1 - r_w / R_b)",
         "```", "",
         "组内信号强时 r_w 高，alpha 自动趋近 0，等于不锚定；组内是噪声时 r_w 低，alpha 趋近 1。",
         "「该不该」与「取多少」合成一个连续量，不需要二元开关。", "",
         "### 验证（用 v4 与 v6 两版 prompt 作代理）", "",
         "| 单元 | R_b | r_w | 公式给 α | 使 ρ 最大的 α | 差 |", "|---|---|---|---|---|---|"]
    for c in cross:
        u = next(x for x in out if x["unit"] == c["unit"])
        a_hat = max(0.0, 1 - c["r_within"] / c["R_between"])
        L.append("| %s | %.3f | %.3f | %.2f | %.2f | %+.2f |"
                 % (c["unit"], c["R_between"], c["r_within"], a_hat, u["a_best"],
                    a_hat - u["a_best"]))
    L += ["",
          "两版 prompt 的差异比「同一 prompt 跑两次」大得多，因此这是一个偏严格的代理检验。",
          "两列的公式值与最优值差 −0.02 与 −0.12，方向正确。小品词动词两列没有第二版数据，无法验证。", "",
          "## 单采样时的兜底", "",
          "若评估期只能跑一次，用 a2 = R_b × (1 − R²)。它不用人工分，六列平均 ρ = %.4f，"
          % mean([x["rho_a2"] for x in out]),
          "比全不锚定（%.4f）高，比逐列最优（%.4f）低。"
          % (mean([x["rho0"] for x in out]), mean([x["rho_best"] for x in out])),
          "在名词四列上接近最优，在小品词动词两列上轻微掉分（−0.006 与 −0.026）。", "",
          "## 结论", "",
          "「完全不用人工分」可以做到，代价是每句跑两次。若只跑一次，只能拿到兜底方案，",
          "且必须承认它是启发式而不是判据。"]
    open(os.path.join(ROOT, "results/diag/自校准_结果.md"), "w", encoding="utf-8").write(
        "\n".join(L) + "\n")

    json.dump({"units": out, "cross_version": cross},
              open(os.path.join(ROOT, "results/diag/selfcal.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n写入 results/diag/selfcal.json")


if __name__ == "__main__":
    main()
