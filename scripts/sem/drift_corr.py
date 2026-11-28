# -*- coding: utf-8 -*-
"""把词义漂移幅度和人工组合性评分做相关，并控制词频。

为什么控制词频：漂移值本身和词频强相关——低频词在两个十年里的向量本来就抖，
算出来漂移大，但这不是「词义变了」。若不加控制，看到的相关可能只是
「低频词漂移大 + 低频词恰好评分低」这种假联系。

做法（偏 Spearman）：
  1. drift、gold_mean、log(rank) 三列都换成名次；
  2. 用 log(rank) 的名次分别回归 drift 名次和 gold 名次，取残差；
  3. 两组残差求 Pearson，就是去掉词频影响后的名次相关。
bootstrap：按词重采样（同一个词只算一次），2000 次，取 2.5%/97.5% 分位。

用法：
    python scripts/sem/drift_corr.py
"""
import csv
import os

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

SETS = [
    ("en-nn", "sem_drift_en_1900_2000.csv", ("Mod", "Head")),
    ("en-pv", "sem_drift_en_1900_2000.csv", ("Base", "Particle")),
    ("de-nn", "sem_drift_de_1900_1990.csv", ("Mod", "Head")),
    ("de-pv", "sem_drift_de_1900_1990.csv", ("Base", "Particle")),
]


def rankdata(a):
    """平均名次法，处理并列。"""
    a = np.asarray(a, dtype=float)
    order = a.argsort()
    r = np.empty(len(a), dtype=float)
    r[order] = np.arange(1, len(a) + 1, dtype=float)
    # 并列取平均
    vals, inv, cnt = np.unique(a, return_inverse=True, return_counts=True)
    if len(vals) < len(a):
        sums = np.zeros(len(vals))
        np.add.at(sums, inv, r)
        r = (sums / cnt)[inv]
    return r


def pearson(a, b):
    a = a - a.mean()
    b = b - b.mean()
    d = np.sqrt((a * a).sum() * (b * b).sum())
    return float((a * b).sum() / d) if d > 0 else float("nan")


def resid(y, x):
    """y 对 x 回归后的残差。"""
    xc = x - x.mean()
    yc = y - y.mean()
    beta = float((xc * yc).sum() / max((xc * xc).sum(), 1e-12))
    return yc - beta * xc


def analyze(drift, gold, freq):
    rx = rankdata(drift)
    ry = rankdata(gold)
    rz = rankdata(freq)
    raw = pearson(rx, ry)
    part = pearson(resid(rx, rz), resid(ry, rz))
    return raw, part


def boot(drift, gold, freq, n=2000, seed=20261125):
    rng = np.random.RandomState(seed)
    m = len(drift)
    raws, parts = [], []
    for _ in range(n):
        idx = rng.randint(0, m, m)
        if np.std(freq[idx]) == 0 or np.std(drift[idx]) == 0 or np.std(gold[idx]) == 0:
            continue
        r, p = analyze(drift[idx], gold[idx], freq[idx])
        raws.append(r)
        parts.append(p)
    return (np.percentile(raws, [2.5, 97.5]), np.percentile(parts, [2.5, 97.5]))


def load(path):
    rows = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            rows.append(r)
    return rows


def main():
    print("%-8s %-10s %4s %8s %20s %8s %20s %8s %10s" % (
        "单元", "角色", "n", "原始ρ", "原始95%CI", "控频ρ", "控频95%CI", "高频半ρ", "评分-词频ρ"))
    print("-" * 108)
    out = []
    for unit, fn, roles in SETS:
        p = os.path.join(ROOT, "results", fn)
        if not os.path.exists(p):
            print("%-8s 缺文件 %s" % (unit, fn))
            continue
        rows = load(p)
        for role in roles:
            sub = [r for r in rows if r["role"] == role and int(r["n_rows"]) > 0]
            if len(sub) < 8:
                print("%-8s %-10s n=%d 太少，跳过" % (unit, role, len(sub)))
                continue
            drift = np.array([float(r["drift"]) for r in sub])
            gold = np.array([float(r["gold_mean"]) for r in sub])
            rank = np.array([float(r["rank"]) if int(r["rank"]) > 0 else 1e9 for r in sub])
            freq = np.log10(rank + 1.0)          # rank 小=高频，取对数后仍小=高频

            raw, part = analyze(drift, gold, freq)
            ci_raw, ci_part = boot(drift, gold, freq)
            # 词频本身和评分的名次相关：用来判断「控频后系数变化」是谁造成的
            r_gf = pearson(rankdata(gold), rankdata(freq))
            # 高频一半（rank 小的一半）
            med = np.median(rank)
            hi = rank <= med
            rh = analyze(drift[hi], gold[hi], freq[hi]) if hi.sum() >= 8 else (float("nan"),) * 2

            # 效应量：漂移高的一半 vs 低的一半，金标准均分之差
            dm = np.median(drift)
            g_hi = float(gold[drift > dm].mean()) if (drift > dm).sum() else float("nan")
            g_lo = float(gold[drift <= dm].mean()) if (drift <= dm).sum() else float("nan")

            print("%-8s %-10s %4d %8.4f [%+7.4f,%+7.4f] %8.4f [%+7.4f,%+7.4f] %8.4f %8.4f" % (
                unit, role, len(sub), raw, ci_raw[0], ci_raw[1], part, ci_part[0], ci_part[1], rh[1], r_gf))
            out.append(dict(unit=unit, role=role, n=len(sub), rho_raw=round(raw, 4),
                            raw_lo=round(float(ci_raw[0]), 4), raw_hi=round(float(ci_raw[1]), 4),
                            rho_partial=round(part, 4),
                            part_lo=round(float(ci_part[0]), 4), part_hi=round(float(ci_part[1]), 4),
                            rho_highfreq=round(rh[1], 4), rho_gold_freq=round(r_gf, 4),
                            gold_drift_high=round(g_hi, 3), gold_drift_low=round(g_lo, 3),
                            gold_gap=round(g_hi - g_lo, 3)))
    print()
    print("效应量（漂移高于中位 vs 不高于中位，金标准平均分）：")
    for r in out:
        print("  %-8s %-10s 高漂移 %.3f / 低漂移 %.3f / 差 %+.3f" % (
            r["unit"], r["role"], r["gold_drift_high"], r["gold_drift_low"], r["gold_gap"]))
    op = os.path.join(ROOT, "results", "sem_drift_corr.csv")
    with open(op, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        wr.writeheader()
        wr.writerows(out)
    print("\n已写出 %s" % op)


if __name__ == "__main__":
    main()
