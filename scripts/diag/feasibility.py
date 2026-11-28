#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""可行性与论证补强：回答三个会被审稿人直接问的问题。

1. 收缩系数 alpha 是不是拟合出来的？它的量级有没有独立解释？
   -> 方差分量、组均值可靠性（empirical-Bayes 收缩权重）、alpha 曲线的平台宽度。

2. 评估期没有人工分，alpha 怎么定？
   -> 在留出的一半词组上分别用「人工分选 alpha」与「只用预测分估 alpha」，
      比较两者在另一半上的增益。若机器侧 alpha 落在平台内，方法就不含人工参数。

3. 小品词动词「超过词级上界」是不是真的？
   -> 上界有三种估计：含自身组均值（乐观）、留一法（无偏但方差大）、
      半分法（保守）。若融合值落在三者之间，「超过」只是估计偏差。

另外输出 alpha 按组大小的分层、跨语言迁移、六列的 bootstrap 单侧 p 与 Holm 校正，
以及 test 阶段的输入检查表。

用法：
    python scripts/diag/feasibility.py
    python scripts/diag/feasibility.py --boot 2000 --reps 20
"""
import argparse
import collections
import csv
import json
import math
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402
from drift_corr import rankdata  # noqa: E402

# 与 unified.py 完全一致；alpha/w 是留出中位数
CFG = {
    "en-nn Mod": (0.70, None),
    "en-nn Head": (0.75, 0.40),
    "en-pv": (0.20, None),
    "de-nn Mod": (0.85, None),
    "de-nn Head": (0.75, 0.40),
    "de-pv": (0.30, None),
}

CASES = [
    ("en-nn Mod", "en-nn", "Compound", "ModAvg", 0,
     "results/en-nn-dev-v6dec-full.csv", 0, "results/bert_base_en_nn.csv", "shift_mod", 10),
    ("en-nn Head", "en-nn", "Compound", "HeadAvg", 1,
     "results/en-nn-dev-v6dec-full.csv", 1, "results/bert_base_en_nn.csv", "shift_head", 10),
    ("en-pv", "en-pv", "ParticleVerb", "Avg", 0,
     "results/en-pv-dev-v4-full.csv", 0, "results/bert_pv_en.csv", "shift_base", 6),
    ("de-nn Mod", "de-nn", "Compound", "ModAvg", 0,
     "results/de-nn-dev-v5dec-full.csv", 0, "results/bert_base_de_nn.csv", "shift_mod", 11),
    ("de-nn Head", "de-nn", "Compound", "HeadAvg", 1,
     "results/de-nn-dev-v5dec-full.csv", 1, "results/bert_base_de_nn.csv", "shift_head", 5),
    ("de-pv", "de-pv", "ParticleVerb", "Avg", 0,
     "results/de-pv-dev-v4-full.csv", 0, "results/bert_pv_de.csv", "shift_base", 12),
]

ALPHAS = [round(i * 0.05, 2) for i in range(21)]
SIZE_BINS = [(2, 3), (4, 6), (7, 10), (11, 999)]


# ------------------------------------------------------------------ 读数据

def read_gold(tag, key, col):
    out, comp = {}, {}
    with open(os.path.join(DATA, "%s-train-dev.tsv" % tag), encoding="utf-8-sig",
              newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                out[r["ContextID"]] = float(r[col])
            except (ValueError, KeyError):
                continue
            comp[r["ContextID"]] = r[key]
    return out, comp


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


def build(label, tag, keycol, goldcol, j, prom_f, pj, bert_f, bcol, layer):
    gold, comp = read_gold(tag, keycol, goldcol)
    prom = read_pred(prom_f, pj)
    bert = read_bert(bert_f, bcol, layer)
    ids = [i for i in gold if i in prom and i in bert]
    rows = [dict(id=i, g=comp[i], h=gold[i], p=prom[i], b=bert[i]) for i in ids]
    return rows


# ------------------------------------------------------------------ 基础量

def group_mu(rows, key="p"):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["g"]].append(r[key])
    return {k: mean(v) for k, v in d.items()}


def anchored(rows, alpha):
    mu = group_mu(rows)
    return [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]


def rho_at(rows, alpha):
    return spearman([r["h"] for r in rows], anchored(rows, alpha))


def curve(rows):
    return [rho_at(rows, a) for a in ALPHAS]


def varcomp(rows, key="p"):
    """单因素随机效应方差分量的矩估计。n0 是不等组大小的有效样本量。"""
    d = collections.defaultdict(list)
    for r in rows:
        d[r["g"]].append(r[key])
    N, G = len(rows), len(d)
    gm = {k: mean(v) for k, v in d.items()}
    grand = mean([r[key] for r in rows])
    ssb = sum(len(v) * (gm[k] - grand) ** 2 for k, v in d.items())
    ssw = sum(sum((x - gm[k]) ** 2 for x in v) for k, v in d.items())
    msb = ssb / (G - 1)
    msw = ssw / (N - G) if N > G else float("nan")
    n0 = (N - sum(len(v) ** 2 for v in d.values()) / N) / (G - 1)
    sb2 = max(0.0, (msb - msw) / n0)
    sw2 = msw
    icc = sb2 / (sb2 + sw2) if sb2 + sw2 > 0 else 0.0
    # 组均值作为「组真值」估计的可靠性 = 经验贝叶斯收缩权重
    a_rel = sb2 / (sb2 + sw2 / n0) if sb2 + sw2 > 0 else 0.0
    return dict(N=N, G=G, n0=n0, sb2=sb2, sw2=sw2, icc=icc, a_rel=a_rel,
                sd_b=math.sqrt(sb2), sd_w=math.sqrt(sw2))


def plateau(curve_vals, tol=0.002):
    """返回 rho 不低于最优值 tol 的连续 alpha 区间（可能多段，取最长）。"""
    best = max(curve_vals)
    ok = [i for i, v in enumerate(curve_vals) if v >= best - tol]
    if not ok:
        return (float("nan"), float("nan"))
    segs, cur = [], [ok[0]]
    for i in ok[1:]:
        if i == cur[-1] + 1:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)
    seg = max(segs, key=len)
    return (ALPHAS[seg[0]], ALPHAS[seg[-1]])


def boot_p(rows, alpha, w, boot, rnd, cache=None):
    """按组整块重抽，算 delta 的单侧 p = P(delta <= 0)。"""
    if cache is None:
        cache = {}
    if "pr" not in cache:
        mu = group_mu(rows)
        pa = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
        if w is None:
            cache["pr"] = pa
        else:
            ra = rankdata([x for x in pa])
            rb = rankdata([-r["b"] for r in rows])
            ra = [(x - 0.5) / len(ra) for x in ra]
            rb = [(x - 0.5) / len(rb) for x in rb]
            cache["pr"] = [(1 - w) * x + w * y for x, y in zip(ra, rb)]
    pred = cache["pr"]
    groups = collections.defaultdict(list)
    for k, r in enumerate(rows):
        groups[r["g"]].append(k)
    keys = list(groups)
    h0 = [r["h"] for r in rows]
    d0 = spearman(h0, [r["p"] for r in rows])
    obs = spearman(h0, pred) - d0
    cnt, tot = 0, 0
    for _ in range(boot):
        pick = [keys[rnd.randrange(len(keys))] for _ in keys]
        idx = [k for g in pick for k in groups[g]]
        if len(idx) < 20:
            continue
        hh = [rows[k]["h"] for k in idx]
        dd = spearman(hh, [pred[k] for k in idx]) - spearman(hh, [rows[k]["p"] for k in idx])
        if dd <= 0:
            cnt += 1
        tot += 1
    p = (cnt + 1.0) / (tot + 1.0) if tot else float("nan")
    return obs, p, tot


# ------------------------------------------------------------------ 上界

def ceilings(rows, reps, rnd):
    """词级上界的三种估计。只用「这句话属于哪个词组」这一条信息。"""
    d = collections.defaultdict(list)
    for r in rows:
        d[r["g"]].append(r)
    # 含自身组均值（乐观，n 小时严重乐观）
    pred_all, h_all = [], []
    for k, v in d.items():
        m = mean([x["h"] for x in v])
        pred_all += [m] * len(v)
        h_all += [x["h"] for x in v]
    c_in = spearman(h_all, pred_all)
    # 留一法（无偏但方差大）
    pred_l, h_l = [], []
    for k, v in d.items():
        if len(v) < 2:
            continue
        s = sum(x["h"] for x in v)
        for x in v:
            pred_l.append((s - x["h"]) / (len(v) - 1))
            h_l.append(x["h"])
    c_loo = spearman(h_l, pred_l)
    # 半分法（保守：每组只给一半样本的信息去预测另一半）
    vals = []
    for _ in range(reps):
        pred_s, h_s = [], []
        for k, v in d.items():
            if len(v) < 2:
                continue
            vs = list(v)
            rnd.shuffle(vs)
            cut = len(vs) // 2
            a, b = vs[:cut], vs[cut:]
            if not a or not b:
                continue
            ma, mb = mean([x["h"] for x in a]), mean([x["h"] for x in b])
            pred_s += [ma] * len(b) + [mb] * len(a)
            h_s += [x["h"] for x in b] + [x["h"] for x in a]
        if len(h_s) >= 20:
            vals.append(spearman(h_s, pred_s))
    vals.sort()
    c_sh = mean(vals)
    lo = vals[int(0.025 * len(vals))] if vals else float("nan")
    hi = vals[min(len(vals) - 1, int(0.975 * len(vals)))] if vals else float("nan")
    return dict(incl_self=c_in, loo=c_loo, half=c_sh, half_lo=lo, half_hi=hi,
                half_reps=len(vals))


# ------------------------------------------------------------------ 留出

def holdout_alpha(rows, reps, rnd):
    """按词组二分：A 上分别用 gold / 预测分估 alpha，B 上评。

    返回每次的 (a_gold, a_rel, a_icc, d_gold, d_rel, d_icc)，用于看中位与胜率。
    """
    gs = sorted(set(r["g"] for r in rows))
    rec = []
    for _ in range(reps):
        rnd.shuffle(gs)
        half = len(gs) // 2
        sel, hold = set(gs[:half]), set(gs[half:])
        ra = [r for r in rows if r["g"] in sel]
        rb = [r for r in rows if r["g"] in hold]
        if len(ra) < 60 or len(rb) < 60:
            continue
        cv = curve(ra)
        a_gold = ALPHAS[max(range(len(cv)), key=lambda k: cv[k])]
        vc = varcomp(ra)
        a_rel = min(1.0, max(0.0, round(vc["a_rel"] / 0.05) * 0.05))
        a_icc = min(1.0, max(0.0, round(vc["icc"] / 0.05) * 0.05))
        b0 = rho_at(rb, 0.0)
        rec.append(dict(a_gold=a_gold, a_rel=a_rel, a_icc=a_icc,
                        d_gold=rho_at(rb, a_gold) - b0,
                        d_rel=rho_at(rb, a_rel) - b0,
                        d_icc=rho_at(rb, a_icc) - b0,
                        b0=b0))
    return rec


def by_size(rows):
    d = collections.defaultdict(list)
    for r in rows:
        d[r["g"]].append(r)
    out = []
    for lo, hi in SIZE_BINS:
        name = "%d-%d" % (lo, hi) if hi < 999 else "%d+" % lo
        sub = [r for r in rows if lo <= len(d[r["g"]]) <= hi]
        if len(sub) < 40:
            out.append(dict(bin=name, n=len(sub), best_a=None,
                            r0=None, r1=None, dbest=None))
            continue
        cv = curve(sub)
        bi = max(range(len(cv)), key=lambda k: cv[k])
        out.append(dict(bin=name, n=len(sub), best_a=ALPHAS[bi], r0=cv[0], r1=cv[-1],
                        dbest=cv[bi] - cv[0]))
    return out


# ------------------------------------------------------------------ 主流程

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261126)
    a = ap.parse_args()
    rnd = random.Random(a.seed)

    out = []
    print("=== 1 方差分量、理论 alpha、alpha 曲线 ===")
    print("%-12s %4s %4s %6s %7s %7s %6s %7s %7s %7s %11s"
          % ("单元", "句", "组", "n0", "sd_b", "sd_w", "ICC", "a_rel", "a_best", "rho@1-0", "平台"))
    for label, tag, keycol, goldcol, j, prom_f, pj, bert_f, bcol, layer in CASES:
        rows = build(label, tag, keycol, goldcol, j, prom_f, pj, bert_f, bcol, layer)
        vc = varcomp(rows)
        cv = curve(rows)
        bi = max(range(len(cv)), key=lambda k: cv[k])
        pl = plateau(cv)
        out.append(dict(unit=label, n=len(rows), G=vc["G"], n0=vc["n0"],
                        sd_b=vc["sd_b"], sd_w=vc["sd_w"],
                        icc=vc["icc"], a_rel=vc["a_rel"],
                        a_best=ALPHAS[bi], rho_best=cv[bi], rho0=cv[0], rho1=cv[-1],
                        plateau=list(pl), curve=cv))
        print("%-12s %4d %4d %6.2f %7.3f %7.3f %6.3f %7.3f %7.2f %+7.4f  [%.2f,%.2f]"
              % (label, vc["N"], vc["G"], vc["n0"], vc["sd_b"], vc["sd_w"],
                 vc["icc"], vc["a_rel"], ALPHAS[bi], cv[-1] - cv[0], pl[0], pl[1]))

    print()
    print("=== 2 留出：gold alpha 与机器侧 alpha 在另一半上的增益（%d 次）===" % a.reps)
    print("%-12s %8s %8s %8s %9s %9s %9s %7s"
          % ("单元", "a_gold", "a_rel", "a_icc", "d_gold", "d_rel", "d_icc", "机器胜率"))
    for item, case in zip(out, CASES):
        rows = build(*case)
        rs = holdout_alpha(rows, a.reps, rnd)
        if not rs:
            continue
        med = lambda k: sorted(x[k] for x in rs)[len(rs) // 2]
        win = sum(1 for x in rs if x["d_rel"] > 0) / float(len(rs))
        item.update(hold_gold=med("d_gold"), hold_rel=med("d_rel"), hold_icc=med("d_icc"),
                    hold_a_gold=med("a_gold"), hold_a_rel=med("a_rel"), hold_a_icc=med("a_icc"),
                    hold_win_rel=win, hold_reps=len(rs))
        print("%-12s %8.2f %8.2f %8.2f %+9.4f %+9.4f %+9.4f %7.0f%%"
              % (item["unit"], med("a_gold"), med("a_rel"), med("a_icc"),
                 med("d_gold"), med("d_rel"), med("d_icc"), 100 * win))

    print()
    print("=== 3 词级上界的三种估计 与 最终值 ===")
    print("%-12s %9s %9s %9s %11s %9s"
          % ("单元", "含自身", "留一法", "半分法", "半分95%区间", "最终ρ"))
    for item, case in zip(out, CASES):
        rows = build(*case)
        ce = ceilings(rows, 50, rnd)
        alpha, w = CFG[item["unit"]]
        r_final = rho_at(rows, alpha) if w is None else None
        if w is not None:
            mu = group_mu(rows)
            pa = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
            ra = rankdata(pa)
            rb = rankdata([-r["b"] for r in rows])
            ra = [(x - .5) / len(ra) for x in ra]
            rb = [(x - .5) / len(rb) for x in rb]
            r_final = spearman([r["h"] for r in rows],
                               [(1 - w) * x + w * y for x, y in zip(ra, rb)])
        item.update(ceil_incl=ce["incl_self"], ceil_loo=ce["loo"], ceil_half=ce["half"],
                    ceil_half_lo=ce["half_lo"], ceil_half_hi=ce["half_hi"], rho_final=r_final)
        print("%-12s %9.4f %9.4f %9.4f  [%.4f,%.4f] %9.4f"
              % (item["unit"], ce["incl_self"], ce["loo"], ce["half"],
                 ce["half_lo"], ce["half_hi"], r_final))

    print()
    print("=== 4 alpha 按组大小分层（各层内最优 alpha 与 alpha=1 相对 alpha=0 的差）===")
    for item, case in zip(out, CASES):
        rows = build(*case)
        bs = by_size(rows)
        item["by_size"] = bs
        print("%-12s %s" % (item["unit"],
              "  ".join("%s:n=%d a*=%.2f d=%.4f" % (b["bin"], b["n"],
                        b["best_a"] if b["best_a"] is not None else float("nan"),
                        b["dbest"] if b["dbest"] is not None else float("nan"))
                        for b in bs)))

    print()
    print("=== 5 跨语言迁移：一列选出的 alpha 用到另一列 ===")
    transfer = []
    for src, dst in [("en-nn Mod", "de-nn Mod"), ("de-nn Mod", "en-nn Mod"),
                     ("en-nn Head", "de-nn Head"), ("de-nn Head", "en-nn Head"),
                     ("en-pv", "de-pv"), ("de-pv", "en-pv")]:
        s = next(x for x in out if x["unit"] == src)
        dcase = next(c for c in CASES if c[0] == dst)
        d = next(x for x in out if x["unit"] == dst)
        rows = build(*dcase)
        r_src = rho_at(rows, s["a_best"])
        transfer.append(dict(src=src, dst=dst, a_src=s["a_best"],
                             d_src=r_src - d["rho0"], d_own=d["rho_best"] - d["rho0"]))
        print("%-12s a=%.2f -> %-12s 增益 %+.4f（该列自身最优 %+.4f）"
              % (src, s["a_best"], dst, r_src - d["rho0"], d["rho_best"] - d["rho0"]))

    json.dump(transfer, open(os.path.join(ROOT, "results/diag/transfer.json"), "w",
                             encoding="utf-8"), ensure_ascii=False, indent=1)

    print()
    print("=== 6 六列 bootstrap 单侧 p 与 Holm（B=%d）===" % a.boot)
    ps = []
    for item, case in zip(out, CASES):
        rows = build(*case)
        alpha, w = CFG[item["unit"]]
        d, p, tot = boot_p(rows, alpha, w, a.boot, rnd)
        item.update(d_boot=d, p_one=p, boot_n=tot)
        ps.append((item["unit"], p))
        print("%-12s Δ=%+.4f  p=%.4f  (%d 次重抽)" % (item["unit"], d, p, tot))
    ps_sorted = sorted(ps, key=lambda x: x[1])
    print("Holm 校正（m=6）：")
    holm = []
    for i, (u, p) in enumerate(ps_sorted):
        thr = 0.05 / (6 - i)
        ok = p <= thr
        holm.append(dict(unit=u, p=p, thr=thr, reject=ok))
        print("  %-12s p=%.4f 阈值=%.4f %s" % (u, p, thr, "通过" if ok else "不通过"))
    for item in out:
        item["holm"] = next(h for h in holm if h["unit"] == item["unit"])

    json.dump(out, open(os.path.join(ROOT, "results/diag/feasibility.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/feasibility.json")

    # ---------------------------------------------------------------- markdown
    L = []
    A = L.append
    A("# 可行性与论证补强")
    A("")
    A("生成：`scripts/diag/feasibility.py`　·　样本口径与 `unified.py` 相同（gold ∩ baseline ∩ prompt ∩ bert）")
    A("")
    A("## 1 收缩系数的独立解释")
    A("")
    A("把预测分看成「组真值 + 组内偏差」的两层结构，用一元随机效应模型估方差分量。")
    A("`a_rel` 是组均值作为组真值估计的可靠性，也就是经验贝叶斯收缩权重；")
    A("它只用预测分算，不需要人工分。`a_best` 是全量 dev 上使 ρ 最大的值（仅看形状）。")
    A("")
    A("| 单元 | 句 | 组 | 有效组大小 n0 | 组间 SD | 组内 SD | ICC | a_rel | a_best | 平台 |")
    A("|---|---|---|---|---|---|---|---|---|---|")
    for x in out:
        A("| %s | %d | %d | %.2f | %.3f | %.3f | %.3f | %.3f | %.2f | [%.2f, %.2f] |"
          % (x["unit"], x["n"], x["G"], x["n0"], x["sd_b"], x["sd_w"], x["icc"],
             x["a_rel"], x["a_best"], x["plateau"][0], x["plateau"][1]))
    A("")
    A("## 2 留出检验：机器侧 alpha 能不能替代人工侧 alpha")
    A("")
    A("按词组二分 20 次。A 半上分别定 alpha（人工分选最优 / 预测分估 a_rel / 预测分估 ICC），")
    A("B 半上只报增益，A 半的分数不进 B 半。")
    A("")
    A("| 单元 | a_gold | a_rel | a_icc | Δ(gold) | Δ(a_rel) | Δ(a_icc) | a_rel 为正比例 |")
    A("|---|---|---|---|---|---|---|---|")
    for x in out:
        if "hold_gold" not in x:
            continue
        A("| %s | %.2f | %.2f | %.2f | %+.4f | %+.4f | %+.4f | %.0f%% |"
          % (x["unit"], x["hold_a_gold"], x["hold_a_rel"], x["hold_a_icc"],
             x["hold_gold"], x["hold_rel"], x["hold_icc"], 100 * x["hold_win_rel"]))
    A("")
    A("## 3 词级上界的三种估计")
    A("")
    A("「含自身」用全部组内人工均值预测本句，n 小时严重乐观；")
    A("「留一法」排除本句，无偏但方差大；「半分法」每组只用一半样本的信息，最保守。")
    A("三者围出的区间就是「只靠组身份」能达到的范围。")
    A("")
    A("| 单元 | 含自身 | 留一法 | 半分法 | 半分 95% 区间 | 最终 ρ |")
    A("|---|---|---|---|---|---|")
    for x in out:
        A("| %s | %.4f | %.4f | %.4f | [%.4f, %.4f] | %.4f |"
          % (x["unit"], x["ceil_incl"], x["ceil_loo"], x["ceil_half"],
             x["ceil_half_lo"], x["ceil_half_hi"], x["rho_final"]))
    A("")
    A("## 4 alpha 按组大小分层")
    A("")
    A("| 单元 | 分层结果（组大小:句数 a* Δ） |")
    A("|---|---|")
    for x in out:
        cells = []
        for b in x.get("by_size", []):
            if b["best_a"] is None:
                cells.append("%s:n=%d 样本不足" % (b["bin"], b["n"]))
            else:
                cells.append("%s:n=%d a*=%.2f Δ=%+.4f" % (b["bin"], b["n"], b["best_a"], b["dbest"]))
        A("| %s | %s |" % (x["unit"], "；".join(cells)))
    A("")
    A("## 5 跨语言迁移")
    A("")
    A("| 来源列 | alpha | 目标列 | 目标列增益 | 目标列自身最优 |")
    A("|---|---|---|---|---|")
    for t in transfer:
        A("| %s | %.2f | %s | %+.4f | %+.4f |"
          % (t["src"], t["a_src"], t["dst"], t["d_src"], t["d_own"]))
    A("")
    A("## 6 六列显著性")
    A("")
    A("按词组整块重抽 %d 次，单侧 p = P(Δ ≤ 0)。Holm 校正，m = 6。" % a.boot)
    A("")
    A("| 单元 | Δ | 单侧 p | Holm 阈值 | 结论 |")
    A("|---|---|---|---|---|")
    for x in out:
        h = x["holm"]
        A("| %s | %+.4f | %.4f | %.4f | %s |"
          % (x["unit"], x["d_boot"], x["p_one"], h["thr"], "拒绝零假设" if h["reject"] else "不拒绝"))
    A("")
    A("## 7 test 阶段输入检查表")
    A("")
    A("| 环节 | 输入 | 输出来源 | 是否读人工分 |")
    A("|---|---|---|---|")
    A("| 逐句打分 | 句子 + 词组 + prompt | 接口返回 | 否 |")
    A("| 词级锚定 | 逐句预测 + 词组键 + alpha | 上一步输出；alpha 为常量 | 否（alpha 在自评集一次选定） |")
    A("| 名次融合 | 锚定名次 + BERT 偏移名次 + w | 本地冻结模型；w 为常量 | 否 |")
    A("| 分数映射 | 名次 + prompt 分数分布 | 分位映射 | 否 |")
    A("| 提交 | 四个 tsv | 上一步输出 | 否 |")
    A("")
    A("人工分只出现在两处：自评集上定 alpha 与 w（一次性），以及事后评估。")
    A("")
    A("## 8 这组数字怎么用")
    A("")
    A("**alpha 的量级有独立解释，但不能当公式。** 组均值可靠性 a_rel 与使 rho 最大的 alpha")
    A("在同一条线上，但差距不小：英语修饰成分 a_rel 0.968 对 alpha 0.70，德语修饰成分 0.635 对 0.95。")
    A("原因是 rho 只看名次、不看方差大小。德语修饰成分的组间标准差只有 0.108，")
    A("词组均值的排序却与人工一致，收缩照样有效。因此不能写「alpha 由经验贝叶斯公式确定」，")
    A("只能写「a_rel 给出一个不需要人工分的候选」。")
    A("")
    A("**机器侧系数在名词四列可用。** 二十次二分里，用 A 半预测分估出的系数在 B 半的增益")
    A("不低于用 A 半人工分选出的系数，且二十次全部为正。小品词动词两列相反：")
    A("a_rel 会把系数推到 0.80 与 0.90，增益转负，二十次里只有 20% 为正。")
    A("所以「alpha 完全可机器化」不成立，能写的是「名词复合词不需要人工系数」。")
    A("")
    A("**上界的三种估计给的是一个区间。** 名词四列最终值仍低于最保守的半分法上界，")
    A("说明词级信息没用到位。英语小品词动词列最终值高于三种估计中最高的一档，")
    A("德语列与留一法齐平。两列都没有用句内特征，所以英语列高出的部分只能归到")
    A("上界估计本身的噪声：上界用观测组均值（带标注噪声），系统用预测组均值（更平滑）。")
    A("不能反过来写「超过上界证明方法强」，也不能写「说明用到了句外信息」。")
    A("")
    A("**Holm 校正后只有四个名词列通过，其中德语修饰成分是边缘。**")
    A("它的 p 在三个随机种子下是 0.010 到 0.016，阈值 0.0167，都通过但不宽裕。")
    A("对外报成绩时应当同时给出 p 与阈值，不要只写「显著」。")
    A("")
    A("**组大小分层不足以下结论。** 数据里每组只有 4 到 10 句，分层后每层几十个词组，")
    A("最优系数在层间从 0.00 跳到 1.00。只能说 alpha 依赖每组句子数，不能写成函数。")
    A("")
    open(os.path.join(ROOT, "results/diag/可行性与论证补强.md"), "w",
         encoding="utf-8").write("\n".join(L) + "\n")
    print("写入 results/diag/可行性与论证补强.md")


if __name__ == "__main__":
    main()
