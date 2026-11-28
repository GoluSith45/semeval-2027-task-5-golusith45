#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""增益分解：把「评分预测能力」拆成词身份与句内上下文两部分。

这个脚本不绑定任何数据集，也不绑定任何模型。它只吃一张表，每行四列：

    group   分组键（复合词、歧义词、实体……由你决定什么算「同一个单位」）
    item    样本编号，组内唯一
    human   人工评分（连续值）
    pred    模型预测分（可选；不给就只做数据侧的方差结构分析）

它回答两个问题：

1. 人工分里有多少是「词本身的属性」？—— eta2，组间方差占总方差的比例。
   eta2 高说明同一个词换个句子人给的分基本不动，评分靠的是关于这个词的知识；
   eta2 低说明同一个词换句子分就变，评分依赖句子。

2. 如果给了预测分，预测能力里有多少来自「认得这个词」，多少来自「读懂了这句话」？
   - rho_all      全量 Spearman
   - rho_between  只用组均值排序（等价于「只给词、不给句子」能做到的上界）
   - rho_within   组内去均值后的 Spearman（同一单位内部，模型能否排出句子顺序）
   - loo_rho      留一法组均值对人工分的 Spearman，不含任何模型，是词级知识的经验上界

用法：
    python scripts/diag/gain_decomp.py --table X.jsonl
    python scripts/diag/gain_decomp.py --table X.jsonl --boot 2000 --out y.json

指标口径（对外写论文时要照这个说）：
    eta2        组间平方和 / 总平方和，一元方差分析的 R^2，取值 0-1
    rho_within  先把每组的人工分与预测分各自减去组均值，再算 Spearman
    loo_rho     对每个样本，用同组其他样本的人工分均值作为预测值，再与人工分算 Spearman
    CI          按「组」整块重抽样的 bootstrap 百分位区间（组内样本不独立，不能按样本抽）
"""
import argparse
import json
import math
import os
import random
import sys

# ---------------------------------------------------------------- 基础统计


def mean(xs):
    return sum(xs) / float(len(xs)) if xs else float("nan")


def ranks(xs):
    """平均秩（处理并列）。"""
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


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return float("nan")
    mx, my = mean(xs), mean(ys)
    sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    sy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if sx == 0 or sy == 0:
        return float("nan")
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / (sx * sy)


def spearman(xs, ys):
    if len(xs) < 3:
        return float("nan")
    return pearson(ranks(xs), ranks(ys))


def percentile(xs, p):
    if not xs:
        return float("nan")
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    lo = int(math.floor(k))
    hi = int(math.ceil(k))
    if lo == hi:
        return s[lo]
    return s[lo] * (hi - k) + s[hi] * (k - lo)


# ---------------------------------------------------------------- 核心计算


def load_table(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                raise SystemExit("第 %d 行不是合法 JSON" % ln)
            for k in ("group", "item", "human"):
                if k not in r:
                    raise SystemExit("第 %d 行缺字段 %s" % (ln, k))
            rows.append(r)
    if not rows:
        raise SystemExit("表是空的")
    return rows


def group_rows(rows):
    g = {}
    for r in rows:
        g.setdefault(str(r["group"]), []).append(r)
    return g


def variance_parts(groups):
    """返回 eta2、组间/组内/总平方和、组内标准差均值。"""
    allv = [r["human"] for g in groups.values() for r in g]
    gm = mean(allv)
    sst = sum((v - gm) ** 2 for v in allv)
    ssb = 0.0
    ssw = 0.0
    sds = []
    for g in groups.values():
        vals = [r["human"] for r in g]
        m = mean(vals)
        ssb += len(vals) * (m - gm) ** 2
        ssw += sum((v - m) ** 2 for v in vals)
        if len(vals) > 1:
            sds.append(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)))
    eta2 = ssb / sst if sst > 0 else float("nan")
    return {
        "n_items": len(allv),
        "n_groups": len(groups),
        "eta2": eta2,
        "ss_between": ssb,
        "ss_within": ssw,
        "ss_total": sst,
        "within_sd_mean": mean(sds) if sds else float("nan"),
        "human_mean": gm,
        "human_sd": math.sqrt(sst / (len(allv) - 1)) if len(allv) > 1 else float("nan"),
    }


def loo_group_mean(groups):
    """留一法组均值：每个样本用同组其他样本的人工分均值作为预测。单样本组跳过。"""
    pred = {}
    for gname, g in groups.items():
        if len(g) < 2:
            continue
        s = sum(r["human"] for r in g)
        for r in g:
            pred[(gname, r["item"])] = (s - r["human"]) / (len(g) - 1)
    return pred


def within_center(rows, key):
    """按组减去组均值。返回与 rows 对齐的列表。"""
    g = group_rows(rows)
    out = []
    for r in rows:
        m = mean([x[key] for x in g[str(r["group"])]])
        out.append(r[key] - m)
    return out


def compute(rows):
    groups = group_rows(rows)
    base = variance_parts(groups)
    res = dict(base)

    # 数据侧：词级知识上界
    loo = loo_group_mean(groups)
    keys = [k for k in loo]
    if len(keys) >= 3:
        res["loo_rho"] = spearman([loo[k] for k in keys],
                                  [next(r["human"] for r in rows
                                        if str(r["group"]) == k[0] and r["item"] == k[1])
                                   for k in keys])
        res["loo_n"] = len(keys)
    else:
        res["loo_rho"] = float("nan")
        res["loo_n"] = 0

    # 模型侧
    has_pred = all(("pred" in r and r["pred"] is not None
                    and not (isinstance(r["pred"], float) and math.isnan(r["pred"])))
                   for r in rows)
    res["has_pred"] = has_pred
    if has_pred:
        h = [r["human"] for r in rows]
        p = [r["pred"] for r in rows]
        res["rho_all"] = spearman(h, p)
        hc = within_center(rows, "human")
        pc = within_center(rows, "pred")
        res["rho_within"] = spearman(hc, pc)
        # 组间：组均值对组均值（组数少，仅作描述）
        gm_h, gm_p = [], []
        for gname, g in groups.items():
            gm_h.append(mean([r["human"] for r in g]))
            gm_p.append(mean([r["pred"] for r in g]))
        res["rho_between"] = spearman(gm_h, gm_p) if len(gm_h) >= 3 else float("nan")
        res["pred_sd"] = math.sqrt(sum((x - mean(p)) ** 2 for x in p) / (len(p) - 1)) if len(p) > 1 else float("nan")
    return res


def bootstrap(rows, n_boot, seed=20261126):
    """按组整块重抽样，给 rho_all / rho_within / eta2 的 CI。"""
    if n_boot <= 0:
        return {}
    groups = group_rows(rows)
    names = list(groups.keys())
    rnd = random.Random(seed)
    has_pred = all("pred" in r for r in rows)
    acc = {"eta2": [], "rho_all": [], "rho_within": [], "loo_rho": []}
    for _ in range(n_boot):
        pick = [rnd.choice(names) for _ in names]
        sample = []
        for i, nm in enumerate(pick):
            for r in groups[nm]:
                r2 = dict(r)
                r2["group"] = "%s#%d" % (nm, i)   # 重抽后同组副本要区分
                sample.append(r2)
        if len(sample) < 4:
            continue
        s = compute(sample)
        for k in acc:
            v = s.get(k)
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                acc[k].append(v)
    out = {}
    for k, vs in acc.items():
        if len(vs) >= 50:
            out[k + "_ci"] = [percentile(vs, 2.5), percentile(vs, 97.5)]
            out[k + "_boot_n"] = len(vs)
    return out


# ---------------------------------------------------------------- 输出


def fmt(x, nd=4):
    if x is None:
        return "-"
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return ("%." + str(nd) + "f") % x
    return str(x)


def report(res, title=""):
    L = []
    if title:
        L.append("== %s ==" % title)
    L.append("样本 %d，分组 %d，平均每组 %.1f 个"
             % (res["n_items"], res["n_groups"], res["n_items"] / float(res["n_groups"])))
    L.append("")
    L.append("人工分的方差结构")
    L.append("  eta2（组间/总）      %s     组身份能解释的人工分方差比例" % fmt(res["eta2"]))
    L.append("  组内标准差均值       %s     同一单位换句子后人工分的典型波动" % fmt(res["within_sd_mean"]))
    L.append("  人工分 均值/标准差   %s / %s" % (fmt(res["human_mean"], 2), fmt(res["human_sd"], 2)))
    L.append("")
    L.append("词级知识的经验上界（不含任何模型）")
    L.append("  loo_rho              %s     n=%d  用同组其他样本的人工分均值预测，能到多少"
             % (fmt(res["loo_rho"]), res["loo_n"]))
    if res.get("has_pred"):
        L.append("")
        L.append("模型预测能力分解")
        L.append("  rho_all              %s" % fmt(res["rho_all"]))
        L.append("  rho_between          %s     只用组均值排序（词级）" % fmt(res["rho_between"]))
        L.append("  rho_within           %s     组内去均值后（句级）" % fmt(res["rho_within"]))
        L.append("  pred_sd              %s     预测分标准差" % fmt(res["pred_sd"]))
    else:
        L.append("")
        L.append("模型预测能力分解：未提供 pred 列，跳过")
    ci_keys = [k for k in res if k.endswith("_ci")]
    if ci_keys:
        L.append("")
        L.append("bootstrap 95% 区间（按组整块重抽样）")
        for k in sorted(ci_keys):
            lo, hi = res[k]
            L.append("  %-18s [%s, %s]" % (k[:-3], fmt(lo), fmt(hi)))
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", required=True)
    ap.add_argument("--boot", type=int, default=0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    rows = load_table(a.table)
    res = compute(rows)
    res.update(bootstrap(rows, a.boot))
    txt = report(res, a.title or os.path.basename(a.table))
    print(txt)
    if a.out:
        d = os.path.dirname(os.path.abspath(a.out))
        if d and not os.path.isdir(d):
            os.makedirs(d)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump({"table": a.table, "result": res, "report": txt},
                      f, ensure_ascii=False, indent=1)
        print("\n写入 %s" % a.out)


if __name__ == "__main__":
    main()
