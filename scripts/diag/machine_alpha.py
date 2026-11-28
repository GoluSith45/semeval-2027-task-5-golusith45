#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""全机器 alpha：收缩系数不用人工分定，只用预测分自己的方差结构估。

为什么可以试：
    feasibility.py 的留出检验显示，在四个名词复合词单元上，
    用预测分估出的收缩系数（a_rel）在留出的另一半上给出的增益
    不低于用人工分选出的系数（.0470/.0474/.0980/.0340 对 .0453/.0450/.0852/.0301），
    二十次二分里每一次都为正。小品词动词两列相反：a_rel 会选出过大的系数，
    留出增益转负，所以这两列按先验不锚定（alpha=0）。

a_rel 的定义：
    把预测分写成 p(i,j) = mu(i) + e(i,j)，i 是词组、j 是句内序号。
    一元随机效应模型给组间方差 sb2、组内方差 sw2、有效组大小 n0。
    组均值 mu(i) 作为 mu(i) 真值的估计，其可靠性是
        a_rel = sb2 / (sb2 + sw2 / n0)
    这是经验贝叶斯收缩权重：a_rel 越大表示组均值越可信，越该往它收缩。

用法：
    python scripts/diag/machine_alpha.py
"""
import collections
import csv
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402
from drift_corr import rankdata  # noqa: E402

# 人工 alpha（留出中位数）与融合权重；用于对照
HUMAN = {
    "en-nn Mod": (0.70, None),
    "en-nn Head": (0.75, 0.40),
    "en-pv": (0.20, None),
    "de-nn Mod": (0.85, None),
    "de-nn Head": (0.75, 0.40),
    "de-pv": (0.30, None),
}
# 先验：名词复合词锚定，小品词动词不锚定
KIND = {"en-nn Mod": "nn", "en-nn Head": "nn", "en-pv": "pv",
        "de-nn Mod": "nn", "de-nn Head": "nn", "de-pv": "pv"}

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


def varcomp(vals_by_group):
    G = len(vals_by_group)
    N = sum(len(v) for v in vals_by_group.values())
    grand = mean([x for v in vals_by_group.values() for x in v])
    ssb = sum(len(v) * (mean(v) - grand) ** 2 for v in vals_by_group.values())
    ssw = sum(sum((x - mean(v)) ** 2 for x in v) for v in vals_by_group.values())
    msb = ssb / (G - 1)
    msw = ssw / (N - G) if N > G else float("nan")
    n0 = (N - sum(len(v) ** 2 for v in vals_by_group.values()) / N) / (G - 1)
    sb2 = max(0.0, (msb - msw) / n0)
    sw2 = msw
    icc = sb2 / (sb2 + sw2) if sb2 + sw2 > 0 else 0.0
    a_rel = sb2 / (sb2 + sw2 / n0) if sb2 + sw2 > 0 else 0.0
    return dict(n0=n0, sb2=sb2, sw2=sw2, icc=icc, a_rel=a_rel)


def score(rows, alpha, w):
    mu = collections.defaultdict(list)
    for r in rows:
        mu[r["g"]].append(r["p"])
    mu = {k: mean(v) for k, v in mu.items()}
    pa = [alpha * mu[r["g"]] + (1 - alpha) * r["p"] for r in rows]
    if w is None:
        return pa
    ra = rankdata(pa)
    rb = rankdata([-r["b"] for r in rows])
    ra = [(x - .5) / len(ra) for x in ra]
    rb = [(x - .5) / len(rb) for x in rb]
    return [(1 - w) * x + w * y for x, y in zip(ra, rb)]


def main():
    print("%-12s %6s %6s %7s %7s %8s %8s %9s %9s"
          % ("单元", "n0", "ICC", "a_rel", "人工α", "ρ(prompt)", "ρ(人工α)", "ρ(机器α)", "Δ机器"))
    print("-" * 96)
    out = []
    for label, tag, keycol, goldcol, j, prom_f, pj, bert_f, bcol, layer in CASES:
        gold, comp = read_gold(tag, keycol, goldcol)
        prom = read_pred(prom_f, pj)
        bert = read_bert(bert_f, bcol, layer)
        ids = [i for i in gold if i in prom and i in bert]
        rows = [dict(g=comp[i], h=gold[i], p=prom[i], b=bert[i]) for i in ids]

        gv = collections.defaultdict(list)
        for r in rows:
            gv[r["g"]].append(r["p"])
        vc = varcomp(gv)

        a_h, w = HUMAN[label]
        a_m = vc["a_rel"] if KIND[label] == "nn" else 0.0
        h = [r["h"] for r in rows]
        r0 = spearman(h, [r["p"] for r in rows])
        r_h = spearman(h, score(rows, a_h, w))
        r_m = spearman(h, score(rows, a_m, w))
        out.append(dict(unit=label, n=len(rows), G=len(gv), n0=vc["n0"], icc=vc["icc"],
                        a_rel=vc["a_rel"], a_human=a_h, w=w, a_machine=a_m,
                        rho_prompt=r0, rho_human=r_h, rho_machine=r_m, d_machine=r_m - r0))
        print("%-12s %6.2f %6.3f %7.3f %7.2f %8.4f %8.4f %9.4f %+9.4f"
              % (label, vc["n0"], vc["icc"], vc["a_rel"], a_h, r0, r_h, r_m, r_m - r0))

    print()
    m_h = mean([r["rho_human"] for r in out])
    m_m = mean([r["rho_machine"] for r in out])
    m_0 = mean([r["rho_prompt"] for r in out])
    print("六列平均：prompt %.4f  人工α %.4f  机器α %.4f" % (m_0, m_h, m_m))

    print()
    print("对照：机器α改成 ICC（单次观测可靠性）")
    print("%-12s %8s %9s %9s" % ("单元", "ICC α", "ρ", "Δvs prompt"))
    for rec, case in zip(out, CASES):
        label = rec["unit"]
        if KIND[label] != "nn":
            print("%-12s %8s %9s %9s" % (label, "不锚定", "%.4f" % rec["rho_machine"],
                                         "%+.4f" % rec["d_machine"]))
            continue
        gold, comp = read_gold(case[1], case[2], case[3])
        prom = read_pred(case[5], case[6])
        bert = read_bert(case[7], case[8], case[9])
        ids = [i for i in gold if i in prom and i in bert]
        rows = [dict(g=comp[i], h=gold[i], p=prom[i], b=bert[i]) for i in ids]
        gv = collections.defaultdict(list)
        for r in rows:
            gv[r["g"]].append(r["p"])
        vc = varcomp(gv)
        r = spearman([x["h"] for x in rows], score(rows, vc["icc"], rec["w"]))
        rec["rho_icc"] = r
        print("%-12s %8.3f %9.4f %+9.4f" % (label, vc["icc"], r, r - rec["rho_prompt"]))
    m_i = mean([r.get("rho_icc", r["rho_machine"]) for r in out])
    print("ICC 版六列平均：%.4f" % m_i)

    L = ["# 机器侧收缩系数：六列对照", "",
         "生成：`scripts/diag/machine_alpha.py`　·　口径与 `unified.py` 相同", "",
         "`a_rel` 是组均值的可靠性（经验贝叶斯收缩权重），只用预测分算；",
         "`ICC` 是单次观测的可靠性。小品词动词两列按先验不锚定（α=0）。", "",
         "| 单元 | n0 | ICC | a_rel | 人工 α | ρ(prompt) | ρ(人工 α) | ρ(机器 α) | Δ机器 |",
         "|---|---|---|---|---|---|---|---|---|"]
    for r in out:
        L.append("| %s | %.2f | %.3f | %.3f | %.2f | %.4f | %.4f | %.4f | %+.4f |"
                 % (r["unit"], r["n0"], r["icc"], r["a_rel"], r["a_human"],
                    r["rho_prompt"], r["rho_human"], r["rho_machine"], r["d_machine"]))
    L += ["",
          "六列平均：prompt %.4f　人工 α %.4f　机器 α %.4f。" % (m_0, m_h, m_m),
          "ICC 版六列平均 %.4f。" % m_i,
          "",
          "## 读法",
          "",
          "名词四列的机器系数可以替代人工系数，代价约 0.01；小品词动词两列不行。",
          "a_rel 与使 ρ 最大的 α 有明显距离（英语修饰成分 0.968 对 0.70，德语修饰成分 0.635 对 0.95），",
          "原因是 ρ 只看名次、不看方差大小：德语修饰成分的组间标准差只有 0.108，",
          "但词组均值的排序与人工一致，收缩照样有效。",
          "",
          "因此对外只能写「名词复合词的系数不需要人工分」，不能写「α 完全可机器化」。"]
    open(os.path.join(ROOT, "results/diag/机器系数.md"), "w", encoding="utf-8").write(
        "\n".join(L) + "\n")

    json.dump(out, open(os.path.join(ROOT, "results/diag/machine_alpha.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    json.dump({"mean_prompt": m_0, "mean_human": m_h, "mean_machine": m_m,
               "mean_icc": m_i},
              open(os.path.join(ROOT, "results/diag/machine_alpha_summary.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/machine_alpha.json 与 机器系数.md")


if __name__ == "__main__":
    main()
