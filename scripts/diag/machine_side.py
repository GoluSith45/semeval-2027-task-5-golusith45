#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""纯机器侧诊断：不碰人工分，只用模型预测分判断「上下文融合值不值得做」。

上一版诊断用 eta2（人工分的方差结构）当判据。问题在于 test 阶段没有人工分。
本脚本把判据换成三个只依赖预测分的量：

    eta2_pred          预测分里由「组身份」解释的比例
    within_ratio_pred  预测分的组内标准差 / 预测分总标准差
    agree_within       两路预测在组内去均值后的 Spearman
                       （词级路 vs 句级路，同一单位内部排序是否一致）

前两个衡量「模型自己有没有在组内给分」，第三个衡量「两路是不是在说同一件事」。
三者在 test 阶段全部可算——只要有两次预测输出，不需要 gold。

被解释量仍是 gain（句级路 ρ − 词级路 ρ），但那只是拿来做对照，不进流程。

用法：
    python scripts/diag/machine_side.py
"""
import collections
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gain_decomp import mean, ranks, spearman  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results")


def eta2_of(groups, key):
    """组间平方和 / 总平方和。完全只用 key 指定的那一列。"""
    allv = [r[key] for g in groups.values() for r in g]
    if len(allv) < 3:
        return float("nan")
    gm = mean(allv)
    sst = sum((v - gm) ** 2 for v in allv)
    if sst <= 0:
        return float("nan")
    ssb = 0.0
    sds = []
    for g in groups.values():
        vals = [r[key] for r in g]
        m = mean(vals)
        ssb += len(vals) * (m - gm) ** 2
        if len(vals) > 1:
            sds.append(math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)))
    psd = math.sqrt(sst / (len(allv) - 1))
    return {
        "eta2": ssb / sst,
        "within_sd_mean": mean(sds) if sds else float("nan"),
        "within_ratio": (mean(sds) / psd) if sds and psd > 0 else float("nan"),
        "sd": psd,
        "n": len(allv),
        "n_groups": len(groups),
    }


def center(groups, key):
    """返回 {id(row): 组内去均值}。用 id() 做键避免行重复问题。"""
    out = {}
    for g in groups.values():
        vals = [r[key] for r in g]
        m = mean(vals)
        for r in g:
            out[id(r)] = r[key] - m
    return out


def normalise(xs):
    """把任意实数映射到 [0,1]，避免 0/5 与 0/1 两种刻度混算。"""
    lo, hi = min(xs), max(xs)
    if hi == lo:
        return [0.5] * len(xs)
    return [(x - lo) / (hi - lo) for x in xs]


def read_tsv_gold(path, key, col):
    import csv
    out, comp = {}, {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                out[r["ContextID"]] = float(r[col])
            except (ValueError, KeyError):
                continue
            comp[r["ContextID"]] = r[key]
    return out, comp


def read_pred_csv(path, j):
    import csv
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd, None)
        for r in rd:
            if len(r) > j + 1:
                try:
                    out[r[0]] = float(r[j + 1])
                except ValueError:
                    pass
    return out


CASES = [
    ("en-nn Mod", "data/en-nn-train-dev.tsv", "Compound", "ModAvg",
     "results/baseline-en-nn-train-dev.csv", 0, "results/en-nn-dev-v6dec-full.csv", 0),
    ("en-nn Head", "data/en-nn-train-dev.tsv", "Compound", "HeadAvg",
     "results/baseline-en-nn-train-dev.csv", 1, "results/en-nn-dev-v6dec-full.csv", 1),
    ("en-pv", "data/en-pv-train-dev.tsv", "ParticleVerb", "Avg",
     "results/baseline-en-pv-train-dev.csv", 0, "results/en-pv-dev-v4-full.csv", 0),
    ("de-nn Mod", "data/de-nn-train-dev.tsv", "Compound", "ModAvg",
     "results/baseline-de-nn-train-dev.csv", 0, "results/de-nn-dev-v5dec-full.csv", 0),
    ("de-nn Head", "data/de-nn-train-dev.tsv", "Compound", "HeadAvg",
     "results/baseline-de-nn-train-dev.csv", 1, "results/de-nn-dev-v5dec-full.csv", 1),
    ("de-pv", "data/de-pv-train-dev.tsv", "ParticleVerb", "Avg",
     "results/baseline-de-pv-train-dev.csv", 0, "results/de-pv-dev-v4-full.csv", 0),
]


def compartment():
    out = []
    for label, gold_f, keycol, goldcol, base_f, bj, prom_f, pj in CASES:
        gold, comp = read_tsv_gold(os.path.join(ROOT, gold_f), keycol, goldcol)
        base = read_pred_csv(os.path.join(ROOT, base_f), bj)
        prom = read_pred_csv(os.path.join(ROOT, prom_f), pj)
        ids = [i for i in gold if i in base and i in prom]
        if len(ids) < 50:
            print("跳过 %s：对齐后仅 %d 行" % (label, len(ids)))
            continue
        # 统一到 [0,1]，消除两路刻度差异（基线是 0-5，prompt 也是 0-5，但归一更稳）
        b = normalise([base[i] for i in ids])
        p = normalise([prom[i] for i in ids])
        rows = [{"g": comp[i], "id": i, "h": gold[i], "b": b[k], "p": p[k]}
                for k, i in enumerate(ids)]
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r["g"]].append(r)
        groups = dict(groups)

        mb = eta2_of(groups, "b")
        mp = eta2_of(groups, "p")
        mh = eta2_of(groups, "h")
        cb, cp = center(groups, "b"), center(groups, "p")
        agree_w = spearman([cb[id(r)] for r in rows], [cp[id(r)] for r in rows])
        agree_all = spearman([r["b"] for r in rows], [r["p"] for r in rows])
        # 有 gold 才算，仅作被解释量
        rho_b = spearman([r["h"] for r in rows], [r["b"] for r in rows])
        rho_p = spearman([r["h"] for r in rows], [r["p"] for r in rows])
        out.append({
            "dataset": "ComPartMent", "unit": label, "n": len(rows), "G": len(groups),
            "eta2_human": mh["eta2"],
            "eta2_pred": mp["eta2"], "eta2_base": mb["eta2"],
            "within_ratio_pred": mp["within_ratio"], "within_ratio_base": mb["within_ratio"],
            "agree_within": agree_w, "agree_all": agree_all,
            "rho_base": rho_b, "rho_prompt": rho_p, "gain": rho_p - rho_b,
        })
    return out


def ambistory():
    p = os.path.join(RES, "diag/ambistory_ft.json")
    dev = os.path.join(RES, "diag/ambistory_dev.jsonl")
    if not (os.path.exists(p) and os.path.exists(dev)):
        return []
    ft = json.load(open(p, encoding="utf-8"))
    gmap, pos = {}, {}
    for line in open(dev, encoding="utf-8"):
        r = json.loads(line)
        k = r["item"].split("|")[0]
        gmap[k] = r["group"]
        pos[k] = r["meta"]["pos"]
    out = []
    for code, name in [("N", "歧义词-N"), ("V", "歧义词-V")]:
        idx = [i for i, m in enumerate(ft["ids"]) if pos.get(m) == code]
        if len(idx) < 30:
            continue
        t = normalise([ft["pred"]["type"][i] for i in idx])
        c = normalise([ft["pred"]["ctx"][i] for i in idx])
        rows = [{"g": gmap[ft["ids"][i]], "id": ft["ids"][i],
                 "h": ft["human"][i], "b": t[k], "p": c[k]} for k, i in enumerate(idx)]
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r["g"]].append(r)
        groups = dict(groups)
        mb, mp, mh = eta2_of(groups, "b"), eta2_of(groups, "p"), eta2_of(groups, "h")
        cb, cp = center(groups, "b"), center(groups, "p")
        out.append({
            "dataset": "AmbiStory", "unit": name, "n": len(rows), "G": len(groups),
            "eta2_human": mh["eta2"], "eta2_pred": mp["eta2"], "eta2_base": mb["eta2"],
            "within_ratio_pred": mp["within_ratio"], "within_ratio_base": mb["within_ratio"],
            "agree_within": spearman([cb[id(r)] for r in rows], [cp[id(r)] for r in rows]),
            "agree_all": spearman([r["b"] for r in rows], [r["p"] for r in rows]),
            "rho_base": spearman([r["h"] for r in rows], [r["b"] for r in rows]),
            "rho_prompt": spearman([r["h"] for r in rows], [r["p"] for r in rows]),
            "gain": spearman([r["h"] for r in rows], [r["p"] for r in rows])
                    - spearman([r["h"] for r in rows], [r["b"] for r in rows]),
        })
    return out


def magpie():
    p = os.path.join(RES, "diag/magpie_probe.json")
    if not os.path.exists(p):
        return []
    mg = json.load(open(p, encoding="utf-8"))
    out = []
    for code, name in [("N", "习语-N"), ("V", "习语-V")]:
        idx = [i for i, c in enumerate(mg["cls"]) if c == code]
        if len(idx) < 60:
            continue
        t = normalise([mg["pred"]["type"][i] for i in idx])
        c = normalise([mg["pred"]["ctx"][i] for i in idx])
        rows = [{"g": mg["group"][i], "id": str(i), "h": mg["human"][i],
                 "b": t[k], "p": c[k]} for k, i in enumerate(idx)]
        groups = collections.defaultdict(list)
        for r in rows:
            groups[r["g"]].append(r)
        groups = dict(groups)
        mb, mp, mh = eta2_of(groups, "b"), eta2_of(groups, "p"), eta2_of(groups, "h")
        cb, cp = center(groups, "b"), center(groups, "p")
        out.append({
            "dataset": "MAGPIE", "unit": name, "n": len(rows), "G": len(groups),
            "eta2_human": mh["eta2"], "eta2_pred": mp["eta2"], "eta2_base": mb["eta2"],
            "within_ratio_pred": mp["within_ratio"], "within_ratio_base": mb["within_ratio"],
            "agree_within": spearman([cb[id(r)] for r in rows], [cp[id(r)] for r in rows]),
            "agree_all": spearman([r["b"] for r in rows], [r["p"] for r in rows]),
            "rho_base": spearman([r["h"] for r in rows], [r["b"] for r in rows]),
            "rho_prompt": spearman([r["h"] for r in rows], [r["p"] for r in rows]),
            "gain": spearman([r["h"] for r in rows], [r["p"] for r in rows])
                    - spearman([r["h"] for r in rows], [r["b"] for r in rows]),
        })
    return out


def main():
    rows = compartment() + magpie() + ambistory()
    if not rows:
        raise SystemExit("没有可用数据")
    hdr = ["dataset", "unit", "n", "G", "eta2_human",
           "within_ratio_pred", "agree_within", "agree_all", "gain"]
    print("%-12s %-12s %5s %4s %10s %16s %13s %10s %8s" % tuple(hdr))
    print("-" * 100)
    for r in rows:
        print("%-12s %-12s %5d %4d %10.4f %16.4f %13.4f %10.4f %8.4f"
              % (r["dataset"], r["unit"], r["n"], r["G"], r["eta2_human"],
                 r["within_ratio_pred"], r["agree_within"], r["agree_all"], r["gain"]))
    print()
    # 相关性：三个机器侧量与 gain
    for k in ["within_ratio_pred", "agree_within", "eta2_pred"]:
        a = [r[k] for r in rows]
        b = [r["gain"] for r in rows]
        c = [r["eta2_human"] for r in rows]
        print("%-20s 与 gain 的 Spearman %7.3f   与 eta2_human %7.3f   与 within_ratio_pred %7.3f"
              % (k, spearman(a, b), spearman(a, c),
                 spearman(a, [r["within_ratio_pred"] for r in rows])))
    out = os.path.join(RES, "diag/machine_side.json")
    json.dump(rows, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 %s" % out)


if __name__ == "__main__":
    main()
