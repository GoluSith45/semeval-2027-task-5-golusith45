# -*- coding: utf-8 -*-
"""人类天花板：人工分本身有多可靠，系统的 rho 最多能到多少。

思路
----
每句的人工分是 10 位标注者的平均。这个平均值本身带测量误差：
    观测分 = 真值 + 误差，误差方差 = Std² / 10
于是
    真值方差 = var(观测分) − mean(Std²) / 10
    可靠性   = 真值方差 / var(观测分)
任何预测与观测分的相关，其上限是 sqrt(可靠性)。

这个上限回答的是「评审觉得不知道你 relative 什么水平」——不是与别人比，
而是与这批标注本身能提供的最大信息量比。

用法：
    python scripts/diag/human_ceiling.py
"""
import csv
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")

CASES = [
    ("en-nn Mod", "en-nn", "ModAvg", "ModStd"),
    ("en-nn Head", "en-nn", "HeadAvg", "HeadStd"),
    ("en-pv", "en-pv", "Avg", "Std"),
    ("de-nn Mod", "de-nn", "ModAvg", "ModStd"),
    ("de-nn Head", "de-nn", "HeadAvg", "HeadStd"),
    ("de-pv", "de-pv", "Avg", "Std"),
]
K = 10  # 标注者人数


def var(xs):
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def main():
    out = []
    print("%-12s %5s %8s %10s %10s %9s %9s"
          % ("单元", "句", "var(观测)", "误差方差", "真值方差", "可靠性", "rho 上限"))
    print("-" * 78)
    for label, tag, gcol, scol in CASES:
        obs, err = [], []
        with open(os.path.join(DATA, "%s-train-dev.tsv" % tag), encoding="utf-8-sig",
                  newline="") as f:
            for r in csv.DictReader(f, delimiter="\t"):
                try:
                    obs.append(float(r[gcol]))
                    err.append(float(r[scol]) ** 2 / K)
                except (ValueError, KeyError):
                    continue
        v_obs = var(obs)
        v_err = sum(err) / len(err)
        v_true = max(0.0, v_obs - v_err)
        rel = v_true / v_obs if v_obs else float("nan")
        cap = math.sqrt(rel) if rel == rel else float("nan")
        out.append(dict(unit=label, n=len(obs), var_obs=v_obs, var_err=v_err,
                        var_true=v_true, reliability=rel, rho_cap=cap))
        print("%-12s %5d %8.4f %10.4f %10.4f %9.4f %9.4f"
              % (label, len(obs), v_obs, v_err, v_true, rel, cap))

    print()
    print("对照：系统最终 rho 占上限的比例")
    uni = {x["unit"]: x for x in json.load(
        open(os.path.join(ROOT, "results/diag/unified.json"), encoding="utf-8"))}
    for x in out:
        r = uni[x["unit"]]["rho_final"]
        x["rho_final"] = r
        x["share"] = r / x["rho_cap"]
        print("  %-12s %.4f / %.4f = %.1f%%" % (x["unit"], r, x["rho_cap"], 100 * r / x["rho_cap"]))

    json.dump(out, open(os.path.join(ROOT, "results/diag/human_ceiling.json"), "w",
                        encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/human_ceiling.json")


if __name__ == "__main__":
    main()
