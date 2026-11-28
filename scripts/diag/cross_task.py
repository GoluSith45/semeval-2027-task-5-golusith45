#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""跨数据集汇总：把各处的增益分解结果拉到同一张表上。

只做一件事——用同一套口径重算，避免「拿 A 的 η² 比 B 的相关系数」。

三张表共用四个量：
    eta2            组身份能解释的人工分方差比例（0-1）
    within_ratio    组内标准差 / 人工分总标准差（去掉量纲，可跨数据集比）
    rho_within      同一单位内部，模型能否排出句子顺序（去组均值后的 Spearman）
    gain            句级路 ρ 减词级路 ρ（只有给了两路预测的数据集才有）

用法：
    python scripts/diag/cross_task.py
"""
import collections
import csv
import io
import json
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gain_decomp import compute, group_rows  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results", "diag")


def load_tsv(path, key, val, tag):
    g = collections.defaultdict(list)
    with io.open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                g[r[key]].append(float(r[val]))
            except (ValueError, KeyError):
                pass
    rows = []
    for k, vs in g.items():
        for i, v in enumerate(vs):
            rows.append({"group": k, "item": "%s#%d" % (k, i), "human": v, "src": tag})
    return rows


def summarise(rows):
    r = compute(rows)
    return {
        "n_items": r["n_items"],
        "n_groups": r["n_groups"],
        "eta2": r["eta2"],
        "within_ratio": r["within_sd_mean"] / r["human_sd"] if r["human_sd"] else float("nan"),
        "human_sd": r["human_sd"],
    }


# 本届的组内 ρ 来自 scripts/sem/within_group.py（上下文偏移特征 vs 人工分，
# 双方各减组均值后的 Spearman）。这里不重算，只引用，复核命令见 README。
# 格式：列名 -> (rho_within, 区间下界, 区间上界)
COMPARTMENT_WITHIN = {
    "en-nn Mod": (-0.0231, -0.0957, 0.0528),
    "en-nn Head": (0.0412, -0.0456, 0.1247),
    "en-pv": (0.1994, 0.0606, 0.3327),
    "de-nn Mod": (-0.0190, -0.1021, 0.0613),
    "de-nn Head": (0.0179, -0.0808, 0.1146),
    "de-pv": (0.2129, 0.0688, 0.3612),
}


def main():
    lines = []
    table = []

    # ---- 1. 本届六列（人工分侧）----
    for tag, fn, key, val in [
        ("en-nn Mod", "en-nn-train-dev.tsv", "Compound", "ModAvg"),
        ("en-nn Head", "en-nn-train-dev.tsv", "Compound", "HeadAvg"),
        ("en-pv", "en-pv-train-dev.tsv", "ParticleVerb", "Avg"),
        ("de-nn Mod", "de-nn-train-dev.tsv", "Compound", "ModAvg"),
        ("de-nn Head", "de-nn-train-dev.tsv", "Compound", "HeadAvg"),
        ("de-pv", "de-pv-train-dev.tsv", "ParticleVerb", "Avg"),
    ]:
        rows = load_tsv(os.path.join(DATA, fn), key, val, tag)
        s = summarise(rows)
        w = COMPARTMENT_WITHIN.get(tag)
        s.update({"dataset": "ComPartMent", "unit": tag, "kind": "名词性" if "nn" in tag else "动词性",
                  "rho_within": w[0] if w else None, "gain": None,
                  "within_ci": "[%.4f, %.4f]" % (w[1], w[2]) if w else None})
        table.append(s)

    # ---- 2. AmbiStory（SemEval-2026 Task 5）----
    ft_path = os.path.join(RES, "ambistory_ft.json")
    if os.path.exists(ft_path):
        ft = json.load(io.open(ft_path, encoding="utf-8"))
        meta = {}
        for ln in io.open(os.path.join(RES, "ambistory_dev.jsonl"), encoding="utf-8"):
            r = json.loads(ln)
            meta[r["item"].split("|")[0]] = (r["group"], r["meta"]["pos"])
        CN = {"N": "名词性", "V": "动词性", "A": "形容词性", "R": "副词/小品词"}
        for pos in ["N", "V"]:
            idx = [i for i, m in enumerate(ft["ids"]) if meta.get(m, ("", ""))[1] == pos]
            if len(idx) < 30:
                continue
            rows = [{"group": meta[ft["ids"][i]][0], "item": ft["ids"][i],
                     "human": ft["human"][i], "pred": ft["pred"]["ctx"][i]} for i in idx]
            s = summarise(rows)
            c = compute(rows)
            rt = compute([dict(x, pred=ft["pred"]["type"][i])
                          for x, i in zip(rows, idx)])
            s.update({"dataset": "AmbiStory (SE2026-T5)", "unit": "歧义词-" + pos,
                      "kind": CN[pos], "rho_within": c["rho_within"],
                      "rho_all": c["rho_all"], "gain": c["rho_all"] - rt["rho_all"]})
            table.append(s)

    # ---- 3. MAGPIE ----
    mg_path = os.path.join(RES, "magpie_probe.json")
    if os.path.exists(mg_path):
        mg = json.load(io.open(mg_path, encoding="utf-8"))
        CN = {"N": "名词性", "V": "动词性", "P": "介词短语"}
        for cls in ["N", "V"]:
            idx = [i for i, c in enumerate(mg["cls"]) if c == cls]
            if len(idx) < 100:
                continue
            rows = [{"group": mg["group"][i], "item": str(i),
                     "human": mg["human"][i], "pred": mg["pred"]["ctx"][i]} for i in idx]
            s = summarise(rows)
            c = compute(rows)
            rt = compute([dict(x, pred=mg["pred"]["type"][i]) for x, i in zip(rows, idx)])
            s.update({"dataset": "MAGPIE", "unit": "习语-" + cls, "kind": CN[cls],
                      "rho_within": c["rho_within"], "rho_all": c["rho_all"],
                      "gain": c["rho_all"] - rt["rho_all"]})
            table.append(s)

    # ---- 输出 ----
    cols = ["dataset", "unit", "kind", "n_items", "n_groups", "eta2",
            "within_ratio", "rho_all", "rho_within", "within_ci", "gain"]

    def f(x, nd=4):
        if x is None:
            return "—"
        if isinstance(x, float):
            return ("%." + str(nd) + "f") % x
        return str(x)

    lines.append("| " + " | ".join(cols) + " |")
    lines.append("|" + "|".join(["---"] * len(cols)) + "|")
    for s in table:
        lines.append("| " + " | ".join(f(s.get(c)) for c in cols) + " |")

    txt = "\n".join(lines)
    print(txt)
    os.makedirs(RES, exist_ok=True)
    out = os.path.join(RES, "cross_task.md")
    with io.open(out, "w", encoding="utf-8") as fh:
        fh.write("# 跨数据集增益分解汇总\n\n")
        fh.write("eta2 = 组身份能解释的人工分方差比例；within_ratio = 组内标准差 / 人工分标准差；\n")
        fh.write("rho_within = 组内去均值后的 Spearman；gain = 句级路 ρ − 词级路 ρ。\n\n")
        fh.write(txt + "\n")
    print("\n写入 %s" % out)

    # 同时存一份 json 便于引用
    with io.open(os.path.join(RES, "cross_task.json"), "w", encoding="utf-8") as fh:
        json.dump(table, fh, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
