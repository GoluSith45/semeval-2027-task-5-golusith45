# -*- coding: utf-8 -*-
"""看小数版全量跑到哪、当前 ρ、以及义项数与漂移的对照。"""
import csv
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "scripts", "sem"))
from drift_corr import rankdata, pearson  # noqa: E402


def main():
    gold = {}
    with open(os.path.join(ROOT, "data", "en-nn-train-dev.tsv"),
              encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            gold[r["ContextID"]] = (float(r["ModAvg"]), float(r["HeadAvg"]))
    print("dev 总行数 %d" % len(gold))

    p = os.path.join(ROOT, "results", "en-nn-dev-v6dec-full.csv")
    ids, pm, ph = [], [], []
    with open(p, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) < 3 or r[0] not in gold:
                continue
            try:
                a, b = float(r[1]), float(r[2])
            except ValueError:
                continue
            ids.append(r[0])
            pm.append(a)
            ph.append(b)
    n = len(ids)
    print("已跑 %d 行（%.1f%% 于 %d）" % (n, 100.0 * n / len(gold), len(gold)))
    gm = np.array([gold[i][0] for i in ids])
    gh = np.array([gold[i][1] for i in ids])
    pm = np.array(pm)
    ph = np.array(ph)
    print("当前 Mod ρ=%.4f  Head ρ=%.4f" % (
        pearson(rankdata(pm), rankdata(gm)), pearson(rankdata(ph), rankdata(gh))))
    print("预测取值种类 Mod=%d Head=%d" % (len(set(pm.tolist())), len(set(ph.tolist()))))
    print("预测均值/金标均值：Mod %.2f/%.2f，Head %.2f/%.2f" % (
        pm.mean(), gm.mean(), ph.mean(), gh.mean()))

    # 义项数 vs 漂移：挑几个词看
    lex = {}
    for q in os.listdir(os.path.join(ROOT, "data", "etym", "kaikki")):
        if not q.endswith(".jsonl"):
            continue
        stem = q[:-6].replace("_", " ").lower()
        c = 0
        for line in open(os.path.join(ROOT, "data", "etym", "kaikki", q), encoding="utf-8"):
            line = line.strip()
            if line:
                try:
                    c += len((__import__("json").loads(line).get("senses") or []))
                except ValueError:
                    pass
        lex[stem] = c

    print("\n词 / 义项数 / 漂移 / 该词作 Mod 时的均分")
    dr = {}
    with open(os.path.join(ROOT, "results", "sem_drift_en_1900_2000.csv"), encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["role"] == "Mod":
                dr[r["word"].lower()] = (float(r["drift"]), float(r["gold_mean"]))
    for w in ("art", "head", "hand", "door", "back", "web", "telegraph", "fan", "consumer", "fraud"):
        s = lex.get(w, 0)
        d = dr.get(w)
        if d:
            print("  %-10s %4d   %.3f   %.2f" % (w, s, d[0], d[1]))
        else:
            print("  %-10s %4d   （未作 Mod 或不在漂移表）" % (w, s))


if __name__ == "__main__":
    main()
