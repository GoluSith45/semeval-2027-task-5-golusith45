# -*- coding: utf-8 -*-
"""义项数 × 漂移 四格：看两个变量是各自起作用，还是只在某一格里起作用。

这是「义项数随时间怎么展开」这个提法能用现有数据做的最低成本检验：
如果两个变量各自独立地压低分数，四格应该呈阶梯；
如果只有一格特别低，说明是交互，需要另找解释。
"""
import csv
import json
import os
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def senses():
    out = {}
    d = os.path.join(ROOT, "data", "etym", "kaikki")
    for q in os.listdir(d):
        if not q.endswith(".jsonl"):
            continue
        stem = q[:-6].replace("_", " ").lower()
        c = 0
        for line in open(os.path.join(d, q), encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                c += len((json.loads(line).get("senses") or []))
            except ValueError:
                pass
        if c:
            out[stem] = c
    return out


def main():
    lex = senses()
    rows = []
    with open(os.path.join(ROOT, "results", "sem_drift_en_1900_2000.csv"),
              encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["role"] not in ("Mod", "Head") or int(r["n_rows"]) <= 0:
                continue
            k = r["word"].strip().lower()
            if k not in lex:
                continue
            rows.append((r["role"], lex[k], float(r["drift"]), float(r["gold_mean"]), int(r["n_rows"])))

    for role in ("Mod", "Head"):
        sub = [x for x in rows if x[0] == role]
        s = np.array([x[1] for x in sub], dtype=float)
        d = np.array([x[2] for x in sub])
        g = np.array([x[3] for x in sub])
        w = np.array([x[4] for x in sub], dtype=float)
        ms, md = np.median(s), np.median(d)
        print("\n== en-nn %s（n=%d）义项中位 %.0f，漂移中位 %.3f" % (role, len(sub), ms, md))
        print("  分格              词数  词数占比  金标准均分（按行加权）")
        cells = {}
        for hi_s in (False, True):
            for hi_d in (False, True):
                m = ((s > ms) == hi_s) & ((d > md) == hi_d)
                if m.sum() == 0:
                    continue
                gw = float((g[m] * w[m]).sum() / w[m].sum())
                name = "%s义项 %s漂移" % ("多" if hi_s else "少", "大" if hi_d else "小")
                cells[(hi_s, hi_d)] = gw
                print("  %-16s %4d  %5.0f%%  %.3f" % (name, m.sum(), 100.0 * m.sum() / len(sub), gw))
        # 主效应与交互（简单差值，不做检验）
        if len(cells) == 4:
            eff_s = (cells[(True, True)] + cells[(True, False)]) / 2 - (cells[(False, True)] + cells[(False, False)]) / 2
            eff_d = (cells[(True, True)] + cells[(False, True)]) / 2 - (cells[(True, False)] + cells[(False, False)]) / 2
            inter = (cells[(True, True)] - cells[(True, False)]) - (cells[(False, True)] - cells[(False, False)])
            print("  义项多的主效应 %+.3f 分；漂移大的主效应 %+.3f 分；交互 %+.3f 分" % (eff_s, eff_d, inter))


if __name__ == "__main__":
    main()
