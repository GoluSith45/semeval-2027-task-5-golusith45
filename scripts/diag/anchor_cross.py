# -*- coding: utf-8 -*-
"""在 MAGPIE 与 AmbiStory 上复算「词级锚定」，检验它是否跨数据集成立。

协议与本届完全一致：按组二分留出，A 半选 alpha（使 rho 最大），B 半报 rho。
重复 9 次不同切分。若规律成立，应看到：
  eta2 高 -> alpha 大、增益为正；eta2 低 -> alpha 接近 0、增益为零。

用法：
    python scripts/diag/anchor_cross.py
"""
import collections
import json
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
from gain_decomp import spearman, mean  # noqa: E402

RES = os.path.join(ROOT, "results", "diag")
ALPHAS = [i / 10.0 for i in range(11)]


def eta2(groups, values):
    by = collections.defaultdict(list)
    for g, v in zip(groups, values):
        by[g].append(v)
    by = {k: v for k, v in by.items() if len(v) >= 2}
    allv = [x for v in by.values() for x in v]
    gm = mean(allv)
    sst = sum((x - gm) ** 2 for x in allv)
    ssb = sum(len(v) * (mean(v) - gm) ** 2 for v in by.values())
    return ssb / sst if sst else 0.0, len(by)


def run(name, groups, human, pred, reps=9, seed=7):
    alpha, ngrp = eta2(groups, human)
    idx_by_g = collections.defaultdict(list)
    for i, g in enumerate(groups):
        idx_by_g[g].append(i)
    gs = [g for g, v in idx_by_g.items() if len(v) >= 2]
    base = spearman(human, pred)

    rnd = random.Random(seed)
    gains, picks = [], []
    for _ in range(reps):
        order = gs[:]
        rnd.shuffle(order)
        half = len(order) // 2
        A, B = set(order[:half]), set(order[half:])
        ia = [i for g in A for i in idx_by_g[g]]
        ib = [i for g in B for i in idx_by_g[g]]

        mu = {g: mean([pred[i] for i in idx_by_g[g]]) for g in gs}
        best = (-9, 0.0)
        for a in ALPHAS:
            s = [a * mu[groups[i]] + (1 - a) * pred[i] for i in ia]
            v = spearman([human[i] for i in ia], s)
            if v > best[0]:
                best = (v, a)
        a = best[1]
        s_b = [a * mu[groups[i]] + (1 - a) * pred[i] for i in ib]
        p_b = [pred[i] for i in ib]
        h_b = [human[i] for i in ib]
        gains.append(spearman(h_b, s_b) - spearman(h_b, p_b))
        picks.append(a)

    wins = sum(1 for d in gains if d > 0)
    picks_sorted = sorted(picks)
    print("%-22s eta2 %.3f  组 %3d  全量rho %.4f | alpha中位 %.2f  留出增益 %+.4f  %d/%d 次为正"
          % (name, alpha, ngrp, base, picks_sorted[len(picks) // 2], mean(gains), wins, reps))
    return {"name": name, "eta2": alpha, "groups": ngrp, "rho": base,
            "alpha_med": picks_sorted[len(picks) // 2], "gain": mean(gains),
            "win": wins, "reps": reps}


def load_magpie():
    p = json.load(open(os.path.join(RES, "magpie_probe.json"), encoding="utf-8"))
    out = []
    for cls in ["N", "V", "P", None]:
        idx = [i for i, c in enumerate(p["cls"]) if cls is None or c == cls]
        if len(idx) < 200:
            continue
        g = [p["group"][i] for i in idx]
        h = [p["human"][i] for i in idx]
        pr = [p["pred"]["ctx"][i] for i in idx]
        out.append((("MAGPIE " + {None: "全体", "N": "名词性", "V": "动词性", "P": "介词短语"}[cls]),
                    g, h, pr))
    return out


def load_ambistory():
    p = json.load(open(os.path.join(RES, "ambistory_ft.json"), encoding="utf-8"))
    gmap, pos = {}, {}
    for line in open(os.path.join(RES, "ambistory_dev.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        k = r["item"].split("|")[0]
        gmap[k] = r["group"]
        pos[k] = r["meta"]["pos"]
    out = []
    for cls in ["N", "V", None]:
        idx = [i for i, m in enumerate(p["ids"]) if cls is None or pos.get(m) == cls]
        if len(idx) < 100:
            continue
        g = [gmap[p["ids"][i]] for i in idx]
        h = [p["human"][i] for i in idx]
        pr = [p["pred"]["ctx"][i] for i in idx]
        out.append((("AmbiStory " + {None: "全体", "N": "名词性", "V": "动词性"}[cls]),
                    g, h, pr))
    return out


if __name__ == "__main__":
    print("同协议：组二分留出选 alpha，另一半报 rho，重复 9 次\n")
    rows = []
    for item in load_magpie() + load_ambistory():
        rows.append(run(*item))
    json.dump(rows, open(os.path.join(RES, "anchor_cross.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    print("\n已存 results/diag/anchor_cross.json")
