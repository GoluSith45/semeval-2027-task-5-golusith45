# -*- coding: utf-8 -*-
"""
把 BERT 的 shift 特征与 prompt 预测做名次平均融合。
融合权重在复合词二分的一半上选，另一半报数，避免「在 dev 上挑权重」的乐观偏差。
"""
import collections
import csv
import random
import sys

import numpy as np

sys.path.insert(0, "scripts/sem") if "scripts/sem" not in sys.path else None
from drift_corr import pearson, rankdata  # noqa: E402

PROMPT = "results/en-nn-dev-v6dec-full.csv"
BERT = "results/bert_base_en_nn.csv"
LAYER = 10


def percentile_rank(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def load_prompt(p):
    out = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f); next(rd)
        for r in rd:
            if len(r) >= 3:
                try:
                    out[r[0]] = (float(r[1]), float(r[2]))
                except ValueError:
                    pass
    return out


def load_bert(p, layer):
    out = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) != layer:
                continue
            out[r["ContextID"]] = (float(r["shift_mod"]), float(r["shift_head"]),
                                   float(r["ModAvg"]), float(r["HeadAvg"]), r["Compound"])
    return out


def main():
    pr = load_prompt(PROMPT)
    be = load_bert(BERT, LAYER)
    ids = [i for i in be if i in pr]
    print("配对行 %d" % len(ids))
    comp = {i: be[i][4] for i in ids}
    gold_m = np.array([be[i][2] for i in ids])
    gold_h = np.array([be[i][3] for i in ids])
    pm = percentile_rank(np.array([pr[i][0] for i in ids]))
    ph = percentile_rank(np.array([pr[i][1] for i in ids]))
    # 语义偏移越大 -> 组合性越低，取负号后与分数同向
    bm = percentile_rank(np.array([-be[i][0] for i in ids]))
    bh = percentile_rank(np.array([-be[i][1] for i in ids]))

    print("\n=== 单特征 ρ ===")
    for name, v, g in (("prompt Mod", pm, gold_m), ("bert Mod", bm, gold_m),
                       ("prompt Head", ph, gold_h), ("bert Head", bh, gold_h)):
        print("  %-11s %+.4f" % (name, pearson(rankdata(v), rankdata(g))))

    by_comp = collections.defaultdict(list)
    for k, i in enumerate(ids):
        by_comp[comp[i]].append(k)
    keys = sorted(by_comp)
    grid = np.arange(0, 1.01, 0.1)

    print("\n=== 全 dev 权重曲线（乐观）===")
    for name, a, b, g in (("Mod", pm, bm, gold_m), ("Head", ph, bh, gold_h)):
        line = []
        for w in grid:
            s = (1 - w) * a + w * b
            line.append("%.1f:%+.4f" % (w, pearson(rankdata(s), rankdata(g))))
        print("  %-4s %s" % (name, "  ".join(line)))

    print("\n=== 复合词二分：一半选权重，另一半报 ρ（5 种子）===")
    for name, a, b, g in (("Mod", pm, bm, gold_m), ("Head", ph, bh, gold_h)):
        test_rows, best_ws, base_rows = [], [], []
        for seed in range(5):
            rng = random.Random(2000 + seed)
            ks = keys[:]; rng.shuffle(ks)
            half = len(ks) // 2
            A = [i for k in ks[:half] for i in by_comp[k]]
            B = [i for k in ks[half:] for i in by_comp[k]]
            best_w, best_r = 0.0, -9
            for w in grid:
                s = (1 - w) * a[A] + w * b[A]
                r = pearson(rankdata(s), rankdata(g[A]))
                if r > best_r:
                    best_w, best_r = w, r
            sB = (1 - best_w) * a[B] + best_w * b[B]
            test_rows.append(pearson(rankdata(sB), rankdata(g[B])))
            base_rows.append(pearson(rankdata(a[B]), rankdata(g[B])))
            best_ws.append(best_w)
        arr, barr = np.array(test_rows), np.array(base_rows)
        base_only = pearson(rankdata(a), rankdata(g))
        print("  %-4s 选中的 w=%s  留出半融合 %+.4f [%+.4f, %+.4f]  留出半单 prompt %+.4f [%+.4f, %+.4f]  差 %+.4f（全 dev prompt %+.4f）"
              % (name, best_ws, arr.mean(), arr.min(), arr.max(),
                 barr.mean(), barr.min(), barr.max(), arr.mean() - barr.mean(), base_only))

    # 固定 w=0.3 的稳健性 + 复合词级 bootstrap
    print("\n=== 固定 w=0.3 的全 dev ρ 与复合词级 bootstrap（2000 次）===")
    rng = random.Random(20261125)
    for name, a, b, g in (("Mod", pm, bm, gold_m), ("Head", ph, bh, gold_h)):
        s = 0.7 * a + 0.3 * b
        base = pearson(rankdata(s), rankdata(g))
        boot, boot_base = [], []
        for _ in range(2000):
            pick = [i for k in (rng.choice(keys) for _ in keys) for i in by_comp[k]]
            if len(set(pick)) < 20:
                continue
            boot.append(pearson(rankdata(s[pick]), rankdata(g[pick])))
            boot_base.append(pearson(rankdata(a[pick]), rankdata(g[pick])))
        boot = np.array(boot); boot_base = np.array(boot_base)
        d = boot - boot_base
        print("  %-4s 融合 %+.4f [%+.4f, %+.4f]   单 prompt %+.4f   Δ=%+.4f [%+.4f, %+.4f] 跨0=%s"
              % (name, base, np.percentile(boot, 2.5), np.percentile(boot, 97.5),
                 np.mean(boot_base), base - np.mean(boot_base),
                 np.percentile(d, 2.5), np.percentile(d, 97.5),
                 "是" if np.percentile(d, 2.5) * np.percentile(d, 97.5) < 0 else "否"))


if __name__ == "__main__":
    main()
