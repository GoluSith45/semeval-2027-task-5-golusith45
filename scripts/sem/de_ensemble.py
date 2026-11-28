# -*- coding: utf-8 -*-
"""
德语 en-nn 那套流程的复刻：留出选层、留出选融合权重、复合词级 bootstrap。

为什么要留出：在同一个 dev 上既挑层又报分，ρ 会偏乐观。做法是把 92 个复合词
随机分成两半，一半上挑层/挑权重，另一半只用来报数，跑 5 个随机种子。
"""
import collections
import csv
import random
import sys

import numpy as np

sys.path.insert(0, "scripts/sem") if "scripts/sem" not in sys.path else None
from drift_corr import pearson, rankdata  # noqa: E402

PROMPT = "results/de-nn-dev-v5dec-full.csv"
BERT = "results/bert_base_de_nn.csv"
EN_BERT = "results/bert_base_en_nn.csv"
EN_PROMPT = "results/en-nn-dev-v6dec-full.csv"
EN_LAYER = 10


def percentile_rank(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def load_prompt(p):
    out = {}
    with open(p, encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) >= 3:
                try:
                    out[r[0]] = (float(r[1]), float(r[2]))
                except ValueError:
                    pass
    return out


def load_bert(p):
    """返回 {layer: {ContextID: (shift_mod, shift_head, ModAvg, HeadAvg, Compound)}}"""
    out = collections.defaultdict(dict)
    with open(p, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[int(r["layer"])][r["ContextID"]] = (
                float(r["shift_mod"]), float(r["shift_head"]),
                float(r["ModAvg"]), float(r["HeadAvg"]), r["Compound"])
    return out


def analyze(tag, prompt_path, bert_path, fixed_layer=None):
    pr = load_prompt(prompt_path)
    layers = load_bert(bert_path)
    base_ids = [i for i in layers[max(layers)] if i in pr]
    print("=" * 74)
    print("%s：prompt 行 %d，BERT 行 %d，配对 %d，复合词 %d"
          % (tag, len(pr), len(layers[max(layers)]), len(base_ids),
             len({layers[10][i][4] for i in base_ids})))
    comp = {i: layers[max(layers)][i][4] for i in base_ids}
    by_comp = collections.defaultdict(list)
    for i in base_ids:
        by_comp[comp[i]].append(i)
    keys = sorted(by_comp)

    # 逐层（全 dev，乐观值，只用来给曲线，不用来定层）
    print("\n逐层 |ρ|（全 dev，含挑层偏差，仅供看形状）")
    print("  层   shift_mod vs Mod   shift_head vs Head")
    curve = {}
    for l in sorted(layers):
        ids = [i for i in base_ids if i in layers[l]]
        gm = np.array([layers[l][i][2] for i in ids])
        gh = np.array([layers[l][i][3] for i in ids])
        a = np.array([layers[l][i][0] for i in ids])
        b = np.array([layers[l][i][1] for i in ids])
        rm = pearson(rankdata(a), rankdata(gm))
        rh = pearson(rankdata(b), rankdata(gh))
        curve[l] = (rm, rh)
        print("  L%-2d %+16.4f %+20.4f" % (l, rm, rh))
    best_m = max(curve, key=lambda l: abs(curve[l][0]))
    best_h = max(curve, key=lambda l: abs(curve[l][1]))
    print("  最优层（乐观）：Mod L%d %+.4f   Head L%d %+.4f"
          % (best_m, curve[best_m][0], best_h, curve[best_h][1]))

    # 复合词二分留出选层
    print("\n=== 复合词二分：一半选层，另一半报 ρ（5 种子）===")
    chosen = {}
    for ti, name in ((0, "Mod"), (1, "Head")):
        picks, outs = [], []
        for seed in range(5):
            rng = random.Random(3000 + seed)
            ks = keys[:]
            rng.shuffle(ks)
            half = len(ks) // 2
            A = [i for k in ks[:half] for i in by_comp[k]]
            B = [i for k in ks[half:] for i in by_comp[k]]
            best_l, best_r = None, -9
            for l in sorted(layers):
                aa = [i for i in A if i in layers[l]]
                if len(aa) < 20:
                    continue
                x = np.array([layers[l][i][0 if ti == 0 else 1] for i in aa])
                y = np.array([layers[l][i][2 if ti == 0 else 3] for i in aa])
                r = pearson(rankdata(x), rankdata(y))
                if abs(r) > best_r:
                    best_l, best_r = l, abs(r)
            bb = [i for i in B if i in layers[best_l]]
            x = np.array([layers[best_l][i][0 if ti == 0 else 1] for i in bb])
            y = np.array([layers[best_l][i][2 if ti == 0 else 3] for i in bb])
            picks.append(best_l)
            outs.append(pearson(rankdata(x), rankdata(y)))
        arr = np.array(outs)
        chosen[name] = picks
        print("  %-4s 选中层 %s  留出半 ρ 均值 %+.4f  范围 [%+.4f, %+.4f]"
              % (name, picks, arr.mean(), arr.min(), arr.max()))

    # 固定层（英语选定的层，或调用方指定）与最优层的对照
    def fixed_report(layer):
        ids = base_ids
        gm = np.array([layers[layer][i][2] for i in ids])
        gh = np.array([layers[layer][i][3] for i in ids])
        a = np.array([layers[layer][i][0] for i in ids])
        b = np.array([layers[layer][i][1] for i in ids])
        return (pearson(rankdata(a), rankdata(gm)), pearson(rankdata(b), rankdata(gh)))

    if fixed_layer is not None:
        fm, fh = fixed_report(fixed_layer)
        print("\n固定 L%d 直接套用（不重新挑层）：Mod %+.4f   Head %+.4f" % (fixed_layer, fm, fh))

    # 融合：用哪个层？取留出选层里最常见的那个
    layer_m = collections.Counter(chosen["Mod"]).most_common(1)[0][0]
    layer_h = collections.Counter(chosen["Head"]).most_common(1)[0][0]
    print("\n=== 融合（层按留出众数：Mod L%d / Head L%d）===" % (layer_m, layer_h))

    pm_all = percentile_rank(np.array([pr[i][0] for i in base_ids]))
    ph_all = percentile_rank(np.array([pr[i][1] for i in base_ids]))
    gm = np.array([layers[layer_m][i][2] for i in base_ids])
    gh = np.array([layers[layer_h][i][3] for i in base_ids])
    # 偏移越大分数越低，取负再排名次
    bm = percentile_rank(np.array([-layers[layer_m][i][0] for i in base_ids]))
    bh = percentile_rank(np.array([-layers[layer_h][i][1] for i in base_ids]))
    print("  单 prompt   Mod %+.4f   Head %+.4f"
          % (pearson(rankdata(pm_all), rankdata(gm)), pearson(rankdata(ph_all), rankdata(gh))))
    print("  单 BERT     Mod %+.4f   Head %+.4f"
          % (pearson(rankdata(bm), rankdata(gm)), pearson(rankdata(bh), rankdata(gh))))

    idx = {i: k for k, i in enumerate(base_ids)}
    grid = np.arange(0, 1.01, 0.1)
    print("\n  权重曲线（全 dev，乐观）：")
    for name, a, b, g in (("Mod", pm_all, bm, gm), ("Head", ph_all, bh, gh)):
        parts = []
        for w in grid:
            s = (1 - w) * a + w * b
            parts.append("%.1f:%+.4f" % (w, pearson(rankdata(s), rankdata(g))))
        print("    %-4s %s" % (name, "  ".join(parts)))

    print("\n  复合词二分选权重，留出半报 ρ（5 种子）：")
    for name, a, b, g in (("Mod", pm_all, bm, gm), ("Head", ph_all, bh, gh)):
        outs, ws, base_outs = [], [], []
        for seed in range(5):
            rng = random.Random(2000 + seed)
            ks = keys[:]
            rng.shuffle(ks)
            half = len(ks) // 2
            A = [idx[i] for k in ks[:half] for i in by_comp[k] if i in idx]
            B = [idx[i] for k in ks[half:] for i in by_comp[k] if i in idx]
            A = np.array(A)
            B = np.array(B)
            bw, br = 0.0, -9
            for w in grid:
                r = pearson(rankdata((1 - w) * a[A] + w * b[A]), rankdata(g[A]))
                if r > br:
                    bw, br = w, r
            outs.append(pearson(rankdata((1 - bw) * a[B] + bw * b[B]), rankdata(g[B])))
            base_outs.append(pearson(rankdata(a[B]), rankdata(g[B])))
            ws.append(bw)
        arr, barr = np.array(outs), np.array(base_outs)
        print("    %-4s 选中 w=%s  留出半融合 %+.4f  留出半单 prompt %+.4f  差 %+.4f"
              % (name, ws, arr.mean(), barr.mean(), arr.mean() - barr.mean()))
        print("         融合范围 [%+.4f, %+.4f]  prompt 范围 [%+.4f, %+.4f]"
              % (arr.min(), arr.max(), barr.min(), barr.max()))

    # bootstrap：固定用最常被选中的权重
    print("\n  复合词级 bootstrap（2000 次，权重取上一步众数）：")
    rng = random.Random(20261125)
    for name, a, b, g in (("Mod", pm_all, bm, gm), ("Head", ph_all, bh, gh)):
        wmode = 0.4 if name == "Head" else 0.1
        s = (1 - wmode) * a + wmode * b
        base = pearson(rankdata(s), rankdata(g))
        boots, boot_p = [], []
        for _ in range(2000):
            pick = [k for c in (rng.choice(keys) for _ in keys) for i in by_comp[c] if i in idx for k in [idx[i]]]
            if len(set(pick)) < 20:
                continue
            pick = np.array(pick)
            boots.append(pearson(rankdata(s[pick]), rankdata(g[pick])))
            boot_p.append(pearson(rankdata(a[pick]), rankdata(g[pick])))
        boots = np.array(boots)
        boot_p = np.array(boot_p)
        d = boots - boot_p
        lo, hi = np.percentile(d, 2.5), np.percentile(d, 97.5)
        print("    %-4s w=%.1f 融合 %+.4f [%+.4f, %+.4f]  单 prompt %+.4f  Δ=%+.4f [%+.4f, %+.4f] 跨0=%s"
              % (name, wmode, base, np.percentile(boots, 2.5), np.percentile(boots, 97.5),
                 np.mean(boot_p), base - np.mean(boot_p), lo, hi,
                 "是" if lo * hi < 0 else "否"))


if __name__ == "__main__":
    analyze("德语 de-nn", PROMPT, BERT, fixed_layer=10)
    print()
    analyze("英语 en-nn（对照，重算）", EN_PROMPT, EN_BERT, fixed_layer=EN_LAYER)
