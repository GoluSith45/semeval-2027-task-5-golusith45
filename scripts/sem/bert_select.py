# -*- coding: utf-8 -*-
"""
在 dev 上做「选层」这种操作会让 ρ 偏乐观。这里用复合词二分：一半选配置，另一半报数。
对 Mod / Head 两个目标各自独立选，重复 5 个随机种子，报留出半的平均 ρ。
"""
import csv
import random
import sys

import numpy as np

sys.path.insert(0, "scripts/sem") if "scripts/sem" not in sys.path else None
from drift_corr import pearson, rankdata  # noqa: E402

FILES = {
    "distil": "results/bert_distil_en_nn.csv",
    "bert": "results/bert_base_en_nn.csv",
}
METRICS = ["shift_mod", "shift_head", "cos_ph_mod", "cos_ph_head",
           "cos_sent_mod", "cos_sent_head", "cos_mod_head"]


def load(path):
    """返回 {(model,layer,metric): {ContextID: value}}，以及 gold 与 compound 映射"""
    out, gold, comp = {}, {}, {}
    tag = path.split("/")[-1].replace("bert_", "").replace("_en_nn.csv", "")
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            l = int(r["layer"])
            cid = r["ContextID"]
            gold[cid] = (float(r["ModAvg"]), float(r["HeadAvg"]))
            comp[cid] = r["Compound"]
            for m in METRICS:
                out.setdefault((tag, l, m), {})[cid] = float(r[m])
    return out, gold, comp


def main():
    allv, gold, comp = {}, {}, {}
    for tag, p in FILES.items():
        v, g, c = load(p)
        allv.update(v); gold.update(g); comp.update(c)
    ids = sorted(gold)
    by_comp = {}
    for i in ids:
        by_comp.setdefault(comp[i], []).append(i)
    keys = sorted(by_comp)
    print("配置数 %d，行数 %d，复合词 %d" % (len(allv), len(ids), len(keys)))

    def rho(conf, sub, ti):
        v = allv[conf]
        x = np.array([v[i] for i in sub])
        y = np.array([gold[i][ti] for i in sub])
        return pearson(rankdata(x), rankdata(y))

    # 全 dev 上逐配置（乐观值，仅作参考）
    print("\n=== 全 dev 上每个配置的 |ρ| 前 4（乐观，含选择偏差）===")
    for ti, name in ((0, "Mod"), (1, "Head")):
        scored = sorted(((abs(rho(c, ids, ti)), rho(c, ids, ti), c) for c in allv), reverse=True)
        for a, s, c in scored[:4]:
            print("  %-4s %-22s layer=%-2d %-14s ρ=%+.4f" % (name, c[0], c[1], c[2], s))

    # 复合词二分留出
    print("\n=== 复合词二分：一半选配置，另一半报 ρ（5 个种子）===")
    for ti, name in ((0, "Mod"), (1, "Head")):
        rows = []
        for seed in range(5):
            rng = random.Random(1000 + seed)
            ks = keys[:]; rng.shuffle(ks)
            half = len(ks) // 2
            A = [i for k in ks[:half] for i in by_comp[k]]
            B = [i for k in ks[half:] for i in by_comp[k]]
            best = max(allv, key=lambda c: abs(rho(c, A, ti)))
            rows.append((abs(rho(best, A, ti)), rho(best, B, ti), best))
        arr = np.array([r[1] for r in rows])
        print("  %-4s 留出半 ρ 均值 %+.4f  范围 [%+.4f, %+.4f]   （选中的配置示例：%s/%d/%s）"
              % (name, arr.mean(), arr.min(), arr.max(),
                 rows[0][2][0], rows[0][2][1], rows[0][2][2]))

    # 单配置稳定性：fix (bert, layer, metric) 在两个半上的差值
    print("\n=== 前 3 配置在两个半上的稳定性（bert 最后一层 + 中间层）===")
    for name, ti in (("Mod", 0), ("Head", 1)):
        scored = sorted(((abs(rho(c, ids, ti)), c) for c in allv), reverse=True)[:3]
        for a, c in scored:
            rng = random.Random(1000)
            ks = keys[:]; rng.shuffle(ks)
            half = len(ks) // 2
            A = [i for k in ks[:half] for i in by_comp[k]]
            B = [i for k in ks[half:] for i in by_comp[k]]
            print("  %-4s %-4s L%-2d %-14s 半A %+.4f  半B %+.4f"
                  % (name, c[0], c[1], c[2], rho(c, A, ti), rho(c, B, ti)))


if __name__ == "__main__":
    main()
