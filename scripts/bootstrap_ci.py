# -*- coding: utf-8 -*-
r"""
bootstrap_ci.py —— 给 Spearman ρ 算 95% 置信区间。

【为什么需要它】
dev 只有 728 句、89 个目标词。这个量级下 ρ 本身带明显随机波动，
两次实验的 ρ 差 0.02 时，你无法凭肉眼看出来是真提升还是噪声。
这个脚本回答：如果换一批同分布的目标词，ρ 会落在什么范围里。

【重采样单位是目标词，不是句子】
同一个 compound 的几句话分数高度相关（同一标注者看同一批部件）。
按句子重采样会把这种相关性当独立信息，算出的区间偏窄、显得过分自信。
正确做法是整块重采：抽到一个目标词，就把它名下所有句子一起带进来。
这个做法在统计上叫 cluster bootstrap（按簇重采样）。

【用法】
    python scripts\bootstrap_ci.py --pred results\en-nn-dev-v4.csv --gold data\en-nn-train-dev.tsv
    python scripts\bootstrap_ci.py --pred A.csv --pred2 B.csv --gold data\en-nn-train-dev.tsv

给两个预测文件时，额外报告两者的 ρ 差的置信区间，用来判断“提升是否显著”。
"""

import os
import sys
import csv
import random
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as S


def load_pairs(gold_path, pred_path):
    """返回 [(target, gold, pred), ...]，只保留有预测的行。"""
    header, rows = S.read_tsv(gold_path)
    cols = [c.strip() for c in header]
    pred = S.read_pred(pred_path)
    is_nn = ("Compound" in cols) and ("ModAvg" in cols)

    id_i = cols.index("ContextID")
    if is_nn:
        g_i, t_i = cols.index("ModAvg"), cols.index("Compound")
    else:
        g_i, t_i = cols.index("Avg"), cols.index("ParticleVerb")

    out = []
    for r in rows:
        cid = r[id_i]
        if cid not in pred:
            continue
        s, _h = pred[cid]
        if s is None:
            continue
        out.append((r[t_i], float(r[g_i]), s))
    return out, is_nn


def rho_of(triples):
    gold = [t[1] for t in triples]
    pred = [t[2] for t in triples]
    r, _n = S.spearman(pred, gold)
    return r


def cluster_bootstrap(triples, n_boot=1000, seed=20261124):
    by_target = defaultdict(list)
    for t in triples:
        by_target[t[0]].append(t)
    keys = list(by_target)
    rng = random.Random(seed)
    vals = []
    for _ in range(n_boot):
        sample = []
        for _k in keys:
            sample.extend(by_target[rng.choice(keys)])
        vals.append(rho_of(sample))
    vals.sort()
    lo = vals[int(0.025 * len(vals))]
    hi = vals[int(0.975 * len(vals)) - 1]
    return vals, lo, hi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="预测 csv")
    ap.add_argument("--pred2", default="", help="第二个预测 csv，用于比较两个方案")
    ap.add_argument("--gold", required=True, help="金标准 tsv")
    ap.add_argument("--n_boot", type=int, default=1000)
    args = ap.parse_args()

    tri, is_nn = load_pairs(args.gold, args.pred)
    if len(tri) < 30:
        print("[警告] 参与计算的样本只有 %d 条，置信区间会非常宽，仅供参考。" % len(tri))
    n_target = len(set(t[0] for t in tri))

    print("\n=== %s ===" % os.path.basename(args.pred))
    print("样本 %d 句 / %d 个目标词" % (len(tri), n_target))
    r0 = rho_of(tri)
    vals, lo, hi = cluster_bootstrap(tri, args.n_boot)
    print("rho = %+.4f   95%% 置信区间 [%+.4f, %+.4f]   区间宽度 %.4f"
          % (r0, lo, hi, hi - lo))
    print("读法：真实水平大概率落在这个区间里。区间跨过 0 表示“无法排除纯噪声”。")

    if args.pred2:
        tri2, _ = load_pairs(args.gold, args.pred2)
        common = set(t[0] for t in tri) & set(t[0] for t in tri2)
        tri_a = [t for t in tri if t[0] in common]
        tri_b = [t for t in tri2 if t[0] in common]
        r1 = rho_of(tri_b)
        print("\n=== 对比：%s ===" % os.path.basename(args.pred2))
        print("共同目标词 %d 个，rho = %+.4f" % (len(common), r1))
        print("差值 Δ = %+.4f（后者减小者）" % (r1 - rho_of(tri_a)))

        # 配对重采样：每次抽同一批目标词，两边都算，得到 Δ 的分布
        by_a, by_b = defaultdict(list), defaultdict(list)
        for t in tri_a:
            by_a[t[0]].append(t)
        for t in tri_b:
            by_b[t[0]].append(t)
        keys = list(by_a)
        rng = random.Random(20261124)
        deltas = []
        for _ in range(args.n_boot):
            sa, sb = [], []
            for _k in keys:
                k = rng.choice(keys)
                sa.extend(by_a[k])
                sb.extend(by_b[k])
            deltas.append(rho_of(sb) - rho_of(sa))
        deltas.sort()
        dlo = deltas[int(0.025 * len(deltas))]
        dhi = deltas[int(0.975 * len(deltas)) - 1]
        print("Δ 的 95%% 置信区间 [%+.4f, %+.4f]" % (dlo, dhi))
        if dlo > 0:
            print("→ 区间整体大于 0：提升在 95%% 水平上可辨。")
        elif dhi < 0:
            print("→ 区间整体小于 0：后者更差，且差异可辨。")
        else:
            print("→ 区间跨过 0：这个差值还不足以和噪声区分，不要当成结论。")


if __name__ == "__main__":
    main()
