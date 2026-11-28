# -*- coding: utf-8 -*-
"""确认「当前方案是不是最好的」：把全部候选配置放在同一批句子上比。

五个配置，同集合（gold ∩ 规则基线 ∩ prompt ∩ BERT 特征）：
    baseline      规则基线（查表）
    prompt        单 prompt
    prompt+fuse   旧主线：prompt 与 BERT 偏移直接做名次融合
    anchor        词级锚定
    anchor+fuse   当前方案：锚定之后，两列再加融合

用法：
    python scripts/diag/compare_plans.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402
from drift_corr import rankdata  # noqa: E402
import unified  # noqa: E402

# 旧主线的融合权重（来自 make_fusion_submission.PLANS）
W_OLD = {"en-nn Mod": 0.1, "en-nn Head": 0.4, "en-pv": 0.1,
         "de-nn Mod": 0.1, "de-nn Head": 0.4, "de-pv": 0.3}


def pr(x):
    r = rankdata(np.asarray(x, dtype=float))
    return (r - 0.5) / len(r)


def main():
    rows = []
    print("%-12s %5s %9s %9s %9s %9s %9s" %
          ("单元", "句", "基线", "prompt", "prompt+fuse", "anchor", "anchor+fuse"))
    print("-" * 74)
    for label, tag, keycol, goldcol, j, base_f, bj, prom_f, pj, bert_f, bcol, layer in unified.CASES:
        gold, comp = unified.read_gold(tag, keycol, goldcol)
        base = unified.read_pred(base_f, bj)
        prom = unified.read_pred(prom_f, pj)
        bert = unified.read_bert(bert_f, bcol, layer)
        ids = [i for i in gold if i in base and i in prom and i in bert]
        h = [gold[i] for i in ids]
        p = [prom[i] for i in ids]
        alpha, w = unified.CFG[label]

        g = {}
        for i in ids:
            g.setdefault(comp[i], []).append(i)
        mu = {k: mean([prom[i] for i in v]) for k, v in g.items()}

        r_base = spearman(h, [base[i] for i in ids])
        r_p = spearman(h, p)

        # 旧主线：prompt 与偏移各换名次后按 w 平均
        wo = W_OLD[label]
        r_of = spearman(h, (1 - wo) * pr(p) + wo * pr([-bert[i] for i in ids]))

        p_a = [alpha * mu[comp[i]] + (1 - alpha) * p[k] for k, i in enumerate(ids)]
        r_a = spearman(h, p_a)

        if w is None:
            r_af = r_a
        else:
            r_af = spearman(h, (1 - w) * pr(p_a) + w * pr([-bert[i] for i in ids]))

        print("%-12s %5d %9.4f %9.4f %9.4f %9.4f %9.4f"
              % (label, len(ids), r_base, r_p, r_of, r_a, r_af))
        rows.append(dict(unit=label, n=len(ids), baseline=r_base, prompt=r_p,
                         prompt_fuse=r_of, anchor=r_a, anchor_fuse=r_af))

    print("-" * 74)
    cols = ["baseline", "prompt", "prompt_fuse", "anchor", "anchor_fuse"]
    means = {c: mean([r[c] for r in rows]) for c in cols}
    print("%-12s %5s %9.4f %9.4f %9.4f %9.4f %9.4f"
          % ("六列平均", "—", *[means[c] for c in cols]))
    print()
    best = max(cols, key=lambda c: means[c])
    print("均值最高的配置：%s（%.4f）" % (best, means[best]))
    print("相对 prompt：基线 %+.4f  prompt+fuse %+.4f  锚定 %+.4f  锚定+融合 %+.4f"
          % (means["baseline"] - means["prompt"], means["prompt_fuse"] - means["prompt"],
             means["anchor"] - means["prompt"], means["anchor_fuse"] - means["prompt"]))
    print("相对旧主线：锚定+融合 %+.4f" % (means["anchor_fuse"] - means["prompt_fuse"]))

    json.dump({"rows": rows, "means": means},
              open(os.path.join(unified.ROOT, "results/diag/compare_plans.json"), "w",
                   encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/compare_plans.json")


if __name__ == "__main__":
    main()
