# -*- coding: utf-8 -*-
"""trial 提交演练：用官方 trial 数据走一遍完整链路，验证提交格式。

trial 只有英语、每个子任务 2 个目标 10 句话，分数没有统计意义，
这一步只用来确认四件事：
    1. 预测 CSV 能被读进来
    2. 锚定在只有 2 个组时不会报错（组内 5 句，alpha 按固定值）
    3. 输出文件无表头、三列/两列、值域 0-5
    4. 官方 scores.txt 能算出三个指标

用法：
    python scripts/make_trial_submission.py
"""
import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sem"))
sys.path.insert(0, os.path.join(HERE, "diag"))
from make_fusion_submission import anchor_scores, pr, to_scores  # noqa: E402
from gain_decomp import spearman  # noqa: E402

OUT = os.path.join(ROOT, "submissions/trial")
os.makedirs(OUT, exist_ok=True)

CASES = [
    ("en-nn", "Compound", ["ModAvg", "HeadAvg"], "results/_trial_en_nn.csv", [0.70, 0.75]),
    ("en-pv", "ParticleVerb", ["Avg"], "results/_trial_en_pv.csv", [0.20]),
]


def main():
    for tag, key, gcols, pred_f, alphas in CASES:
        tab = list(csv.DictReader(
            open(os.path.join(ROOT, "data", "%s-trial.tsv" % tag),
                 encoding="utf-8-sig", newline=""), delimiter="\t"))
        ids = [r["ContextID"] for r in tab]
        comp = [r[key] for r in tab]
        raw = {}
        with open(os.path.join(ROOT, pred_f), encoding="utf-8-sig", newline="") as f:
            rd = csv.reader(f)
            next(rd, None)
            for r in rd:
                if len(r) > 1:
                    try:
                        raw[r[0]] = [float(x) if x else np.nan for x in r[1:]]
                    except ValueError:
                        pass
        missing = [i for i in ids if i not in raw]
        if missing:
            print("[跳过] %s 缺 %d 句预测" % (tag, len(missing)))
            continue

        cols = []
        for j, (gc, al) in enumerate(zip(gcols, alphas)):
            p = np.array([raw[i][j] for i in ids])
            if np.isnan(p).any():
                p[np.isnan(p)] = np.nanmedian(p)
            a = anchor_scores(p, comp, al)
            vals, _ = to_scores(p, pr(a))
            cols.append(vals)
            gold = np.array([float(r[gc]) for r in tab])
            r0 = spearman(gold, p)
            r1 = spearman(gold, vals)
            print("  %s %-8s alpha=%.2f  组数 %d  ρ 提示 %.4f → 提交 %.4f"
                  % (tag, gc, al, len(set(comp)), r0, r1))

        path = os.path.join(OUT, "%s-pred.tsv" % tag)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            for k, cid in enumerate(ids):
                row = [cid] + ["%.6f" % c[k] for c in cols]
                w.writerow(row)
        n = sum(1 for _ in open(path, encoding="utf-8"))
        print("  写出 %s  %d 行 × %d 列" % (os.path.relpath(path, ROOT), n, len(cols) + 1))

    print("\ntrial 只有 10 句、2 个词组，上面的 ρ 没有统计意义。")
    print("这一步只验证格式：无表头、制表符分隔、值域 0-5。")


if __name__ == "__main__":
    main()
