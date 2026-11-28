"""dist_baseline.py —— 不用任何 API 的分布语义基线。

思路来自 Bott & Schulte im Walde 2014（德语小品词动词）与 Schulte im Walde et al. 2016：
组合性可以用「整体向量离成分向量多远」来近似，全部在本地向量上算，不调用模型。

资源：data/sem/coha-word/{decade}-{vocab.pkl,w.npy}，COHA 按十年训的 300 维词向量。
覆盖率已核：成分词 78/78、53/53 命中，复合词 0/89 命中（词表是单词表，不含空格），
所以复合词向量必须自己构造。

三种构造：加法、元素积、只取成分词的加权和（权重按两词余弦）。
四个指标：整体-修饰余弦、整体-中心余弦、修饰-中心余弦、以及三者的组合。

用法：
  python scripts/sem/dist_baseline.py --decade 2000
"""
import argparse
import csv
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_corr import rankdata, pearson


def load_vectors(path, decade):
    vocab = pickle.load(open(os.path.join(path, decade + "-vocab.pkl"), "rb"))
    W = np.load(os.path.join(path, decade + "-w.npy"), mmap_mode="r")
    return {w: i for i, w in enumerate(vocab)}, W


def norm(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else v


def cos(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-8 or nb < 1e-8:
        return float("nan")
    return float(np.dot(a, b) / (na * nb))


def build_targets(tsv):
    """每个复合词一条：Mod/Head 字符串 + 两列金标的词级均值。"""
    agg = {}
    with open(tsv, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            c = r["Compound"]
            d = agg.setdefault(c, {"Mod": r["Mod"], "Head": r["Head"],
                                   "mod": [], "head": []})
            d["mod"].append(float(r["ModAvg"]))
            d["head"].append(float(r["HeadAvg"]))
    out = []
    for c, d in agg.items():
        out.append({"compound": c, "mod": d["Mod"], "head": d["Head"],
                    "gold_mod": sum(d["mod"]) / len(d["mod"]),
                    "gold_head": sum(d["head"]) / len(d["head"]),
                    "n_sent": len(d["mod"])})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", default="data/sem/coha-word")
    ap.add_argument("--decade", default="2000")
    ap.add_argument("--tsv", default="data/en-nn-train-dev.tsv")
    ap.add_argument("--out", default="results/sem_dist_baseline.csv")
    args = ap.parse_args()

    idx, W = load_vectors(args.path, args.decade)
    tg = build_targets(args.tsv)
    print("目标复合词 %d 个，向量表 %d 词" % (len(tg), len(idx)))

    rows = []
    skip = {"mod_miss": 0, "head_miss": 0}
    for t in tg:
        mi = idx.get(t["mod"].lower())
        hi = idx.get(t["head"].lower())
        if mi is None:
            skip["mod_miss"] += 1
            continue
        if hi is None:
            skip["head_miss"] += 1
            continue
        vm = np.asarray(W[mi], dtype=np.float64)
        vh = np.asarray(W[hi], dtype=np.float64)
        if np.linalg.norm(vm) < 1e-8 or np.linalg.norm(vh) < 1e-8:
            continue

        # 三种复合词向量构造
        v_add = norm(vm + vh)
        v_mul = norm(vm * vh)
        cmh = cos(vm, vh)                      # 修饰与中心的语义距离
        # 加权和：两个成分越不相似，越依赖中心
        w_head = 0.5 + 0.5 * max(0.0, 1.0 - cmh)
        v_wsum = norm(vm * (1.0 - w_head) + vh * w_head)

        feat = {
            "cos_add_mod": cos(v_add, vm),
            "cos_add_head": cos(v_add, vh),
            "cos_mul_mod": cos(v_mul, vm),
            "cos_mul_head": cos(v_mul, vh),
            "cos_wsum_mod": cos(v_wsum, vm),
            "cos_wsum_head": cos(v_wsum, vh),
            "cos_mod_head": cmh,
        }
        feat.update({"compound": t["compound"], "mod": t["mod"], "head": t["head"],
                     "gold_mod": t["gold_mod"], "gold_head": t["gold_head"],
                     "n_sent": t["n_sent"]})
        rows.append(feat)

    print("可用 %d 个（修饰缺 %d，中心缺 %d）" % (
        len(rows), skip["mod_miss"], skip["head_miss"]))

    keys = ["cos_add_mod", "cos_add_head", "cos_mul_mod", "cos_mul_head",
            "cos_wsum_mod", "cos_wsum_head", "cos_mod_head"]
    gm = np.array([r["gold_mod"] for r in rows])
    gh = np.array([r["gold_head"] for r in rows])
    print("\n%-16s %10s %10s" % ("指标", "vs 修饰金标", "vs 中心金标"))
    print("-" * 40)
    for k in keys:
        v = np.array([r[k] for r in rows])
        ok = ~np.isnan(v)
        rm = pearson(rankdata(v[ok]), rankdata(gm[ok]))
        rh = pearson(rankdata(v[ok]), rankdata(gh[ok]))
        print("%-16s %+10.4f %+10.4f  (n=%d)" % (k, rm, rh, ok.sum()))

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    cols = ["compound", "mod", "head", "n_sent", "gold_mod", "gold_head"] + keys
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(r[k], 6) if isinstance(r[k], float) else r[k])
                        for k in cols})
    print("\n写入 %s" % args.out)


if __name__ == "__main__":
    main()
