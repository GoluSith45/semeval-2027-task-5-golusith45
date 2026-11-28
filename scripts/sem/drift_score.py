# -*- coding: utf-8 -*-
"""算每个成分词的词义漂移幅度，并与人工组合性评分做相关。

方法（Hamilton, Leskovec & Jurafsky 2016 的标准做法）：
  1. 取两个十年的词向量矩阵，各自 L2 归一化；
  2. 用两边都有向量的高频词做锚点，学一个正交旋转 R（Procrustes），
     把早期矩阵旋转到晚期空间里；
  3. 对每个词算 cosine distance = 1 - cos(v_early @ R, v_late)。
     0 表示这个词在两个时代的位置完全一样（词义没动），
     越大表示漂移越多。

为什么必须对齐：两个十年的向量空间是各自独立训练的，坐标轴含义不同。
不对齐直接算余弦，得到的是「空间旋转了多少」，与词义无关。
Procrustes 找一个纯旋转（不缩放、不平移），把它消掉。

用法：
    python scripts/sem/drift_score.py --lang en --early 1900 --late 2000
"""
import argparse
import csv
import json
import os
import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

UNITS = {
    "en": [("en-nn", "Compound", ("Mod", "Head")), ("en-pv", "ParticleVerb", ("Base", "Particle"))],
    "de": [("de-nn", "Compound", ("Mod", "Head")), ("de-pv", "ParticleVerb", ("Base", "Particle"))],
}
DIRS = {"en": "coha-word", "de": "ger-all"}


def load(dec, lang):
    d = os.path.join(ROOT, "data", "sem", DIRS[lang])
    v = pickle.load(open(os.path.join(d, "%s-vocab.pkl" % dec), "rb"), encoding="latin1")
    m = np.load(os.path.join(d, "%s-w.npy" % dec))
    if m.dtype != np.float32:
        m = m.astype(np.float32)
    n = np.linalg.norm(m, axis=1)
    return v, m, n


def normalize(m, n, eps=1e-8):
    out = m.copy()
    ok = n > eps
    out[ok] /= n[ok, None]
    return out, ok


def align(early_m, early_ok, late_m, late_ok, vocab_e, vocab_l, n_anchor=4000):
    """用高频共同词学旋转，返回（early 旋转后矩阵, 锚点数, 残差）。"""
    idx_l = {w: i for i, w in enumerate(vocab_l)}
    pairs = []
    for i, w in enumerate(vocab_e):
        if not early_ok[i] or len(pairs) >= n_anchor:
            continue
        j = idx_l.get(w)
        if j is not None and late_ok[j]:
            pairs.append((i, j))
    ie = np.array([p[0] for p in pairs])
    il = np.array([p[1] for p in pairs])
    A = early_m[ie]
    B = late_m[il]
    # 正交 Procrustes：min ||A R - B||，解 R = U V^T，其中 A^T B = U S V^T
    U, S, Vt = np.linalg.svd(A.T @ B, full_matrices=False)
    R = U @ Vt
    res = float(np.linalg.norm(A @ R - B) / max(np.linalg.norm(B), 1e-8))
    return R, len(pairs), res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en", choices=["en", "de"])
    ap.add_argument("--early", default="1900")
    ap.add_argument("--late", default="2000")
    ap.add_argument("--n_anchor", type=int, default=4000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    ve, me, ne = load(a.early, a.lang)
    vl, ml, nl = load(a.late, a.lang)
    Me, oke = normalize(me, ne)
    Ml, okl = normalize(ml, nl)
    print("%s：%s 有向量 %d/%d，%s 有向量 %d/%d" % (
        a.lang, a.early, oke.sum(), len(ve), a.late, okl.sum(), len(vl)))

    R, n_anc, res = align(Me, oke, Ml, okl, ve, vl, a.n_anchor)
    print("对齐锚点 %d 个，旋转后残差 %.4f（越小说明两个空间越一致）" % (n_anc, res))

    # 逐词算漂移
    idx_e = {w: i for i, w in enumerate(ve)}
    idx_l = {w: i for i, w in enumerate(vl)}
    drift = {}
    rank = {}
    for w, i in idx_e.items():
        if not oke[i]:
            continue
        j = idx_l.get(w)
        if j is None or not okl[j]:
            continue
        cos = float(Me[i] @ R @ Ml[j])
        drift[w] = 1.0 - cos
        rank[w] = i          # 词表中的位置即词频排名，越小越高频

    print("可算漂移的词：%d" % len(drift))

    # 收集金标准：每个成分词作为 modifier / head 的均分
    gold = {}
    for unit, key, parts in UNITS[a.lang]:
        for split in ("train-trainonly", "train-dev"):
            p = os.path.join(ROOT, "data", "%s-%s.tsv" % (unit, split))
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    # 名词复合词分 ModAvg/HeadAvg 两列；小品词动词只有一个 Avg 列，
                    # Base 和 Particle 两个成分共用这一列的分。
                    if key == "Compound":
                        pairs = ((parts[0], "ModAvg"), (parts[1], "HeadAvg"))
                    else:
                        pairs = ((parts[0], "Avg"), (parts[1], "Avg"))
                    for role, col in pairs:
                        w = (r.get(role) or "").strip()
                        v = r.get(col)
                        if not w or v in (None, ""):
                            continue
                        gold.setdefault((w, role), []).append(float(v))

    rows = []
    for (w, role), vals in sorted(gold.items()):
        key = w.strip().lower()
        if key not in drift:
            continue
        rows.append({
            "word": w, "role": role, "drift": drift[key], "rank": rank.get(key, -1),
            "n_rows": len(vals), "gold_mean": float(np.mean(vals)),
        })

    out = a.out or os.path.join(ROOT, "results", "sem_drift_%s_%s_%s.csv" % (a.lang, a.early, a.late))
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["word", "role", "drift", "rank", "n_rows", "gold_mean"])
        wr.writeheader()
        for r in rows:
            wr.writerow({"word": r["word"], "role": r["role"],
                         "drift": round(r["drift"], 6), "rank": r["rank"],
                         "n_rows": r["n_rows"], "gold_mean": round(r["gold_mean"], 4)})
    print("已写出 %s（%d 行）" % (out, len(rows)))


if __name__ == "__main__":
    main()
