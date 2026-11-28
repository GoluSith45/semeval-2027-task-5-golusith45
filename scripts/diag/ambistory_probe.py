#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AmbiStory 上的两路预测器：词级路 vs 句级路。

为什么要两路：诊断要回答的不是「模型能得多少分」，而是「这些分从哪儿来」。
所以同一批样本跑两个受限模型，唯一差别是允许看到什么：

    词级路（type）   只能看到「这个词义的词典例句」与词义释义，看不到当前故事
    句级路（ctx）    只能看到当前故事（前文 + 歧义句 + 结局）与词义释义
    全量（full）     两路都给

两路之差就是句内上下文带来的增益。增益在名词性单位与动词性单位上是否不同，
就是「名词靠词级知识、动词靠句内上下文」这条规律的可检验形式。

编码器用本地 bert-base-uncased，回归器用岭回归（闭式解，无需 sklearn）。
训练在 train 切分，测试在 dev 切分。alpha 由 train 内部按词分组交叉验证选。

用法：
    python scripts/diag/ambistory_probe.py
    python scripts/diag/ambistory_probe.py --alpha 3.0 --out results/diag/ambistory_probe.json
"""
import argparse
import io
import json
import math
import os

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "_ext", "ambistory", "data")
MODEL = os.path.join(ROOT, "data", "models", "bert-base-uncased")
OUT = os.path.join(ROOT, "results", "diag")


# ---------------------------------------------------------------- 编码

def load_encoder():
    tok = AutoTokenizer.from_pretrained(MODEL)
    mdl = AutoModel.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mdl.to(dev).eval()
    return tok, mdl, dev


def encode(texts, tok, mdl, dev, bs=64, maxlen=256):
    """mean-pooling，返回 L2 归一化后的向量，余弦直接用点积。"""
    out = []
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            b = [t if t and t.strip() else " " for t in texts[i:i + bs]]
            enc = tok(b, padding=True, truncation=True, max_length=maxlen,
                      return_tensors="pt").to(dev)
            h = mdl(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1).clamp(min=1e-6)
            v = torch.nn.functional.normalize(v, dim=-1)
            out.append(v.cpu().numpy())
    return np.vstack(out)


# ---------------------------------------------------------------- 特征

def toks(s):
    return set(w for w in (s or "").lower().replace(",", " ").replace(".", " ").split() if len(w) > 1)


def overlap(a, b):
    ta, tb = toks(a), toks(b)
    return len(ta & tb) / float(len(tb)) if tb else 0.0


def segments(v):
    return {
        "story": " ".join(x for x in [v.get("precontext", ""), v.get("sentence", ""),
                                      v.get("ending", "")] if x),
        "sentence": v.get("sentence", ""),
        "ending": v.get("ending", ""),
        "pre": v.get("precontext", ""),
        "example": v.get("example_sentence", ""),
        "meaning": v.get("judged_meaning", ""),
        "word": v.get("homonym", ""),
    }


TYPE_KEYS = ["example"]
CTX_KEYS = ["story", "sentence", "ending", "pre"]


def build_features(data, tok, mdl, dev):
    """返回 X_type, X_ctx, X_full, y, groups, meta。"""
    ids = list(data.keys())
    segs = [segments(data[i]) for i in ids]
    flat = []
    index = {}
    for s in segs:
        for k, t in s.items():
            if t not in index:
                index[t] = len(flat)
                flat.append(t)
    emb = encode(flat, tok, mdl, dev)

    def e(t):
        return emb[index[t]]

    rows_type, rows_ctx, rows_full = [], [], []
    for s in segs:
        m = e(s["meaning"])
        tf = []
        for k in TYPE_KEYS:
            tf.append(float(e(s[k]) @ m))
            tf.append(overlap(s[k], s["meaning"]))
        tf.append(float(e(s["word"]) @ m))
        cf = []
        for k in CTX_KEYS:
            cf.append(float(e(s[k]) @ m))
            cf.append(overlap(s[k], s["meaning"]))
        # 上下文与词义例句的一致度：故事是否把该词义往它的典型用法上拉
        cf.append(float(e(s["story"]) @ e(s["example"])))
        cf.append(float(e(s["ending"]) @ e(s["example"])))
        cf.append(float(e(s["sentence"]) @ e(s["example"])))
        extra = [len(s["story"].split()) / 50.0, len(s["ending"].split()) / 25.0]
        rows_type.append(tf)
        rows_ctx.append(cf)
        rows_full.append(tf + cf + extra)

    y = np.array([data[i]["average"] for i in ids], dtype=float)
    groups = [data[i]["homonym"].lower() for i in ids]
    meta = [{"id": i, "homonym": data[i]["homonym"].lower(),
             "pos": data[i].get("_pos"), "sense": data[i]["judged_meaning"]} for i in ids]
    return (np.array(rows_type), np.array(rows_ctx), np.array(rows_full), y, groups, meta)


# ---------------------------------------------------------------- 岭回归

def ridge_fit(X, y, alpha):
    mu = X.mean(0)
    sd = X.std(0) + 1e-8
    Xs = (X - mu) / sd
    Xb = np.hstack([Xs, np.ones((len(Xs), 1))])
    n, d = Xb.shape
    A = Xb.T @ Xb + alpha * np.eye(d)
    A[-1, -1] -= alpha           # 截距不惩罚
    w = np.linalg.solve(A, Xb.T @ y)
    return mu, sd, w


def ridge_pred(X, mu, sd, w):
    Xs = (X - mu) / sd
    return np.hstack([Xs, np.ones((len(Xs), 1))]) @ w


def group_kfold(groups, k, seed=7):
    uniq = sorted(set(groups))
    rng = np.random.RandomState(seed)
    rng.shuffle(uniq)
    fold = {g: i % k for i, g in enumerate(uniq)}
    return [np.array([fold[g] == i for g in groups]) for i in range(k)]


def pick_alpha(X, y, groups, alphas=(0.3, 1.0, 3.0, 10.0, 30.0, 100.0)):
    best, best_a = 1e9, None
    folds = group_kfold(groups, 4)
    for a in alphas:
        err = 0.0
        for m in folds:
            tr = ~m
            if tr.sum() < 20 or m.sum() < 5:
                continue
            mu, sd, w = ridge_fit(X[tr], y[tr], a)
            p = ridge_pred(X[m], mu, sd, w)
            err += float(((p - y[m]) ** 2).sum())
        if err < best:
            best, best_a = err, a
    return best_a, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=None)
    ap.add_argument("--out", default=os.path.join(OUT, "ambistory_probe.json"))
    a = ap.parse_args()

    tr = json.load(io.open(os.path.join(SRC, "train.json"), encoding="utf-8"))
    dv = json.load(io.open(os.path.join(SRC, "dev.json"), encoding="utf-8"))

    # 把 dev 的 hornonym 是否在 train 出现过记下来，判断是否为跨词泛化
    tr_words = set(v["homonym"].lower() for v in tr.values())
    dv_words = set(v["homonym"].lower() for v in dv.values())
    overlap_words = tr_words & dv_words
    print("train 词 %d，dev 词 %d，重叠 %d（%s）"
          % (len(tr_words), len(dv_words), len(overlap_words),
             "跨词泛化" if not overlap_words else "有重叠，需注意泄漏"))

    tok, mdl, dev = load_encoder()
    print("编码 train ...")
    Xt, Xc, Xf, ytr, gtr, _ = build_features(tr, tok, mdl, dev)
    print("编码 dev ...")
    Dt, Dc, Df, ydv, gdv, mdv = build_features(dv, tok, mdl, dev)
    print("特征维度：type %d，ctx %d，full %d" % (Xt.shape[1], Xc.shape[1], Xf.shape[1]))

    result = {"alpha": {}, "pred": {}}
    for name, X, D in [("type", Xt, Dt), ("ctx", Xc, Dc), ("full", Xf, Df)]:
        if a.alpha is not None:
            al, mse = a.alpha, None
        else:
            al, mse = pick_alpha(X, ytr, gtr)
        mu, sd, w = ridge_fit(X, ytr, al)
        p = ridge_pred(D, mu, sd, w)
        result["alpha"][name] = al
        result["pred"][name] = p.tolist()
        rmse = math.sqrt(float(((p - ydv) ** 2).mean()))
        print("  %-5s alpha=%-6s train_cv_sse=%s  dev_rmse=%.4f  pred_sd=%.3f"
              % (name, al, "%.1f" % mse if mse is not None else "-", rmse, float(np.std(p))))

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"pred": result["pred"], "alpha": result["alpha"], "meta": mdv,
               "human": ydv.tolist()}, io.open(a.out, "w", encoding="utf-8"),
              ensure_ascii=False)
    print("写入 %s" % a.out)


if __name__ == "__main__":
    main()
