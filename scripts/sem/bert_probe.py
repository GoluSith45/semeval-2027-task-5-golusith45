# -*- coding: utf-8 -*-
"""
L1.5 预训练表示探针：用 BERT 的上下文向量做「成分词在这句里离它的默认义有多远」。
不训练，只做前向；输出每行的若干余弦量，交给 score 端算 Spearman。

指标定义（v 均为 BERT 隐状态均值）：
  shift_mod  = 1 - cos(v_mod_ctx,  v_mod_iso)   成分词在这句里偏离默认义的程度
  shift_head = 1 - cos(v_head_ctx, v_head_iso)
  cos_ph_mod = cos(v_phrase, v_mod_ctx)          整条表达与修饰成分的贴合
  cos_ph_head= cos(v_phrase, v_head_ctx)
  cos_sent_mod / cos_sent_head                   整句与成分的贴合
  cos_mod_head                                   两成分相互距离
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_corr import pearson, rankdata  # noqa: E402

TEMPLATES = ["This is a {w}.", "It was a {w} indeed.", "We talked about the {w} yesterday."]


def load_rows(path, limit=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return rows[:limit] if limit else rows


def find_span(offsets, start, end):
    idx = [i for i, (a, b) in enumerate(offsets)
           if a is not None and b is not None and a < end and b > start]
    return idx


def encode_batch(tok, texts, max_len=160):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_len, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")
    return enc, offs


@torch.no_grad()
def hidden(model, enc, layers):
    out = model(**enc, output_hidden_states=True)
    return [out.hidden_states[l] for l in layers]   # list of [B,T,H]


def pool(vec, idx_list):
    """vec [T,H]; idx_list 可为空 -> 返回 None"""
    if not idx_list:
        return None
    return vec[idx_list].mean(dim=0)


def unit(x):
    n = torch.norm(x, dim=-1, keepdim=True).clamp_min(1e-8)
    return x / n


def cos(a, b):
    return float(torch.dot(unit(a), unit(b)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/en-nn-train-dev.tsv")
    ap.add_argument("--model", default="data/models/distilbert-base-uncased")
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="")          # 逗号分隔；空 = 全部层
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--comp-col", default="Compound")
    ap.add_argument("--mod-col", default="Mod")
    ap.add_argument("--head-col", default="Head")
    ap.add_argument("--gold-mod", default="ModAvg")
    ap.add_argument("--gold-head", default="HeadAvg")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(dev).eval()
    n_layer = model.config.num_hidden_layers
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(n_layer + 1))
    print("模型 %s  层数 %d  选用 %s  设备 %s" % (os.path.basename(args.model), n_layer, layers, dev))

    rows = load_rows(args.data, args.limit or None)
    print("行数", len(rows))

    # ---------- 1. 上下文向量 ----------
    recs = []
    miss = 0
    for s in range(0, len(rows), args.batch):
        chunk = rows[s:s + args.batch]
        texts = [r["Context"] for r in chunk]
        enc, offs = encode_batch(tok, texts)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hs = hidden(model, enc, layers)
        for bi, r in enumerate(chunk):
            ctx = r["Context"]
            low = ctx.lower()
            comp = r[args.comp_col].lower()
            p = low.find(comp)
            if p < 0:
                # 退一步：分别找成分词
                miss += 1
                mod_p = low.find(r[args.mod_col].lower())
                head_p = low.find(r[args.head_col].lower(), mod_p + 1 if mod_p >= 0 else 0)
                if mod_p < 0 or head_p < 0:
                    recs.append(None)
                    continue
                sp = (mod_p, mod_p + len(r[args.mod_col]))
                hp = (head_p, head_p + len(r[args.head_col]))
            else:
                sp = (p, p + len(comp))
                hp = None
            off = offs[bi].tolist()
            cidx = find_span(off, sp[0], sp[1])
            if not cidx:
                recs.append(None)
                continue
            if hp is None:
                # 用词形长度切：mod 占前若干字符
                cut = sp[0] + len(r[args.mod_col])
                midx = find_span(off, sp[0], cut)
                hidx = find_span(off, cut, sp[1])
            else:
                midx = find_span(off, hp[0], hp[1])
                hidx = find_span(off, sp[0], sp[1])
            sidx = list(range(len(off)))
            per_layer = []
            for h in hs:
                v = h[bi].float().cpu()
                vp = pool(v, cidx); vm = pool(v, midx); vh = pool(v, hidx); vs = pool(v, sidx)
                per_layer.append((vp, vm, vh, vs))
            # 2026-11-28 修：test TSV 只有 ContextID/Compound/Mod/Head/Context，
            # 没有人工分列。金标准只用于第 4 步的逐层 rho，不参与特征计算；
            # 缺列时留空并跳过 rho，特征照常写出。
            def _gold(col):
                v = r.get(col, "")
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
            recs.append((r["ContextID"], r[args.comp_col], r[args.mod_col], r[args.head_col],
                         _gold(args.gold_mod), _gold(args.gold_head), per_layer))
    ok = [x for x in recs if x is not None]
    print("上下文对齐成功 %d / %d（复合词整串未命中 %d）" % (len(ok), len(rows), miss))

    # ---------- 2. 孤立义向量（模板平均） ----------
    words = sorted({r[2].lower() for r in ok} | {r[3].lower() for r in ok})
    print("唯一成分词", len(words))
    iso = {w: [torch.zeros(1)] * len(layers) for w in words}
    for w in words:
        texts = [t.format(w=w) for t in TEMPLATES]
        enc, offs = encode_batch(tok, texts)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hs = hidden(model, enc, layers)
        for li, h in enumerate(hs):
            acc = []
            for bi, t in enumerate(texts):
                p = t.lower().find(w)
                idx = find_span(offs[bi].tolist(), p, p + len(w))
                if idx:
                    acc.append(h[bi].float().cpu()[idx].mean(dim=0))
            if acc:
                iso[w][li] = torch.stack(acc).mean(dim=0)

    # ---------- 3. 每行每层的指标 ----------
    header = ["ContextID", "Compound", "Mod", "Head", "ModAvg", "HeadAvg", "layer",
              "shift_mod", "shift_head", "cos_ph_mod", "cos_ph_head",
              "cos_sent_mod", "cos_sent_head", "cos_mod_head"]
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for cid, comp, mod, head, gm, gh, per_layer in ok:
            for li, l in enumerate(layers):
                vp, vm, vh, vs = per_layer[li]
                im, ih = iso[mod.lower()][li], iso[head.lower()][li]
                w.writerow([cid, comp, mod, head, gm, gh, l,
                            round(1 - cos(vm, im), 5), round(1 - cos(vh, ih), 5),
                            round(cos(vp, vm), 5), round(cos(vp, vh), 5),
                            round(cos(vs, vm), 5), round(cos(vs, vh), 5),
                            round(cos(vm, vh), 5)])
    print("写出", args.out)

    # ---------- 4. 逐层 ρ（仅当输入带人工分时） ----------
    with open(args.out, encoding="utf-8-sig", newline="") as f:
        has_gold = any(x["ModAvg"] and x["HeadAvg"] for x in csv.DictReader(f))
    if not has_gold:
        print("\n输入无人工分列，跳过逐层 rho；特征文件已写出，可直接供提交脚本使用。")
        return
    data = {}
    with open(args.out, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            data.setdefault(int(r["layer"]), []).append(r)
    metrics = header[7:]
    print("\n%-6s %-13s %8s %8s" % ("层", "指标", "vs Mod", "vs Head"))
    for l in layers:
        rs = data[l]
        gm = np.array([float(x["ModAvg"]) for x in rs])
        gh = np.array([float(x["HeadAvg"]) for x in rs])
        for m in metrics:
            v = np.array([float(x[m]) for x in rs])
            print("%-6d %-13s %+8.4f %+8.4f" % (l, m, pearson(rankdata(v), rankdata(gm)),
                                                pearson(rankdata(v), rankdata(gh))))
        print("")


if __name__ == "__main__":
    main()
