# -*- coding: utf-8 -*-
"""把一句话变成向量、再算出上下文偏移的中间过程逐行打印出来。

输入：数据里 ContextID=11227 的那一行（词组 flea market）。
输出：切词结果、每个词的编号、向量形状、第 0 层与第 10 层的具体数值、
      三种中性句里的平时向量、句中向量与平时向量的余弦、上下文偏移。

在项目根目录运行：

python scripts/sem/show_pipeline.py

不联网、不训练、不写文件。
"""
import csv
import os

import torch
from transformers import AutoModel, AutoTokenizer

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
MODEL = os.path.join(ROOT, "data", "models", "bert-base-uncased")
TEMPLATES = ["This is a {w}.", "It was a {w} indeed.", "We talked about the {w} yesterday."]


def load_row():
    with open(os.path.join(ROOT, "data", "en-nn-train-dev.tsv"), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            if r["ContextID"] == "11227":
                return r
    raise SystemExit("没找到 ContextID=11227")


def spans(tok, text, word):
    p = text.lower().find(word.lower())
    enc = tok(text, return_offsets_mapping=True)
    off = enc["offset_mapping"]
    return [i for i, (a, b) in enumerate(off) if a is not None and b is not None and a < p + len(word) and b > p]


def show_vec(name, v, n=6):
    print("  %s: %d 个数，前 %d 位是 %s" % (
        name, v.numel(), n, ", ".join("%+.4f" % x for x in v[:n].tolist())))


def cos(a, b):
    return float(torch.dot(a / a.norm(), b / b.norm()))


@torch.no_grad()
def main():
    torch.set_grad_enabled(False)
    row = load_row()
    text = row["Context"]
    print("【输入】ContextID=%s  词组=%s  Mod=%s  Head=%s" % (
        row["ContextID"], row["Compound"], row["Mod"], row["Head"]))
    print("  人工平均分：ModAvg=%s  HeadAvg=%s" % (row["ModAvg"], row["HeadAvg"]))
    print("  句子原文：%s" % text)

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL).eval()
    print("\n【模型文件】%s" % MODEL)
    print("  词表 %d 条，层数 %d，每个向量 %d 维" % (
        model.config.vocab_size, model.config.num_hidden_layers, model.config.hidden_size))

    enc = tok(text, return_tensors="pt", return_offsets_mapping=True)
    off = enc.pop("offset_mapping")[0].tolist()
    ids = enc["input_ids"][0].tolist()
    pieces = tok.convert_ids_to_tokens(ids)
    print("\n【第 1 步：切词与查表】")
    print("  原句长度 %d 个字符，切成 %d 个词片" % (len(text), len(ids)))
    for i, (p, t, (a, b)) in enumerate(zip(ids, pieces, off)):
        flag = ""
        if "flea" in t or "market" in t:
            flag = "   <- 目标成分"
        print("   位置%2d  词片=%-12s 编号=%5d  原文第%d-%d字符%s" % (i, t, p, a, b, flag))

    out = model(**enc, output_hidden_states=True)
    hs = out.hidden_states
    print("\n【第 2 步：逐层加工】")
    print("  取出位置数 %d（0 个初始 + %d 层），每层张量形状 %s" % (
        len(hs), model.config.num_hidden_layers, tuple(hs[0].shape)))

    i_flea = spans(tok, text, "flea")[0]
    i_market = spans(tok, text, "market")[0]
    print("\n【第 3 步：取句中向量】")
    v0 = hs[0][0, i_market].float()
    v10 = hs[10][0, i_market].float()
    show_vec("market 在初始输入层（第0层）的向量", v0)
    show_vec("market 在第10层的向量", v10)
    print("  这两串数形状相同、数值不同：第10层已经揉进了这句话的上下文。")

    print("\n【第 4 步：取平时向量】")
    iso = {}
    for w in ("flea", "market"):
        acc = []
        for t in TEMPLATES:
            s = t.format(w=w)
            e = tok(s, return_tensors="pt", return_offsets_mapping=True)
            o = e.pop("offset_mapping")[0].tolist()
            h = model(**e, output_hidden_states=True).hidden_states[10][0]
            k = [i for i, (a, b) in enumerate(o) if a is not None and b is not None and a < s.lower().find(w) + len(w) and b > s.lower().find(w)]
            acc.append(h[k].float().mean(dim=0))
        iso[w] = torch.stack(acc).mean(dim=0)
        print("  %s 在三句中性句里的向量先各取平均，再三句平均" % w)
        show_vec("  %s 的平时向量" % w, iso[w])

    print("\n【第 5 步：算余弦与偏移】")
    for w, i in (("flea", i_flea), ("market", i_market)):
        v = hs[10][0, i].float()
        c = cos(v, iso[w])
        print("  %s：1 − cos(句中向量, 平时向量) = 1 − %.5f = %.5f" % (w, c, 1 - c))
    print("  偏移越大，表示这个词在这句里离平时意思越远。")


if __name__ == "__main__":
    main()
