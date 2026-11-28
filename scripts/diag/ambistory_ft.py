#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""AmbiStory 两路微调：把「词级路 / 句级路」的预测器从余弦相似度换成微调回归。

余弦相似度那版几乎学不到东西（词级路预测标准差 0.07，等于常数）。
这一版用同一架构、同一训练预算，唯一区别是输入里放什么：

    type  [CLS] 词义释义 [SEP] 该词义的词典例句 [SEP]
    ctx   [CLS] 词义释义 [SEP] 前文 + 歧义句 + 结局 [SEP]

两路都在 train 上训练、dev 上测试。因为两路共享架构与训练步数，
两者之差可以归因于「看到了当前故事」这件事，而不是模型容量。

用法：
    python scripts/diag/ambistory_ft.py --epochs 4
"""
import argparse
import io
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "_ext", "ambistory", "data")
MODEL = os.path.join(ROOT, "data", "models", "bert-base-uncased")
OUT = os.path.join(ROOT, "results", "diag")


def ctx_text(v, kind):
    if kind == "type":
        return v.get("example_sentence", "") or v.get("sentence", "")
    return " ".join(x for x in [v.get("precontext", ""), v.get("sentence", ""),
                                v.get("ending", "")] if x)


class PairDS(Dataset):
    def __init__(self, data, kind, tok, maxlen=192):
        self.ids = list(data.keys())
        self.data = data
        self.kind = kind
        self.tok = tok
        self.maxlen = maxlen

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        v = self.data[self.ids[i]]
        enc = self.tok(v["judged_meaning"], ctx_text(v, self.kind),
                       truncation=True, max_length=self.maxlen,
                       padding="max_length", return_tensors="pt")
        return {k: t.squeeze(0) for k, t in enc.items()}, torch.tensor(v["average"], dtype=torch.float)


class Reg(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL)
        self.head = nn.Sequential(nn.Dropout(0.15), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, **enc):
        h = self.bert(**enc).last_hidden_state[:, 0]
        return self.head(h).squeeze(-1)


def run(kind, tr, dv, tok, dev, epochs, bs, lr, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Reg().to(dev)
    dl = DataLoader(PairDS(tr, kind, tok), batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = max(1, len(dl) * epochs)
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    lossf = nn.SmoothL1Loss()
    for ep in range(epochs):
        model.train()
        tot = 0.0
        for enc, y in dl:
            enc = {k: v.to(dev) for k, v in enc.items()}
            y = y.to(dev)
            opt.zero_grad()
            p = model(**enc)
            loss = lossf(p, y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += float(loss) * len(y)
        print("    %s epoch %d  loss %.4f" % (kind, ep + 1, tot / len(dl.dataset)))

    model.eval()
    preds, ys, ids = [], [], []
    dl2 = DataLoader(PairDS(dv, kind, tok), batch_size=32, shuffle=False)
    with torch.no_grad():
        for enc, y in dl2:
            enc = {k: v.to(dev) for k, v in enc.items()}
            preds.extend(model(**enc).cpu().numpy().tolist())
            ys.extend(y.numpy().tolist())
    return np.array(preds), np.array(ys), list(PairDS(dv, kind, tok).ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--out", default=os.path.join(OUT, "ambistory_ft.json"))
    a = ap.parse_args()

    tr = json.load(io.open(os.path.join(SRC, "train.json"), encoding="utf-8"))
    dv = json.load(io.open(os.path.join(SRC, "dev.json"), encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    res = {"pred": {}, "ids": None, "human": None, "alpha": {}, "epochs": a.epochs}
    for kind in ["type", "ctx"]:
        t0 = time.time()
        print("[%s] 训练 ..." % kind)
        p, y, ids = run(kind, tr, dv, tok, dev, a.epochs, a.bs, a.lr, a.seed)
        rmse = math.sqrt(float(((p - y) ** 2).mean()))
        print("  %s dev_rmse %.4f  pred_sd %.3f  用时 %.0fs"
              % (kind, rmse, float(np.std(p)), time.time() - t0))
        res["pred"][kind] = p.tolist()
        res["ids"] = ids
        res["human"] = y.tolist()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写入 %s" % a.out)


if __name__ == "__main__":
    main()
