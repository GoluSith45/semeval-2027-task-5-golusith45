#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""MAGPIE 上的两路增益分解：惯用性是词的属性，还是句子的属性。

MAGPIE 与本届任务同构：同一个习语（idiom）出现在很多句子里，人给的是
「这个用法有多惯用」的连续判断（这里用标注者中判为惯用/比喻的比例）。
所以它能检验同一条规律，而不用换任务类型。

两路：
    type  [CLS] 习语本身            —— 不知道句子，只能凭这个词组的固有惯用度
    ctx   [CLS] 习语 [SEP] 上下文    —— 能看到它出现在什么句子里

划分按习语分组（同一习语不会同时出现在训练与验证），保证测的是对新习语的
泛化，而不是记住某个习语。

用法：
    python scripts/diag/magpie_probe.py --per-class 6000 --epochs 2
"""
import argparse
import collections
import io
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "_ext", "magpie", "MAGPIE_filtered_split_random.jsonl")
MODEL = os.path.join(ROOT, "data", "models", "bert-base-uncased")
OUT = os.path.join(ROOT, "results", "diag")

PREP = set("""in on at by under off behind over for with to out up from of into about above across after
against along among around as before below beneath beside between beyond during except inside like near onto
outside past since through throughout till toward towards until upon within without down back away""".split())
VERB = set("""go take get come make turn have break keep play fall give do bring put run set hold look see find
carry catch cut draw drive drop eat feel fight fill follow hit jump kick lead leave let live lose meet move pass
pay pick pull push raise reach read ride ring rise roll say sell send shoot show sit sleep speak spend split
spread spring stand start stay steal stick strike swear sweep swim swing teach tell think throw touch try walk
wash watch wear win work write bear beat begin bend bet bind bite blow burn burst buy cast choose climb close
cook cost cover deal dig die end enjoy enter explain express face fail feed fetch fly fold forget forgive freeze
gain gather grow hang happen hear heat help hide hurt improve include increase join judge know land laugh lay
lend lie lift light list listen mark marry mean mention mind miss name need notice offer open order own prove
provide quit rain record remain remember rent repeat reply report rest return rob save search seem serve share
shift shine shout shut sing sink sort sound stare state step stop study succeed suffer suggest supply support
suppose survive talk taste tear thank travel treat trust type understand use visit wait wake want warn waste
wave weigh welcome wish wonder worry""".split())


def cls_of(idiom):
    f = idiom.split()[0].lower().strip(".,")
    if f in PREP:
        return "P"
    if f in VERB:
        return "V"
    return "N"


def load(per_class, seed=11):
    by_cls = collections.defaultdict(list)
    for ln in io.open(SRC, encoding="utf-8"):
        r = json.loads(ln)
        d = r["label_distribution"]
        s = d.get("i", 0.0) + d.get("f", 0.0)
        by_cls[cls_of(r["idiom"])].append({
            "idiom": r["idiom"],
            "text": " ".join(r["context"]),
            "y": s,
            "cls": cls_of(r["idiom"]),
            "group": r["idiom"].lower(),
        })
    rng = random.Random(seed)
    rows = []
    for c, v in by_cls.items():
        rng.shuffle(v)
        rows.extend(v[:per_class])
    rng.shuffle(rows)
    return rows


def split_by_group(rows, frac=0.2):
    groups = sorted(set(r["group"] for r in rows))
    random.Random(5).shuffle(groups)
    cut = int(len(groups) * (1 - frac))
    tr_g, va_g = set(groups[:cut]), set(groups[cut:])
    tr = [r for r in rows if r["group"] in tr_g]
    va = [r for r in rows if r["group"] in va_g]
    return tr, va


class DS(Dataset):
    def __init__(self, rows, kind, tok, maxlen=160):
        self.rows, self.kind, self.tok, self.maxlen = rows, kind, tok, maxlen

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.kind == "type":
            a, b = r["idiom"], None
        else:
            a, b = r["idiom"], r["text"]
        enc = self.tok(a, b, truncation=True, max_length=self.maxlen,
                       padding="max_length", return_tensors="pt")
        return {k: t.squeeze(0) for k, t in enc.items()}, torch.tensor(r["y"], dtype=torch.float)


class Reg(nn.Module):
    def __init__(self):
        super().__init__()
        self.bert = AutoModel.from_pretrained(MODEL)
        self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(self.bert.config.hidden_size, 1))

    def forward(self, **enc):
        return self.head(self.bert(**enc).last_hidden_state[:, 0]).squeeze(-1)


def run(kind, tr, va, tok, dev, epochs, bs, lr, seed=13):
    torch.manual_seed(seed)
    model = Reg().to(dev)
    dl = DataLoader(DS(tr, kind, tok), batch_size=bs, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total = max(1, len(dl) * epochs)
    sch = get_linear_schedule_with_warmup(opt, int(total * 0.1), total)
    lossf = nn.SmoothL1Loss()
    for ep in range(epochs):
        model.train()
        tot, n = 0.0, 0
        for enc, y in dl:
            enc = {k: v.to(dev) for k, v in enc.items()}
            y = y.to(dev)
            opt.zero_grad()
            loss = lossf(model(**enc), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            tot += float(loss) * len(y)
            n += len(y)
        print("    %s epoch %d loss %.4f" % (kind, ep + 1, tot / n))
    model.eval()
    out = []
    dl2 = DataLoader(DS(va, kind, tok), batch_size=64, shuffle=False)
    with torch.no_grad():
        for enc, _ in dl2:
            enc = {k: v.to(dev) for k, v in enc.items()}
            out.extend(model(**enc).cpu().numpy().tolist())
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=6000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--out", default=os.path.join(OUT, "magpie_probe.json"))
    a = ap.parse_args()

    rows = load(a.per_class)
    tr, va = split_by_group(rows)
    print("抽样 %d 条；按习语分组划分：train %d 条 / %d 习语，val %d 条 / %d 习语"
          % (len(rows), len(tr), len(set(r["group"] for r in tr)),
             len(va), len(set(r["group"] for r in va))))
    print("验证集类别分布", collections.Counter(r["cls"] for r in va))

    tok = AutoTokenizer.from_pretrained(MODEL)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"pred": {}, "human": [r["y"] for r in va],
           "group": [r["group"] for r in va], "cls": [r["cls"] for r in va],
           "idiom": [r["idiom"] for r in va], "n_train": len(tr), "n_val": len(va)}
    for kind in ["type", "ctx"]:
        t0 = time.time()
        print("[%s] 训练 ..." % kind)
        p = run(kind, tr, va, tok, dev, a.epochs, a.bs, a.lr)
        rmse = math.sqrt(float(((p - np.array(res["human"])) ** 2).mean()))
        print("  %s val_rmse %.4f pred_sd %.3f 用时 %.0fs" % (kind, rmse, float(np.std(p)), time.time() - t0))
        res["pred"][kind] = p.tolist()

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, io.open(a.out, "w", encoding="utf-8"), ensure_ascii=False)
    print("写入 %s" % a.out)


if __name__ == "__main__":
    main()
