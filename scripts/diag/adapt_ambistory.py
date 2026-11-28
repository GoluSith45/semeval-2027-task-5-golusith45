#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""把 AmbiStory（SemEval-2026 Task 5）转成 gain_decomp 能吃的那张表。

分组键用 homonym（同一个歧义词的不同故事算一组），这正是「词身份 vs 句内上下文」
所要的那个分组：同一词换故事，人工分怎么变。

同时输出两列方便分层看：sense（候选词义）与 pos（该词在句中实际充当的成分）。

词性不是查词典查出来的潜在词性，而是这个词在 AmbiStory 那句固定 sentence 里
实际做的成分。判定依据写在 pos_evidence 里（句中前一个词 + 屈折形态），可以逐条核。

用法：
    python scripts/diag/adapt_ambistory.py --split dev
"""
import argparse
import io
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "_ext", "ambistory", "data")
OUT = os.path.join(ROOT, "results", "diag")

# 该词在句中的实际成分。依据：句中位置 + 前一词 + 屈折形态。
# N = 名词性（冠词/介词/形容词后，作主语宾语）；V = 动词性（作谓语）；
# A = 形容词性（系动词后作表语，或名词前作定语）；R = 副词/小品词。
POS = {
    # --- 名词性 ---
    "bank": "N", "bill": "N", "blaze": "N", "branch": "N", "fallout": "N",
    "fledgling": "N", "goal": "N", "guts": "N", "identities": "N", "log": "N",
    "logs": "N", "hops": "N", "peach": "N", "picture": "N", "pile": "N",
    "plant": "N", "point": "N", "reservation": "N", "reservations": "N",
    "sage": "N", "star": "N", "stars": "N", "suit": "N", "suits": "N",
    "tip": "N", "tips": "N", "track": "N", "trailer": "N", "try": "N",
    "vision": "N",
    # --- 动词性 ---
    "coached": "V", "croak": "V", "croaked": "V", "docked": "V", "draw": "V",
    "drawing": "V", "drawn": "V", "dribbled": "V", "dribbling": "V",
    "fiddle": "V", "fiddling": "V", "flop": "V", "pay": "V", "pick": "V",
    "pictured": "V", "snorted": "V", "tipped": "V",
    # --- 形容词性 ---
    "comfortable": "A", "flexible": "A", "mean": "A", "rare": "A",
    # --- 副词 / 小品词 ---
    "downhill": "R", "underground": "A", "up": "R",
}

POS_ZH = {"N": "名词性", "V": "动词性", "A": "形容词性", "R": "副词/小品词"}


def window(sentence, word, k=2):
    w = sentence.split()
    for i, x in enumerate(w):
        if word.lower() in x.lower():
            return " ".join(w[max(0, i - k):i + k + 1])
    return sentence[:60]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    src = os.path.join(SRC, "%s.json" % a.split)
    data = json.load(io.open(src, encoding="utf-8"))
    if not isinstance(data, dict):
        raise SystemExit("期望 dict，实际 %s" % type(data).__name__)

    out = a.out or os.path.join(OUT, "ambistory_%s.jsonl" % a.split)
    d = os.path.dirname(os.path.abspath(out))
    if not os.path.isdir(d):
        os.makedirs(d)

    unknown = set()
    n = 0
    with io.open(out, "w", encoding="utf-8") as f:
        for sid, v in data.items():
            key = v["homonym"].lower()
            pos = POS.get(key)
            if pos is None:
                unknown.add(key)
                pos = "?"
            rec = {
                "group": key,                       # 分组键：歧义词
                "item": "%s|%s" % (sid, v.get("sample_id", sid)),
                "human": float(v["average"]),
                "meta": {
                    "pos": pos,
                    "pos_zh": POS_ZH.get(pos, "未判定"),
                    "pos_evidence": window(v["sentence"], v["homonym"]),
                    "sense": v["judged_meaning"],
                    "homonym_raw": v["homonym"],
                    "ending": v.get("ending", ""),
                    "stdev": v.get("stdev"),
                    "n_raters": len(v.get("choices") or []),
                },
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1

    print("写出 %s：%d 行" % (out, n))
    import collections
    c = collections.Counter(POS.get(v["homonym"].lower(), "?") for v in data.values())
    print("成分分布（按样本）：", {POS_ZH.get(k, k): c[k] for k in c})
    words = collections.Counter(POS.get(v["homonym"].lower(), "?")
                               for v in {v["homonym"].lower(): v for v in data.values()}.values())
    print("成分分布（按词）：  ", {POS_ZH.get(k, k): words[k] for k in words})
    if unknown:
        print("未判定词（%d 个）：%s" % (len(unknown), sorted(unknown)))


if __name__ == "__main__":
    main()
