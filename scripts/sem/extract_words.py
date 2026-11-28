# -*- coding: utf-8 -*-
"""从 HistWords 的 zip 里抽出目标词与锚点词的向量。

只抽需要的词，不整体加载：zip 内每个十年一个 txt（word2vec 文本格式，
首行 "词表大小 维度"），按词频降序。锚点取每个文件的前 N 个高频词，
用来做 Procrustes 对齐；目标词是四个数据单元里出现过的成分词。

用法：
    python scripts/sem/extract_words.py --zip data/sem/coha-word_sgns.zip --lang en
"""
import argparse
import csv
import json
import os
import sys
import time
import zipfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

UNITS = {
    "en": [("en-nn", "Compound", ("Mod", "Head")), ("en-pv", "ParticleVerb", ("Base", "Particle"))],
    "de": [("de-nn", "Compound", ("Mod", "Head")), ("de-pv", "ParticleVerb", ("Base", "Particle"))],
}


def load_targets(lang):
    """收集该语言四个单元（训练+dev）里出现过的全部成分词，保留原形。"""
    words = {}
    for unit, key, parts in UNITS[lang]:
        for split in ("train-trainonly", "train-dev"):
            p = os.path.join(ROOT, "data", "%s-%s.tsv" % (unit, split))
            if not os.path.exists(p):
                continue
            with open(p, encoding="utf-8-sig", newline="") as f:
                for r in csv.DictReader(f, delimiter="\t"):
                    for c in parts:
                        w = (r.get(c) or "").strip()
                        if w:
                            words.setdefault(w, set()).add(unit)
    return words


def variants(w):
    """一个词的候选写法。德语名词大写、动词小写，向量表未必一致，逐个试。"""
    out = [w, w.lower(), w.capitalize(), w.upper()]
    seen = []
    for x in out:
        if x and x not in seen:
            seen.append(x)
    return seen


def scan(zip_path, targets, anchor_n, log_every=200000):
    """返回 {decade: {word: np.array}}，以及每个十年的锚点词表。"""
    tz = zipfile.ZipFile(zip_path)
    members = sorted([n for n in tz.namelist() if n.lower().endswith(".txt")])
    print("zip 内 %d 个十年文件：%s ... %s" % (
        len(members), os.path.basename(members[0]), os.path.basename(members[-1])))

    # 目标词的所有写法都收，最后再映射回原形
    lookup = {}
    for w in targets:
        for v in variants(w):
            lookup.setdefault(v, set()).add(w)

    result = {}
    for m in members:
        decade = os.path.basename(m)[:-4]
        t0 = time.time()
        with tz.open(m) as f:
            head = f.readline().decode("utf-8", "ignore").split()
            if len(head) < 2:
                print("  跳过（首行异常）：%s" % m)
                continue
            dim = int(head[1])
            keep_words, keep_vecs = [], []
            for i, line in enumerate(f):
                if i < anchor_n:
                    sp = line.rstrip(b"\n").split(b" ")
                    if len(sp) < dim + 1:
                        continue
                    w = sp[0].decode("utf-8", "ignore")
                    keep_words.append(w)
                    keep_vecs.append(np.fromstring(b" ".join(sp[1:dim + 1]), dtype=np.float32, sep=" "))
                else:
                    sp = line.split(b" ", 1)
                    w = sp[0].decode("utf-8", "ignore")
                    if w in lookup:
                        keep_words.append(w)
                        rest = sp[1].rstrip(b"\n")
                        keep_vecs.append(np.fromstring(rest[:4000], dtype=np.float32, sep=" "))
                if log_every and i and i % log_every == 0:
                    print("    %s  %d 行  已收 %d 词" % (decade, i, len(keep_words)), flush=True)

        mat = np.vstack(keep_vecs) if keep_vecs else np.zeros((0, dim), np.float32)
        # L2 归一化，后面算余弦直接用点积
        n = np.linalg.norm(mat, axis=1, keepdims=True)
        n[n == 0] = 1.0
        mat = mat / n
        result[decade] = {"words": keep_words, "mat": mat}
        print("  %s：%d 词（含锚点）  %.1f 秒" % (decade, len(keep_words), time.time() - t0), flush=True)

    return result, lookup


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", required=True)
    ap.add_argument("--lang", required=True, choices=["en", "de"])
    ap.add_argument("--anchor_n", type=int, default=6000)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    targets = load_targets(a.lang)
    print("目标成分词（原形）：%d 个" % len(targets))

    data, lookup = scan(os.path.abspath(a.zip), list(targets), a.anchor_n)

    out = a.out or os.path.join(ROOT, "data", "sem", "%s_vectors.npz" % a.lang)
    save = {}
    for dec, d in data.items():
        save["w_" + dec] = np.array(d["words"], dtype=object)
        save["m_" + dec] = d["mat"]
    np.savez_compressed(out, **save)

    # 同时写一份覆盖报告：每个目标词在多少个十年里能找到
    cover = {}
    for w in targets:
        hit = []
        for dec, d in data.items():
            ws = set(d["words"])
            if any(v in ws for v in variants(w)):
                hit.append(dec)
        cover[w] = hit
    with open(os.path.join(ROOT, "data", "sem", "%s_coverage.json" % a.lang), "w", encoding="utf-8") as f:
        json.dump(cover, f, ensure_ascii=False, indent=1)

    full = sum(1 for w, h in cover.items() if len(h) >= len(data) - 2)
    none = [w for w, h in cover.items() if not h]
    print("\n覆盖：%d/%d 个词在几乎全部十年都能找到；完全找不到 %d 个" % (full, len(targets), len(none)))
    if none:
        print("  缺失示例：" + "、".join(none[:15]))
    print("已写出：" + out)


if __name__ == "__main__":
    main()
