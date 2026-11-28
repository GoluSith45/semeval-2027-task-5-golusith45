# -*- coding: utf-8 -*-
"""清点外部资源对数据集词表的实际覆盖。

为什么需要这张表：词表型资源（词典、历时向量、词源表）的覆盖上限就是数据集
里出现过的不同词数。数据集有 9,825 句，但不同成分词只有几百个，所以「只做了
四五百个词」和「做完了」是同一件事，必须用比例说清，不能用条数说。

四类资源各自回答一个问题：
  1. kaikki 词典 —— 有多少成分词能查到义项数；
  2. 词源表 —— 有多少词组两个成分都有词源链；
  3. 历时向量词表 —— 有多少成分词在早晚期两个词表里都在；
  4. 训练/自评划分 —— 自评集里有多少成分词是训练集没见过的（衡量资源到
     测试集上的覆盖率会掉多少）。

用法：
    python scripts/sem/resource_coverage.py
"""
import collections
import csv
import glob
import json
import os
import pickle
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))

TRACKS = [
    ("en-nn", "Mod", "Head"),
    ("de-nn", "Mod", "Head"),
    ("en-pv", "Base", "Particle"),
    ("de-pv", "Base", "Particle"),
]
FILES = {
    "train": "%s-train.tsv",
    "dev": "%s-train-dev.tsv",
    "trainonly": "%s-train-trainonly.tsv",
}


def read_tsv(name):
    path = os.path.join(ROOT, "data", name)
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def components(rows, cols):
    """返回 (词频 Counter, 词组类型集合)"""
    cnt = collections.Counter()
    types = set()
    for r in rows:
        for c in cols:
            w = (r.get(c) or "").strip().lower()
            if w:
                cnt[w] += 1
        types.add((r.get("Compound") or r.get("ParticleVerb") or "").strip())
    return cnt, types


def kaikki_words():
    out = set()
    for p in glob.glob(os.path.join(ROOT, "data", "etym", "kaikki", "*.jsonl")):
        out.add(os.path.basename(p)[:-6].replace("_", " ").lower().strip())
    return out


def vocab(path):
    with open(os.path.join(ROOT, path), "rb") as f:
        return set(str(w).lower() for w in pickle.load(f))


def main():
    w = 78
    print("=" * w)
    print("一  数据集本身的规模：句子多，词少")
    print("-" * w)
    print("%-6s %8s %8s %10s %10s" % ("单元", "句数", "词组类型", "成分词", "成分词次"))
    lang_cnt = collections.defaultdict(collections.Counter)
    lang_rows = collections.defaultdict(int)
    for tag, a, b in TRACKS:
        rows = read_tsv(FILES["train"] % tag)
        cnt, types = components(rows, (a, b))
        print("%-6s %8d %8d %10d %10d" % (tag, len(rows), len(types), len(cnt), sum(cnt.values())))
        lang_cnt[tag[:2]].update(cnt)
        lang_rows[tag[:2]] += len(rows)

    print()
    print("按语言合并（英两个单元、德两个单元）：")
    for lang in ("en", "de"):
        print("  %s  %d 句  %d 个不同成分词  %d 个成分词次"
              % (lang, lang_rows[lang], len(lang_cnt[lang]), sum(lang_cnt[lang].values())))

    print()
    print("=" * w)
    print("二  四类资源对成分词的覆盖")
    print("-" * w)
    kw = kaikki_words()
    print("kaikki 词条文件：%d 个" % len(kw))

    for lang in ("en", "de"):
        cnt = lang_cnt[lang]
        hit = set(cnt) & kw
        tok = sum(v for k, v in cnt.items() if k in hit)
        print("  kaikki %s：%d/%d 个词，覆盖 %.2f%% 的成分词次"
              % (lang, len(hit), len(cnt), 100.0 * tok / sum(cnt.values())))
        miss = sorted(set(cnt) - kw)
        if miss:
            print("    缺：%s%s" % ("、".join(miss[:8]), " 等" if len(miss) > 8 else ""))

    en_v = vocab("data/sem/coha-word/1900-vocab.pkl") & vocab("data/sem/coha-word/2000-vocab.pkl")
    de_v = vocab("data/sem/ger-all/1900-vocab.pkl") & vocab("data/sem/ger-all/1990-vocab.pkl")
    for lang, v in (("en", en_v), ("de", de_v)):
        cnt = lang_cnt[lang]
        hit = set(cnt) & v
        tok = sum(x for k, x in cnt.items() if k in hit)
        print("  历时向量 %s：%d/%d 个词，覆盖 %.2f%% 的成分词次"
              % (lang, len(hit), len(cnt), 100.0 * tok / sum(cnt.values())))

    print()
    with open(os.path.join(ROOT, "data", "etym", "compound_etym.tsv"), encoding="utf-8-sig") as f:
        et = list(csv.DictReader(f, delimiter="\t"))
    by_unit = collections.Counter(r["unit"] for r in et)
    blank = sum(1 for r in et if not r["a_langs"].strip() or not r["b_langs"].strip())
    print("词源表：%d 个词组（%s），其中 %d 个有一条成分链为空"
          % (len(et), "、".join("%s %d" % (k, v) for k, v in sorted(by_unit.items())), blank))
    for tag in ("en-nn", "en-pv"):
        _, types = components(read_tsv(FILES["train"] % tag), ("Mod", "Head"))
        have = set(r["target"] for r in et if r["unit"] == tag)
        print("  %s：%d/%d 个词组有词源条目" % (tag, len(types & have), len(types)))
    print("  德语：0 个（未建词源表，也没有德语词典层）")

    print()
    print("=" * w)
    print("三  自评集里的成分词有多少是训练集没见过的（资源到测试集会掉多少）")
    print("-" * w)
    for tag, a, b in TRACKS:
        tr = read_tsv(FILES["trainonly"] % tag)
        dv = read_tsv(FILES["dev"] % tag)
        seen, _ = components(tr, (a, b))
        cnt, _ = components(dv, (a, b))
        tok = sum(cnt.values())
        hit = sum(v for k, v in cnt.items() if k in seen)
        print("  %-6s 自评集成分词次 %4d，训练集见过 %4d（%.1f%%），未见 %d 个不同词"
              % (tag, tok, hit, 100.0 * hit / tok, len(set(cnt) - set(seen))))


if __name__ == "__main__":
    main()
