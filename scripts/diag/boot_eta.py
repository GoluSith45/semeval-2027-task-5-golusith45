#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""给 eta2 与 within_ratio 补按组重抽样的置信区间。

eta2 是比值，不能用正态近似；组内样本不独立，不能按样本抽。
这里按「组」整块重抽样，重算 eta2 与 within_ratio，取百分位区间。

用法：
    python scripts/diag/boot_eta.py
"""
import collections
import csv
import io
import json
import math
import os
import random
import statistics
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA = os.path.join(ROOT, "data")
RES = os.path.join(ROOT, "results", "diag")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def pct(xs, p):
    s = sorted(xs)
    k = (len(s) - 1) * p / 100.0
    lo, hi = int(math.floor(k)), int(math.ceil(k))
    return s[lo] if lo == hi else s[lo] * (hi - k) + s[hi] * (k - lo)


def eta2_of(groups):
    allv = [x for v in groups.values() for x in v]
    if len(allv) < 3:
        return float("nan")
    gm = sum(allv) / len(allv)
    sst = sum((x - gm) ** 2 for x in allv)
    ssb = sum(len(v) * (sum(v) / len(v) - gm) ** 2 for v in groups.values())
    sds = [statistics.stdev(v) for v in groups.values() if len(v) > 1]
    sd_all = math.sqrt(sst / (len(allv) - 1))
    return (ssb / sst if sst else float("nan"),
            (statistics.mean(sds) / sd_all) if sds and sd_all else float("nan"))


def boot(groups, n=2000, seed=20261126):
    names = list(groups.keys())
    rnd = random.Random(seed)
    e, w = [], []
    for _ in range(n):
        pick = [rnd.choice(names) for _ in names]
        g = collections.defaultdict(list)
        for i, nm in enumerate(pick):
            g["%s#%d" % (nm, i)] = groups[nm]
        a, b = eta2_of(g)
        if not math.isnan(a):
            e.append(a)
        if not math.isnan(b):
            w.append(b)
    return ([pct(e, 2.5), pct(e, 97.5)], [pct(w, 2.5), pct(w, 97.5)]) if e else (None, None)


def load_tsv(path, key, val):
    g = collections.defaultdict(list)
    with io.open(path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                g[r[key]].append(float(r[val]))
            except (ValueError, KeyError):
                pass
    return dict(g)


def show(name, groups):
    e, w = eta2_of(groups)
    ec, wc = boot(groups)
    print("%-24s 组%4d 样本%6d  eta2 %.4f [%.4f, %.4f]  within_ratio %.4f [%.4f, %.4f]"
          % (name, len(groups), sum(len(v) for v in groups.values()), e, ec[0], ec[1], w, wc[0], wc[1]))


def main():
    print("== ComPartMent（人工分，按复合词/小品词动词分组）==")
    for tag, fn, key, val in [
        ("en-nn Mod", "en-nn-train-dev.tsv", "Compound", "ModAvg"),
        ("en-nn Head", "en-nn-train-dev.tsv", "Compound", "HeadAvg"),
        ("en-pv", "en-pv-train-dev.tsv", "ParticleVerb", "Avg"),
        ("de-nn Mod", "de-nn-train-dev.tsv", "Compound", "ModAvg"),
        ("de-nn Head", "de-nn-train-dev.tsv", "Compound", "HeadAvg"),
        ("de-pv", "de-pv-train-dev.tsv", "ParticleVerb", "Avg"),
    ]:
        show(tag, load_tsv(os.path.join(DATA, fn), key, val))

    print("\n== AmbiStory（按歧义词分组）==")
    g = collections.defaultdict(list)
    pos = {}
    for ln in io.open(os.path.join(RES, "ambistory_dev.jsonl"), encoding="utf-8"):
        r = json.loads(ln)
        g[(r["meta"]["pos"], r["group"])].append(r["human"])
        pos[r["group"]] = r["meta"]["pos"]
    for p in ["N", "V"]:
        sub = {k[1]: v for k, v in g.items() if k[0] == p}
        show("歧义词-" + p, sub)

    print("\n== MAGPIE（按习语分组，验证集）==")
    mg = json.load(io.open(os.path.join(RES, "magpie_probe.json"), encoding="utf-8"))
    for cls in ["N", "V"]:
        sub = collections.defaultdict(list)
        for i, c in enumerate(mg["cls"]):
            if c == cls:
                sub[mg["group"][i]].append(mg["human"][i])
        show("习语-" + cls, dict(sub))


if __name__ == "__main__":
    main()
