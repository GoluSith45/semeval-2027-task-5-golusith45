# -*- coding: utf-8 -*-
r"""
analyze_failures.py —— 把跑批失败日志对齐回原数据，看失败和什么有关。

问题来源：2026-11-24 的 en-nn 全量跑批，728 条跑到 530 条时失败 63 条（12%）。
当时的猜测是「失败集中在长句」。这个脚本把猜测变成可核对的数字：
按句子长度分组算失败率，并给出失败组与成功组的长度分位数。

用法：
    python scripts/analyze_failures.py --fail logs/fail_en-nn-dev-v4-full_run1.log ^
        --gold data/en-nn-train-dev.tsv
"""

import argparse
import csv
import re
import statistics as st


def load_gold(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig"), delimiter="\t"))
    return {r["ContextID"]: r for r in rows}


def load_fail(path):
    bad = {}
    for line in open(path, encoding="utf-8", errors="replace"):
        parts = line.rstrip("\n").split("\t")
        if len(parts) >= 2:
            bad[parts[0]] = parts[1]
    return bad


def q(v, p):
    v = sorted(v)
    if not v:
        return float("nan")
    k = (len(v) - 1) * p
    f = int(k)
    c = min(f + 1, len(v) - 1)
    return v[f] + (v[c] - v[f]) * (k - f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fail", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--col", default="Context")
    args = ap.parse_args()

    gold = load_gold(args.gold)
    bad = load_fail(args.fail)

    ok_len, bad_len = [], []
    for cid, rec in gold.items():
        n = len(rec.get(args.col, ""))
        (bad_len if cid in bad else ok_len).append(n)

    print("失败条数 %d / 数据 %d（%.1f%%）" % (len(bad_len), len(gold),
                                            100.0 * len(bad_len) / max(1, len(gold))))
    print("失败类型：", ", ".join("%s %d" % (k, v) for k, v in
                                sorted({t: list(bad.values()).count(t)
                                        for t in set(bad.values())}.items())))
    print()
    print("按句子字符长度：")
    for name, v in (("成功", ok_len), ("失败", bad_len)):
        print("  %s n=%4d  中位 %5.0f  q25 %5.0f  q75 %5.0f  均值 %6.1f  最长 %5d"
              % (name, len(v), st.median(v), q(v, .25), q(v, .75),
                 sum(v) / max(1, len(v)), max(v) if v else 0))

    # 按长度四分位分组算失败率：这里用全体长度排序，避免用失败组自己定边界
    all_len = sorted(ok_len + bad_len)
    cuts = [q(all_len, x) for x in (.25, .5, .75)]
    print()
    print("按全体长度四分位分组：")
    for i in range(4):
        lo = 0 if i == 0 else cuts[i - 1]
        hi = cuts[i] if i < 3 else 10 ** 9
        ids = [cid for cid, rec in gold.items() if lo < len(rec.get(args.col, "")) <= hi]
        nb = sum(1 for cid in ids if cid in bad)
        print("  第%d组 %4.0f–%4.0f 字符  n=%4d  失败 %3d  %5.1f%%"
              % (i + 1, lo, min(hi, max(all_len)), len(ids), nb,
                 100.0 * nb / max(1, len(ids))))

    # 历史句 vs 现代句：用引文标记粗略区分（例句里带年份/引号来源）
    def looks_historical(s):
        return bool(re.search(r"\b(1[5-9]\d\d|20[0-2]\d)\b", s)) or '"' in s or "“" in s
    grp = {"含年份或引号": [[], []], "其余": [[], []]}
    for cid, rec in gold.items():
        g = grp["含年份或引号" if looks_historical(rec.get(args.col, "")) else "其余"]
        (g[1] if cid in bad else g[0]).append(1)
    print()
    print("按是否带引文标记：")
    for k, (o, b) in grp.items():
        print("  %-10s 总数 %4d  失败 %3d  %5.1f%%" % (k, len(o) + len(b), len(b),
                                                     100.0 * len(b) / max(1, len(o) + len(b))))


if __name__ == "__main__":
    main()
