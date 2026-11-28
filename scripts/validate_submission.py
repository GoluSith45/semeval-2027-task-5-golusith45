# -*- coding: utf-8 -*-
r"""
validate_submission.py —— 在打包前把提交文件按官方要求逐条核对。

官方要求（00_官方信息中文摘要.md 第六节）：
  1. 单个 zip
  2. 内含 [language]-[task]-pred.tsv
  3. 无表头
  4. 名词复合词 3 列：ContextID / modifier / head
     小品词动词 2 列：ContextID / 单值
  5. 数值落在 0–5

这个脚本检查的是「格式」，不是「分数好坏」。给一个参考 TSV（dev 或 trial）时，
还会核对 ID 集合是否一一对应、有没有缺行或多行。

用法：
    python scripts/validate_submission.py --zip submission.zip --ref data/en-nn-train-dev.tsv --name en-nn-pred.tsv
    python scripts/validate_submission.py --tsv submissions/test/en-nn-pred.tsv --ref data/en-nn-train-dev.tsv
"""

import argparse
import csv
import io
import os
import sys
import zipfile


def read_ids(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig"), delimiter="\t"))
    return [r["ContextID"] for r in rows]


def check_tsv(text, name, ref_ids):
    problems = []
    lines = [l for l in text.replace("\r\n", "\n").split("\n") if l.strip()]
    if not lines:
        return ["文件是空的"], 0

    first = lines[0].split("\t")
    if first[0].strip().lower() in ("contextid", "id"):
        problems.append("第一行像表头（%s），官方要求无表头" % first[0])

    want = 3 if "-nn-" in name else 2
    ids, bad_num, bad_col, dup = [], 0, 0, 0
    seen = set()
    for i, line in enumerate(lines, 1):
        parts = line.split("\t")
        if len(parts) != want:
            bad_col += 1
            if bad_col <= 3:
                problems.append("第 %d 行列数 %d，应为 %d" % (i, len(parts), want))
            continue
        cid = parts[0].strip()
        if cid in seen:
            dup += 1
        seen.add(cid)
        ids.append(cid)
        for v in parts[1:]:
            try:
                f = float(v)
                if f < 0 or f > 5:
                    bad_num += 1
            except ValueError:
                bad_num += 1
    if bad_col > 3:
        problems.append("列数不符的行共 %d 行" % bad_col)
    if dup:
        problems.append("重复 ContextID %d 个" % dup)
    if bad_num:
        problems.append("非数值或越界单元格 %d 个" % bad_num)

    if ref_ids:
        miss = set(ref_ids) - set(ids)
        extra = set(ids) - set(ref_ids)
        if miss:
            problems.append("缺 %d 个 ID，例如 %s" % (len(miss), sorted(miss)[:3]))
        if extra:
            problems.append("多 %d 个 ID，例如 %s" % (len(extra), sorted(extra)[:3]))
        if len(ids) != len(ref_ids):
            problems.append("行数 %d，参考 %d" % (len(ids), len(ref_ids)))
    return problems, len(ids)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip")
    ap.add_argument("--tsv")
    ap.add_argument("--ref", help="参考 TSV，用来核对 ID 集合")
    ap.add_argument("--name", default="en-nn-pred.tsv", help="zip 内要检查的文件名")
    args = ap.parse_args()

    ref_ids = read_ids(args.ref) if args.ref else []

    if args.zip:
        if not os.path.exists(args.zip):
            print("[错误] 找不到 " + args.zip)
            return
        with zipfile.ZipFile(args.zip) as z:
            names = z.namelist()
            print("zip 内容：", names)
            bad = [n for n in names if not n.endswith("-pred.tsv")]
            if bad:
                print("[警告] 以下文件不符合 [language]-[task]-pred.tsv：", bad)
            for n in names:
                if not n.endswith("-pred.tsv"):
                    continue
                text = z.read(n).decode("utf-8-sig")
                probs, nrow = check_tsv(text, n, ref_ids if n == args.name else [])
                print("\n%s：%d 行" % (n, nrow))
                print("  结论：" + ("通过格式检查" if not probs else "发现 %d 个问题" % len(probs)))
                for p in probs:
                    print("   - " + p)
        return

    if not args.tsv:
        print("给 --zip 或 --tsv 其中之一。")
        return
    text = open(args.tsv, encoding="utf-8-sig").read()
    probs, nrow = check_tsv(text, os.path.basename(args.tsv), ref_ids)
    print("%s：%d 行" % (args.tsv, nrow))
    print("结论：" + ("通过格式检查" if not probs else "发现 %d 个问题" % len(probs)))
    for p in probs:
        print(" - " + p)


if __name__ == "__main__":
    main()
