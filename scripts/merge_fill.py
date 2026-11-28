# -*- coding: utf-8 -*-
r"""
merge_fill.py —— 把主预测与兜底预测合并成一个完整的预测文件。

为什么需要它：
    评测集的每个 ContextID 都必须出现在提交文件里。2026-11-24 的 en-nn 全量跑批
    有 8.8% 的行因为推理吃光 token 而失败；如果直接把这些行漏掉，提交文件就不完整，
    官方评分程序会报错或只算一部分。所以提交前必须做一次兜底补全。
    兜底用「成分词查表基线」（results/baseline-*.csv），它对训练数据是 100% 覆盖的，
    也是最保守的选择：补进去的行等于把该行退回地板，不会凭空造分。

用法：
    python scripts/merge_fill.py --main results/en-nn-dev-v4-full.csv ^
        --fallback results/baseline-en-nn-train-dev.csv ^
        --gold data/en-nn-train-dev.tsv --out results/en-nn-dev-v4-filled.csv
"""

import argparse
import csv
import os


def read(path):
    rows = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            cid = r.get("ContextID")
            if cid:
                rows[cid] = (r.get("pred_mod", "") or "", r.get("pred_head", "") or "")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", required=True)
    ap.add_argument("--fallback", required=True)
    ap.add_argument("--gold", required=True, help="决定需要覆盖哪些 ContextID 与顺序")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    main_rows = read(args.main)
    fb_rows = read(args.fallback)
    order = [r["ContextID"] for r in
             csv.DictReader(open(args.gold, encoding="utf-8-sig"), delimiter="\t")]

    filled = 0
    missing = 0
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ContextID", "pred_mod", "pred_head"])
        for cid in order:
            if cid in main_rows and any(main_rows[cid]):
                w.writerow([cid, main_rows[cid][0], main_rows[cid][1]])
            elif cid in fb_rows:
                w.writerow([cid, fb_rows[cid][0], fb_rows[cid][1]])
                filled += 1
            else:
                missing += 1

    print(f"需要覆盖 {len(order)} 行")
    print(f"  主预测提供 {len(order) - filled - missing} 行")
    print(f"  兜底补全   {filled} 行（{100.0*filled/max(1,len(order)):.1f}%）")
    print(f"  两边都没有 {missing} 行")
    print(f"输出：{args.out}")


if __name__ == "__main__":
    main()
