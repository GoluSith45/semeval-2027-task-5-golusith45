# -*- coding: utf-8 -*-
r"""
make_submission.py —— 生成符合官方格式的提交包。

官方要求：
  - 单个 zip
  - 内含 [language]-[task]-pred.tsv
  - 无表头
  - 每行制表符分隔：ContextID <tab> modifier分 <tab> head分   （名词复合词）
                     ContextID <tab> 单值                        （小品词动词）

用法：
    python scripts\make_submission.py --pred results\en-nn-test-v2.csv --lang en --task nn
    python scripts\make_submission.py --pred results\en-pv-test-v2.csv --lang en --task pv

如果要一次打包多个文件（交全量用）：
    python scripts\make_submission.py --pack-all
"""

import os
import sys
import csv
import zipfile
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def read_pred_csv(path):
    rows = []
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = row.get("ContextID")
            if cid is None:
                continue
            m = row.get("pred_mod", "")
            h = row.get("pred_head", "")
            rows.append((cid, m, h))
    return rows


def check_scores(rows, is_pv):
    bad = 0
    for cid, m, h in rows:
        vals = [h] if is_pv else [m, h]
        if is_pv:
            vals = [m if m not in ("", None) else h]
        for v in vals:
            if v in ("", None):
                bad += 1
                continue
            try:
                fv = float(v)
                if fv < 0 or fv > 5:
                    bad += 1
            except ValueError:
                bad += 1
    return bad


def make_one(pred_csv, lang, task, out_dir):
    is_pv = (task == "pv")
    rows = read_pred_csv(pred_csv)
    if not rows:
        print(f"[跳过] {pred_csv} 是空的")
        return None

    os.makedirs(out_dir, exist_ok=True)
    fname = f"{lang}-{task}-pred.tsv"
    outpath = os.path.join(out_dir, fname)

    with open(outpath, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        for cid, m, h in rows:
            if is_pv:
                v = m if m not in ("", None) else h
                w.writerow([cid, v])
            else:
                w.writerow([cid, m, h])

    bad = check_scores(rows, is_pv)
    print(f"\n已生成：{outpath}")
    print(f"  行数：{len(rows)}")
    print(f"  列数：{'2（ID+单值）' if is_pv else '3（ID+mod+head）'}")
    print(f"  表头：无（正确）")
    if bad:
        print(f"  [警告] {bad} 个单元格为空或超出 0-5 范围，请检查")
    else:
        print(f"  分数范围：全部在 0-5 之间（正常）")

    # 打印前两行方便肉眼确认
    with open(outpath, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= 2:
                break
            print("  样例：" + line.rstrip().replace("\t", " <TAB> "))
    return outpath


def pack(out_dir, zip_path):
    files = [f for f in os.listdir(out_dir) if f.endswith("-pred.tsv")]
    if not files:
        print("[错误] 没有可打包的 *-pred.tsv 文件")
        return
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for f in files:
            z.write(os.path.join(out_dir, f), arcname=f)
    print(f"\n已打包：{zip_path}")
    print(f"  内含 {len(files)} 个文件：{files}")
    print(f"  大小：{os.path.getsize(zip_path)/1024:.1f} KB")
    print("\n这个 zip 就是你要上传到 CodaBench 的东西。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", help="预测结果 csv")
    ap.add_argument("--lang", choices=["en", "de"], help="语言")
    ap.add_argument("--task", choices=["nn", "pv"], help="任务类型")
    ap.add_argument("--pack-all", action="store_true", help="把 submission 目录下所有 pred.tsv 打包")
    args = ap.parse_args()

    out_dir = os.path.join(config.ROOT, "submission")
    zip_path = os.path.join(config.ROOT, "submission.zip")

    if args.pack_all:
        pack(out_dir, zip_path)
        return

    if not (args.pred and args.lang and args.task):
        print("用法：")
        print("  python scripts\\make_submission.py --pred results\\en-nn-test.csv --lang en --task nn")
        print("  python scripts\\make_submission.py --pack-all")
        return

    if not os.path.exists(args.pred):
        print("[错误] 找不到预测文件：" + args.pred)
        return

    p = make_one(args.pred, args.lang, args.task, out_dir)
    if p:
        print("\n下一步（确认无误后打包）：")
        print("  python scripts\\make_submission.py --pack-all")


if __name__ == "__main__":
    main()
