# -*- coding: utf-8 -*-
r"""
make_dev.py —— 从 train 里切出本地自评用的 dev 集。

为什么需要它：官方 test 文件把答案列删掉了，你没法在本地算分。
所以必须自己从 train 里切一份带答案的 dev 出来。

关键：按【目标词】为单位切，不是按句子切。
因为官方就是这么切的（同一个词的所有例句全在同一侧）。
如果按句子切，同一个词的其他句子还在训练集里，会让你高估成绩。

用法：
    python scripts\make_dev.py
    python scripts\make_dev.py --ratio 0.2 --seed 42

输出（写到 data/ 下）：
    xxx-dev.tsv        dev 集，带答案，你的本地考卷
    xxx-trainonly.tsv  剩下的部分，可用于 few-shot 示例
"""

import os
import sys
import csv
import glob
import random
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

DATA_DIR = config.DATA_DIR


def read_tsv(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            return rows[0], rows[1:]
        except UnicodeDecodeError:
            continue
    raise RuntimeError("编码识别失败：" + path)


def write_tsv(path, header, rows):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(header)
        w.writerows(rows)


def split_file(path, ratio, seed):
    header, rows = read_tsv(path)
    cols = [c.strip() for c in header]

    # 找目标词列
    if "Compound" in cols:
        key = "Compound"
    elif "ParticleVerb" in cols:
        key = "ParticleVerb"
    else:
        print(f"  [跳过] {os.path.basename(path)}：找不到目标词列")
        return None

    ki = cols.index(key)
    targets = []
    for r in rows:
        if len(r) > ki and r[ki] not in targets:
            targets.append(r[ki])

    if len(targets) < 5:
        print(f"  [跳过] {os.path.basename(path)}：只有 {len(targets)} 个目标词，太少")
        return None

    rnd = random.Random(seed)
    shuffled = targets[:]
    rnd.shuffle(shuffled)
    n_dev = max(1, int(round(len(targets) * ratio)))
    dev_targets = set(shuffled[:n_dev])

    dev_rows = [r for r in rows if len(r) > ki and r[ki] in dev_targets]
    rest_rows = [r for r in rows if len(r) > ki and r[ki] not in dev_targets]

    base = os.path.splitext(path)[0]
    dev_path = base + "-dev.tsv"
    rest_path = base + "-trainonly.tsv"

    write_tsv(dev_path, header, dev_rows)
    write_tsv(rest_path, header, rest_rows)

    print(f"  {os.path.basename(path)}")
    print(f"    目标词 {len(targets)} 个 -> dev {len(dev_targets)} 个 / 训练 {len(targets)-len(dev_targets)} 个")
    print(f"    句子   {len(rows)} 行 -> dev {len(dev_rows)} 行 / 训练 {len(rest_rows)} 行")
    print(f"    输出：{os.path.basename(dev_path)}, {os.path.basename(rest_path)}")
    return dev_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ratio", type=float, default=0.2, help="dev 比例，默认 0.2（与官方 80/20 一致）")
    ap.add_argument("--seed", type=int, default=42, help="随机种子，固定它保证可复现")
    ap.add_argument("--pattern", default="*-train.tsv", help="要切分的文件模式")
    args = ap.parse_args()

    print("\n=== 切分 dev 集 ===")
    print(f"目录：{DATA_DIR}")
    print(f"比例：dev {args.ratio:.0%} / 训练 {1-args.ratio:.0%}    种子：{args.seed}\n")

    files = sorted(glob.glob(os.path.join(DATA_DIR, args.pattern)))
    if not files:
        files = sorted(glob.glob(os.path.join(DATA_DIR, "*", args.pattern)))

    if not files:
        print(f"[错误] 没找到匹配 {args.pattern} 的文件。")
        print("       请确认训练数据已放在 data\\ 下，且文件名里含 'train'。")
        print("       当前目录内容：")
        if os.path.isdir(DATA_DIR):
            for x in os.listdir(DATA_DIR):
                print("         " + x)
        return

    done = 0
    for f in files:
        if split_file(f, args.ratio, args.seed):
            done += 1

    print(f"\n完成：{done} 个文件已切分。")
    if done:
        print("\n下一步：")
        print("  python scripts\\run_llm.py --input data\\en-nn-train-dev.tsv --prompt prompts\\v2_etymology.txt --out results\\en-nn-dev-v2.csv")


if __name__ == "__main__":
    main()
