# -*- coding: utf-8 -*-
r"""
baseline_constituent.py —— 成分词先验基线（Baseline B1）。

【它算什么】
不用任何大模型，只用训练集里"某个词作为 modifier（或 head）时，历史上平均拿多少分"，
去预测 dev 里新句子。遇到没见过的词就退回全局均值。

【为什么这个基线必须存在】
1. 官方 80/20 是在"目标表达"层面切的，test 里的 compound 不会出现在 train 里。
   所以"直接查这个 compound 的历史均分"是作弊且无效的。
2. 但 compound 的**组成词**（air / pressure）大概率在 train 里出现过。
   用组成词的历史均分做先验，是合法且可泛化的。
3. 它给出一个诚实的下限：如果你的 LLM 方案打不过这个基线，说明 Prompt 没起作用。

【用法】
    python scripts\baseline_constituent.py
    python scripts\baseline_constituent.py --dev data\en-nn-train-dev.tsv --train data\en-nn-train-trainonly.tsv

【输出】
    results\baseline-<dev文件名>.csv，格式与 run_llm.py 一致，可直接喂给 score.py
"""

import os
import sys
import csv
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def read_tsv(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            return [c.strip() for c in rows[0]], rows[1:]
        except UnicodeDecodeError:
            continue
    raise RuntimeError("编码识别失败：" + path)


def build_priors(train_path):
    """从训练侧统计每个成分词的历史均分。

    nn（名词复合词）：Mod 词用 ModAvg、Head 词用 HeadAvg，两个先验互相独立。
    pv（小品词动词）：只有一个 Avg，所以分别统计 Base 词和 Particle 词的
        历史 Avg，预测时取两者平均，作为一个先验使用。
        两列输出同一个值，便于直接喂给 score.py。
    """
    cols, rows = read_tsv(train_path)
    idx = {c: i for i, c in enumerate(cols)}
    is_nn = ("ModAvg" in idx) and ("HeadAvg" in idx)
    is_pv = ("Avg" in idx) and ("Base" in idx) and ("Particle" in idx)
    if not (is_nn or is_pv):
        raise RuntimeError("训练侧列名既不像 nn 也不像 pv：" + str(cols))

    mod_sum = defaultdict(float)
    mod_cnt = defaultdict(int)
    head_sum = defaultdict(float)
    head_cnt = defaultdict(int)
    all_mod = all_head = 0.0
    n = 0

    for r in rows:
        try:
            if is_nn:
                m = float(r[idx["ModAvg"]])
                h = float(r[idx["HeadAvg"]])
                mod_word = r[idx["Mod"]].strip().lower()
                head_word = r[idx["Head"]].strip().lower()
            else:
                m = h = float(r[idx["Avg"]])
                mod_word = r[idx["Base"]].strip().lower()
                head_word = r[idx["Particle"]].strip().lower()
        except (KeyError, ValueError, IndexError):
            continue
        mod_sum[mod_word] += m
        mod_cnt[mod_word] += 1
        head_sum[head_word] += h
        head_cnt[head_word] += 1
        all_mod += m
        all_head += h
        n += 1

    if n == 0:
        raise RuntimeError("训练侧没有可用行：" + train_path)
    return {
        "kind": "nn" if is_nn else "pv",
        "mod": {w: mod_sum[w] / mod_cnt[w] for w in mod_cnt},
        "head": {w: head_sum[w] / head_cnt[w] for w in head_cnt},
        "mod_cnt": dict(mod_cnt),
        "head_cnt": dict(head_cnt),
        "global_mod": all_mod / n,
        "global_head": all_head / n,
        "n": n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", default=os.path.join(config.DATA_DIR, "en-nn-train-dev.tsv"))
    ap.add_argument("--train", default=os.path.join(config.DATA_DIR, "en-nn-train-trainonly.tsv"))
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    for p in (args.dev, args.train):
        if not os.path.exists(p):
            print("[错误] 找不到文件：" + p)
            print("       先跑 python scripts\\make_dev.py 生成 dev / trainonly。")
            return

    pri = build_priors(args.train)
    cols, rows = read_tsv(args.dev)
    idx = {c: i for i, c in enumerate(cols)}

    out = args.out or os.path.join(
        config.RESULT_DIR,
        "baseline-" + os.path.splitext(os.path.basename(args.dev))[0] + ".csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    hit_mod = hit_head = 0
    with open(out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["ContextID", "pred_mod", "pred_head"])
        for r in rows:
            if pri["kind"] == "nn":
                mw = r[idx["Mod"]].strip().lower()
                hw = r[idx["Head"]].strip().lower()
            else:
                mw = r[idx["Base"]].strip().lower()
                hw = r[idx["Particle"]].strip().lower()
            pm = pri["mod"].get(mw)
            ph = pri["head"].get(hw)
            if pm is None:
                pm = pri["global_mod"]
            else:
                hit_mod += 1
            if ph is None:
                ph = pri["global_head"]
            else:
                hit_head += 1
            if pri["kind"] == "pv":
                # PV 只有一个分数：取两个成分先验的均值，两列写同一个值
                v = round((pm + ph) / 2.0, 3)
                w.writerow([r[idx["ContextID"]], v, v])
            else:
                w.writerow([r[idx["ContextID"]], round(pm, 3), round(ph, 3)])

    n = len(rows)
    print("\n=== 成分词先验基线（%s）===" % pri["kind"])
    print("训练侧：%s（%d 行，%d 个左成分、%d 个右成分有统计）"
          % (os.path.basename(args.train), pri["n"], len(pri["mod"]), len(pri["head"])))
    print("待预测：%s（%d 行）" % (os.path.basename(args.dev), n))
    print("命中率：左成分 %.1f%%   右成分 %.1f%%"
          % (100.0 * hit_mod / n if n else 0, 100.0 * hit_head / n if n else 0))
    print("兜底均值：左 %.3f   右 %.3f" % (pri["global_mod"], pri["global_head"]))
    print("输出：%s" % out)
    print("\n下一步：")
    print("  python scripts\\score.py --pred %s --gold %s" % (out, args.dev))


if __name__ == "__main__":
    main()
