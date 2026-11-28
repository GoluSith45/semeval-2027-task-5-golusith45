# -*- coding: utf-8 -*-
"""打印一行句子从两路原始分到融合名次的具体计算过程。

输入：ContextID=11227 在模型打分结果和 BERT 偏移结果里的两条记录。
输出：原始分、各自的百分位名次、按权重平均后的融合名次。

python scripts/sem/show_fusion_row.py
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from drift_corr import rankdata  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CID = "11227"


def pct(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


prompt = {}
for r in csv.reader(open(os.path.join(ROOT, "results/en-nn-dev-v6dec-full.csv"), encoding="utf-8-sig")):
    if len(r) >= 3:
        try:
            prompt[r[0]] = (float(r[1]), float(r[2]))
        except ValueError:
            pass

bert = {}
for r in csv.DictReader(open(os.path.join(ROOT, "results/bert_base_en_nn.csv"), encoding="utf-8-sig")):
    if int(r["layer"]) == 10:
        bert[r["ContextID"]] = (float(r["shift_mod"]), float(r["shift_head"]))

ids = [i for i in prompt if i in bert]
pm = pct(np.array([prompt[i][0] for i in ids]))
ph = pct(np.array([prompt[i][1] for i in ids]))
bm = pct(np.array([-bert[i][0] for i in ids]))
bh = pct(np.array([-bert[i][1] for i in ids]))
k = ids.index(CID)

print("对齐的句子 %d 条，本例 ContextID=%s" % (len(ids), CID))
print("人工金标：ModAvg=0.0000  HeadAvg=4.7000")
print()
print("修饰成分：")
print("  API 原始分 %.1f -> 百分位名次 %.5f" % (prompt[CID][0], pm[k]))
print("  偏移原始值 %.5f -> 取负后百分位名次 %.5f" % (bert[CID][0], bm[k]))
print("  融合 w=0.1：0.9×%.5f + 0.1×%.5f = %.5f" % (pm[k], bm[k], 0.9 * pm[k] + 0.1 * bm[k]))
print()
print("中心成分：")
print("  API 原始分 %.1f -> 百分位名次 %.5f" % (prompt[CID][1], ph[k]))
print("  偏移原始值 %.5f -> 取负后百分位名次 %.5f" % (bert[CID][1], bh[k]))
print("  融合 w=0.4：0.6×%.5f + 0.4×%.5f = %.5f" % (ph[k], bh[k], 0.6 * ph[k] + 0.4 * bh[k]))
