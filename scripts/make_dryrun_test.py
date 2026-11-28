# -*- coding: utf-8 -*-
"""生成「无答案」的演练数据：把 train-dev 的答案列删掉，模拟 test 的格式。

输出：
    data/_dryrun/{tag}-test.tsv     只有 ContextID / 词组 / 成分 / 句子
    results/_dryrun/{tag}-pred.csv  假装是 API 跑完的预测（直接复制 dev 的）

用途：验证提交脚本在「读不到人工分」时能不能正常产出四个 tsv，
并与有答案时的输出逐位对比，确认删掉答案不改变结果。
"""
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data", "_dryrun")
R = os.path.join(ROOT, "results", "_dryrun")
os.makedirs(D, exist_ok=True)
os.makedirs(R, exist_ok=True)

DROP = {"ModAvg", "ModStd", "HeadAvg", "HeadStd", "Avg", "Std"}
SRC = {
    "en-nn": ("data/en-nn-train-dev.tsv", "results/en-nn-dev-v6dec-full.csv"),
    "de-nn": ("data/de-nn-train-dev.tsv", "results/de-nn-dev-v5dec-full.csv"),
    "en-pv": ("data/en-pv-train-dev.tsv", "results/en-pv-dev-v4-full.csv"),
    "de-pv": ("data/de-pv-train-dev.tsv", "results/de-pv-dev-v4-full.csv"),
}

for tag, (tsv, pred) in SRC.items():
    src = os.path.join(ROOT, tsv)
    with open(src, encoding="utf-8-sig", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        cols = [c for c in rd.fieldnames if c not in DROP]
        rows = list(rd)
    out = os.path.join(D, "%s-test.tsv" % tag)
    with open(out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({c: r[c] for c in cols})
    # 预测文件原样复制，模拟「已经跑完 API」
    with open(os.path.join(ROOT, pred), encoding="utf-8-sig", newline="") as f:
        body = f.read()
    with open(os.path.join(R, "%s-pred.csv" % tag), "w", encoding="utf-8-sig",
              newline="") as f:
        f.write(body)
    print("%-6s 无答案 %d 行，列 %s" % (tag, len(rows), "/".join(cols)))
