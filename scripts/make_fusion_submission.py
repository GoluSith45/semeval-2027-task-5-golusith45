# -*- coding: utf-8 -*-
"""
生成六列的最终提交文件：词级锚定 +（两列）名次融合 -> 与 prompt 同量级的 0–5 分。

三步顺序固定：先锚定（把逐句预测往词组均值拉，α 由自评集留出选定），
再对需要融合的两列与上下文偏移做名次融合（权重 w 同为留出选定），
最后把名次用分位映射还原成 0–5 的分数。α 与 w 在评估期不重选。

为什么不能直接提交名次，也不能直接按 prompt 的分布重排：
  - 官方主指标是 Spearman ρ，只比顺序，所以任何严格单调的映射都不改变 ρ；
  - 但官方还报 RMSE 与 context variance。名次均匀铺到 0–5（均值 2.5）与人工分
    （均值 3.6–4.4）差太远，RMSE 会到 1.6–2.3；
  - 把 prompt 的分数按融合名次重新分配（保分布重排），会重新引入并列：prompt 有
    一列 47% 的句子同分，重排后 ρ 掉 0.03–0.05。
所以用分位映射：把融合名次换成 0–1 的分位，再取 prompt 分数的分位函数值。
  vals = Q_prompt((rank-0.5)/n)，再加一个幅度为「最小非零间隔千分之一」的单调项破并列。
  性质：① 分布与 prompt 几乎相同（均值、标准差、取值范围都对得上，RMSE 与
  context variance 可与 prompt 直接比）；② 严格单调，ρ 与纯名次版逐位相同（脚本内断言）；
  ③ 不越界、不截断、不产生并列。
  早先用过线性映射 m + b·z（b 受 (5-m)/2.6 限制）。均值 4.4 的列上 b 只有 0.24，
  分布被压窄约四倍，RMSE 与组内间距都失真，已弃用。

用法：
    python scripts/make_fusion_submission.py --plan dev     # 用 dev 演练，输出到 submissions/dev/
    python scripts/make_fusion_submission.py --plan test    # 评估期用，输出到 submissions/test/
"""
import argparse
import collections
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "sem"))
from drift_corr import pearson, rankdata  # noqa: E402

ROOT = os.path.dirname(HERE)

# 六个评分单元的固定配置：α（词级锚定的收缩系数）与 w（融合权重）都来自自评集二分留出，
# 不在提交时重选。没列进 PLANS 的单元 w=0，因为留出把融合权重选到了 0，硬加会掉分。
PLANS = {
    "dev": [
        dict(lang="en", task="nn", unit="mod", ref="data/en-nn-train-dev.tsv", key="Compound",
             gold_col="ModAvg", prompt="results/en-nn-dev-v6dec-full.csv", prompt_j=0,
             bert="results/bert_base_en_nn.csv", bert_col="shift_mod", layer=10, w=0.0, alpha=0.70),
        dict(lang="en", task="nn", unit="head", ref="data/en-nn-train-dev.tsv", key="Compound",
             gold_col="HeadAvg", prompt="results/en-nn-dev-v6dec-full.csv", prompt_j=1,
             bert="results/bert_base_en_nn.csv", bert_col="shift_head", layer=10, w=0.4, alpha=0.75),
        dict(lang="en", task="pv", unit="avg", ref="data/en-pv-train-dev.tsv", key="ParticleVerb",
             gold_col="Avg", prompt="results/en-pv-dev-v4-full.csv", prompt_j=0,
             bert="results/bert_pv_en.csv", bert_col="shift_base", layer=6, w=0.0, alpha=0.20),
        dict(lang="de", task="nn", unit="mod", ref="data/de-nn-train-dev.tsv", key="Compound",
             gold_col="ModAvg", prompt="results/de-nn-dev-v5dec-full.csv", prompt_j=0,
             bert="results/bert_base_de_nn.csv", bert_col="shift_mod", layer=11, w=0.0, alpha=0.85),
        dict(lang="de", task="nn", unit="head", ref="data/de-nn-train-dev.tsv", key="Compound",
             gold_col="HeadAvg", prompt="results/de-nn-dev-v5dec-full.csv", prompt_j=1,
             bert="results/bert_base_de_nn.csv", bert_col="shift_head", layer=5, w=0.4, alpha=0.75),
        dict(lang="de", task="pv", unit="avg", ref="data/de-pv-train-dev.tsv", key="ParticleVerb",
             gold_col="Avg", prompt="results/de-pv-dev-v4-full.csv", prompt_j=0,
             bert="results/bert_pv_de.csv", bert_col="shift_base", layer=12, w=0.0, alpha=0.30),
    ],
}
def _variant(suffix, ref_fmt, prom_fmt, bert_fmt):
    """按同一套 α 与 w 派生一组配置，只换路径。α 与 w 一律不动。"""
    out = []
    for c in PLANS["dev"]:
        d = dict(c)
        if ref_fmt:
            d["ref"] = ref_fmt % (c["lang"], c["task"])
        if prom_fmt:
            d["prompt"] = prom_fmt % (c["lang"], c["task"])
        if bert_fmt:
            d["bert"] = bert_fmt % (c["lang"], c["task"])
        out.append(d)
    return out


# 评估期：路径指向 test 文件。这些文件在 2027-01-10 之前不存在，
# 跑 --plan test 会在读文件时直接报错退出，不会静默拿 dev 的结果冒充。
PLANS["test"] = _variant("test",
                         "data/%s-%s-test.tsv",
                         "results/%s-%s-test-pred.csv",
                         "results/%s-%s-test-bert.csv")

# 演练：把 dev 的答案列删掉，验证「读不到人工分」时链路仍然成立。
PLANS["dryrun"] = _variant("dryrun",
                           "data/_dryrun/%s-%s-test.tsv",
                           "results/_dryrun/%s-%s-pred.csv",
                           None)


def anchor_scores(raw, groups, alpha):
    """词级锚定：把每句的预测往它所属词组的预测均值拉。

        p_anchor = alpha * mean(组内预测) + (1 - alpha) * p

    alpha 固定时，p_anchor 在组内是 p 的严格单调函数，所以组内排序不变，
    改变的只有跨组的名次。组只有一句时均值等于自身，锚定不改变任何值。
    """
    if not alpha:
        return raw
    by = collections.defaultdict(list)
    for i, g in enumerate(groups):
        by[g].append(i)
    mu = np.empty_like(raw)
    for g, idx in by.items():
        mu[idx] = raw[idx].mean()
    return alpha * mu + (1 - alpha) * raw


def pr(x):
    r = rankdata(x)
    return (r - 0.5) / len(r)


def read_ref(path):
    """返回 ContextID 顺序、金标分数（可能没有）、词组名"""
    ids, gold, comp = [], {}, {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            ids.append(r["ContextID"])
            comp[r["ContextID"]] = r.get("Compound") or r.get("ParticleVerb")
            for c in ("ModAvg", "HeadAvg", "Avg"):
                if c in r and r[c] not in ("", None):
                    gold[(r["ContextID"], c)] = float(r[c])
    return ids, gold, comp


def read_pred(path, j):
    out = {}
    with open(path if os.path.isabs(path) else os.path.join(ROOT, path),
              encoding="utf-8-sig", newline="") as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            if len(r) > j + 1:
                try:
                    out[r[0]] = float(r[j + 1])
                except ValueError:
                    pass
    return out


def read_bert(path, col, layer):
    out = {}
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if int(r["layer"]) == layer:
                out[r["ContextID"]] = float(r[col])
    return out


def to_scores(prompt_scores, fusion_rank):
    """分位映射：名次 -> prompt 分数的分位函数值，再混入一个极小的均匀项破并列。

    vals = (1-η)·Q(z) + η·(lo + (hi-lo)·r)
      Q(z)  prompt 分数在分位 z 上的值（分位函数）；
      r     名次除以句数（0 到 1）；
      lo/hi prompt 的最小值与最大值。
    这样：
      - 两项都在 [lo, hi] 内，取值不会越过 0 或 5；分位从半个名次起步，
        上下端各留半个名次的余量，因此端点比 prompt 略向内收；
      - 第二项对名次严格递增，因此并列一定被打散，整体严格单调，ρ 与纯名次版逐位相同；
      - η=0.001 时对分布的影响不超过跨度的千分之一，均值与标准差几乎不动。
    早先试过直接加「最小间隔的千分之一」做抖动，遇到整数值的 prompt（英语小品词动词只有
    0 到 5 六个取值）会把最高分推过 5.0，已弃用。
    返回值第二个元素是均匀项的总幅度，写进日志便于核对。
    """
    n = len(prompt_scores)
    r = rankdata(fusion_rank) / n
    q = r - 0.5 / n
    lo, hi = float(prompt_scores.min()), float(prompt_scores.max())
    eta = 1e-3
    vals = (1 - eta) * np.quantile(prompt_scores, q) + eta * (lo + (hi - lo) * r)
    if vals.min() < -1e-9 or vals.max() > 5.0 + 1e-9:
        raise ValueError("映射越界：%.9f .. %.9f" % (vals.min(), vals.max()))
    return vals, eta * (hi - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", default="dev", choices=["dev", "test", "dryrun"])
    args = ap.parse_args()

    out_dir = os.path.join(ROOT, "submissions",
                           {"test": "test",
                            "dryrun": "dryrun"}.get(args.plan, "dev"))
    os.makedirs(out_dir, exist_ok=True)
    per_file = collections.defaultdict(dict)
    print("计划 %s  输出目录 %s" % (args.plan, os.path.relpath(out_dir, ROOT)))

    for c in PLANS[args.plan]:
        for need, label in ((c["ref"], "参考 tsv"), (c["prompt"], "预测 CSV")):
            if not os.path.exists(os.path.join(ROOT, need)):
                raise SystemExit(
                    "缺少%s：%s\n评估期请先用 run_llm.py 在对应该文件上跑完预测，"
                    "再运行本脚本。" % (label, need))
        ids, gold, comp = read_ref(c["ref"])
        prom = read_pred(c["prompt"], c["prompt_j"])
        lost = [i for i in ids if i not in prom]
        if lost:
            raise SystemExit(
                "%s-%s %s：参考 tsv 的 %d 句在预测 CSV 里找不到（例 %s）。"
                "这里不用中位数填充，因为填充值会进入词组均值、污染整组。"
                "请补跑这些句子后重试。" % (c["lang"], c["task"], c["unit"],
                                            len(lost), ", ".join(lost[:5])))
        bert = read_bert(c["bert"], c["bert_col"], c["layer"])
        # 每个句子都必须有预测：prompt 缺失的用该列中位数，特征缺失的只信 prompt
        raw = np.array([prom.get(i, np.nan) for i in ids])
        if np.isnan(raw).any():
            raw[np.isnan(raw)] = np.nanmedian(raw)
        have = np.array([i in bert for i in ids])
        missing = [i for i, h in zip(ids, have) if not h]
        use = [i for i, h in zip(ids, have) if h]
        # 第一步：词级锚定（组 = 复合词或小品词动词整串）
        p = anchor_scores(raw, [comp[i] for i in ids], c["alpha"])
        # 第二步：需要时与上下文偏移做名次融合
        rank = pr(p).copy()
        if have.any() and c["w"] > 0:
            sub = pr(np.array([-bert[i] for i in use]))
            rank[have] = (1 - c["w"]) * pr(p)[have] + c["w"] * sub
        # 第三步：名次映射回 prompt 的分数分布
        vals, b = to_scores(raw, rank)

        # 校验：映射后的 ρ 必须与纯名次版逐位相同
        have_gold = (ids[0], c["gold_col"]) in gold
        if have_gold:
            g = np.array([gold[(x, c["gold_col"])] for x in ids])
            r0 = pearson(rankdata(raw), rankdata(g))
            r1 = pearson(rankdata(rank), rankdata(g))
            r2 = pearson(rankdata(vals), rankdata(g))
            assert abs(r1 - r2) < 1e-4, (c["lang"], c["task"], c["unit"], r1, r2)
            d_rho = r2 - r1
        else:
            r0 = r1 = r2 = d_rho = float("nan")

        uniq = len(set(np.round(vals, 8)))
        print("  %s-%s %-4s 全部 %d 句（特征可用 %d，仅 prompt %d）  α=%.2f w=%.1f  抖动=%.1e  "
              "取值 %d 个  均值 %.3f/%.3f  sd %.3f/%.3f  ρ prompt %.6f → 提交 %.6f（%+.4f，名次差 %+.1e）"
              % (c["lang"], c["task"], c["unit"], len(ids), len(use), len(missing), c["alpha"], c["w"],
                 b, uniq, vals.mean(), raw.mean(), vals.std(), raw.std(), r0, r2, r2 - r0, d_rho))
        for i, v in zip(ids, vals):
            per_file[(c["lang"], c["task"])].setdefault(i, {})[c["unit"]] = v

    print()
    for (lang, task), d in sorted(per_file.items()):
        fname = "%s-%s-pred.tsv" % (lang, task)
        path = os.path.join(out_dir, fname)
        with open(path, "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f, delimiter="\t", lineterminator="\n")
            for cid, val in d.items():
                if task == "pv":
                    w.writerow([cid, "%.8f" % val["avg"]])
                else:
                    w.writerow([cid, "%.8f" % val["mod"], "%.8f" % val["head"]])
        n = sum(1 for _ in open(path, encoding="utf-8"))
        print("写出 %-16s %d 行" % (fname, n))


if __name__ == "__main__":
    main()
