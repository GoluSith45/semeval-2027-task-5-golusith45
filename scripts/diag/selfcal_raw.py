#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""用同一 prompt 的两次采样，验证自校准公式 alpha = max(0, 1 - r_w / R_b)。

输入：run_llm.py --repeat 2 产出的 *_raw.csv（列 ContextID, rep, pred_mod, pred_head）
     与 gold（data/{tag}-train-dev.tsv）

输出：
    R_b      两次运行的组均值之间的跨组 Spearman
    r_w      组内两次排序的 Spearman（按组加权）
    alpha_hat 公式值
    与 alpha=0、现用值、逐列最优值的对照

用法：
    python scripts/diag/selfcal_raw.py --lang en --task pv
"""
import argparse
import collections
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
DATA = os.path.join(ROOT, "data")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "sem"))
from gain_decomp import mean, spearman  # noqa: E402

ALPHAS = [round(i * 0.05, 2) for i in range(21)]


def read_raw(path, pred_col="pred_mod"):
    """返回 {cid: [score_rep0, score_rep1, ...]}。

    2026-11-28 改：原来固定读 pred_mod，遇到中心成分列（pred_head）会读错。
    现在按 --pred 指定；缺值时才回退到另一列，兼容早期只有一列的文件。
    """
    out = collections.defaultdict(dict)
    other = "pred_head" if pred_col == "pred_mod" else "pred_mod"
    with open(os.path.join(ROOT, path), encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            v = r.get(pred_col) or r.get(other)
            if not v:
                continue
            try:
                out[r["ContextID"]][int(r["rep"])] = float(v)
            except (ValueError, KeyError):
                pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", default="en")
    ap.add_argument("--task", default="pv")
    ap.add_argument("--raw", default=None)
    ap.add_argument("--current", type=float, default=0.20, help="现用的 alpha")
    ap.add_argument("--gold", default=None,
                    help="gold 列名。pv 默认 Avg，nn 默认 ModAvg；名词中心成分用 HeadAvg")
    ap.add_argument("--pred", default=None,
                    help="预测列名。默认 pred_mod；中心成分类用 pred_head")
    a = ap.parse_args()

    tag = "%s-%s" % (a.lang, a.task)
    raw_path = a.raw or ("results/%s-dev-raw2_raw.csv" % tag)
    tab_path = os.path.join(DATA, "%s-train-dev.tsv" % tag)
    key = "ParticleVerb" if a.task == "pv" else "Compound"
    gcol = a.gold or ("Avg" if a.task == "pv" else "ModAvg")
    pcol = a.pred or "pred_mod"

    raw = read_raw(raw_path, pcol)
    gold, comp = {}, {}
    with open(tab_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            try:
                gold[r["ContextID"]] = float(r[gcol])
            except (ValueError, KeyError):
                continue
            comp[r["ContextID"]] = r[key]

    ids = [i for i in raw if i in gold and 0 in raw[i] and 1 in raw[i]]
    if not ids:
        print("没有可用的两次采样数据：", raw_path)
        return 1

    g = collections.defaultdict(list)
    for i in ids:
        g[comp[i]].append(i)
    gs = sorted(g)

    # R_b：两次组均值的跨组相关
    mu0 = [mean([raw[i][0] for i in g[k]]) for k in gs]
    mu1 = [mean([raw[i][1] for i in g[k]]) for k in gs]
    R_b = spearman(mu0, mu1)

    # r_w：组内两次排序的相关（只有 >=3 句的组算）
    num = den = 0.0
    for k in gs:
        v = g[k]
        if len(v) < 3:
            continue
        r = spearman([raw[i][0] for i in v], [raw[i][1] for i in v])
        if r == r:
            num += r * len(v)
            den += len(v)
    r_w = num / den if den else float("nan")

    alpha_hat = max(0.0, min(1.0, 1 - r_w / R_b)) if R_b else float("nan")

    # 用两次均值作为该句的预测，再看不同 alpha 下的 rho
    p = {i: mean([raw[i][0], raw[i][1]]) for i in ids}
    order = [i for k in gs for i in g[k]]

    def rho_at(al):
        mu = {k: mean([p[i] for i in g[k]]) for k in gs}
        pred = [al * mu[comp[i]] + (1 - al) * p[i] for i in order]
        return spearman([gold[i] for i in order], pred)

    curve = [rho_at(x) for x in ALPHAS]
    bi = max(range(len(curve)), key=lambda k: curve[k])

    print("单元 %s（gold=%s, pred=%s）　可用句 %d　词组 %d"
          % (tag, gcol, pcol, len(order), len(gs)))
    print("R_b = %.3f　r_w = %.3f　公式 alpha = %.2f" % (R_b, r_w, alpha_hat))
    print("alpha=0 时 rho %.4f；现用 %.2f 时 %.4f；公式值 %.2f 时 %.4f；最优 %.2f 时 %.4f"
          % (curve[0], a.current, rho_at(a.current), alpha_hat,
             rho_at(round(alpha_hat / 0.05) * 0.05), ALPHAS[bi], curve[bi]))

    key_out = "%s:%s" % (tag, gcol)
    out = dict(unit=tag, gold_col=gcol, pred_col=pcol, n=len(order), G=len(gs),
               R_between=R_b, r_within=r_w,
               alpha_hat=alpha_hat, alpha_current=a.current, alpha_best=ALPHAS[bi],
               rho0=curve[0], rho_current=rho_at(a.current),
               rho_hat=rho_at(round(alpha_hat / 0.05) * 0.05), rho_best=curve[bi])
    jp = os.path.join(ROOT, "results/diag/selfcal_raw.json")
    data = {}
    if os.path.exists(jp):
        try:
            with open(jp, encoding="utf-8") as f:
                data = json.load(f)
        except ValueError:
            data = {}
    if not isinstance(data, dict):
        data = {}
    data[key_out] = out
    json.dump(data, open(jp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 results/diag/selfcal_raw.json（键 %s）" % key_out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
