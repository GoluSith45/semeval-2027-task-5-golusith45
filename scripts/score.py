# -*- coding: utf-8 -*-
r"""
score.py —— 算官方三个指标：Spearman ρ / context variance ρ / RMSE

不需要装 scipy，只用 Python 自带库。
（Spearman 本质就是"把两列数换成排名后算 Pearson"，自己实现十几行就够。）

用法：
    python scripts\score.py --pred results\en-nn-dev-v2.csv --gold data\en-nn-train-dev.tsv --tag V2
"""

import os
import sys
import csv
import math
import argparse
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config


def read_tsv(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            return rows[0], rows[1:]
        except UnicodeDecodeError:
            continue
    raise RuntimeError("编码识别失败：" + path)


def read_pred(path):
    out = {}
    with open(path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            cid = row.get("ContextID") or row.get("contextid")
            if cid is None:
                continue

            def conv(k):
                v = row.get(k, "")
                if v in ("", None):
                    return None
                try:
                    return float(v)
                except ValueError:
                    return None

            out[cid] = (conv("pred_mod"), conv("pred_head"))
    return out


def rankdata(vals):
    """平均秩（处理并列）：[3,1,3] -> [2.5,1,2.5]"""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        avg = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg
        i = j + 1
    return ranks


def pearson(x, y):
    n = len(x)
    if n < 2:
        return float("nan")
    mx = sum(x) / n
    my = sum(y) / n
    num = sum((a - mx) * (b - my) for a, b in zip(x, y))
    dx = math.sqrt(sum((a - mx) ** 2 for a in x))
    dy = math.sqrt(sum((b - my) ** 2 for b in y))
    if dx == 0 or dy == 0:
        return float("nan")
    return num / (dx * dy)


def spearman(x, y):
    if len(x) < 3:
        return float("nan"), len(x)
    if len(set(x)) == 1 or len(set(y)) == 1:
        return 0.0, len(x)
    rho = pearson(rankdata(x), rankdata(y))
    if rho != rho:
        return 0.0, len(x)
    return rho, len(x)


def rmse(pairs):
    if not pairs:
        return float("nan")
    return math.sqrt(sum((p - g) ** 2 for p, g in pairs) / len(pairs))


def stdev(vals):
    n = len(vals)
    if n < 2:
        return 0.0
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / n)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--tag", default="", help="给这次结果起个名字，写进汇总表")
    args = ap.parse_args()

    if not os.path.exists(args.pred):
        print("[错误] 找不到预测文件：" + args.pred)
        return
    if not os.path.exists(args.gold):
        print("[错误] 找不到金标准文件：" + args.gold)
        return

    header, rows = read_tsv(args.gold)
    cols = [c.strip() for c in header]
    pred = read_pred(args.pred)

    is_nn = ("Compound" in cols) and ("ModAvg" in cols)
    is_pv = ("ParticleVerb" in cols) and ("Avg" in cols)

    if not (is_nn or is_pv):
        print("[错误] 金标准文件既不像 nn 也不像 pv。列名：", cols)
        return

    id_i = cols.index("ContextID")
    name = os.path.basename(args.gold)

    print("\n" + "=" * 62)
    print("评估：" + name)
    print("预测：" + os.path.basename(args.pred))
    print("=" * 62)

    per_target_sys = defaultdict(list)
    per_target_gold = defaultdict(list)

    if is_nn:
        mod_i = cols.index("ModAvg")
        head_i = cols.index("HeadAvg")
        comp_i = cols.index("Compound")

        gold_m, pm, pm_pairs = [], [], []
        gold_h, ph, ph_pairs = [], [], []

        for r in rows:
            cid = r[id_i]
            if cid not in pred:
                continue
            gm, gh = float(r[mod_i]), float(r[head_i])
            sm, sh = pred[cid]
            if sm is not None:
                gold_m.append(gm); pm.append(sm); pm_pairs.append((sm, gm))
                per_target_sys[r[comp_i]].append(sm)
                per_target_gold[r[comp_i]].append(gm)
            if sh is not None:
                gold_h.append(gh); ph.append(sh); ph_pairs.append((sh, gh))

        rho_m, n_m = spearman(pm, gold_m)
        rho_h, n_h = spearman(ph, gold_h)

        print("\nmodifier    Spearman rho = %+.4f    RMSE = %.4f    n = %d" % (rho_m, rmse(pm_pairs), n_m))
        print("head        Spearman rho = %+.4f    RMSE = %.4f    n = %d" % (rho_h, rmse(ph_pairs), n_h))
        vals = [v for v in (rho_m, rho_h) if v == v]
        main_rho = sum(vals) / len(vals) if vals else float("nan")

    else:
        avg_i = cols.index("Avg")
        pv_i = cols.index("ParticleVerb")
        gold, sysp, pairs = [], [], []

        for r in rows:
            cid = r[id_i]
            if cid not in pred:
                continue
            g = float(r[avg_i])
            s, h = pred[cid]
            s = s if s is not None else h
            if s is None:
                continue
            gold.append(g); sysp.append(s); pairs.append((s, g))
            per_target_sys[r[pv_i]].append(s)
            per_target_gold[r[pv_i]].append(g)

        rho, n = spearman(sysp, gold)
        print("\nparticle verb   Spearman rho = %+.4f    RMSE = %.4f    n = %d" % (rho, rmse(pairs), n))
        main_rho = rho

    targets = [t for t in per_target_sys if len(per_target_sys[t]) >= 2]
    cv_rho = float("nan")
    if len(targets) >= 3:
        sys_std = [stdev(per_target_sys[t]) for t in targets]
        gold_std = [stdev(per_target_gold[t]) for t in targets]
        cv_rho, cv_n = spearman(sys_std, gold_std)
        print("\ncontext variance rho = %+.4f    （目标数 %d）" % (cv_rho, cv_n))
    else:
        print("\ncontext variance rho = 样本太少，跳过（需要至少 3 个目标词、每个 2 句以上）")

    missing = len(rows) - sum(1 for r in rows if r[id_i] in pred)
    n_used = n_m if is_nn else n
    print("\n覆盖：金标准 %d 行，已预测 %d 行，缺 %d 行" % (len(rows), len(rows) - missing, missing))
    if missing:
        print("  [提示] 有缺失时，上面的指标只基于子集计算（实际参与计算 %d 行）。" % n_used)

    print("\n--- 怎么读这些数字 ---")
    if main_rho != main_rho:
        print("指标无法计算，检查预测文件格式。")
    elif main_rho < 0.2:
        print("主指标 < 0.2：系统基本没学到东西。先查是不是全给同一个值、或 mod/head 弄反。")
    elif main_rho < 0.35:
        print("主指标 0.2-0.35：弱相关。与传统方法的上限区间重叠，仍有较大改进空间。")
    elif main_rho < 0.6:
        print("主指标 0.35-0.6：中等相关。可以写进论文的合格结果。")
    else:
        print("主指标 > 0.6：强相关。请排查数据泄漏（dev 与 train 是否有重叠目标词）。")

    os.makedirs(config.RESULT_DIR, exist_ok=True)
    summ = os.path.join(config.RESULT_DIR, "scores_summary.csv")
    newfile = not os.path.exists(summ)
    with open(summ, "a", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        if newfile:
            w.writerow(["tag", "gold_file", "pred_file", "main_rho",
                        "context_variance_rho", "n_rows", "n_pairs"])
        w.writerow([args.tag or os.path.basename(args.pred),
                    name, os.path.basename(args.pred),
                    round(main_rho, 4) if main_rho == main_rho else "",
                    round(cv_rho, 4) if cv_rho == cv_rho else "",
                    len(rows), n_used])
    print("\n汇总已追加到：" + summ)
    print("  n_rows = 金标准总行数；n_pairs = 实际参与算分的行数。"
          "两者差很大时，上面的指标只代表一小部分样本。")


if __name__ == "__main__":
    main()
