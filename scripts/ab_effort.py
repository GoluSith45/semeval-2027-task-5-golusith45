# -*- coding: utf-8 -*-
"""
推理强度对照实验：同一批句子，分别在 effort=high（默认）与 effort=low 下跑，
比较 ①预测排序的差异 ②各自的 token 消耗与耗时。

用途：判断能不能把「消融实验、错误分析」这类非正式提交的跑批降到 low，
      把正式提交留在 high。判据写在 --help 与报告末尾。

用法（不必改参数）：
    python scripts/ab_effort.py \
        --input data/en-nn-train-dev.tsv \
        --prompt prompts/v4_rubric_en_nn.txt \
        --n 200 --workers 2

输出：
    results/ab_effort/<prompt名>_calls.csv   每次调用的明细（含 token）
    results/ab_effort/<prompt名>_summary.txt 汇总
"""
import argparse
import csv
import os
import random
import statistics as st
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config
from run_llm import read_tsv, build_messages, parse_scores

try:
    import requests
except ImportError:
    raise SystemExit("Missing dependency: pip install requests")

LOCK = threading.Lock()
CONDS = [("high", None), ("low", "low")]


def strat_sample(rows, cols, n, seed=20261125):
    """按金标准 head 分位分层抽样，保证难度分布与全量一致。"""
    if n >= len(rows):
        return list(range(len(rows)))
    keys = []
    for i, r in enumerate(rows):
        v = None
        for c in ("HeadAvg", "Avg", "ModAvg"):
            if c in cols:
                try:
                    v = float(r[cols.index(c)])
                    break
                except (ValueError, IndexError):
                    continue
        keys.append((v if v is not None else 3.0, i))
    keys.sort()
    rnd = random.Random(seed)
    picked, per = [], n // 5
    for b in range(5):
        seg = keys[b * len(keys) // 5:(b + 1) * len(keys) // 5]
        picked.extend(rnd.sample(seg, min(per, len(seg))))
    rest = [k for k in keys if k not in picked]
    rnd.shuffle(rest)
    picked.extend(rest[:max(0, n - len(picked))])
    return [i for _, i in picked]


def one_call(msgs, effort):
    payload = {
        "model": config.MODEL,
        "messages": msgs,
        "temperature": config.TEMPERATURE,
        "max_tokens": config.MAX_TOKENS,
    }
    if effort:
        payload["effort"] = effort
    t0 = time.time()
    r = requests.post(
        config.BASE_URL,
        headers={"Authorization": "Bearer " + config.API_KEY,
                 "Content-Type": "application/json"},
        json=payload, timeout=600)
    dt = time.time() - t0
    d = r.json()
    ch = d["choices"][0]
    usage = d.get("usage", {}) or {}
    det = usage.get("completion_tokens_details") or {}
    return {
        "text": ch["message"].get("content") or "",
        "finish": ch.get("finish_reason"),
        "out_tokens": usage.get("completion_tokens", 0) or 0,
        "reason_tokens": det.get("reasoning_tokens", 0) or 0,
        "secs": dt,
        "status": r.status_code,
    }


def rho(x, y):
    """斯皮尔曼：并列取平均名次。"""
    def rank(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        rk = [0.0] * len(v)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and v[order[j + 1]] == v[order[i]]:
                j += 1
            avg = (i + j) / 2.0 + 1
            for k in range(i, j + 1):
                rk[order[k]] = avg
            i = j + 1
        return rk

    if len(x) < 3:
        return float("nan")
    rx, ry = rank(x), rank(y)
    mx, my = st.mean(rx), st.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = (sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)) ** 0.5
    return num / den if den else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--outdir", default=os.path.join(config.RESULT_DIR, "ab_effort"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    tag = os.path.splitext(os.path.basename(args.prompt))[0]
    calls_path = os.path.join(args.outdir, tag + "_calls.csv")
    sum_path = os.path.join(args.outdir, tag + "_summary.txt")

    hdr, rows = read_tsv(args.input)
    cols = [c.strip() for c in hdr]
    tpl = open(args.prompt, encoding="utf-8").read()
    idx = strat_sample(rows, cols, args.n)
    print("抽样 %d 条（按金标准 head 五等分分层）" % len(idx))

    done = set()
    if os.path.exists(calls_path):
        for r in csv.DictReader(open(calls_path, encoding="utf-8-sig")):
            done.add((r["cond"], r["ContextID"]))
        print("已有明细 %d 条，跳过它们" % len(done))

    tasks = []
    id_i = cols.index("ContextID") if "ContextID" in cols else 0
    for i in idx:
        rec = rows[i]
        cid = rec[id_i]
        for cond, eff in CONDS:
            if (cond, cid) not in done:
                tasks.append((cond, eff, cid, rec))
    print("待跑 %d 次调用" % len(tasks))

    new_file = not os.path.exists(calls_path)
    fout = open(calls_path, "a", encoding="utf-8-sig", newline="")
    w = csv.writer(fout)
    if new_file:
        w.writerow(["cond", "ContextID", "pred_mod", "pred_head", "out_tokens",
                    "reason_tokens", "secs", "finish", "status"])

    def work(t):
        cond, eff, cid, rec = t
        try:
            res = one_call(build_messages(tpl, rec, cols), eff)
        except Exception as e:
            with LOCK:
                w.writerow([cond, cid, "", "", 0, 0, 0, "ERR:%s" % str(e)[:40], 0])
                fout.flush()
            return
        mod, head = parse_scores(res["text"])
        with LOCK:
            w.writerow([cond, cid,
                        "" if mod is None else mod,
                        "" if head is None else head,
                        res["out_tokens"], res["reason_tokens"],
                        round(res["secs"], 1), res["finish"], res["status"]])
            fout.flush()

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        list(ex.map(work, tasks))
    fout.close()
    print("调用完成，明细在", calls_path)
    summarise(calls_path, args.input, sum_path)


def summarise(calls_path, gold_path, sum_path):
    gh, g_rows = read_tsv(gold_path)
    g_cols = [c.strip() for c in gh]
    gi = g_cols.index("ContextID")
    gold = {}
    for r in g_rows:
        gold[r[gi]] = r
    has_mod = "ModAvg" in g_cols
    has_head = "HeadAvg" in g_cols
    has_avg = "Avg" in g_cols

    data = {"high": {}, "low": {}}
    toks = {"high": [], "low": []}
    secs = {"high": [], "low": []}
    for r in csv.DictReader(open(calls_path, encoding="utf-8-sig")):
        data[r["cond"]][r["ContextID"]] = r
        if r["out_tokens"]:
            toks[r["cond"]].append(int(r["out_tokens"]))
            secs[r["cond"]].append(float(r["secs"]))

    shared = sorted(set(data["high"]) & set(data["low"]))
    lines = []
    def out(s=""):
        print(s)
        lines.append(s)

    out("=" * 66)
    out("推理强度对照　共同样本 %d 条" % len(shared))
    out("=" * 66)
    for cond in ("high", "low"):
        if toks[cond]:
            out("%-5s 输出 token 均值 %8.1f　中位 %8.0f　单条耗时均值 %5.1f 秒"
                % (cond, st.mean(toks[cond]), st.median(toks[cond]), st.mean(secs[cond])))

    def vals(cond, key):
        return [float(data[cond][c][key]) for c in shared
                if data[cond][c][key] not in ("", None)]

    idx_ok = [c for c in shared if data["high"][c]["pred_mod"] not in ("", None)
              and data["low"][c]["pred_mod"] not in ("", None)]
    out("两边都有分：%d 条" % len(idx_ok))

    if has_mod:
        gm = {c: float(gold[c][g_cols.index("ModAvg")]) for c in idx_ok}
        for cond in ("high", "low"):
            pm = {c: float(data[cond][c]["pred_mod"]) for c in idx_ok}
            out("%-5s modifier ρ = %+.4f　不同取值 %d 个"
                % (cond, rho([pm[c] for c in idx_ok], [gm[c] for c in idx_ok]),
                   len({pm[c] for c in idx_ok})))
    if has_head:
        gh_ = {c: float(gold[c][g_cols.index("HeadAvg")]) for c in idx_ok}
        for cond in ("high", "low"):
            ph = {c: float(data[cond][c]["pred_head"]) for c in idx_ok
                  if data[cond][c]["pred_head"] not in ("", None)}
            ks = [c for c in idx_ok if c in ph]
            out("%-5s head　　ρ = %+.4f　不同取值 %d 个"
                % (cond, rho([ph[c] for c in ks], [gh_[c] for c in ks]),
                   len({ph[c] for c in ks})))
    if has_avg:
        ga = {c: float(gold[c][g_cols.index("Avg")]) for c in idx_ok}
        for cond in ("high", "low"):
            pa = {c: float(data[cond][c]["pred_mod"]) for c in idx_ok}
            out("%-5s 整句　　ρ = %+.4f　不同取值 %d 个"
                % (cond, rho([pa[c] for c in idx_ok], [ga[c] for c in idx_ok]),
                   len({pa[c] for c in idx_ok})))

    # 完全一致率
    same = sum(1 for c in idx_ok
               if data["high"][c]["pred_mod"] == data["low"][c]["pred_mod"]
               and data["high"][c]["pred_head"] == data["low"][c]["pred_head"])
    out("两条件预测完全相同：%d / %d = %.1f%%" % (same, len(idx_ok), 100.0 * same / max(1, len(idx_ok))))

    with open(sum_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n汇总已写入", sum_path)


if __name__ == "__main__":
    main()
