"""run_batch.py —— L2 批量上下文打分。

把一个复合词的所有句子放进同一次调用，让模型先排序再给分。
产出两种预测：SCORES 块里的分数，以及 ORDER 行里的名次（名次转成分数）。

用法：
  python scripts/run_batch.py --input data/en-nn-train-dev.tsv \
      --prompt prompts/v7_batch_en_nn.txt \
      --out results/en-nn-dev-v7batch.csv --limit 20
"""
import argparse
import csv
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import config
from run_llm import read_tsv, split_template, call_api, parse_usage, _need_requests


def build_user_block(tpl, compound, mod, head, rows, id_col, ctx_col):
    """把一组句子拼成 prompt 的 DATA 段。"""
    lines = []
    for r in rows:
        cid = (r.get(id_col) or "").strip()
        txt = " ".join((r.get(ctx_col) or "").split())
        lines.append("[%s] %s" % (cid, txt))
    return (tpl.replace("{Compound}", compound)
               .replace("{Mod}", mod)
               .replace("{Head}", head)
               .replace("{n_sent}", str(len(rows)))
               .replace("{sentences}", "\n".join(lines)))


def parse_block(text):
    """抽出 ORDER 列表与 {id: (mod, head)}。返回 (order, scores, 解析问题列表)。"""
    problems = []
    order = []
    scores = {}

    m = re.search(r"ORDER\s*[:：]\s*(.+)", text, re.I)
    if m:
        for tok in re.split(r"[,，\s]+", m.group(1).strip()):
            tok = tok.strip(" .;；[]")
            if re.fullmatch(r"\d+", tok):
                order.append(tok)
    else:
        problems.append("无 ORDER 行")

    # SCORES 之后的行：ID 分数 分数
    tail = text
    m2 = re.search(r"SCORES\s*[:：]?", text, re.I)
    if m2:
        tail = text[m2.end():]
    else:
        problems.append("无 SCORES 标记")

    for line in tail.splitlines():
        parts = line.strip().strip("[]").replace(",", " ").split()
        if len(parts) < 3:
            continue
        cid = parts[0].strip(" .;；")
        if not re.fullmatch(r"\d+", cid):
            continue
        nums = []
        for p in parts[1:]:
            try:
                nums.append(float(p.strip(" .;；")))
            except ValueError:
                continue
        if len(nums) >= 2:
            scores[cid] = (nums[0], nums[1])
    if not scores:
        problems.append("未解析到任何 分数行")
    return order, scores, problems


def order_to_score(order, ids):
    """名次转分数：第 1 名得 n 分，最后一名得 1 分；同分同名次取平均名次。"""
    n = len(order)
    sc = {}
    # 并列处理：同一位置出现过的 id 集合
    rank_of = {}
    for i, cid in enumerate(order):
        rank_of.setdefault(cid, []).append(i)
    for cid, pos in rank_of.items():
        avg = sum(pos) / len(pos)
        sc[cid] = (n - avg) / n * 5.0
    return sc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 个复合词，0 表示全部")
    ap.add_argument("--model", default=config.MODEL)
    ap.add_argument("--group", default="Compound", help="按哪一列分组")
    ap.add_argument("--id-col", default="ContextID")
    ap.add_argument("--ctx-col", default="Context")
    ap.add_argument("--mod-col", default="Mod")
    ap.add_argument("--head-col", default="Head")
    ap.add_argument("--raw-out", default="", help="原始回答另存路径，默认 out 同名 .raw.txt")
    args = ap.parse_args()

    _need_requests()
    rows = read_tsv(args.input)
    if not rows:
        raise SystemExit("输入为空")

    groups = {}
    for r in rows:
        key = (r.get(args.group) or "").strip()
        if key:
            groups.setdefault(key, []).append(r)
    keys = list(groups.keys())
    if args.limit:
        keys = keys[:args.limit]

    tpl = open(args.prompt, encoding="utf-8").read()
    system_text, user_tpl = split_template(tpl)

    raw_path = args.raw_out or (os.path.splitext(args.out)[0] + ".raw.txt")
    done = set()
    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8-sig", newline="") as f:
            for r in csv.reader(f):
                if r and r[0] != "ContextID":
                    done.add(r[0])

    n_sent = 0
    n_call = 0
    total_hit = total_miss = 0
    t0 = time.time()

    mode = "a" if done else "w"
    with open(args.out, mode, encoding="utf-8", newline="") as fout, \
            open(raw_path, "a", encoding="utf-8") as fraw:
        w = csv.writer(fout)
        if mode == "w":
            w.writerow(["ContextID", "Mod", "Head", "Compound", "OrderScore",
                        "InOrder", "OrderRankPos"])

        for gi, key in enumerate(keys, 1):
            grp = groups[key]
            pending = [r for r in grp if (r.get(args.id_col) or "").strip() not in done]
            if not pending:
                continue
            mod = (grp[0].get(args.mod_col) or "").strip()
            head = (grp[0].get(args.head_col) or "").strip()
            user_text = build_user_block(user_tpl, key, mod, head, grp,
                                        args.id_col, args.ctx_col)
            msgs = [{"role": "system", "content": system_text},
                    {"role": "user", "content": user_text}]

            try:
                text, usage = call_api(msgs, args.model, max_tokens=16384, effort=None)
            except Exception as e:
                print("[%d/%d] %s 失败：%s" % (gi, len(keys), key, str(e)[:120]))
                continue
            n_call += 1
            hit, miss = parse_usage(usage)
            total_hit += hit
            total_miss += miss

            order, scores, problems = parse_block(text)
            ids = [(r.get(args.id_col) or "").strip() for r in grp]
            ord_sc = order_to_score(order, ids)
            pos_of = {cid: i for i, cid in enumerate(order)}

            fraw.write("===== %s =====\n%s\n" % (key, text))
            fraw.flush()

            n_ok = 0
            for r in pending:
                cid = (r.get(args.id_col) or "").strip()
                mh = scores.get(cid)
                m = mh[0] if mh else ""
                h = mh[1] if mh else ""
                o = ord_sc.get(cid, "")
                inord = 1 if cid in pos_of else 0
                rankpos = pos_of.get(cid, "")
                w.writerow([cid, m, h, key, round(o, 4) if o != "" else "",
                            inord, rankpos])
                n_sent += 1
                n_ok += 1
            fout.flush()

            el = time.time() - t0
            eta = el / max(gi, 1) * (len(keys) - gi)
            print("[%2d/%d] %-22s 句%2d 解析%2d %s 缓存%5.1f%% 余约%3.0f分" % (
                gi, len(keys), key[:22], len(grp), n_ok,
                ("问题:" + "/".join(problems)) if problems else "OK",
                100.0 * total_hit / max(total_hit + total_miss, 1), eta / 60.0))

    print("\n完成：%d 个表达 / %d 次调用 / %d 条句子" % (len(keys), n_call, n_sent))
    print("缓存合计 命中 %d / 未命中 %d = %.1f%%" % (
        total_hit, total_miss, 100.0 * total_hit / max(total_hit + total_miss, 1)))
    print("预测写入 %s" % args.out)
    print("原始回答 %s" % raw_path)


if __name__ == "__main__":
    main()
