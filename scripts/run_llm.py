# -*- coding: utf-8 -*-
r"""
run_llm.py —— 批量调用 API，给每条数据打分。

用法：
    python scripts\run_llm.py --input data\en-nn-train-dev.tsv --prompt prompts\v2_etymology.txt --out results\en-nn-dev-v2.csv

可选参数：
    --limit 20          只跑前 20 条（调试用，强烈建议先用这个）
    --model deepseek-chat
    --lang en           只影响提示信息，不影响逻辑

输出 CSV 列：ContextID, pred_mod, pred_head  （小品词动词只有 pred_mod 一列有值）
"""

import os
import re
import sys
import csv
import json
import time
import hashlib
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

def _need_requests():
    """只在真正要调 API 时才要求 requests，方便单独测试解析逻辑。"""
    try:
        import requests
        return requests
    except ImportError:
        print("[错误] 缺少 requests 库。请先在命令行运行：pip install requests")
        print("       （只装这一个就够，本项目的评分脚本不需要 scipy）")
        sys.exit(1)


def read_tsv(path):
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            return rows[0], rows[1:]
        except UnicodeDecodeError:
            continue
    raise RuntimeError("编码识别失败：" + path)


DATA_MARKER = "===DATA==="


def write_run_meta(args, n_rows):
    """给每一批结果留一份「这批分数是谁产的」记录。

    为什么另开一个文件、而不是往结果 CSV 里加列（2026-11-27）：
        结果 CSV 的列顺序被 make_fusion_submission.py 一类下游按位置读取，
        加列会让所有已核对的读数位移。溯源信息写进同名的 _meta.json，
        主表一个字节都不动，下游不受影响。
        续跑时往 runs 数组里追加一条，不覆盖上一批。
    """
    meta_path = os.path.splitext(args.out)[0] + "_meta.json"
    try:
        with open(args.prompt, "r", encoding="utf-8") as f:
            prompt_sha = hashlib.sha1(f.read().encode("utf-8")).hexdigest()[:12]
    except OSError:
        prompt_sha = ""
    rec = {
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "input": args.input,
        "rows_this_run": n_rows,
        "prompt": args.prompt,
        "prompt_sha1_12": prompt_sha,
        "model": args.model,
        "temperature": (args.temperature if args.temperature is not None
                        else config.TEMPERATURE),
        "repeat": args.repeat,
        "resume": bool(args.resume),
        "python": sys.version.split()[0],
    }
    data = {"output": args.out, "runs": []}
    if os.path.exists(meta_path):
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, ValueError):
            pass
    if not isinstance(data, dict):
        data = {"output": args.out, "runs": []}
    data.setdefault("runs", []).append(rec)
    data["output"] = args.out
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    return meta_path


def split_template(template):
    """把 prompt 模板拆成「静态 system 段」和「动态 user 段」。

    为什么要有这个函数（2026-11-25）：
        DeepSeek 的上下文缓存是**前缀缓存**——从第一个 token 开始，
        连续相同的部分才算命中。原先把 {Compound}/{Context} 放在第 3 行，
        等于从第 3 行起每条都不同，后面 20 多行静态说明全部作废，
        实测命中率只有 16%（241k / 8.05M）。

    约定：
        模板里写一行 ===DATA===，它之前是永远不变的说明，之后是每条数据独有的内容。
        分隔线之前出现任何 {占位符} 都直接报错，因为那会让缓存静默失效。

    返回 (system_text, user_template)；没有分隔符时 system_text 为 None，
    整个模板当 user 用（兼容旧 prompt）。
    """
    if DATA_MARKER in template:
        head, tail = template.split(DATA_MARKER, 1)
        head, tail = head.strip(), tail.strip()
        leaked = re.findall(r"\{[A-Za-z_]+\}", head)
        if leaked:
            raise RuntimeError(
                "prompt 的 ===DATA=== 之前仍有占位符 %s，缓存会失效。"
                "把这一段挪到分隔线之后。" % sorted(set(leaked)))
        if not head:
            raise RuntimeError("===DATA=== 之前的静态段是空的，缓存无从命中。")
        return head, tail
    return None, template.strip()


def fill_placeholders(text, rec, cols):
    """把 {xxx} 换成数据里的值。"""
    def get(name, default=""):
        if name in cols:
            i = cols.index(name)
            if i < len(rec):
                return rec[i]
        return default

    mapping = {
        "Compound": get("Compound"),
        "ParticleVerb": get("ParticleVerb"),
        "Mod": get("Mod"),
        "Head": get("Head"),
        "Base": get("Base"),
        "Particle": get("Particle"),
        "Context": get("Context"),
        "context": get("Context"),
        "compound": get("Compound") or get("ParticleVerb"),
        "mod": get("Mod"),
        "head": get("Head"),
        "Etym": get("Etym"),
        "etym": get("Etym"),
    }
    filled = text
    for k, v in mapping.items():
        filled = filled.replace("{" + k + "}", str(v))
    return filled


def build_messages(system_text, user_template, rec, cols):
    """静态段装 system，动态段装 user。顺序固定，缓存才有命中的可能。"""
    msgs = []
    if system_text:
        msgs.append({"role": "system", "content": system_text})
    msgs.append({"role": "user", "content": fill_placeholders(user_template, rec, cols)})
    return msgs


def parse_scores(text):
    """从模型输出里抠出分数。宽容一点，尽量不因为格式失败。"""
    # 1) 优先找 JSON 块
    for m in re.finditer(r"\{[^{}]*\}", text):
        frag = m.group(0)
        try:
            d = json.loads(frag)
        except Exception:
            # 容错：把键名补引号
            try:
                d = json.loads(re.sub(r"(\w+)\s*:", r'"\1":', frag))
            except Exception:
                continue
        mod = None
        head = None
        score = None
        for k, v in d.items():
            kl = k.lower()
            try:
                val = float(v)
            except (TypeError, ValueError):
                continue
            if "mod" in kl:
                mod = val
            elif "head" in kl:
                head = val
            elif "score" in kl or kl in ("avg", "prediction", "rating"):
                score = val
        if mod is not None or head is not None:
            return mod, head
        if score is not None:
            return score, None

    # 2) 兜底：找 "modifier_score: 3.2" 这类写法
    mod = re.search(r"mod(?:ifier)?[_ ]?score\s*[:：=]\s*([0-9.]+)", text, re.I)
    head = re.search(r"head[_ ]?score\s*[:：=]\s*([0-9.]+)", text, re.I)
    if mod or head:
        return (float(mod.group(1)) if mod else None,
                float(head.group(1)) if head else None)

    # 3) 再兜底：整段只有一两个数字
    nums = re.findall(r"\b([0-5](?:\.\d+)?)\b", text)
    if len(nums) == 1:
        return float(nums[0]), None
    if len(nums) >= 2:
        return float(nums[0]), float(nums[1])

    return None, None


# 缓存与 token 的累计器。DeepSeek 的缓存是自动的、无需显式断点，
# 因此没有 Anthropic 的 cache_creation_input_tokens；对应字段是
# prompt_cache_hit_tokens（命中）与 prompt_cache_miss_tokens（未命中）。
USAGE = {"calls": 0, "hit": 0, "miss": 0, "out": 0}


def parse_usage(u):
    """从 API 返回的 usage 里取出缓存命中/未命中/输出 token。

    字段名以 DeepSeek 文档为准；同时兼容 prompt_tokens_details.cached_tokens
    这种 OpenAI 风格的写法，缺失时返回 0 而不是报错。
    """
    if not u:
        return 0, 0, 0
    hit = u.get("prompt_cache_hit_tokens")
    miss = u.get("prompt_cache_miss_tokens")
    if hit is None:
        hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if hit is None:
        hit = 0
    if miss is None:
        p = u.get("prompt_tokens") or 0
        miss = max(0, p - hit)
    return int(hit), int(miss), int(u.get("completion_tokens") or 0)


_SESSION = None


def _session():
    """返回一个不走系统代理的 requests.Session。

    为什么（2026-11-25）：本机环境变量里设了 https_proxy=http://127.0.0.1:3230，
    这个本地代理会间歇性 RemoteDisconnected，表现为整批请求成片失败
    （实测 20 条里 15 条 ERROR，同一时刻直连却返回 200）。
    api.deepseek.com 本身可直连，因此把这个会话的 trust_env 关掉，
    不让环境代理接管。要恢复走代理，删掉 trust_env=False 即可。
    """
    global _SESSION
    if _SESSION is None:
        requests = _need_requests()
        s = requests.Session()
        s.trust_env = False
        _SESSION = s
    return _SESSION


def call_api(messages, model, max_tokens=None, effort=None, temperature=None):
    requests = _need_requests()
    headers = {
        "Authorization": "Bearer " + config.API_KEY,
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": config.TEMPERATURE if temperature is None else temperature,
        "max_tokens": max_tokens or config.MAX_TOKENS,
    }
    eff = effort if effort is not None else getattr(config, "EFFORT", None)
    if eff:
        payload["effort"] = eff

    last_err = None
    for attempt in range(1, config.MAX_RETRY + 1):
        try:
            # 超时 300 秒（2026-11-25 改）：原值 90 秒对德语 v5 小数版不够。
            # 实测该单元单条默认推理 8,135 token / 74 秒，尾部常超过 90 秒；
            # 超时后 requests 抛异常，重试 3 次等于把同一段推理烧三遍，
            # 既费 token 又慢（每次重试还要等 90 秒）。给到 300 秒，让长推理跑完。
            try:
                r = _session().post(config.BASE_URL, headers=headers, json=payload, timeout=300)
            except Exception as e:
                # 本机证书链偶发失效（2026-11-25 实测：同一批 20 条请求里，
                # 中间 5 条成功、两头 15 条报 CERTIFICATE_VERIFY_FAILED）。
                # 这不是 prompt 或额度问题，重试同一路径也不会好。降级为不校验证书重发一次：
                # 报文仍是 TLS 加密，只是跳过服务端身份校验，换取跑批不中断。
                msg = str(e)
                if "CERTIFICATE_VERIFY_FAILED" not in msg and "SSL" not in msg:
                    raise
                try:
                    import urllib3
                    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
                except Exception:
                    pass
                print("  [提示] 证书校验失败，改用不校验模式重发（仅本地跳过身份校验）")
                r = _session().post(config.BASE_URL, headers=headers, json=payload,
                                    timeout=300, verify=False)
            if r.status_code == 200:
                data = r.json()
                ch = data["choices"][0]
                msg = ch.get("message", {})
                content = (msg.get("content") or "").strip()
                hit, miss, out = parse_usage(data.get("usage"))
                USAGE["calls"] += 1
                USAGE["hit"] += hit
                USAGE["miss"] += miss
                USAGE["out"] += out
                if content:
                    return content, (hit, miss, out)
                # 空回复：最常见的原因是推理把 max_tokens 吃光
                if ch.get("finish_reason") == "length":
                    raise RuntimeError(
                        "模型的推理过程耗尽了 max_tokens（finish_reason=length），答案为空。"
                        "请把 scripts\\config.py 里的 MAX_TOKENS 调大（当前 %d）。" % config.MAX_TOKENS)
                raise RuntimeError("模型返回空内容，finish_reason=%s" % ch.get("finish_reason"))
            if r.status_code in (401, 403):
                raise RuntimeError("API 认证失败（401/403）。请检查 config.py 里的 API_KEY 是否正确、账户是否有余额。")
            if r.status_code == 429:
                time.sleep(5 * attempt)
                last_err = "429 限流"
                continue
            last_err = f"HTTP {r.status_code}: {r.text[:200]}"
        except RuntimeError:
            raise
        except Exception as e:
            last_err = str(e)[:200]
        time.sleep(2 * attempt)

    raise RuntimeError("重试 %d 次仍失败：%s" % (config.MAX_RETRY, last_err))


def score_one(msgs, model, temperature=None):
    """跑一次打分，额度不够时自动升档。返回 (mod, head, text, 是否升过档)。"""
    budgets = []
    for mt, eff in ((config.MAX_TOKENS, None), (12000, None), (16384, "low")):
        if mt >= (budgets[-1][0] if budgets else 0):
            budgets.append((mt, eff))

    last = None
    for mt, eff in budgets:
        try:
            text, _usage = call_api(msgs, model, max_tokens=mt, effort=eff,
                                    temperature=temperature)
            mod, head = parse_scores(text)
            return mod, head, text, (mt != config.MAX_TOKENS)
        except Exception as e:
            last = e
            if "认证失败" in str(e) or "max_tokens" not in str(e):
                raise
    raise last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0, help="只跑前 N 条，0 表示全部")
    ap.add_argument("--model", default=config.MODEL)
    ap.add_argument("--resume", action="store_true",
                    help="续跑：输出文件已存在的 ContextID 跳过，新结果追加写入")
    ap.add_argument("--repeat", type=int, default=1,
                    help="同一条重复采样几次。>1 时结果取平均，原始采样另存 *_raw.csv")
    ap.add_argument("--temperature", type=float, default=None,
                    help="覆盖 config.TEMPERATURE。多次采样建议 0.7（文献区间 0.6-0.9）")
    args = ap.parse_args()

    if "在这里粘贴" in config.API_KEY:
        print("[错误] 你还没填 API Key。")
        print("       打开 scripts\\config.py，把 API_KEY 那一行改成你自己的 key。")
        return

    if not os.path.exists(args.input):
        print("[错误] 找不到输入文件：" + args.input)
        return
    if not os.path.exists(args.prompt):
        print("[错误] 找不到 Prompt 文件：" + args.prompt)
        return

    with open(args.prompt, "r", encoding="utf-8") as f:
        template = f.read()
    system_text, user_template = split_template(template)

    header, rows = read_tsv(args.input)
    cols = [c.strip() for c in header]

    if args.limit:
        rows = rows[:args.limit]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    os.makedirs(config.LOG_DIR, exist_ok=True)
    fail_log = os.path.join(config.LOG_DIR, "fail_%s.log" % os.path.basename(args.out).replace(".csv", ""))

    print(f"\n=== 批量打分 ===")
    print(f"输入：{args.input}  ({len(rows)} 条)")
    print(f"Prompt：{args.prompt}")
    # 2026-11-27 修：原来打印的是 config.TEMPERATURE，用 --temperature 覆盖时
    # 屏幕上仍显示 0.0，日志因此把 0.7 的双采样记成 0.0，事后核对会误判。
    eff_temp = args.temperature if args.temperature is not None else config.TEMPERATURE
    print(f"模型：{args.model}    temperature={eff_temp}")
    print(f"输出：{args.out}")
    if system_text:
        print(f"缓存结构：system {len(system_text)} 字符（固定） + user 动态段（每条不同）")
    else:
        print("缓存结构：整段当 user，没有固定前缀 —— 缓存不会命中")
    print()

    id_i = cols.index("ContextID") if "ContextID" in cols else 0

    meta_path = write_run_meta(args, len(rows))
    print(f"溯源记录：{meta_path}\n")

    # 续跑：先把已完成的 ContextID 读进来
    done = set()
    mode = "w"
    if args.resume and os.path.exists(args.out) and os.path.getsize(args.out) > 0:
        with open(args.out, "r", encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if row and row[0] != "ContextID":
                    done.add(row[0])
        mode = "a"
        print(f"续跑模式：已有 {len(done)} 条，跳过它们\n")

    ok = 0
    fail = 0
    skipped = 0
    escalated = 0
    raw_path = os.path.splitext(args.out)[0] + "_raw.csv"
    with open(args.out, mode, encoding="utf-8-sig", newline="") as fout, \
            open(raw_path, mode, encoding="utf-8-sig", newline="") as fraw:
        w = csv.writer(fout)
        wraw = csv.writer(fraw)
        if mode == "w":
            w.writerow(["ContextID", "pred_mod", "pred_head"])
            if args.repeat > 1:
                wraw.writerow(["ContextID", "rep", "pred_mod", "pred_head"])

        for idx, rec in enumerate(rows, 1):
            cid = rec[id_i] if id_i < len(rec) else str(idx)
            if cid in done:
                skipped += 1
                continue
            try:
                msgs = build_messages(system_text, user_template, rec, cols)
                mods, heads, last_text = [], [], ""
                for rep in range(args.repeat):
                    m1, h1, t1, esc = score_one(msgs, args.model, args.temperature)
                    if esc:
                        escalated += 1
                    last_text = t1
                    if m1 is not None:
                        mods.append(m1)
                    if h1 is not None:
                        heads.append(h1)
                    if args.repeat > 1:
                        wraw.writerow([cid, rep,
                                       "" if m1 is None else round(m1, 3),
                                       "" if h1 is None else round(h1, 3)])
                        fraw.flush()
                    if rep + 1 < args.repeat:
                        time.sleep(config.SLEEP_BETWEEN)

                if not mods and not heads:
                    fail += 1
                    with open(fail_log, "a", encoding="utf-8") as fl:
                        fl.write(f"{cid}\tPARSE_FAIL\t{last_text[:300]}\n")
                    print(f"  [{idx}/{len(rows)}] {cid}  解析失败，已记录")
                else:
                    # 多次采样取平均（2026-11-25 加）：
                    # 依据 arXiv 2506.13639 的实证——非确定性采样评分与人类判断的
                    # 相关性高于贪婪解码，且「平均」优于「中位数」和「多数投票」，
                    # 原因是平均值允许 4.5 这种更细的粒度，整数聚合会把粒度压掉。
                    mod = sum(mods) / len(mods) if mods else None
                    head = sum(heads) / len(heads) if heads else None
                    w.writerow([cid,
                                "" if mod is None else round(mod, 3),
                                "" if head is None else round(head, 3)])
                    fout.flush()          # 逐行落盘，进程被杀也不丢已完成的行
                    ok += 1
                    if idx % 10 == 0 or idx <= 3:
                        extra = ""
                        if args.repeat > 1:
                            extra = "  样本 mod=%s head=%s" % (
                                [round(x, 2) for x in mods], [round(x, 2) for x in heads])
                        print(f"  [{idx}/{len(rows)}] {cid}  mod={mod} head={head}{extra}")
            except Exception as e:
                fail += 1
                with open(fail_log, "a", encoding="utf-8") as fl:
                    fl.write(f"{cid}\tERROR\t{e}\n")
                print(f"  [{idx}/{len(rows)}] {cid}  出错：{str(e)[:120]}")
                if "认证失败" in str(e):
                    print("\n[中止] API Key 有问题，先修好再跑。")
                    break

            time.sleep(config.SLEEP_BETWEEN)

    print(f"\n完成：成功 {ok} 条，失败 {fail} 条，跳过 {skipped} 条，升额度救回 {escalated} 条")
    if USAGE["calls"]:
        prompt_tok = USAGE["hit"] + USAGE["miss"]
        rate = 100.0 * USAGE["hit"] / prompt_tok if prompt_tok else 0.0
        print("\n--- token 与缓存（本次进程累计）---")
        print(f"请求 {USAGE['calls']} 次")
        print(f"输入 {prompt_tok:,} token，其中缓存命中 {USAGE['hit']:,}（{rate:.1f}%），未命中 {USAGE['miss']:,}")
        print(f"输出 {USAGE['out']:,} token")
        print("说明：命中率低说明 prompt 里仍有靠前的可变内容，或首轮冷启动占比重。")
    if fail:
        print(f"失败明细见：{fail_log}")
    if ok:
        print(f"\n下一步：")
        print(f"  python scripts\\score.py --pred {args.out} --gold {args.input}")


if __name__ == "__main__":
    main()
