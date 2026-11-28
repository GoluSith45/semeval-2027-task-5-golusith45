"""fetch_resources.py —— 抢下所有还需要的外部资源。

走系统代理 127.0.0.1:7890（实测唯一能通 HF 的链路）。
支持断点续传：已下载的文件按 Content-Length 校验，不足就 Range 接着下。

用法：
  python scripts/fetch_resources.py            # 下全部
  python scripts/fetch_resources.py --only hf  # 只下 HuggingFace 那批
"""
import argparse
import os
import sys
import time

import requests

PROXY = "http://127.0.0.1:7890"
ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "models")
UA = {"User-Agent": "Mozilla/5.0"}

HF = "https://huggingface.co/%s/resolve/main/%s"

# (分组, 目标路径, URL, 预估字节, 说明)
RES = [
    # ---- 模型权重：句级上下文表示，L1.5 的核心 ----
    ("hf", "distilbert-base-uncased/config.json", HF % ("distilbert-base-uncased", "config.json"), 483, ""),
    ("hf", "distilbert-base-uncased/vocab.txt", HF % ("distilbert-base-uncased", "vocab.txt"), 232_000, ""),
    ("hf", "distilbert-base-uncased/tokenizer.json", HF % ("distilbert-base-uncased", "tokenizer.json"), 466_000, ""),
    ("hf", "distilbert-base-uncased/tokenizer_config.json", HF % ("distilbert-base-uncased", "tokenizer_config.json"), 1_300, ""),
    ("hf", "distilbert-base-uncased/model.safetensors", HF % ("distilbert-base-uncased", "model.safetensors"), 268_000_000, "268MB"),

    ("hf", "bert-base-uncased/config.json", HF % ("bert-base-uncased", "config.json"), 570, ""),
    ("hf", "bert-base-uncased/vocab.txt", HF % ("bert-base-uncased", "vocab.txt"), 232_000, ""),
    ("hf", "bert-base-uncased/tokenizer.json", HF % ("bert-base-uncased", "tokenizer.json"), 2_300_000, ""),
    ("hf", "bert-base-uncased/tokenizer_config.json", HF % ("bert-base-uncased", "tokenizer_config.json"), 1_300, ""),
    ("hf", "bert-base-uncased/model.safetensors", HF % ("bert-base-uncased", "model.safetensors"), 440_000_000, "440MB"),

    ("hf", "all-MiniLM-L6-v2/config.json", HF % ("sentence-transformers/all-MiniLM-L6-v2", "config.json"), 600, ""),
    ("hf", "all-MiniLM-L6-v2/tokenizer.json", HF % ("sentence-transformers/all-MiniLM-L6-v2", "tokenizer.json"), 466_000, ""),
    ("hf", "all-MiniLM-L6-v2/tokenizer_config.json", HF % ("sentence-transformers/all-MiniLM-L6-v2", "tokenizer_config.json"), 1_200, ""),
    ("hf", "all-MiniLM-L6-v2/model.safetensors", HF % ("sentence-transformers/all-MiniLM-L6-v2", "model.safetensors"), 90_000_000, "90MB"),

    # ---- 静态词向量：Kurtyigit 2025 的 Skip-gram 基线同源 ----
    ("vec", "glove.6B.zip", "https://downloads.cs.stanford.edu/nlp/data/glove.6B.zip", 862_182_613, "862MB"),

    # ---- 组合性金标数据集：Cordeiro 2019 的合集，含 Reddy 90 / McCarthy 等 ----
    ("data", "comp-datasets-release-v2.tar.gz",
     "http://pageperso.lis-lab.fr/~carlos.ramisch/download_files/compounds/comp-datasets-release-v2.tar.gz",
     1_949_789, "1.9MB"),
    ("data", "lexsub-nc.tar.gz",
     "http://pageperso.lis-lab.fr/~carlos.ramisch/download_files/compounds/lexsub-nc.tar.gz",
     206_792, "207KB"),

    # ---- 词典：义项数换 WordNet 重算，比 Wiktionary 的 79 个义项稳 ----
    ("data", "WordNet-3.0.tar.gz",
     "https://wordnetcode.princeton.edu/3.0/WordNet-3.0.tar.gz",
     11_537_239, "11.5MB"),

    # ---- Kurtyigit 2025 的代码与 Reddy 数据 ----
    ("data", "CouchPotato-main.zip",
     "https://github.com/seinan9/CouchPotato/archive/refs/heads/main.zip",
     0, "未知"),
]

PKGS = {
    "hf": [r for r in RES if r[0] == "hf"],
    "vec": [r for r in RES if r[0] == "vec"],
    "data": [r for r in RES if r[0] == "data"],
    "all": RES,
}


def fetch(session, rel, url, expect):
    dest = os.path.join(ROOT, rel)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if have and expect and have >= expect * 0.98:
        print("  跳过（已有 %.1fMB）%s" % (have / 1e6, rel))
        return True
    headers = dict(UA)
    if have:
        headers["Range"] = "bytes=%d-" % have
        print("  续传 %s（已有 %.1fMB）" % (rel, have / 1e6))
    else:
        print("  下载 %s" % rel)

    t0 = time.time()
    last = 0
    try:
        r = session.get(url, headers=headers, stream=True, timeout=60, verify=False,
                        allow_redirects=True)
        if r.status_code not in (200, 206):
            print("    失败 %d %s" % (r.status_code, url))
            return False
        total = int(r.headers.get("content-length", 0)) + (have if r.status_code == 206 else 0)
        mode = "ab" if (have and r.status_code == 206) else "wb"
        done = have if mode == "ab" else 0
        with open(dest, mode) as f:
            for chunk in r.iter_content(262144):
                f.write(chunk)
                done += len(chunk)
                if time.time() - last > 5:
                    last = time.time()
                    sp = done / max(time.time() - t0, 0.01) / 1e6
                    pct = 100.0 * done / total if total else 0
                    print("    %6.1f/%6.1fMB %5.1f%% %5.2fMB/s" % (
                        done / 1e6, total / 1e6 if total else 0, pct, sp))
        print("  完成 %.1fMB 用时 %.1fs" % (done / 1e6, time.time() - t0))
        return True
    except Exception as e:
        print("    异常 %s %s" % (type(e).__name__, str(e)[:90]))
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="all", choices=list(PKGS))
    args = ap.parse_args()

    session = requests.Session()
    session.trust_env = False
    session.proxies = {"http": PROXY, "https": PROXY}
    os.makedirs(ROOT, exist_ok=True)

    ok = fail = 0
    t_all = time.time()
    for grp, rel, url, expect, note in PKGS[args.only]:
        if fetch(session, rel, url, expect):
            ok += 1
        else:
            fail += 1
    print("\n合计 %d 成功 / %d 失败，用时 %.0f 秒" % (ok, fail, time.time() - t_all))
    print("落地目录 %s" % ROOT)


if __name__ == "__main__":
    main()
