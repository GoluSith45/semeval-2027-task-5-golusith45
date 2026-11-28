# -*- coding: utf-8 -*-
"""下载 HistWords 历时词向量（Hamilton et al. 2016）。

英语用 coha-word（COHA 语料，1810-2009，每十年一份，0.51GB），
德语用 ger-all（Google Ngram，1800-1990，0.42GB）。
两者都比 eng-all（1.69GB）小，覆盖常用词足够；不够再补。

用法：
    python scripts/sem/fetch_vectors.py --which coha-word
    python scripts/sem/fetch_vectors.py --which ger-all
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "scripts"))

BASE = "https://snap.stanford.edu/historical_embeddings/%s_sgns.zip"
OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "sem")


def fetch(name, outdir):
    import requests
    url = BASE % name
    os.makedirs(outdir, exist_ok=True)
    dest = os.path.join(outdir, "%s_sgns.zip" % name)

    head = requests.head(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
    total = int(head.headers.get("Content-Length") or 0)

    have = os.path.getsize(dest) if os.path.exists(dest) else 0
    if total and have >= total:
        print("已完整下载：%s（%.2f GB）" % (dest, have / 1e9))
        return dest

    headers = {"User-Agent": "Mozilla/5.0"}
    if have:
        headers["Range"] = "bytes=%d-" % have
        print("断点续传，从 %.1f MB 开始" % (have / 1e6))

    s = requests.Session()
    s.trust_env = False          # 本机代理 127.0.0.1:3230 会间歇断连，直连
    t0 = time.time()
    last = t0
    with s.get(url, headers=headers, stream=True, timeout=120) as r:
        r.raise_for_status()
        mode = "ab" if have and r.status_code == 206 else "wb"
        if mode == "wb":
            have = 0
        with open(dest, mode) as f:
            for chunk in r.iter_content(1 << 20):
                if not chunk:
                    continue
                f.write(chunk)
                have += len(chunk)
                now = time.time()
                if now - last > 15:
                    last = now
                    sp = have / max(now - t0, 1e-6) / 1e6
                    pct = 100.0 * have / total if total else 0
                    print("  %.1f%%  %.0f/%.0f MB  %.1f MB/s" % (
                        pct, have / 1e6, total / 1e6, sp), flush=True)
    print("完成：%s（%.2f GB，%.0f 秒）" % (dest, os.path.getsize(dest) / 1e9, time.time() - t0))
    return dest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True, help="coha-word / ger-all / eng-all / coha-lemma")
    ap.add_argument("--outdir", default=OUTDIR)
    a = ap.parse_args()
    fetch(a.which, a.outdir)
