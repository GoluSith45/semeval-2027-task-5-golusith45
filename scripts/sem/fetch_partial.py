# -*- coding: utf-8 -*-
"""只取 HistWords zip 里的指定十年，不全量下载。

本机到 snap.stanford.edu 约 80 KB/s，coha-word 全量 0.51 GB 要一个多小时。
算语义漂移只需要最早的十年和最晚的十年（再加一个中间点做检查），
所以直接用 HTTP Range 读 zip 的中央目录，定位条目，只取那几个 txt。

zip 结构：EOCD 在文件尾部 -> 中央目录 -> 每个条目的 local header -> 压缩数据。
不依赖 zipfile，因为它要求 seekable 的整体文件。

用法：
    python scripts/sem/fetch_partial.py --which coha-word --decades 1810,1900,2000
"""
import argparse
import os
import struct
import sys
import time
import zlib

BASE = "https://snap.stanford.edu/historical_embeddings/%s_sgns.zip"
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
OUTDIR = os.path.join(ROOT, "data", "sem")


def make_session():
    import requests
    s = requests.Session()
    s.trust_env = False
    s.headers.update({"User-Agent": "Mozilla/5.0"})
    return s


def get_range(s, url, start, end, retries=4):
    """取 [start, end] 闭区间。返回 bytes。"""
    last = None
    for i in range(retries):
        try:
            r = s.get(url, headers={"Range": "bytes=%d-%d" % (start, end)}, timeout=120)
            if r.status_code in (200, 206):
                return r.content
            last = "HTTP %d" % r.status_code
        except Exception as e:
            last = type(e).__name__
            time.sleep(2 * (i + 1))
    raise RuntimeError("Range 失败 %d-%d：%s" % (start, end, last))


def tail_size(s, url):
    r = s.head(url, timeout=30)
    return int(r.headers["Content-Length"])


def read_central_directory(s, url, size):
    """从尾部找 EOCD，返回条目列表。"""
    tail = get_range(s, url, max(0, size - 65536), size - 1)
    pos = tail.rfind(b"PK\x05\x06")
    if pos < 0:
        raise RuntimeError("找不到 EOCD，可能需要更大尾部窗口")
    (_, _, _, _, total, cd_size, cd_off, _) = struct.unpack("<IHHHHIIH", tail[pos:pos + 22])
    cd = get_range(s, url, cd_off, cd_off + cd_size - 1)

    entries = []
    i = 0
    while i + 46 <= len(cd) and cd[i:i + 4] == b"PK\x01\x02":
        # 中央目录头 46 字节：从 offset 10 起是 method/time/date/crc/两个 size/
        # 三个 len/disk/int_attr/ext_attr/local_header_offset
        (method, _t, _d, _crc, comp_size, uncomp_size,
         name_len, extra_len, comment_len, _disk, _ia, _ea,
         lho) = struct.unpack("<HHHIIIHHHHHII", cd[i + 10:i + 46])
        name = cd[i + 46:i + 46 + name_len].decode("utf-8", "ignore")
        entries.append({
            "name": name, "method": method, "comp_size": comp_size,
            "uncomp_size": uncomp_size, "offset": lho,
        })
        i += 46 + name_len + extra_len + comment_len
    return entries, total


def read_entry(s, url, e):
    """取一个条目的解压后内容。"""
    lh = get_range(s, url, e["offset"], e["offset"] + 29)
    name_len, extra_len = struct.unpack("<HH", lh[26:30])
    data_start = e["offset"] + 30 + name_len + extra_len
    raw = get_range(s, url, data_start, data_start + e["comp_size"] - 1)
    if e["method"] == 0:
        return raw
    return zlib.decompress(raw, -15)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--which", required=True)
    ap.add_argument("--decades", default="", help="逗号分隔；留空则取最早、中间、最晚各一个")
    a = ap.parse_args()

    url = BASE % a.which
    s = make_session()
    size = tail_size(s, url)
    print("远端 %s  %.2f GB" % (a.which, size / 1e9))

    entries, _ = read_central_directory(s, url, size)
    # HistWords 的 zip 里是 <decade>-w.npy（40000×300 或 100000×300 的矩阵）
    # 与 <decade>-vocab.pkl（对应词表），不是文本
    mats = [e for e in entries if e["name"].endswith("-w.npy")]
    vocab = {os.path.basename(e["name"])[:-4].replace("-vocab", ""): e
             for e in entries if e["name"].endswith("-vocab.pkl")}
    mats.sort(key=lambda e: os.path.basename(e["name"]))
    decades = [os.path.basename(e["name"])[:4] for e in mats]
    print("zip 内 %d 个十年：%s ... %s" % (len(mats), decades[0], decades[-1]))

    if a.decades:
        want = [x.strip() for x in a.decades.split(",") if x.strip()]
    else:
        want = [decades[0], decades[len(decades) // 2], decades[-1]]

    os.makedirs(OUTDIR, exist_ok=True)
    outdir = os.path.join(OUTDIR, a.which)
    os.makedirs(outdir, exist_ok=True)

    for w in want:
        hit = [e for e in mats if os.path.basename(e["name"]).startswith(w)]
        if not hit:
            print("  跳过 %s：zip 内没有这个十年" % w)
            continue
        for e in (hit[0], vocab.get(w)):
            if e is None:
                print("  %s 缺词表，跳过" % w)
                continue
            t0 = time.time()
            base = os.path.basename(e["name"])
            print("  取 %s（压缩 %.1f MB，解压 %.1f MB）..." % (
                base, e["comp_size"] / 1e6, e["uncomp_size"] / 1e6), flush=True)
            data = read_entry(s, url, e)
            p = os.path.join(outdir, base)
            with open(p, "wb") as f:
                f.write(data)
            print("    已保存 %s（%.1f MB，%.0f 秒）" % (p, len(data) / 1e6, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
