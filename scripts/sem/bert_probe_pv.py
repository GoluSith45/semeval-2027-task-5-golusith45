# -*- coding: utf-8 -*-
"""
小品词动词（particle verb）专用上下文偏移探针。

与 bert_probe.py 的差别只在「怎么在句子里找到两个成分」：
  NN 是两个相邻名词，整串 find 通常能命中；
  PV 的动词有屈折（strike -> struck、take -> took），德语的可分离前缀还会
  粘在动词里（ab|gelehnt），整串 find 命中率只有 27% / 16%。
  这里改成：词级切分 -> 词干匹配找动词 -> 整词匹配找小品词 -> 取距离最近的
  一对；德语若两者同处一个词，就用那个词作为整体 span。

输出每个成分的上下文偏移：
  shift_base     = 1 - cos(句中 base 向量, 孤立 base 向量)
  shift_particle = 1 - cos(句中 particle 向量, 孤立 particle 向量)
  shift_pv       = 1 - cos(整条表达向量, 孤立短语向量)
  cos_pv_base / cos_pv_particle = 整条表达与各部件的贴合
"""
import argparse
import csv
import os
import re
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drift_corr import pearson, rankdata  # noqa: E402

# 成分词的孤立模板：给动词和小品词各自合适的句框
TPL_BASE_EN = ["They will {w} it.", "We should {w} now.", "I saw them {w} it."]
TPL_PART_EN = ["He looked {w}.", "She put it {w}.", "They went {w}."]
TPL_PV_EN = ["They decided to {w} it.", "We should {w} now.", "I saw them {w} it."]
TPL_BASE_DE = ["Sie werden es {w}.", "Wir sollen jetzt {w}.", "Ich sah sie {w}."]
TPL_PART_DE = ["Er ging {w}.", "Sie legte es {w}.", "Wir fuhren {w}."]
TPL_PV_DE = ["Sie werden {w}.", "Wir sollen jetzt {w}.", "Ich sah sie {w}."]

WORD_RE = re.compile(r"[A-Za-zÄÖÜäöüß]+(?:['\-][A-Za-zÄÖÜäöüß]+)*")

# 强变化动词的屈折词干表。德语 32 个 base、英语 29 个 base 都在覆盖范围内；
# 表外的词退回「去后缀 + 前 4/3 字符」，仍能匹配规则变化。
IRREG_DE = {
    "nehmen": ["nimm", "nahm", "nomm", "genehm"],
    "geben": ["gib", "gab", "geb"],
    "gehen": ["geh", "ging", "gang"],
    "fahren": ["fahr", "fuhr", "fähr"],
    "fangen": ["fang", "fing", "fäng"],
    "graben": ["grab", "grub", "gräb"],
    "heben": ["heb", "hob", "hüb"],
    "lassen": ["lass", "ließ", "liess"],
    "schreiben": ["schreib", "schrieb"],
    "sprechen": ["sprech", "sprach", "sproch", "sprich"],
    "treffen": ["treff", "traf", "troff", "triff"],
    "weisen": ["weis", "wies"],
    "wenden": ["wend", "wand"],
    "denken": ["denk", "dach"],
    "hauen": ["hau", "hieb"],
}
IRREG_EN = {
    "blow": ["blew", "blown"],
    "break": ["broke", "broken"],
    "catch": ["caught"],
    "fall": ["fell", "fallen"],
    "get": ["got", "gotten"],
    "go": ["went", "gone"],
    "lead": ["led"],
    "run": ["ran"],
    "send": ["sent"],
    "shoot": ["shot"],
    "strike": ["struck", "stricken"],
    "take": ["took", "taken"],
    "put": ["put"],
    "set": ["set"],
}


def load_rows(path, limit=None):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    return rows[:limit] if limit else rows


def find_span(offsets, start, end):
    return [i for i, (a, b) in enumerate(offsets)
            if a is not None and b is not None and a < end and b > start]


def split_words(text):
    """返回 [(start, end, lower_text)]，按字母串切词"""
    return [(m.start(), m.end(), m.group(0).lower()) for m in WORD_RE.finditer(text)]


def stems(base, lang):
    """生成用于匹配句中屈折形式的词干候选，长度从长到短"""
    b = base.lower()
    table = IRREG_DE if lang == "de" else IRREG_EN
    out = [b]
    for w in table.get(b, []):
        out.append(w)
    if lang == "de":
        for suf in ("en", "n", "e", "te", "t"):
            if b.endswith(suf) and len(b) - len(suf) >= 3:
                out.append(b[: -len(suf)])
    else:
        for suf in ("e", "y"):
            if b.endswith(suf) and len(b) - len(suf) >= 3:
                out.append(b[: -len(suf)])
    # 兜底前缀：强变化动词（strike/struck、sprechen/sprach）只有前 3-4 字符稳定
    for k in (4, 3):
        if len(b) >= k:
            out.append(b[:k])
    seen, uniq = set(), []
    for s in out:
        if s not in seen and len(s) >= 3:
            seen.add(s)
            uniq.append(s)
    return uniq


def pick_base(words, base, lang):
    """在词表里找与 base 最像的词，返回下标或 None"""
    cands = stems(base, lang)
    for s in cands:
        hits = [i for i, (_, _, w) in enumerate(words) if s in w and abs(len(w) - len(base)) <= 6]
        if hits:
            return hits, s
    return [], ""


def pick_particle(words, particle):
    """整词匹配，或作为前缀粘在更长的词里（德语可分离前缀）"""
    p = particle.lower()
    exact = [i for i, (_, _, w) in enumerate(words) if w == p]
    if exact:
        return exact, "exact"
    glued = [i for i, (_, _, w) in enumerate(words) if w.startswith(p) and len(w) > len(p) + 1]
    if glued:
        return glued, "glued"
    return [], ""


def choose_span(words, base_idx, part_idx, part_mode, max_dist=8):
    """从候选里选最可能的一对，返回 (start, end, mode) 字符区间

    德语可分离前缀与动词之间常隔一个宾语短语（nimmt die Nummer dir ab），
    窗口放到 12 个词；英语一般不超过 8 个词。
    """
    best = None
    for bi in base_idx:
        for pi in part_idx:
            d = abs(bi - pi)
            if d > max_dist:
                continue
            if best is None or d < best[0]:
                best = (d, bi, pi)
    if best is None:
        return None
    _, bi, pi = best
    # 德语粘着：同一词或相邻词内，前缀在动词词首 -> 用整词
    if part_mode == "glued" and (bi == pi or abs(bi - pi) <= 0):
        s, e, _ = words[bi]
        return (s, e, "glued")
    s1, e1, _ = words[bi]
    s2, e2, _ = words[pi]
    return (min(s1, s2), max(e1, e2), "split")


def encode_batch(tok, texts, max_len=192):
    enc = tok(texts, return_tensors="pt", padding=True, truncation=True,
              max_length=max_len, return_offsets_mapping=True)
    offs = enc.pop("offset_mapping")
    return enc, offs


@torch.no_grad()
def hidden(model, enc, layers):
    out = model(**enc, output_hidden_states=True)
    return [out.hidden_states[l] for l in layers]


def unit(x):
    return x / torch.norm(x, dim=-1, keepdim=True).clamp_min(1e-8)


def cos(a, b):
    if a is None or b is None:
        return float("nan")
    return float(torch.dot(unit(a), unit(b)))


def iso_vector(tok, model, dev, word, templates, layers):
    """把一个词放进若干模板，取该词 span 的均值向量，逐层返回"""
    texts = [t.format(w=word) for t in templates]
    enc, offs = encode_batch(tok, texts)
    enc = {k: v.to(dev) for k, v in enc.items()}
    hs = hidden(model, enc, layers)
    out = []
    for h in hs:
        acc = []
        for bi, t in enumerate(texts):
            p = t.lower().find(word.lower())
            idx = find_span(offs[bi].tolist(), p, p + len(word))
            if idx:
                acc.append(h[bi].float().cpu()[idx].mean(dim=0))
        out.append(torch.stack(acc).mean(dim=0) if acc else None)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--lang", default="en", choices=["en", "de"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModel.from_pretrained(args.model).to(dev).eval()
    n_layer = model.config.num_hidden_layers
    layers = [int(x) for x in args.layers.split(",")] if args.layers else list(range(n_layer + 1))
    print("模型 %s  层数 %d  层 %s  设备 %s" % (os.path.basename(args.model.rstrip("/")), n_layer, layers, dev))

    rows = load_rows(args.data, args.limit or None)
    print("行数", len(rows))

    tpl_base = TPL_BASE_DE if args.lang == "de" else TPL_BASE_EN
    tpl_part = TPL_PART_DE if args.lang == "de" else TPL_PART_EN
    tpl_pv = TPL_PV_DE if args.lang == "de" else TPL_PV_EN

    # ---------- 1. 句中向量 ----------
    recs, miss, modes = [], 0, {}
    for s in range(0, len(rows), args.batch):
        chunk = rows[s:s + args.batch]
        texts = [r["Context"] for r in chunk]
        enc, offs = encode_batch(tok, texts)
        enc = {k: v.to(dev) for k, v in enc.items()}
        hs = hidden(model, enc, layers)
        for bi, r in enumerate(chunk):
            ctx = r["Context"]
            words = split_words(ctx)
            b_idx, used_stem = pick_base(words, r["Base"], args.lang)
            p_idx, p_mode = pick_particle(words, r["Particle"])
            span = choose_span(words, b_idx, p_idx, p_mode, 12 if args.lang == "de" else 8)
            if span is None:
                miss += 1
                recs.append(None)
                continue
            start, end, mode = span
            modes[mode] = modes.get(mode, 0) + 1
            off = offs[bi].tolist()
            pv_idx = find_span(off, start, end)
            # 两个成分各自的字符区间：分开时各取本词，粘着时两者同为该词
            cand = []
            for i in b_idx:
                for j in p_idx:
                    cand.append((abs(i - j), i, j))
            cand.sort()
            if not cand:
                miss += 1
                recs.append(None)
                continue
            _, bi_, pi_ = cand[0]
            if mode == "glued":
                bs, be, _ = words[bi_]
                ps, pe, _ = words[bi_]
            else:
                bs, be, _ = words[bi_]
                ps, pe, _ = words[pi_]
            bidx = find_span(off, bs, be)
            pidx2 = find_span(off, ps, pe)
            if not pv_idx or not bidx or not pidx2:
                miss += 1
                recs.append(None)
                continue
            per_layer = []
            for h in hs:
                v = h[bi].float().cpu()
                per_layer.append((v[pv_idx].mean(dim=0), v[bidx].mean(dim=0), v[pidx2].mean(dim=0)))
            recs.append((r["ContextID"], r["ParticleVerb"], r["Base"], r["Particle"],
                         float(r["Avg"]), per_layer, mode))
    ok = [x for x in recs if x is not None]
    print("对齐成功 %d / %d（%.1f%%）  定位方式 %s"
          % (len(ok), len(rows), 100.0 * len(ok) / len(rows), modes))

    # ---------- 2. 孤立向量 ----------
    # 三组分开建：base 用动词模板，particle 用副词/介词模板，整条短语用短语模板
    iso = {}
    for w in sorted({r[2].lower() for r in ok}):
        iso["B:" + w] = iso_vector(tok, model, dev, w, tpl_base, layers)
    for w in sorted({r[3].lower() for r in ok}):
        iso["P:" + w] = iso_vector(tok, model, dev, w, tpl_part, layers)
    for w in sorted({r[1].lower() for r in ok}):
        iso["V:" + w] = iso_vector(tok, model, dev, w, tpl_pv, layers)
    print("孤立向量：base %d  particle %d  短语 %d"
          % (len([k for k in iso if k.startswith("B:")]),
             len([k for k in iso if k.startswith("P:")]),
             len([k for k in iso if k.startswith("V:")])))

    # ---------- 3. 写出 ----------
    header = ["ContextID", "ParticleVerb", "Base", "Particle", "Avg", "layer", "mode",
              "shift_base", "shift_particle", "shift_pv",
              "cos_pv_base", "cos_pv_particle", "cos_base_particle"]
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for cid, pv, base, part, gold, per_layer, mode in ok:
            for li, l in enumerate(layers):
                vpv, vb, vp = per_layer[li]
                ib = iso["B:" + base.lower()][li]
                ip = iso["P:" + part.lower()][li]
                iv = iso["V:" + pv.lower()][li]
                w.writerow([cid, pv, base, part, gold, l, mode,
                            round(1 - cos(vb, ib), 5), round(1 - cos(vp, ip), 5),
                            round(1 - cos(vpv, iv), 5),
                            round(cos(vpv, vb), 5), round(cos(vpv, vp), 5),
                            round(cos(vb, vp), 5)])
    print("写出", args.out)

    # ---------- 4. 逐层 ρ ----------
    data = {}
    with open(args.out, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            data.setdefault(int(r["layer"]), []).append(r)
    metrics = header[7:]
    print("\n%-4s %-17s %8s" % ("层", "指标", "vs Avg"))
    for l in layers:
        rs = data[l]
        g = np.array([float(x["Avg"]) for x in rs])
        for m in metrics:
            v = np.array([float(x[m]) for x in rs])
            msk = ~np.isnan(v)
            print("%-4d %-17s %+8.4f" % (l, m, pearson(rankdata(v[msk]), rankdata(g[msk]))))
        print("")


if __name__ == "__main__":
    main()
