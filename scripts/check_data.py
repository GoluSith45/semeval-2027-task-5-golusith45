# -*- coding: utf-8 -*-
r"""
check_data.py —— 检查 ComPartMent 数据是否下载完整、格式是否正确。

用法（在 ComPartMent_项目 目录下）：
    python scripts\check_data.py

它会自动扫描 data/ 目录下所有 .tsv 文件并打印诊断信息。
"""

import os
import sys
import csv
import glob

# 让脚本无论从哪个目录运行都能找到 config
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config

DATA_DIR = config.DATA_DIR


def read_tsv(path):
    """读 tsv，返回 (表头, 行列表, 编码)"""
    for enc in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            with open(path, "r", encoding=enc, newline="") as f:
                rows = list(csv.reader(f, delimiter="\t"))
            if not rows:
                return [], [], enc
            return rows[0], rows[1:], enc
        except UnicodeDecodeError:
            continue
    raise RuntimeError("无法识别文件编码：" + path)


def analyse(path):
    name = os.path.basename(path)
    size = os.path.getsize(path)
    header, rows, enc = read_tsv(path)

    print("=" * 78)
    print(f"文件：{name}    大小：{size/1024:.1f} KB    编码：{enc}")
    print(f"行数（不含表头）：{len(rows)}")

    if not header:
        print("  [警告] 文件是空的")
        return

    print(f"列名（{len(header)} 列）：{header}")

    # 判断类型
    cols = [c.strip() for c in header]
    is_nn = "Compound" in cols
    is_pv = "ParticleVerb" in cols
    kind = "名词复合词(nn)" if is_nn else ("小品词动词(pv)" if is_pv else "未知类型")

    has_label = ("ModAvg" in cols) or ("Avg" in cols)
    print(f"类型：{kind}    是否带答案列：{'是' if has_label else '否（这是 test 集）'}")

    # 统计目标词数与分数范围
    def col_index(name_):
        try:
            return cols.index(name_)
        except ValueError:
            return None

    id_col = col_index("ContextID")
    comp_col = col_index("Compound") if is_nn else col_index("ParticleVerb")

    targets = set()
    if comp_col is not None:
        for r in rows:
            if len(r) > comp_col:
                targets.add(r[comp_col])
    print(f"唯一目标表达数：{len(targets)}")

    def score_range(colname):
        i = col_index(colname)
        if i is None:
            return None
        vals = []
        for r in rows:
            if len(r) > i:
                try:
                    vals.append(float(r[i]))
                except ValueError:
                    pass
        if not vals:
            return None
        return min(vals), max(vals), sum(vals) / len(vals), len(vals)

    for c in ("ModAvg", "HeadAvg", "Avg", "ModStd", "HeadStd", "Std"):
        rng = score_range(c)
        if rng:
            lo, hi, mean, n = rng
            flag = ""
            if (c.endswith("Avg") or c == "Avg") and (lo < 0 or hi > 5):
                flag = "  [警告] 超出 0-5 范围！"
            print(f"  {c:8s}  min={lo:.2f}  max={hi:.2f}  均值={mean:.2f}  有效值={n}{flag}")

    # 检查 ID 是否唯一
    if id_col is not None:
        ids = [r[id_col] for r in rows if len(r) > id_col]
        if len(ids) != len(set(ids)):
            print(f"  [警告] ContextID 有重复：{len(ids)-len(set(ids))} 个")
        else:
            print("  ContextID 全部唯一（正常）")

    # 抽样看一行
    if rows:
        r = rows[0]
        print("  第一条样本：")
        for i, c in enumerate(cols):
            if i < len(r):
                v = r[i]
                if len(v) > 90:
                    v = v[:90] + "..."
                print(f"      {c} = {v}")


def main():
    print("\n=== ComPartMent 数据体检 ===\n")
    print(f"数据目录：{DATA_DIR}\n")

    if not os.path.isdir(DATA_DIR):
        print("[错误] 找不到 data 目录。请确认已创建：")
        print("       " + DATA_DIR)
        return

    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.tsv")))
    # 也支持嵌套一层（解压时多套了一层目录的情况）
    if not files:
        files = sorted(glob.glob(os.path.join(DATA_DIR, "*", "*.tsv")))

    if not files:
        print("[错误] data 目录里没有任何 .tsv 文件。")
        print("")
        print("请检查：")
        print("  1. 数据是否已经从 CodaBench 下载？")
        print("  2. 如果是 zip，是否已经解压？")
        print("  3. tsv 文件是否直接放在 data\\ 下？")
        print("")
        print("当前 data 目录里的内容：")
        for x in os.listdir(DATA_DIR):
            print("   " + x)
        return

    print(f"找到 {len(files)} 个 tsv 文件\n")
    total_rows = 0
    train_found = []
    for f in files:
        analyse(f)
        try:
            _, rows, _ = read_tsv(f)
            total_rows += len(rows)
        except Exception:
            pass
        if "train" in os.path.basename(f).lower():
            train_found.append(os.path.basename(f))

    print("=" * 78)
    print(f"\n汇总：{len(files)} 个文件，{total_rows} 行数据")

    if train_found:
        print(f"训练集文件：{train_found}")
        print("\n[通过] 你已经有训练数据，可以进入下一步。")
    else:
        print("\n[警告] 没有找到名字含 'train' 的文件。")
        print("       trial 数据只有 2 个目标词，做不了实验。")
        print("       请回 CodaBench 下载 'Training Data'。")

    if total_rows < 1000:
        print("\n[警告] 总行数偏少（少于 1000）。正常训练集应该有数千行。")
        print("       很可能你只下载了 trial 数据。")


if __name__ == "__main__":
    main()
