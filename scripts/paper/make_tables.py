#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从 results/ 的 json 生成论文表格（LaTeX）。数字不手抄，一律现算现写。

用法：
    python scripts/paper/make_tables.py
输出：
    paper/tables/*.tex
"""
import csv
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
R = os.path.join(ROOT, "results")
D = os.path.join(ROOT, "data")
OUT = os.path.join(ROOT, "paper", "tables")
os.makedirs(OUT, exist_ok=True)

UNITS = ["en-nn Mod", "en-nn Head", "en-pv", "de-nn Mod", "de-nn Head", "de-pv"]
SHORT = {"en-nn Mod": "EN-nn-M", "en-nn Head": "EN-nn-H", "en-pv": "EN-pv",
         "de-nn Mod": "DE-nn-M", "de-nn Head": "DE-nn-H", "de-pv": "DE-pv"}


def load(name):
    return json.load(open(os.path.join(R, name), encoding="utf-8"))


def w(name, txt):
    open(os.path.join(OUT, name), "w", encoding="utf-8").write(txt)


def f4(x):
    return "%.4f" % x


def fd(x):
    return "%+.4f" % x


def put(tmpl, body, name):
    """宽表用 table* 跨栏，窄表用 table。双栏排版下必须区分。"""
    NARROW = {"t1_data.tex", "t8_ceiling.tex"}
    if name in NARROW:
        out = tmpl.replace("@@BODY@@", body)
    else:
        out = (tmpl.replace("\\begin{table}[t]", "\\begin{table*}[t]")
                  .replace("\\end{table}", "\\end{table*}")
                  .replace("@@BODY@@", body))
    w(name, out)


def t1():
    rows = []
    for tag in ("en-nn", "de-nn", "en-pv", "de-pv"):
        key = "Compound" if "nn" in tag else "ParticleVerb"
        n_tr, g_tr = 0, set()
        with open(os.path.join(D, "%s-train.tsv" % tag), encoding="utf-8-sig",
                  newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                n_tr += 1
                g_tr.add(r[key])
        n_dv, g_dv = 0, set()
        with open(os.path.join(D, "%s-train-dev.tsv" % tag), encoding="utf-8-sig",
                  newline="") as fh:
            for r in csv.DictReader(fh, delimiter="\t"):
                n_dv += 1
                g_dv.add(r[key])
        rows.append("%s & %d & %d & %d & %d \\\\" % (tag.upper(), len(g_tr), n_tr,
                                                     len(g_dv), n_dv))
    tmpl = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lrrrr}
\toprule
Track & \multicolumn{2}{c}{Training} & \multicolumn{2}{c}{Local dev} \\
\cmidrule(lr){2-3}\cmidrule(lr){4-5}
 & Targets & Sentences & Targets & Sentences \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{Data used. The local dev split is carved from the official training file by
target, so no target appears in both parts.}
\label{tab:data}
\end{table}
"""
    put(tmpl, "\n".join(rows), "t1_data.tex")


def t2():
    d = load("diag/compare_plans.json")
    rows = {r["unit"]: r for r in d["rows"]}
    lines = []
    for u in UNITS:
        r = rows[u]
        lines.append("%s & %s & %s & %s & %s & \\textbf{%s} \\\\" % (
            SHORT[u], f4(r["baseline"]), f4(r["prompt"]), f4(r["prompt_fuse"]),
            f4(r["anchor"]), f4(r["anchor_fuse"])))
    m = d["means"]
    lines.append("\\midrule")
    lines.append("Mean & %s & %s & %s & %s & \\textbf{%s} \\\\" % (
        f4(m["baseline"]), f4(m["prompt"]), f4(m["prompt_fuse"]),
        f4(m["anchor"]), f4(m["anchor_fuse"])))
    tmpl = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{0pt}
\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}lccccc@{}}
\toprule
Unit & Rule & Prompt & Prompt & Anchor & Anchor \\
 & baseline & only & +fusion & only & +fusion \\
\midrule
@@BODY@@
\bottomrule
\end{tabular*}
\caption{Spearman $\rho$ of five configurations recomputed on the same sentence set
(gold $\cap$ baseline $\cap$ prompt $\cap$ BERT features; 722/609/312/296 sentences).
``Anchor'' is the word-level shrinkage of Section~\ref{sec:anchor}.}
\label{tab:main}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t2_main.tex")


def t3():
    b = {x["unit"]: x for x in load("diag/anchor_boot.json")}
    fz = {x["unit"]: x for x in load("diag/feasibility.json")}
    lines = []
    for u in UNITS:
        x, z = b[u], fz[u]
        if z.get("hold_win_rel") is not None:
            hold = "%d/%d" % (round(z["hold_win_rel"] * z["hold_reps"]), z["hold_reps"])
        else:
            hold = "--"
        lines.append("%s & %s & $[%s,%s]$ & %s & %s \\\\" % (
            SHORT[u], fd(x["d"]), "%+.3f" % x["lo"], "%+.3f" % x["hi"],
            hold, ("<0.001" if z["p_one"] < 0.001 else "%.3f" % z["p_one"])))
    tmpl = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lcccc}
\toprule
Unit & $\Delta\rho$ & 95\% CI & Holdout & Holm $p$ \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{Increment over prompt-only scoring. CIs resample targets (2{,}000 draws).
``Holdout'' counts the twenty target-level half splits in which the coefficient chosen on
one half improved the other half. $p$ is one-sided, from the same target-level bootstrap,
with a Holm correction for multiple comparisons over the six units ($m=6$).}
\label{tab:delta}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t3_delta.tex")


def t4():
    fz = {x["unit"]: x for x in load("diag/feasibility.json")}
    ma = {x["unit"]: x for x in load("diag/machine_alpha.json")}
    lines = []
    for u in UNITS:
        z, m = fz[u], ma[u]
        lines.append("%s & %.2f & %.2f & %.2f & %s & %s & %s & %s \\\\" % (
            SHORT[u], z["hold_a_gold"], z["hold_a_rel"], z["hold_a_icc"],
            fd(z["hold_gold"]), fd(z["hold_rel"]), fd(z["hold_icc"]),
            f4(m["rho_machine"])))
    tmpl = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{3}{c}{Coefficient chosen on half A} & \multicolumn{3}{c}{$\Delta\rho$ on half B} & Full \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Unit & gold & $a_{\mathrm{rel}}$ & ICC & gold & $a_{\mathrm{rel}}$ & ICC & $a_{\mathrm{rel}}$ \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{Robustness of the shrinkage coefficient. Halves are target-level; twenty
random splits. The gold column is the median over these twenty splits, while the frozen
coefficient in Table~\ref{tab:main} comes from a separate nine-split draw, so the two can
differ by one grid step. $a_{\mathrm{rel}}$ and ICC are estimated from predicted scores
only, so they need no human ratings. The last column applies the full-dev
$a_{\mathrm{rel}}$ to prompted units; particle verbs are left unshrunk by prior.}
\label{tab:robust}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t4_robust.tex")


def t5():
    u = {x["unit"]: x for x in load("diag/unified.json")}
    lines = []
    for k in UNITS:
        x = u[k]
        lines.append("%s & %.4f & %.4f & %s & %.4f & %.4f & %s \\\\" % (
            SHORT[k], x["ctx_prompt"], x["ctx_final"],
            fd(x["ctx_final"] - x["ctx_prompt"]),
            x["rmse_prompt"], x["rmse_final"], fd(x["rmse_final"] - x["rmse_prompt"])))
    tmpl = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Context-variance $\rho$} & \multicolumn{3}{c}{RMSE} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Unit & Prompt & Final & $\Delta$ & Prompt & Final & $\Delta$ \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{The two secondary official metrics, before and after the post-processing.}
\label{tab:secondary}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t5_secondary.tex")


def t6():
    d = {x["unit"]: x for x in load("diag/error_analysis.json")}
    lines = []
    for u in UNITS:
        x = d[u]
        cells = []
        for b in x["bins"]:
            v = "%.3f" % b["mae"] if b["mae"] is not None else "--"
            cells.append("%d / %s" % (b["n"], v))
        lines.append("%s & %s & %.3f & %.0f\\%% & %.0f\\%% \\\\" % (
            SHORT[u], " & ".join(cells), x["mae"],
            100 * x["share_all"], 100 * x["share_top"]))
    tmpl = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{lccccccc}
\toprule
 & \multicolumn{4}{c}{Annotator SD bin: $n$ / MAE} & & \multicolumn{2}{c}{SD $\geq1.2$ share} \\
\cmidrule(lr){2-5}\cmidrule(lr){7-8}
Unit & $<0.8$ & $0.8$--$1.2$ & $1.2$--$1.6$ & $\geq1.6$ & MAE & All & Top 20\% \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{Absolute error against annotator disagreement. The last two columns give the
share of high-disagreement items (SD $\geq1.2$) in the whole set and among the 20\%
largest residuals.}
\label{tab:error}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t6_error.tex")


def t7():
    # json 里的小类名是中文，pdflatex 排不出来，这里映射成英文
    EN = {"介词短语": "prepositional phrase", "名词性": "nominal", "动词性": "verbal", "介词性": "prepositional",
          "全体": "all", "名词": "nominal", "动词": "verbal"}
    lines = []
    for x in load("diag/anchor_cross.json"):
        name = x["name"]
        for k, v in EN.items():
            name = name.replace(k, v)
        lines.append("%s & %.3f & %d & %.2f & %s & %d/%d \\\\" % (
            name, x["eta2"], x["groups"], x["alpha_med"], fd(x["gain"]),
            x["win"], x["reps"]))
    tmpl = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lccccr}
\toprule
Dataset / unit & $\eta^2$ & Targets & $\alpha$ & $\Delta\rho$ & Wins \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{Same protocol on three datasets. $\eta^2$ is the share of human-score
variance explained by target identity. Wins counts target-level half splits in which
anchoring helped.}
\label{tab:cross}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t7_cross.tex")




def t8():
    d = {x["unit"]: x for x in load("diag/human_ceiling.json")}
    lines = []
    for u in UNITS:
        x = d[u]
        lines.append("%s & %.3f & %.3f & %.4f & %.0f\\%% \\\\" % (
            SHORT[u], x["reliability"], x["rho_cap"], x["rho_final"], 100 * x["share"]))
    tmpl = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{3pt}
\begin{tabular}{lcccc}
\toprule
Unit & Reliability & Ceiling & Final $\rho$ & Share \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{How much correlation the annotations can support. Reliability is the share of
observed-score variance that is true-score variance, given ten annotators per item; the
ceiling is its square root, the largest correlation any predictor can reach.}
\label{tab:ceiling2}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t8_ceiling.tex")


def t9():
    d = {x["unit"]: x for x in load("diag/error_slices.json")}
    lines = []
    for u in UNITS:
        x = d[u]
        b = {y["name"]: y for y in x["gold_bins"]}
        def m(k):
            v = b.get(k, {}).get("mae")
            return "%.2f" % v if v is not None else "--"
        lines.append("%s & %.0f\\%% & %.0f\\%% & %.0f\\%% & %s & %s & %s \\\\" % (
            SHORT[u], 100 * x["over"], 100 * x["near"], 100 * x["under"],
            m("<2"), m("2–4"), m("≥4")))
    tmpl = r"""\begin{table}[t]
\centering
\small
\begin{tabular}{lcccccc}
\toprule
 & \multicolumn{3}{c}{Direction of error} & \multicolumn{3}{c}{MAE by human score} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Unit & Over & Near & Under & $<2$ & $2$--$4$ & $\geq4$ \\
\midrule
@@BODY@@
\bottomrule
\end{tabular}
\caption{Residuals sliced by direction and by human score band. Over and under count
items off by more than half a point in either direction.}
\label{tab:slices}
\end{table}
"""
    put(tmpl, "\n".join(lines), "t9_slices.tex")


if __name__ == "__main__":
    t1(); t2(); t3(); t4(); t5(); t6(); t7(); t8(); t9()
    print("写出 paper/tables/")
    for n in sorted(os.listdir(OUT)):
        print("  ", n, os.path.getsize(os.path.join(OUT, n)), "bytes")
