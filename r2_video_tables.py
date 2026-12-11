r"""UCSD Ped2 tables (Tables 9 and 10 of the paper), generated from recorded results.

Usage: python r2_video_tables.py [path/to/exp5d_followup.json]
Default input: results/exp5_followup/exp5d_followup.json (whole-window scores there
are identical to results/noise_floor/exp5c_contaminated_training_k1e-3.json).
Writes results/exp5_followup/tab_video.tex (Table 9) and results/exp5_followup/tab_video_splits.tex (Table 10).
"""
import json
import sys
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parent
src = Path(sys.argv[1]) if len(sys.argv) > 1 else root / "results/exp5_followup/exp5d_followup.json"
rows = json.loads(src.read_text(encoding="utf-8"))["rows"]
EPS = (0.0, 0.1, 0.2, 0.3)
METH = [("l1", "L1-TPCA"), ("gauss_em", "Gaussian TPCA"), ("hosvd", "HOSVD"), ("mean_only", "Distance to mean")]
SCORES = [("whole_window", "whole-window"), ("D3_local", "local")]


def vals(score, m, metric, eps):
    return np.array([r[score][m][metric] for r in sorted(rows, key=lambda r: r["split"]) if r["eps_target"] == eps])


def ms(v, new=True):
    """mean (sd). new=False: the mean was already in the R1 table (black), only the sd is new (blue)."""
    if new:
        return rf"\revB{{{v.mean():.3f} ({v.std(ddof=1):.3f})}}"
    return rf"{v.mean():.3f}\revB{{~({v.std(ddof=1):.3f})}}"


# entries of the R1 Table 7: AUROC means at eps 0 and 0.2 (both scores), cleaning AUROC and subspace shift means
R1_EPS = (0.0, 0.2)

out = []
out.append(r"""\begin{table}[pos=htbp]
\centering
\caption{{UCSD Ped2: frame AUROC (A) and average precision (B) by the fraction $\varepsilon$ of abnormal training windows, and (C) cleaning AUROC and subspace shift at $\varepsilon=0.2$. Mean (standard deviation) over three splits; split-level results and prevalence in Table~\ref{tab:video-splits}.}}
\label{tab:video}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ll|cccc}
\toprule
Score & Method & $\varepsilon=0$ & \revB{$\varepsilon=0.1$} & $\varepsilon=0.2$ & \revB{$\varepsilon=0.3$}\\""")
for metric, title in (("auroc", "A. Frame AUROC"), ("ap", "B. Average precision")):
    out.append(r"\midrule" + "\n" + rf"\multicolumn{{6}}{{l}}{{\revB{{\emph{{{title}}}}}}}\\")
    for s, sname in SCORES:
        for j, (m, mname) in enumerate(METH):
            lead = sname if j == 0 else ""
            cells = [ms(vals(s, m, metric, e), new=not (metric == "auroc" and e in R1_EPS)) for e in EPS]
            out.append(f"{lead} & {mname} & " + " & ".join(cells) + r"\\")
# panel C
r02 = [r for r in rows if r["eps_target"] == 0.2]
clean = {"l1": "l1_inverse_weight", "gauss_em": "gauss_em_residual", "hosvd": "hosvd_residual", "mean_only": "distance_to_mean"}
out.append(r"\midrule" + "\n" + r"\multicolumn{6}{l}{\revB{\emph{C. Training-set cleaning AUROC and subspace shift at $\varepsilon=0.2$}}}\\")
out.append(r" & Method & \multicolumn{2}{c}{cleaning AUROC} & \multicolumn{2}{c}{subspace shift}\\")
for m, mname in METH:
    c = np.array([r["D1_cleaning_auroc"][clean[m]] for r in r02])
    sh = ms(np.array([r["D2_subspace_shift"][m] for r in r02]), new=False) if m != "mean_only" else "--"
    out.append(f" & {mname} & \\multicolumn{{2}}{{c}}{{{ms(c, new=False)}}} & \\multicolumn{{2}}{{c}}{{{sh}}}\\\\")
out.append(r"""\bottomrule
\end{tabular}
\end{table}""")
(root / "results/exp5_followup/tab_video.tex").write_text(r"\providecommand{\revB}[1]{#1}" + "\n" + "\n".join(out) + "\n", encoding="utf-8")

# split level, eps in {0, 0.2}
sp = []
sp.append(r"""\begin{table}[pos=htbp]
\centering
\caption{{UCSD Ped2 by split: frame AUROC / average precision at $\varepsilon=0$ and $0.2$. Prevalence (fraction of abnormal evaluation frames) is the average precision of random scoring.}}
\label{tab:video-splits}
\footnotesize
\setlength{\tabcolsep}{3pt}
\begin{tabular}{ll|cc|cc|cc}
\toprule
 & & \multicolumn{2}{c|}{Split 1} & \multicolumn{2}{c|}{Split 2} & \multicolumn{2}{c}{Split 3}\\""")
by = {s: sorted([r for r in rows if r["split"] == s], key=lambda r: r["eps_target"]) for s in (0, 1, 2)}
prev = [by[s][0]["whole_window"]["l1"] for s in (0, 1, 2)]
sp.append(r"\multicolumn{2}{l|}{Evaluation frames (abnormal)} & " + " & ".join(rf"\multicolumn{{2}}{{c{'|' if i < 2 else ''}}}{{{p['frames']} ({p['abnormal']})}}" for i, p in enumerate(prev)) + r"\\")
sp.append(r"\multicolumn{2}{l|}{Prevalence} & " + " & ".join(rf"\multicolumn{{2}}{{c{'|' if i < 2 else ''}}}{{{p['ap_chance']:.3f}}}" for i, p in enumerate(prev)) + r"\\")
sp.append(r"\midrule" + "\n" + r"Score & Method & $\varepsilon=0$ & $\varepsilon=0.2$ & $\varepsilon=0$ & $\varepsilon=0.2$ & $\varepsilon=0$ & $\varepsilon=0.2$\\" + "\n" + r"\midrule")
for s, sname in SCORES:
    for j, (m, mname) in enumerate(METH):
        cells = []
        for k in (0, 1, 2):
            for e in (0.0, 0.2):
                r = [x for x in by[k] if x["eps_target"] == e][0][s][m]
                cells.append(f"{r['auroc']:.3f}/{r['ap']:.3f}")
        sp.append(f"{sname if j == 0 else ''} & {mname} & " + " & ".join(cells) + r"\\")
    if s == "whole_window":
        sp.append(r"\midrule")
sp.append(r"""\bottomrule
\end{tabular}
\end{table}""")
(root / "results/exp5_followup/tab_video_splits.tex").write_text(r"\providecommand{\revB}[1]{#1}" + "\n" + "\n".join(sp) + "\n", encoding="utf-8")

# ranges quoted in the text
for s, _ in SCORES:
    ap = [vals(s, m, "ap", e).mean() for m, _ in METH for e in EPS]
    print(s, "AP range over methods and eps: %.3f-%.3f" % (min(ap), max(ap)))
print("prevalence", [round(p["ap_chance"], 3) for p in prev])
