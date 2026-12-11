r"""Analyse r2_minimal.py results; writes results/r2_controls/tab_controls.tex (Table 3) and results/r2_controls/summary.json."""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
D = HERE / "results" / "r2_controls"
lap = json.loads((D / "exp1_laplace.json").read_text())["rows"]
gau = json.loads((D / "exp1_gaussian.json").read_text())["rows"]
paper = json.loads((HERE / "results/noise_floor/exp1_corrected_k1e-3.json").read_text())["rows"]
P = {(r["N"], r["rho_true"], r["rep"]): r for r in paper}
summary = {}

# --- Comment 1: R1 reproduces Table 4; exact-ELBO/no-ridge equivalence; safeguard counters
d_r1 = max(abs(r["l1_r1"]["subspace_error"] - P[(r["N"], r["rho"], r["rep"])]["l1_floor"]["subspace_error"]) for r in lap)
d_ex = max(abs(r["l1_exact"]["subspace_error"] - r["l1_r1"]["subspace_error"]) for r in lap)
d_rho = max(abs(r["l1_exact"]["rho_hat"] - r["l1_r1"]["rho_hat"]) for r in lap)
same_it = sum(r["l1_exact"]["n_iter"] == r["l1_r1"]["n_iter"] for r in lap)
sg = lambda k, a: [r[a]["safeguard"].get(k) for r in lap]
summary["comment1"] = {
    "max_abs_diff_r1_vs_table4": d_r1, "max_abs_diff_exact_vs_r1": d_ex, "max_abs_diff_rho": d_rho,
    "same_iterations": same_it, "n": len(lap),
    "r1_rejected": int(sum(sg("rejected", "l1_r1"))), "r1_retained": int(sum(sg("retained", "l1_r1"))),
    "r1_iterations": int(sum(sg("iterations", "l1_r1"))),
    "exact_rejected": int(sum(sg("rejected", "l1_exact"))),
    "r1_max_rel_drop_estep": max(v for v in sg("max_rel_drop_estep", "l1_r1") if v is not None),
    "exact_max_rel_drop_estep": max(v for v in sg("max_rel_drop_estep", "l1_exact") if v is not None),
    "min_eig_C": min(sg("min_eig_C", "l1_exact")),
}
print("Comment 1:", json.dumps(summary["comment1"], indent=1))

# --- Comment 2: controls table with paired comparisons
rows_tex = []
summary["comment2"] = {}
for noise, R in (("Laplace", lap), ("Gaussian", gau)):
    for N in (20, 40):
        for rho in (0.75, 2.0, 6.0):
            S = sorted([r for r in R if r["N"] == N and r["rho"] == rho], key=lambda r: r["rep"])
            if noise == "Laplace":
                l1 = np.array([r["l1_r1"]["subspace_error"] for r in S])
                g150 = np.array([P[(N, rho, r["rep"])]["gauss_em"]["subspace_error"] for r in S])
            else:
                l1 = np.array([r["l1"]["subspace_error"] for r in S])
                g150 = np.array([r["g150"]["subspace_error"] for r in S])
            gl = np.array([r["g_long"]["subspace_error"] for r in S])
            it = [r["g_long"]["n_iter"] for r in S]
            conv = sum(r["g_long"]["converged"] for r in S)
            ratio = gl / l1
            wins = int(np.sum(l1 < gl))
            key = f"{noise}_N{N}_rho{rho}"
            summary["comment2"][key] = {"l1": l1.mean(), "g150": g150.mean(), "g_long": gl.mean(),
                                        "budget_change": gl.mean() / g150.mean() - 1, "max_abs_budget_change_paired": float(np.max(np.abs(gl - g150))),
                                        "paired_ratio_glong_over_l1": ratio.tolist(), "wins_l1": wins,
                                        "g_long_iters": it, "g_long_converged": int(conv)}
            lead = noise if (N, rho) == (20, 0.75) else ""
            rows_tex.append(f"{lead} & {N} & {rho:g} & {l1.mean():.4f} & {g150.mean():.4f} & {gl.mean():.4f} & "
                            f"{np.median(ratio):.2f} [{ratio.min():.2f}, {ratio.max():.2f}] & {wins}/5 & {int(np.median(it))}\\\\")
    if noise == "Laplace":
        rows_tex.append("\\midrule")
    allr = [v for k, v in summary["comment2"].items() if k.startswith(noise)]
    l1all = np.concatenate([[x] for v in allr for x in []]) if False else None
    tot = sum(v["wins_l1"] for v in allr)
    bc = [v["budget_change"] for v in allr]
    print(f"{noise}: L1 wins {tot}/30; budget change of Gaussian mean error {min(bc):+.2%} .. {max(bc):+.2%}; "
          f"mean ratio glong/l1 per config {[round(v['g_long'] / v['l1'], 2) for v in allr]}; "
          f"g_long converged {sum(v['g_long_converged'] for v in allr)}/30")
# overall paired test per noise
for noise, R, key in (("Laplace", lap, "l1_r1"), ("Gaussian", gau, "l1")):
    a = np.array([r[key]["subspace_error"] for r in R]); b = np.array([r["g_long"]["subspace_error"] for r in R])
    p = wilcoxon(a, b).pvalue
    summary[f"wilcoxon_{noise}"] = float(p)
    print(f"{noise}: Wilcoxon signed-rank (30 paired runs) L1 vs Gaussian(long) p = {p:.2e}; median ratio {np.median(b / a):.3f}")

tex = r"""\begin{table}[pos=htbp]
\color{blue}
\centering
\caption{\textcolor{blue}{Gaussian-noise control and iteration budget (five paired seeds per configuration). Gauss (long): up to 5000 iterations; ratio: Gauss (long) / L1-TPCA error, median [min, max]; wins: seeds where L1-TPCA is better; iter.: median iterations of the long run.}}
\label{tab:controls}
\footnotesize
\setlength{\tabcolsep}{4pt}
\begin{tabular}{lrr|ccc|ccr}
\toprule
noise & $N$ & $\rho$ & L1-TPCA & Gauss (150) & Gauss (long) & ratio & wins & iter.\\
\midrule
""" + "\n".join(rows_tex) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
(D / "tab_controls.tex").write_text(tex, encoding="utf-8")
(D / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n", encoding="utf-8")
print("wrote results/r2_controls/tab_controls.tex")
