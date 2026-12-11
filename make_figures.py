r"""Figures of the paper (L1-TPCA), drawn only from recorded runs.

Run:  python make_figures.py [name ...]      (all figures if no name is given)
Sources: results/<experiment>/*.json written by the experiment scripts (see README.md).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import figstyle as S

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
FIGDIR = HERE / "figures"
VENUE = "cas_sc"
S.apply_style(VENUE)

NF = RES / "noise_floor"
HEAVY = RES / "exp4_heavier"
REV4 = RES / "exp4_revised"
V5 = RES / "exp5_followup"
RT = RES / "exp3_runtime"


def load(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))["rows"]


def ms(x):
    x = np.asarray(x, float)
    return x.mean(), (x.std(ddof=1) if x.size > 1 else 0.0)


# ------------------------------------------------------------------------------------------------- Figure 1
def exp1_subspace_corrected():
    """Point: L1-TPCA recovers the mode subspaces more accurately than exact Gaussian TPCA at every N and rho."""
    src = NF / "exp1_corrected_k1e-3.json"
    rows = load(src)
    rhos = [0.75, 2.0, 6.0]
    fig, axes = plt.subplots(1, 2, figsize=S.size(VENUE, "double", 0.36), sharey=True)
    for ax, N, lab in zip(axes, (20, 40), ("(a)", "(b)")):
        for key, name in (("gauss_em", "Gaussian TPCA"), ("l1_floor", "L1-TPCA")):
            m, s = zip(*[ms([r[key]["subspace_error"] for r in rows if r["N"] == N and r["rho_true"] == rho]) for rho in rhos])
            S.band_line(ax, rhos, m, s, name, 5)
        ax.set_xscale("log")
        ax.set_xticks(rhos, ["0.75", "2", "6"])
        ax.minorticks_off()
        ax.set_yscale("log")
        ax.text(0.97, 0.95, f"$N={N}$", transform=ax.transAxes, ha="right", va="top")
        S.panel_label(ax, lab)
    axes[0].set_ylabel("subspace error (lower is better)")
    axes[1].legend(loc="lower left")
    # seed note removed 2026-12-11 (author request): "mean +- sd over 5 seeds" is stated in the caption;
    # one shared x label (the two per-panel labels overlapped)
    fig.set_layout_engine("constrained")
    fig.supxlabel(r"scale-mixture precision $\rho$ (larger = lighter noise)", fontsize=plt.rcParams["axes.labelsize"])
    S.finalize(fig, FIGDIR / "exp1_subspace_corrected", sources=[src])


# ------------------------------------------------------------------------------------------------- Figure 2
def exp2_contamination_corrected():
    """Point: Gaussian TPCA's subspace error grows with the contamination rate; L1-TPCA's stays flat."""
    src = NF / "exp2_corrected_k1e-3.json"
    rows = load(src)
    rates = [0.0, 0.05, 0.1, 0.2]
    fig, axes = plt.subplots(1, 2, figsize=S.size(VENUE, "double", 0.36), sharey=True)
    for ax, ctype, lab, title in zip(axes, ("tensor", "slice"), ("(a)", "(b)"), ("whole-tensor outliers", "slice outliers")):
        for scale in (4.0, 12.0):
            for key, base in (("gauss_em", "Gaussian TPCA"), ("l1_floor", "L1-TPCA")):
                name = f"{base} (scale {int(scale)})"
                m, s = zip(*[ms([r[key]["subspace_error"] for r in rows if r["type"] == ctype and r["rate"] == rate and r["scale"] == scale]) for rate in rates])
                S.band_line(ax, rates, m, s, name, 10)
        ax.set_yscale("log")
        ax.set_xticks(rates, ["0", "0.05", "0.1", "0.2"])
        ax.set_xlabel("contamination rate")
        ax.set_title(title, fontsize=plt.rcParams["font.size"])
        S.panel_label(ax, lab)
    axes[0].set_ylabel("subspace error (lower is better)")
    h, l = axes[0].get_legend_handles_labels()
    order = [l.index(n) for n in ("L1-TPCA (scale 12)", "L1-TPCA (scale 4)", "Gaussian TPCA (scale 12)", "Gaussian TPCA (scale 4)")]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fig.subplots_adjust(bottom=0.27)
    # grey note removed 2026-12-11 (stated in the caption)
    S.finalize(fig, FIGDIR / "exp2_contamination_corrected", sources=[src])


# ------------------------------------------------------------------------------------------------- Figure 3
def exp2_weights_corrected():
    """Point: outlying observations receive posterior weights two to three orders of magnitude below clean ones."""
    src = NF / "exp2_corrected_k1e-3.json"
    rows = [r for r in load(src) if r["rate"] > 0]
    fig, ax = plt.subplots(figsize=S.size(VENUE, "single", 0.62))
    data, pos, cols = [], [], []
    for i, ctype in enumerate(("tensor", "slice")):
        clean = [r["l1_floor"]["weight_clean_mean"] for r in rows if r["type"] == ctype]
        outl = [r["l1_floor"]["weight_outlier_mean"] for r in rows if r["type"] == ctype and r["l1_floor"]["weight_outlier_mean"] is not None]
        data += [clean, outl]
        pos += [3 * i + 0.8, 3 * i + 1.8]
        cols += [S.PALETTE["proposed"], S.PALETTE["accent"]]
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=True,
                    flierprops=dict(marker=".", markersize=2, alpha=0.5), medianprops=dict(color="black", lw=1))
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c); patch.set_alpha(0.55); patch.set_edgecolor(c)
    ax.set_yscale("log")
    ax.set_xticks([1.3, 4.3], ["whole-tensor\ncontamination", "slice\ncontamination"])
    ax.set_ylabel(r"mean posterior weight $\mathbb{E}_q[\tau_i^{-1}]$")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(facecolor=S.PALETTE["proposed"], alpha=0.55, label="clean observations"),
                       Patch(facecolor=S.PALETTE["accent"], alpha=0.55, label="outlying observations")], loc="center")
    # grey note removed 2026-12-11 (stated in the caption)
    S.finalize(fig, FIGDIR / "exp2_weights_corrected", sources=[src])


# ------------------------------------------------------------------------------------------------- Section 6.2
ARMS = [("patch_s1", r"whole patch, $N(0,1)$"), ("multiband20", r"20 bands, $N(0,8^2)$"), ("patch_s4", r"whole patch, $N(0,4^2)$")]
DATASETS = [("indian_pines", "Indian Pines"), ("salinas", "Salinas")]


def exp4_hsi_contamination():
    """Point: the more grossly training patches are corrupted, the more Gaussian TPCA and HOSVD degrade, while L1-TPCA stays flat."""
    eps = [0.0, 0.1, 0.2, 0.3]
    fig, axes = plt.subplots(3, 2, figsize=S.size(VENUE, "double", 0.78), sharex=True)
    sources = []
    for j, (ds, dname) in enumerate(DATASETS):
        for i, (arm, aname) in enumerate(ARMS):
            src = HEAVY / f"exp4r_{ds}_{arm}.json"
            sources.append(src)
            rows = load(src)
            ax = axes[i, j]
            for key, name in (("hosvd", "HOSVD"), ("gauss_em", "Gaussian TPCA"), ("l1", "L1-TPCA")):
                base = {r["fold"]: r[key]["rmse_vs_clean"] for r in rows if r["eps_train"] == 0.0}
                m, s = zip(*[ms([100 * (r[key]["rmse_vs_clean"] / base[r["fold"]] - 1) for r in rows if r["eps_train"] == e]) for e in eps])
                S.band_line(ax, eps, m, s, name, 3)
            ax.axhline(0, color="#BBBBBB", lw=0.6, zorder=0)
            ax.set_xticks(eps, ["0", "0.1", "0.2", "0.3"])
            if i == 0:
                ax.set_title(dname, fontsize=plt.rcParams["font.size"])
            if j == 0:
                ax.set_ylabel("RMSE increase (%)")
            if i == 2:
                ax.set_xlabel(r"fraction of contaminated training patches $\varepsilon$")
            ax.text(0.03, 0.92, aname, transform=ax.transAxes, ha="left", va="top", fontsize=plt.rcParams["font.size"] - 0.5)
    for i in range(3):  # common y-range per row, so datasets compare directly
        lo = min(axes[i, 0].get_ylim()[0], axes[i, 1].get_ylim()[0])
        hi = max(axes[i, 0].get_ylim()[1], axes[i, 1].get_ylim()[1])
        for j in range(2):
            axes[i, j].set_ylim(lo, hi * 1.25 if hi > 0 else hi)
    axes[2, 1].legend(loc="center left")
    # grey note removed 2026-12-11 (stated in the caption)
    fig.tight_layout(h_pad=0.6, w_pad=1.0)
    S.finalize(fig, FIGDIR / "exp4_hsi_contamination", sources=sources)


def exp4_hsi_weights():
    """Point: L1-TPCA's weights flag contaminated training patches, more strongly the grosser the corruption."""
    arms = [("band", "1 band, $N(0,8^2)$")] + ARMS
    fig, ax = plt.subplots(figsize=S.size(VENUE, "single", 0.62))
    sources = []
    markers = {"indian_pines": ("o", S.PALETTE["proposed"]), "salinas": ("D", S.PALETTE["variant"])}
    for j, (ds, dname) in enumerate(DATASETS):
        vals = []
        for arm, _ in arms:
            src = (REV4 / f"exp4r_{ds}.json") if arm == "band" else (HEAVY / f"exp4r_{ds}_{arm}.json")
            sources.append(src)
            rr = [r for r in load(src) if r["eps_train"] == 0.2]
            vals.append([r["l1"]["w_train_corrupt"] / r["l1"]["w_train_clean"] for r in rr])
        y = np.arange(len(arms)) + (0.12 if j == 0 else -0.12)
        mk, c = markers[ds]
        for yy, v in zip(y, vals):
            ax.plot(v, [yy] * len(v), ls="none", marker=mk, color=c, alpha=0.75, ms=3.5)
        ax.plot([], [], ls="none", marker=mk, color=c, label=dname)
    ax.set_xscale("log")
    ax.set_yticks(np.arange(len(arms)), [a for _, a in arms])
    ax.axvline(1.0, color="#BBBBBB", lw=0.6)
    ax.set_xlabel("weight of contaminated / clean training patches\n(lower = stronger downweighting)")
    ax.legend(loc="lower left")
    # grey note removed 2026-12-11 (stated in the caption)
    S.finalize(fig, FIGDIR / "exp4_hsi_weights", sources=sources)


# ------------------------------------------------------------------------------------------------- Section 6.3
def exp5_video():
    """Point: on UCSD Ped2, L1-TPCA does not improve detection, training-set cleaning or subspace stability over Gaussian TPCA,
    and no subspace model beats the distance to the training mean."""
    src = V5 / "exp5d_followup.json"
    rows = load(src)
    eps = [0.0, 0.1, 0.2, 0.3]
    fig, axes = plt.subplots(2, 2, figsize=S.size(VENUE, "double", 0.72))
    methods = [("mean_only", "Distance to mean"), ("hosvd", "HOSVD"), ("gauss_em", "Gaussian TPCA"), ("l1", "L1-TPCA")]
    for ax, key, lab, ylabel in ((axes[0, 0], "whole_window", "(a)", "frame AUROC\n(whole window)"),
                                 (axes[0, 1], "D3_local", "(b)", "frame AUROC\n(local cells)")):
        for mkey, name in methods:
            m, s = zip(*[ms([r[key][mkey]["auroc"] for r in rows if r["eps_target"] == e]) for e in eps])
            S.band_line(ax, eps, m, s, name, 3)
        ax.set_ylabel(ylabel)
        ax.set_xticks(eps, ["0", "0.1", "0.2", "0.3"])
        S.panel_label(ax, lab)
    lo = min(axes[0, 0].get_ylim()[0], axes[0, 1].get_ylim()[0]); hi = max(axes[0, 0].get_ylim()[1], axes[0, 1].get_ylim()[1])
    for ax in axes[0]:
        ax.set_ylim(lo, hi)
    e1 = [0.1, 0.2, 0.3]
    ax = axes[1, 0]
    for mkey, name in (("distance_to_mean", "Distance to mean"), ("hosvd_residual", "HOSVD"), ("gauss_em_residual", "Gaussian TPCA"), ("l1_inverse_weight", "L1-TPCA")):
        m, s = zip(*[ms([r["D1_cleaning_auroc"][mkey] for r in rows if r["eps_target"] == e]) for e in e1])
        S.band_line(ax, e1, m, s, name, 3)
    ax.set_ylabel("cleaning AUROC\n(abnormal training windows)")
    ax.set_xticks(e1, ["0.1", "0.2", "0.3"])
    S.panel_label(ax, "(c)")
    ax = axes[1, 1]
    for mkey, name in (("hosvd", "HOSVD"), ("gauss_em", "Gaussian TPCA"), ("l1", "L1-TPCA")):
        m, s = zip(*[ms([r["D2_subspace_shift"][mkey] for r in rows if r["eps_target"] == e]) for e in e1])
        S.band_line(ax, e1, m, s, name, 3)
    ax.set_ylabel("subspace shift\nfrom clean fit")
    ax.set_xticks(e1, ["0.1", "0.2", "0.3"])
    S.panel_label(ax, "(d)")
    for ax in axes[1]:
        ax.set_xlabel(r"fraction of abnormal training windows $\varepsilon$")
    axes[0, 1].legend(loc="lower left", ncol=2)
    # grey note removed 2026-12-11 (stated in the caption)
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    S.finalize(fig, FIGDIR / "exp5_video", sources=[src])


# ------------------------------------------------------------------------------------------------- Figure 4 (runtime)
def exp3_runtime_corrected():
    """Point: with the Kronecker formula the exact second-moment M-step costs little more per iteration than the mean-only update."""
    src = RT / "exp3_corrected.json"
    rows = load(src)
    dims = [64, 144, 256]
    fig, axes = plt.subplots(1, 2, figsize=S.size(VENUE, "double", 0.34), sharey=True)
    names = {"gauss_em": "Gaussian TPCA", "l1_mean_only": "L1-TPCA, mean-only M-step", "l1_exact": "L1-TPCA"}
    for ax, N, lab in zip(axes, (20, 40), ("(a)", "(b)")):
        for key in ("gauss_em", "l1_mean_only", "l1_exact"):
            m, s_ = zip(*[ms([1000 * r["seconds"] / r["n_iter"] for r in rows if r["method"] == key and r["dim"] == d and r["N"] == N]) for d in dims])
            S.band_line(ax, dims, m, s_, names[key], 5)
        ax.set_xticks(dims, ["64 (4x4x4)", "144 (6x6x4)", "256 (8x8x4)"])
        ax.set_xlabel("tensor dimension $p$")
        ax.text(0.03, 0.95, f"$N={N}$", transform=ax.transAxes, ha="left", va="top")
        S.panel_label(ax, lab)
    axes[0].set_ylabel("time per iteration (ms)")
    axes[1].legend(loc="lower right", bbox_to_anchor=(1.0, 0.16))
    # grey note removed 2026-12-11 (stated in the caption)
    S.finalize(fig, FIGDIR / "exp3_runtime_corrected", sources=[src])


def elbo_traces():
    """Point: the L1-TPCA ELBO and the Gaussian TPCA log-likelihood increase monotonically in every run."""
    src = RES / "elbo_traces" / "elbo_traces.json"
    rows = load(src)
    fig, axes = plt.subplots(1, 2, figsize=S.size(VENUE, "double", 0.36), sharey=True)
    for ax, ex, lab, title in ((axes[0], 1, "(a)", "Experiment 1 (30 runs)"), (axes[1], 2, "(b)", "whole-tensor contamination,\nrate 0.2, scale 12 (10 runs)")):
        for key, name in (("gauss_loglik", "Gaussian TPCA"), ("l1_elbo", "L1-TPCA")):
            color, ls, _ = S.style_for(name)
            first = True
            for r in rows:
                if r["exp"] != ex:
                    continue
                f = np.asarray(r[key], float)
                gap = (f[-1] - f[:-1]) / max(abs(f[-1]), 1.0)
                gap = np.maximum(gap, 1e-12)
                ax.plot(np.arange(1, len(gap) + 1), gap, color=color, ls=ls, lw=0.7, alpha=0.6, label=name if first else None)
                first = False
        ax.set_yscale("log")
        ax.set_xlabel("iteration")
        ax.text(0.97, 0.95, title, transform=ax.transAxes, ha="right", va="top")
        S.panel_label(ax, lab)
    axes[0].set_ylabel("relative gap to final objective")
    axes[1].legend(loc="lower left")
    # grey note removed 2026-12-11 (stated in the caption)
    S.finalize(fig, FIGDIR / "elbo_traces", sources=[src])


# ------------------------------------------------------------------------------------------------- image figures
IMG = RES / "image_figures"
DSNAME = {"indian_pines": "Indian Pines", "salinas": "Salinas"}


def _noaxis(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def _gt_cmap(n):
    """Softened categorical colours for class maps (tab20 blended 40% towards white); unlabelled = very light grey."""
    from matplotlib.colors import ListedColormap
    base = plt.get_cmap("tab20")(np.linspace(0, 1, 20))[:n].copy()
    base[:, :3] = 0.6 * base[:, :3] + 0.4
    cols = np.vstack([[0.96, 0.96, 0.96, 1.0], base])
    return ListedColormap(cols)


def hsi_data_protocol():
    """Point: what the hyperspectral data look like, and how the spatially separated folds keep test patches away from training."""
    from matplotlib.patches import Rectangle
    srcs = [IMG / f"hsi_{d}.npz" for d in DSNAME]
    D = [np.load(p) for p in srcs]
    h = 1.75
    widths = []
    for d in D:
        H, W = d["gt"].shape
        widths += [h * W / H] * 2
    gap, left = 0.10, 0.02
    figw = sum(widths) + gap * 3 + 2 * left + 0.12
    fig = plt.figure(figsize=(figw, h + 0.55))
    x = left
    labs = iter("abcd")
    for d, name in zip(D, DSNAME.values()):
        H, W = d["gt"].shape
        lo, hi = d["test_cols"]; buf = int(d["buffer"])
        for kind in ("rgb", "gt"):
            wpanel = h * W / H
            ax = fig.add_axes([x / figw, 0.03, wpanel / figw, h / (h + 0.55)])
            x += wpanel + gap
            if kind == "rgb":
                ax.imshow(d["rgb_full"], interpolation="nearest")
                ttl = f"{name}\ncolour composite"
            else:
                g = d["gt"]
                ax.imshow(g, cmap=_gt_cmap(int(g.max())), vmin=-0.5, vmax=g.max() + 0.5, interpolation="nearest")
                ttl = f"{name}\nground truth"
            for e in d["fold_edges"][1:-1]:
                ax.axvline(e - 0.5, color="white" if kind == "rgb" else "#444444", lw=0.7, ls="--")
            ax.add_patch(Rectangle((lo - 0.5, -0.5), hi - lo, H, fill=False, ec=S.PALETTE["accent"], lw=1.3))
            ax.add_patch(Rectangle((hi - 0.5, -0.5), buf, H, fc="black", alpha=0.45, lw=0))
            ax.set_xlim(-0.5, W - 0.5); ax.set_ylim(H - 0.5, -0.5)
            _noaxis(ax)
            ax.set_title(ttl, fontsize=plt.rcParams["font.size"] - 0.5, pad=3)
            ax.text(0.0, 1.0 + 0.36 / h, f"({next(labs)})", transform=ax.transAxes, fontweight="bold", ha="left", va="bottom")
    S.finalize(fig, FIGDIR / "hsi_data_protocol", sources=srcs)


def hsi_reconstruction_maps():
    """Point (illustrative): with 20% grossly contaminated training patches, the Gaussian TPCA reconstruction error on a
    held-out region is higher than the L1-TPCA error almost everywhere in the region; quantitative comparison in Table 5."""
    from matplotlib.colors import TwoSlopeNorm
    srcs = [IMG / f"hsi_{d}.npz" for d in DSNAME]
    D = {k: np.load(IMG / f"hsi_{k}.npz") for k in DSNAME}
    fs = plt.rcParams["font.size"] - 1.5
    ph, gap, sep, lab_w, top, bot = 1.34, 0.07, 0.30, 0.20, 0.62, 0.52
    pw = {k: ph * D[k]["err_l1"].shape[1] / D[k]["err_l1"].shape[0] for k in D}
    figw = 2 * lab_w + sum(4 * pw[k] + 3 * gap + 0.12 for k in D) + sep + 0.05
    figh = top + ph + bot
    fig = plt.figure(figsize=(figw, figh))
    x = 0.0
    for r, (k, d) in enumerate(D.items()):
        fig.text((x + 0.02) / figw, (bot + ph / 2) / figh, f"({'ab'[r]}) {DSNAME[k]}", rotation=90, ha="left", va="center", fontweight="bold")
        x += lab_w
        e1, eg = d["err_l1"], d["err_g"]
        diff = eg - e1
        vmax = float(np.percentile(np.r_[e1.ravel(), eg.ravel()], 99))
        dlim = float(np.percentile(np.abs(diff), 99))
        panels = [("clean\n\n", d["rgb_clean"], None),
                  (f"L1-TPCA\nerror\n({e1.mean():.2f})", e1, "err"),
                  (f"Gaussian\nerror\n({eg.mean():.2f})", eg, "err"),
                  (f"Gaussian\n− L1\n({(diff > 0).mean() * 100:.0f}% > 0)", diff, "diff")]
        axs = []
        for title, im, kind in panels:
            if kind == "diff":
                x += 0.12
            ax = fig.add_axes([x / figw, bot / figh, pw[k] / figw, ph / figh])
            x += pw[k] + gap
            if kind is None:
                ax.imshow(im, interpolation="nearest")
            elif kind == "err":
                h_err = ax.imshow(im, cmap="magma", vmin=0, vmax=vmax, interpolation="nearest")
            else:
                h_dif = ax.imshow(im, cmap="RdBu_r", norm=TwoSlopeNorm(0.0, -dlim, dlim), interpolation="nearest")
            _noaxis(ax)
            ax.text(0.5, 1.03, title, transform=ax.transAxes, ha="center", va="bottom", fontsize=fs)
            axs.append(ax)
        x += sep - gap
        # horizontal colour bars under the error pair and under the difference map
        p1, p2, p3 = axs[1].get_position(), axs[2].get_position(), axs[3].get_position()
        cax = fig.add_axes([p1.x0, (bot - 0.16) / figh, p2.x1 - p1.x0, 0.06 / figh])
        cb = fig.colorbar(h_err, cax=cax, orientation="horizontal")
        cb.ax.tick_params(labelsize=fs, length=2, pad=1)
        cb.set_label("per-pixel RMSE", fontsize=fs, labelpad=1)
        cb.locator = plt.MaxNLocator(3); cb.update_ticks()
        cax = fig.add_axes([p3.x0, (bot - 0.16) / figh, p3.x1 - p3.x0, 0.06 / figh])
        cb = fig.colorbar(h_dif, cax=cax, orientation="horizontal", ticks=[-0.999 * dlim, 0, 0.999 * dlim])
        cb.ax.tick_params(labelsize=fs - 0.5, length=2, pad=1)
        cb.ax.set_xticklabels([f"{-dlim:.2f}", "0", f"{dlim:.2f}"])
    S.finalize(fig, FIGDIR / "hsi_reconstruction_maps", sources=srcs)


def video_frames_scores():
    """Point (illustrative): on UCSD Ped2 the residual maps localise the anomaly, but so does the distance to the training mean,
    and the frame scores of all three methods rise together; quantitative comparison in Table 7 and Figure 7."""
    src = IMG / "video_ped2.npz"
    d = np.load(src)
    fig = plt.figure(figsize=S.size(VENUE, "double", 0.52))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 0.95], hspace=0.38, wspace=0.06, left=0.06, right=0.995, top=0.93, bottom=0.12)
    Hf, Wf = d["frame_abnormal"].shape
    fa, fn, ws = int(d["f_abnormal"]), int(d["f_normal"]), int(d["win_start"])
    panels = [("frame_normal", f"(a) normal frame {fn + 1}", None),
              ("frame_abnormal", f"(b) abnormal frame {fa + 1}", None),
              ("frame_abnormal", "(c) L1-TPCA cell residuals", "cell_l1"),
              ("frame_abnormal", "(d) distance to mean, cells", "cell_mean")]
    for c, (fk, ttl, ck) in enumerate(panels):
        ax = fig.add_subplot(gs[0, c])
        ax.imshow(d[fk], cmap="gray", vmin=0, vmax=1, interpolation="bilinear")
        if ck is not None:
            m = d[ck]
            ax.imshow(m / m.max(), cmap="magma", alpha=0.55, extent=(-0.5, Wf - 0.5, Hf - 0.5, -0.5), interpolation="nearest", vmin=0, vmax=1)
        if c >= 1:
            ax.contour(d["gt_abnormal"].astype(float), levels=[0.5], colors=[S.PALETTE["accent"] if ck is None else "#7FDBFF"], linewidths=0.8)
        _noaxis(ax)
        ax.set_title(ttl, fontsize=plt.rcParams["font.size"] - 1, pad=2, loc="left")
    ax = fig.add_subplot(gs[1, :])
    lab = d["labels"].astype(bool)
    f = np.arange(lab.size)
    first = True
    k = 0
    while k < lab.size:
        if lab[k]:
            j = k
            while j + 1 < lab.size and lab[j + 1]:
                j += 1
            ax.axvspan(k + 0.5, j + 1.5, color=S.PALETTE["region"], lw=0, zorder=0, label="GT abnormal frames" if first else None)
            first = False
            k = j + 1
        else:
            k += 1
    for key, name in (("score_mean", "Distance to mean"), ("score_gauss", "Gaussian TPCA"), ("score_l1", "L1-TPCA")):
        s = d[key]
        sn = (s - s.min()) / max(s.max() - s.min(), 1e-12)
        color, ls, _ = S.style_for(name)
        ax.plot(f + 1, sn, color=color, ls=ls, lw=1.6 if S.is_proposed(name) else 1.1, label=name, zorder=3 if S.is_proposed(name) else 2)
    ax.axvline(fa + 1, color=S.PALETTE["ink"], lw=0.6, ls=":")
    ax.axvspan(ws + 0.5, ws + 10.5, ymin=0.0, ymax=0.04, color=S.PALETTE["accent"], lw=0)
    ax.set_xlim(0.5, lab.size + 0.5)
    ax.set_xlabel(f"frame of clip {str(d['clip'])}")
    ax.set_ylabel("frame score\n(scaled per clip)")
    ax.legend(loc="upper left", ncol=4, bbox_to_anchor=(0.0, 1.22))
    S.panel_label(ax, "(e)")
    S.finalize(fig, FIGDIR / "video_frames_scores", sources=[src])


FIGURES = {f.__name__: f for f in (elbo_traces, exp1_subspace_corrected, exp2_contamination_corrected, exp2_weights_corrected, exp3_runtime_corrected,
                                   exp4_hsi_contamination, exp4_hsi_weights, exp5_video, hsi_data_protocol, hsi_reconstruction_maps,
                                   video_frames_scores)}

if __name__ == "__main__":
    names = sys.argv[1:] or list(FIGURES)
    for n in names:
        FIGURES[n]()
        print("wrote", n, flush=True)
