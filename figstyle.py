"""Publication figure style used for the figures of the paper.

Minimal high-contrast axes, one colour per method role, vector export with embedded fonts. Design follows
the figures4papers guide (https://github.com/ChenLiu-1996/figures4papers, CC BY-NC 4.0); code written from scratch.
"""
from __future__ import annotations

import datetime as _dt
import json
import subprocess
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------------------------------- venues
# Text widths in inches: (single column, full text width). Check against the venue's current style file.
VENUES = {
    "ieee":     {"single": 3.50, "double": 7.16, "font": 7.5},   # IEEEtran two-column
    "icml":     {"single": 3.25, "double": 6.75, "font": 7.5},   # ICML two-column
    "neurips":  {"single": 5.50, "double": 5.50, "font": 8.0},   # one column, \textwidth = 5.5 in
    "iclr":     {"single": 5.50, "double": 5.50, "font": 8.0},   # one column, \textwidth = 5.5 in
    "elsevier": {"single": 3.54, "double": 7.48, "font": 7.5, "onehalf": 5.51},  # 90 / 190 / 140 mm
    # Elsevier cas-sc (single-column CAS template used by Neurocomputing): 	extwidth = 192 - 2*13.7 mm = 164.6 mm.
    # "double" = 	extwidth; "single" = 0.6667	extwidth (include small figures at exactly that width).
    "cas_sc":   {"single": 3.70, "double": 5.51, "font": 8.0},   # 0.571 and 0.85 of textwidth (scaled-down layout)
}


def size(venue: str, width: str = "single", aspect: float = 0.62):
    """(width, height) in inches for a figure that is placed at 100 % of the given width in LaTeX.

    width: 'single' (\\columnwidth), 'double' (\\textwidth) or 'onehalf' (Elsevier 1.5 column).
    Never rescale the PDF in LaTeX: include it at the same width so fonts stay at the set size.
    """
    w = VENUES[venue][width]
    return (w, w * aspect)


# --------------------------------------------------------------------------------------------- colours
# Fixed meaning per role. Blue = the proposed method; greens/teal = its variants and ablations;
# greys = simple/fixed baselines; reds = classical or competing methods; one warm accent for a special case.
PALETTE = {
    "proposed": "#1F5FA6",
    "proposed_light": "#86AAD6",
    "variant": "#2A9D8F",
    "ablation": "#8CB369",
    "accent": "#C9A227",          # the single warm accent
    "baseline": "#555555",
    "baseline_light": "#9A9A9A",
    "naive": "#BDBDBD",
    "competitor": "#C0392B",
    "competitor_light": "#E3918A",
    "region": "#EEEEEE",
    "ink": "#222222",
}

# Per paper: label -> (role, line style, marker). Edit this block only.
SERIES = {
    "L1-TPCA": ("proposed", "-", "o"),
    "Gaussian TPCA": ("competitor", "--", "s"),
    "HOSVD": ("baseline", "-.", "^"),
    "Distance to mean": ("baseline_light", ":", "x"),
    "L1-TPCA, mean-only M-step": ("variant", "--", "D"),
    "L1-TPCA (scale 12)": ("proposed", "-", "o"),
    "L1-TPCA (scale 4)": ("proposed_light", "-", "D"),
    "Gaussian TPCA (scale 12)": ("competitor", "--", "s"),
    "Gaussian TPCA (scale 4)": ("competitor_light", "--", "v"),
}


def style_for(label: str):
    """(colour, line style, marker) for a series label; unknown labels are drawn in ink so they stand out as unmapped."""
    if label in SERIES:
        role, ls, mk = SERIES[label]
        return PALETTE[role], ls, mk
    return PALETTE["ink"], "-", None


def is_proposed(label: str) -> bool:
    return label in SERIES and SERIES[label][0] == "proposed"


# --------------------------------------------------------------------------------------------- style
def apply_style(venue: str = "ieee", base: float | None = None):
    base = VENUES[venue]["font"] if base is None else base
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5, "legend.fontsize": base - 1,
        "axes.linewidth": 0.7, "axes.spines.top": False, "axes.spines.right": False,
        "xtick.major.width": 0.7, "ytick.major.width": 0.7, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "lines.linewidth": 1.3, "lines.markersize": 3.2, "legend.frameon": False, "legend.handlelength": 1.8,
        "axes.grid": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42,          # embedded TrueType fonts (IEEE PDF eXpress, most publishers)
        "mathtext.default": "regular",
    })


# --------------------------------------------------------------------------------------------- helpers
def panel_label(ax, text: str):
    """Bold (a), (b), ... label at the top-left of a panel."""
    ax.text(-0.02, 1.08, text, transform=ax.transAxes, fontsize=plt.rcParams["font.size"] + 1,
            fontweight="bold", va="bottom", ha="right")


def shade(ax, x0, x1, label=None, ypos=0.03):
    """Grey band for a region (e.g. held-out horizons) with a label at the bottom of the band, away from the data."""
    ax.axvspan(x0, x1, color=PALETTE["region"], zorder=0, lw=0)
    if label:
        ax.text((x0 + x1) / 2, ypos, label, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=plt.rcParams["font.size"] - 1.5, color="#777777")


def band_line(ax, x, mean, sd, label, n):
    """Mean line with a +-sd band. The band is drawn only with at least two seeds; the proposed method is drawn on top."""
    color, ls, mk = style_for(label)
    x, mean = np.asarray(x, float), np.asarray(mean, float)
    top = is_proposed(label)
    ax.plot(x, mean, color=color, ls=ls, marker=mk, label=label, zorder=3 if top else 2, lw=1.7 if top else 1.2)
    if n >= 2:
        sd = np.asarray(sd, float)
        ax.fill_between(x, mean - sd, mean + sd, color=color, alpha=0.16, lw=0, zorder=1)


def seed_note(fig, n: int, preview: bool = False):
    """Small top-right note on what the bands mean. Preview figures (prototype runs) say so and never go in the paper."""
    txt = f"mean $\\pm$ sd over {n} seeds" if n >= 2 else "single seed (no error bands)"
    if preview:
        txt += " - PREVIEW, not for the paper"
    fig.text(0.995, 0.995, txt, ha="right", va="top", fontsize=plt.rcParams["font.size"] - 2, color="#888888")


def _git_commit(path: Path):
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except Exception:
        return None


def finalize(fig, stem, sources=(), tag="reportable", formats=("pdf", "png")):
    """Save vector PDF (paper) + 300-dpi PNG (quick look), and <stem>_sources.json recording which results files,
    which handoff tag and which commit the figure was drawn from. Returns the written paths."""
    stem = Path(stem)
    stem.parent.mkdir(parents=True, exist_ok=True)
    paths = []
    for f in formats:
        p = stem.with_suffix("." + f)
        fig.savefig(p, bbox_inches="tight", pad_inches=0.03)
        paths.append(p)
    plt.close(fig)
    meta = {
        "figure": stem.name,
        "drawn": _dt.datetime.now().isoformat(timespec="seconds"),
        "tag": tag,
        "sources": [str(Path(s)) for s in sources],
        "git_commit": _git_commit(stem.parent),
    }
    meta_path = stem.parent / (stem.name + "_sources.json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    paths.append(meta_path)
    return paths
