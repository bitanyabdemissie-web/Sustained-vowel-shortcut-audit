"""Step 3: figures for the README / report.

    python scripts/03_make_figures.py --features features/ --results results/

Writes results/figures/fig1_feature_comparison.png, fig2_lpc_order.png and
fig3_duration_shortcut.png. Plain matplotlib, 7.2 in wide (a page width).
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FEAT_LABEL = {"lpc_whole_8": "LPC-8,\nwhole clip", "lpc_whole_14": "LPC-14,\nwhole clip",
              "lpc_frame_14": "LPC-14,\nframe-wise", "mfcc": "MFCC\n(39)",
              "logmel_64x128": "log-mel\nCNN"}
MODEL_COLOR = {"MLP": "#1f5fa8", "SVM": "#e08a1e", "RF": "#6a9f58", "CNN": "#7b4fa0"}
GREY = "#8a8a8a"


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
        "xtick.direction": "out", "ytick.direction": "out", "savefig.dpi": 300,
        "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def fig_feature_comparison(res):
    """Balanced accuracy per feature x classifier, full clips vs fixed 0.4 s windows."""
    shortcut = res[(res.experiment == "E4_shortcut") & (res.feature == "duration_only")
                   & (res.model == "RF")].balanced_accuracy.item()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True, gridspec_kw={"wspace": 0.06})
    feats = ["lpc_whole_8", "lpc_whole_14", "lpc_frame_14", "mfcc", "logmel_64x128"]
    for ax, (exp_, view, title) in zip(axes, [("E2_grouped_cv", "full", "Whole recordings"),
                                              ("E5_fixed_0.4s", "win", "Loudest 0.4 s only (no duration cue)")]):
        for i, f in enumerate(feats):
            sub = res[(res.view == view) & (res.feature == f) &
                      ((res.experiment == exp_) | (res.experiment == "E6_cnn"))]
            for j, (m, row) in enumerate(sub.set_index("model").iterrows()):
                off = {"MLP": -0.22, "SVM": 0, "RF": 0.22, "CNN": 0}[m]
                ax.errorbar(i + off, row.balanced_accuracy * 100, yerr=row.balanced_accuracy_sd * 100,
                            fmt="o", ms=4.5, color=MODEL_COLOR[m], capsize=2, lw=1, label=m)
        ax.axhline(shortcut * 100, color=GREY, ls="--", lw=1)
        ax.set_xticks(range(len(feats)), [FEAT_LABEL[f] for f in feats])
        ax.set_title(title)
        ax.margins(x=0.06)
    axes[0].text(2.5, shortcut * 100 - 0.8, "duration only\n(no audio content)", color=GREY,
                 fontsize=7, ha="center", va="top")
    axes[0].set_ylabel("Balanced accuracy, %\n(speaker-independent 5-fold CV)")
    h, l = axes[0].get_legend_handles_labels()
    keep = dict(zip(l, h))
    axes[0].legend(keep.values(), keep.keys(), loc="lower right", ncol=2, handletextpad=0.2,
                   columnspacing=0.8)
    cv = res[res.experiment.isin(["E2_grouped_cv", "E5_fixed_0.4s"])]
    lo = min(80, np.floor((cv.balanced_accuracy - cv.balanced_accuracy_sd).min() * 100) - 2)
    axes[0].set_ylim(lo, 100.8)
    return fig


def fig_lpc_order(res):
    """LPC order sweep: whole-clip vs frame-wise, full vs 0.4 s (MLP, grouped CV)."""
    d = res[res.experiment == "E3_order_sweep"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    spec = {("lpc_frame", "full"): ("#1f5fa8", "-", "frame-wise, whole recording"),
            ("lpc_frame", "win"): ("#1f5fa8", "--", "frame-wise, 0.4 s"),
            ("lpc_whole", "full"): ("#c0392b", "-", "whole-clip, whole recording"),
            ("lpc_whole", "win"): ("#c0392b", "--", "whole-clip, 0.4 s")}
    for (kind, view), (c, ls, lab) in spec.items():
        s = d[(d.kind == kind) & (d.view == view)].sort_values("order")
        ax.errorbar(s.order, s.balanced_accuracy * 100, yerr=s.balanced_accuracy_sd * 100, color=c,
                    ls=ls, marker="o", ms=3.5, lw=1.2, capsize=1.5, label=lab)
    ax.set_xlabel("LPC order")
    ax.set_ylabel("Balanced accuracy, %")
    ax.set_xticks(sorted(d.order.unique()))
    ax.set_title("Frame-wise LPC is stable across orders")
    ax.legend(loc="lower left")
    ax.margins(0.04)
    return fig


def fig_duration(man, meta):
    """Clip duration by source: the cue that separates the classes on its own."""
    fig, ax = plt.subplots(figsize=(2.45, 1.9))
    groups = [("german_a", "German /a/ (positive)", "#1f5fa8"),
              ("coswara_cough", "Coswara cough (negative)", "#e08a1e"),
              ("misc", "Misc. clips (negative)", "#6a9f58")]
    rng = np.random.default_rng(0)
    labels = []
    for i, (src, lab, c) in enumerate(groups):
        dur = meta[man.source.to_numpy() == src, 0]
        ax.scatter(dur, i + rng.uniform(-0.28, 0.28, len(dur)), s=3, color=c, alpha=0.35, lw=0)
        med = np.median(dur)
        ax.plot([med, med], [i - 0.36, i + 0.36], color="black", lw=1.6)
        labels.append(f"{lab}\nn={len(dur):,}, median {med:.1f} s")
    ax.set_yticks(range(len(groups)), labels)
    ax.set_ylim(-0.5, len(groups) - 0.5)
    ax.set_xscale("log")
    ax.set_xticks([0.5, 1, 2, 5, 10, 20], ["0.5", "1", "2", "5", "10", "20"])
    ax.set_xlabel("Clip duration, s (log scale)")
    ax.set_title("Positives are much shorter than negatives")
    ax.invert_yaxis()
    return fig


def main(feat_dir, res_dir):
    style()
    res_dir = Path(res_dir); (res_dir / "figures").mkdir(parents=True, exist_ok=True)
    res = pd.read_csv(res_dir / "tables" / "all_results.csv")
    man = pd.read_csv(Path(feat_dir) / "manifest.csv")
    meta = np.load(Path(feat_dir) / "features.npz")["full/meta"]
    figs = {"fig1_feature_comparison.png": fig_feature_comparison(res),
            "fig2_lpc_order.png": fig_lpc_order(res),
            "fig3_duration_shortcut.png": fig_duration(man, meta)}
    for name, fig in figs.items():
        fig.savefig(res_dir / "figures" / name)
    return figs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--results", default="results")
    a = ap.parse_args()
    for f in main(a.features, a.results).values():
        plt.close(f)
