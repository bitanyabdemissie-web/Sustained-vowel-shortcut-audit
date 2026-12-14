"""Step 5: do explanation methods reveal the silence shortcut?

    python scripts/05_explain.py --features features/ --out results/
    python scripts/05_explain.py --features features/ --out results/ --private path/to/own/wavs

Uses the features from step 1 and one speaker-grouped split. It explains the
whole-recording models (which can use silence) and, as controls, the same
models on the loudest 0.4 s and the log-mel CNN:

  1. SHAP (KernelSHAP) and permutation importance, with each feature's
     correlation with the clip's silent fraction.
  2. Positive control: duration given as an explicit feature.
  3. Interventions: pad German /a/ clips with near-silence, loop the vowel to
     the same length, crop coughs to their loudest part, and re-predict.
  4. How well silence, duration or loudness alone predicts the label.
  5. Grad-CAM on the log-mel CNN, and the same padding test for the CNN.
  6. Optional (--private): SHAP and LIME on your own "aah" recordings that the
     whole-recording MFCC + SVM rejects. Only counts are written, never file
     names or durations.

Writes results/tables/xai_*.csv and results/figures/fig4-6. About 8 minutes on
2 CPU cores (CNN included); --skip-cnn drops step 5. LIME is implemented here as
a weighted local linear surrogate, so the `lime` package is not needed.
"""
import argparse
import glob
import importlib.util
import sys
import time
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import librosa  # noqa: E402
import shap  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.inspection import permutation_importance  # noqa: E402
from sklearn.linear_model import Ridge  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from aahdetect import features as F  # noqa: E402
from aahdetect.evaluate import grouped_folds, metrics  # noqa: E402
from aahdetect.models import make_model  # noqa: E402

warnings.filterwarnings("ignore")
SR = F.SAMPLE_RATE if hasattr(F, "SAMPLE_RATE") else 16000
MFCC_NAMES = ([f"MFCC-{i}" for i in range(13)] + [f"ΔMFCC-{i}" for i in range(13)]
              + [f"ΔΔMFCC-{i}" for i in range(13)])
LPC_NAMES = [f"LPC-{i} mean" for i in range(1, 15)] + [f"LPC-{i} sd" for i in range(1, 15)]
NAMES = {"mfcc": MFCC_NAMES, "lpc_frame_14": LPC_NAMES}
EXPLAINED = [("full", "mfcc", "SVM"), ("full", "mfcc", "RF"), ("full", "lpc_frame_14", "MLP"),
             ("win", "mfcc", "SVM"), ("win", "lpc_frame_14", "MLP")]
LABEL = {"full/mfcc/SVM": "MFCC + SVM", "full/mfcc/RF": "MFCC + RF",
         "full/lpc_frame_14/MLP": "Frame-wise LPC + MLP", "win/mfcc/SVM": "MFCC + SVM, 0.4 s",
         "win/lpc_frame_14/MLP": "Frame-wise LPC + MLP, 0.4 s", "CNN": "Log-mel CNN"}


def style():
    plt.rcParams.update({
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
        "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left",
        "savefig.dpi": 300, "savefig.bbox": "tight", "font.family": "DejaVu Sans"})


def load_extractor():
    spec = importlib.util.spec_from_file_location("extract01", ROOT / "scripts" / "01_extract_features.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.extract


def score_fn(clf, model):
    if model == "SVM":
        return lambda A: clf.decision_function(A)
    return lambda A: clf.predict_proba(A)[:, 1]


def _sample(rng, pool, k):
    """Up to k items of pool without replacement (all of them if the pool is smaller)."""
    return rng.choice(pool, min(k, len(pool)), replace=False)


# ---------------------------------------------------------------- 1. SHAP
def global_explanations(Z, y, tr, te, sil, n_per_class):
    rng = np.random.default_rng(0)
    idx = np.concatenate([_sample(rng, te[y[te] == 1], n_per_class),
                          _sample(rng, te[y[te] == 0], n_per_class)])
    models, rows, shap_imp = {}, [], {}
    for view, feat, m in EXPLAINED:
        key = f"{view}/{feat}/{m}"
        X = Z[f"{view}/{feat}"]
        clf = make_model(m).fit(X[tr], y[tr])
        models[key] = clf
        ex = shap.KernelExplainer(score_fn(clf, m), shap.kmeans(X[tr], 25))
        imp = np.abs(ex.shap_values(X[idx], nsamples=300, silent=True)).mean(0)
        perm = permutation_importance(clf, X[te], y[te], scoring="balanced_accuracy",
                                      n_repeats=5, random_state=0).importances_mean
        rho = np.array([abs(spearmanr(X[:, j], sil).statistic) for j in range(X.shape[1])])
        bal = metrics(y[te], clf.predict(X[te]))["balanced_accuracy"]
        shap_imp[key] = (imp, rho)
        for j, name in enumerate(NAMES[feat]):
            rows.append(dict(model=key, test_balanced_accuracy=round(bal, 4), feature=name,
                             mean_abs_shap=imp[j], permutation_importance=perm[j],
                             abs_rho_silent_fraction=rho[j]))
        top = np.argsort(-imp)[:5]
        print(f"{key}: bal. acc {bal:.3f}; SHAP top 5:",
              ", ".join(f"{NAMES[feat][i]} (|rho| silence {rho[i]:.2f})" for i in top))
    return models, pd.DataFrame(rows), shap_imp, idx


# ---------------------------------------------------------------- 2. positive control
def positive_control(Z, y, tr, idx, dur):
    rows = []
    Xa = np.column_stack([Z["full/mfcc"], dur])
    for m in ["RF", "SVM"]:
        clf = make_model(m).fit(Xa[tr], y[tr])
        if m == "RF":
            sv = shap.TreeExplainer(clf[-1]).shap_values(clf[0].transform(Xa[idx]))
            sv = sv[..., 1] if np.ndim(sv) == 3 else sv[1]
        else:
            sv = shap.KernelExplainer(score_fn(clf, m), shap.kmeans(Xa[tr], 25)).shap_values(
                Xa[idx], nsamples=300, silent=True)
        imp = np.abs(sv).mean(0)
        rank = int((imp > imp[-1]).sum()) + 1
        rows.append(dict(model=f"full/mfcc+duration/{m}", duration_rank=rank, n_features=len(imp),
                         duration_share_of_attribution=round(float(imp[-1] / imp.sum()), 3)))
        print(f"positive control {m}: duration ranked {rank} of {len(imp)}")
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. interventions
def _feats(sig):
    sig = librosa.util.normalize(sig)
    w = F.loudest_window(sig, 0.4)
    return {"full/mfcc": F.mfcc_stats(sig), "full/lpc_frame_14": F.lpc_framewise(sig, 14),
            "win/mfcc": F.mfcc_stats(w), "win/lpc_frame_14": F.lpc_framewise(w, 14)}


def _variants(path, kind):
    y0 = F.load(path)
    out = {"original": _feats(y0)}
    if kind == "aah":
        n = int(4.5 * SR)
        if len(y0) < n:
            noise = np.random.default_rng(0).normal(0, 1e-3, n - len(y0))
            out["pad_silence_4.5s"] = _feats(np.concatenate([y0, noise]))
            out["loop_vowel_4.5s"] = _feats(np.tile(y0, int(np.ceil(n / len(y0))))[:n])
    else:
        out["crop_loudest_1.1s"] = _feats(F.loudest_window(y0, 1.1))
    return out


def interventions(man, y, te, models, private, jobs):
    rng = np.random.default_rng(1)
    pos = te[y[te] == 1]
    neg = _sample(rng, te[y[te] == 0], 150)
    todo = ([(man.path[i], "aah", "German /a/ (test)") for i in pos]
            + [(man.path[i], "other", "Negatives (test)") for i in neg]
            + [(p, "other", "Own recordings") for p in private])
    V = Parallel(n_jobs=jobs, batch_size=8)(delayed(_variants)(p, k) for p, k, _ in todo)
    groups = [g for _, _, g in todo]
    rows = []
    for grp in dict.fromkeys(groups):
        ii = [k for k, g in enumerate(groups) if g == grp]
        for var in V[ii[0]]:
            for key, clf in models.items():
                view, feat, _ = key.split("/")
                X = np.stack([V[k][var][f"{view}/{feat}"] for k in ii if var in V[k]])
                rows.append(dict(group=grp, variant=var, model=key, n=len(X),
                                 pct_called_aah=round(100 * clf.predict(X).mean(), 1)))
    iv = pd.DataFrame(rows)
    print(iv.pivot_table(index=["group", "variant", "n"], columns="model",
                         values="pct_called_aah").to_string())
    return iv, pos


# ---------------------------------------------------------------- 4. single cues
def single_cues(Z, y, groups):
    meta = Z["full/meta"]
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    rows = []
    for name, col in [("duration", 0), ("mean loudness (dB)", 1), ("silent fraction", 2)]:
        s = cross_val_score(make_model("RF"), meta[:, [col]], y, groups=groups, cv=cv,
                            scoring="balanced_accuracy")
        rows.append(dict(cue=name, balanced_accuracy=round(s.mean(), 3),
                         median_aah=round(float(np.median(meta[y == 1, col])), 2),
                         median_other=round(float(np.median(meta[y == 0, col])), 2)))
    out = pd.DataFrame(rows)
    rho = spearmanr(Z["full/mfcc"][:, 0], meta[:, 2]).statistic
    print(out.to_string(index=False))
    print(f"Spearman rho, MFCC-0 mean vs silent fraction: {rho:.2f}")
    return out, rho


# ---------------------------------------------------------------- 5. CNN + Grad-CAM
def cnn_gradcam(Z, man, y, tr, te, dur, pos):
    import torch
    from torch import nn
    from aahdetect.cnn import MelCNN
    torch.manual_seed(42)
    M = Z["full/logmel"]
    mu, sd = M[tr].mean(), M[tr].std() + 1e-6
    xt = torch.tensor((M[tr] - mu) / sd).unsqueeze(1)
    yt = torch.tensor(y[tr], dtype=torch.float32)
    net = MelCNN()
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y[tr] == 0).sum() / (y[tr] == 1).sum(),
                                                        dtype=torch.float32))
    gen = torch.Generator().manual_seed(42)
    t = time.time()
    for _ in range(10):
        net.train()
        for b in torch.randperm(len(xt), generator=gen).split(32):
            opt.zero_grad()
            loss(net(xt[b]), yt[b]).backward()
            opt.step()
    net.eval()
    print(f"CNN trained in {time.time() - t:.0f} s")

    def gradcam(A):
        acts = {}
        h = net.net[3].register_forward_hook(lambda m, i, o: acts.__setitem__("a", o))
        out = net(torch.tensor((A - mu) / sd).unsqueeze(1))
        h.remove()
        g = torch.autograd.grad(out.sum(), acts["a"])[0]
        cam = torch.relu((g.mean((2, 3), keepdim=True) * acts["a"]).sum(1))
        cam = torch.nn.functional.interpolate(cam.unsqueeze(1), size=A.shape[1:], mode="bilinear")
        return cam.squeeze(1).detach().numpy(), torch.sigmoid(out).detach().numpy()

    cam, _ = gradcam(M[pos])
    nfr = np.minimum(M.shape[2], np.ceil(dur[pos] * SR / 512).astype(int) + 1)
    pad_share = 1 - nfr / M.shape[2]
    mass_pad = np.array([cam[k][:, nfr[k]:].sum() / max(cam[k].sum(), 1e-9) for k in range(len(pos))])
    bal = metrics(y[te], (gradcam(M[te])[1] > 0.5).astype(int))["balanced_accuracy"]
    sub = pos[:200]
    padded, looped = [], []
    for i in sub:
        y0 = F.load(man.path[i])
        n = int(4.5 * SR)
        padded.append(F.logmel(librosa.util.normalize(
            np.concatenate([y0, np.random.default_rng(0).normal(0, 1e-3, max(0, n - len(y0)))]))))
        looped.append(F.logmel(librosa.util.normalize(np.tile(y0, int(np.ceil(n / len(y0))))[:n])))
    iv = []
    for var, arr in [("original", M[sub]), ("pad_silence_4.5s", np.stack(padded)),
                     ("loop_vowel_4.5s", np.stack(looped))]:
        iv.append(dict(group="German /a/ (test)", variant=var, model="CNN", n=len(sub),
                       pct_called_aah=round(100 * (gradcam(arr)[1] > 0.5).mean(), 1)))
    summary = pd.DataFrame([dict(test_balanced_accuracy=round(bal, 4),
                                 mean_padding_share_of_image=round(pad_share.mean(), 3),
                                 mean_gradcam_mass_on_padding=round(mass_pad.mean(), 3),
                                 median_gradcam_mass_on_padding=round(float(np.median(mass_pad)), 3))])
    print(summary.to_string(index=False))
    return summary, pd.DataFrame(iv), dict(cam=cam[:8], img=M[pos[:8]], nfr=nfr[:8],
                                           pad_share=pad_share, mass_pad=mass_pad)


# ---------------------------------------------------------------- 6. own recordings
def private_local(Z, y, tr, models, private):
    extract = load_extractor()
    feats = [extract(p)[0] for p in private]
    feats = [f for f in feats if f is not None]
    Xp = np.stack([f["full/mfcc"] for f in feats])
    clf = models["full/mfcc/SVM"]
    Xtr = Z["full/mfcc"][tr]
    sd = Xtr.std(0)
    f = score_fn(clf, "SVM")
    rows = [dict(model=k, n=len(feats),
                 called_aah=int(models[k].predict(np.stack([x[k.rsplit('/', 1)[0]] for x in feats])).sum()))
            for k in models]
    wrong = np.where(clf.predict(Xp) == 0)[0]
    ex = shap.KernelExplainer(f, shap.kmeans(Xtr, 25))
    svp = ex.shap_values(Xp[wrong], nsamples=300, silent=True) if len(wrong) else np.zeros((0, Xp.shape[1]))

    def lime_local(x, n=3000, seed=0):
        rg = np.random.default_rng(seed)
        P = x + rg.normal(0, 1, (n, len(x))) * sd
        d = np.sqrt((((P - x) / sd) ** 2).sum(1))
        w = np.exp(-d ** 2 / (0.75 * np.sqrt(len(x))) ** 2)
        return Ridge(alpha=1.0).fit((P - x) / sd, f(P), sample_weight=w).coef_

    shap_top, lime_top = [], []
    for k, i in enumerate(wrong):
        shap_top += [MFCC_NAMES[j] for j in np.argsort(svp[k])[:3]]
        lime_top += [MFCC_NAMES[j] for j in np.argsort(lime_local(Xp[i]))[:3]]
    counts = pd.concat([pd.Series(shap_top).value_counts().rename("shap"),
                        pd.Series(lime_top).value_counts().rename("lime")], axis=1).fillna(0).astype(int)
    counts.index.name = "feature"
    print(f"own recordings rejected by whole-recording MFCC + SVM: {len(wrong)} of {len(feats)}")
    print(counts.sort_values("shap", ascending=False).to_string())
    return pd.DataFrame(rows), counts.reset_index()


# ---------------------------------------------------------------- figures
def fig_shap(shap_imp, path):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"wspace": 0.75})
    cmap, norm = mpl.colormaps["viridis"], mpl.colors.Normalize(0, 1)
    for ax, key, title in zip(axes, ["full/mfcc/SVM", "win/mfcc/SVM"],
                              ["Whole recordings", "Loudest 0.4 s only"]):
        imp, rho = shap_imp[key]
        top = np.argsort(-imp)[:10][::-1]
        ax.barh(range(10), imp[top], color=cmap(norm(rho[top])))
        ax.set_yticks(range(10), [MFCC_NAMES[i] + " mean" for i in top])
        ax.set_xlabel("Mean |SHAP| (SVM decision value)")
        ax.set_title(title)
    cb = fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, fraction=0.03, pad=0.02)
    cb.set_label("|correlation| with silent fraction")
    fig.savefig(path)
    plt.close(fig)


def fig_interventions(iv, path):
    conds = [("German /a/ (test)", "original", "German /a/\noriginal"),
             ("German /a/ (test)", "pad_silence_4.5s", "German /a/\n+ silence to 4.5 s"),
             ("German /a/ (test)", "loop_vowel_4.5s", "German /a/\nlooped to 4.5 s"),
             ("Negatives (test)", "original", "Negatives\noriginal"),
             ("Negatives (test)", "crop_loudest_1.1s", "Negatives\ncut to 1.1 s")]
    mods = [("full/mfcc/SVM", "#c0392b"), ("full/mfcc/RF", "#e08a1e"),
            ("full/lpc_frame_14/MLP", "#1f5fa8"), ("CNN", "#7b4fa0"), ("win/mfcc/SVM", "#8a8a8a")]
    mods = [m for m in mods if (iv.model == m[0]).any()]
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    w = 0.8 / len(mods)
    for j, (mk, c) in enumerate(mods):
        for i, (g, v, _) in enumerate(conds):
            sel = iv[(iv.group == g) & (iv.variant == v) & (iv.model == mk)]
            x = i + (j - (len(mods) - 1) / 2) * w
            if sel.empty:
                ax.text(x, 2, "n.d.", ha="center", va="bottom", fontsize=6, rotation=90, color="#8a8a8a")
            else:
                ax.bar(x, max(sel.pct_called_aah.item(), 0.8), w, color=c,
                       label=LABEL[mk] if i == 0 else None)
    ax.set_xticks(range(len(conds)), [c[2] for c in conds])
    ax.set_ylabel('Clips called "aah", %')
    ax.set_ylim(0, 105)
    ax.set_title("Adding silence, not length, flips the whole-recording MFCC models")
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.28))
    fig.savefig(path)
    plt.close(fig)


def fig_gradcam(C, path):
    fig = plt.figure(figsize=(7.2, 2.4))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 1.05], wspace=0.35)
    for k, col in zip([0, 7], [0, 1]):
        ax = fig.add_subplot(gs[0, col])
        ax.imshow(C["img"][k], origin="lower", aspect="auto", cmap="Greys")
        ax.imshow(C["cam"][k], origin="lower", aspect="auto", cmap="magma", alpha=0.55)
        ax.axvline(C["nfr"][k] - 0.5, color="#1f5fa8", ls="--", lw=1)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(f"German /a/ clip {col + 1}")
        ax.set_xlabel("time →  (dashed: audio ends)")
        if col == 0:
            ax.set_ylabel("mel band")
    ax = fig.add_subplot(gs[0, 2])
    ax.scatter(100 * C["pad_share"], 100 * C["mass_pad"], s=5, alpha=0.4, color="#7b4fa0", lw=0)
    ax.plot([0, 100], [0, 100], color="#8a8a8a", ls=":", lw=1)
    ax.set_xlim(0, 100); ax.set_ylim(0, 100)
    ax.set_xlabel("Padding share of image, %")
    ax.set_ylabel("Grad-CAM mass on padding, %")
    ax.set_title("CNN mostly ignores padding")
    ax.text(4, 72, "dotted: equal\nshares", color="#8a8a8a", fontsize=7, va="top")
    fig.savefig(path)
    plt.close(fig)


def main(feat_dir, out_dir, private_dir, skip_cnn, n_per_class, jobs):
    feat_dir, out_dir = Path(feat_dir), Path(out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    (out_dir / "figures").mkdir(parents=True, exist_ok=True)
    style()
    man = pd.read_csv(feat_dir / "manifest.csv")
    Z = np.load(feat_dir / "features.npz")
    y, groups = man.label.to_numpy(), man.speaker.to_numpy()
    dur, sil = Z["full/meta"][:, 0], Z["full/meta"][:, 2]
    tr, te = grouped_folds(y, groups)[0]
    print(f"split: {len(tr)} train, {len(te)} test (speaker-grouped)")
    private = sorted(glob.glob(str(Path(private_dir) / "*.wav"))) if private_dir else []

    models, shap_df, shap_imp, idx = global_explanations(Z, y, tr, te, sil, n_per_class)
    shap_df.to_csv(out_dir / "tables" / "xai_global_importance.csv", index=False)
    positive_control(Z, y, tr, idx, dur).to_csv(out_dir / "tables" / "xai_positive_control.csv", index=False)
    iv, pos = interventions(man, y, te, models, [], jobs)
    cues, _ = single_cues(Z, y, groups)
    cues.to_csv(out_dir / "tables" / "xai_single_cues.csv", index=False)
    if not skip_cnn:
        summary, iv_cnn, C = cnn_gradcam(Z, man, y, tr, te, dur, pos)
        summary.to_csv(out_dir / "tables" / "xai_gradcam_summary.csv", index=False)
        iv = pd.concat([iv, iv_cnn], ignore_index=True)
        fig_gradcam(C, out_dir / "figures" / "fig6_gradcam.png")
    iv.to_csv(out_dir / "tables" / "xai_interventions.csv", index=False)
    if private:
        called, counts = private_local(Z, y, tr, models, private)
        called.to_csv(out_dir / "tables" / "xai_own_recordings_called.csv", index=False)
        counts.to_csv(out_dir / "tables" / "xai_own_recordings_local_counts.csv", index=False)
    fig_shap(shap_imp, out_dir / "figures" / "fig4_shap_vs_silence.png")
    fig_interventions(iv, out_dir / "figures" / "fig5_interventions.png")
    print(f"tables and figures written to {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="results")
    ap.add_argument("--private", default=None,
                    help="folder of your own .wav recordings (only counts are written)")
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--n-per-class", type=int, default=100, help="test clips per class for SHAP")
    ap.add_argument("--jobs", type=int, default=2)
    a = ap.parse_args()
    main(a.features, a.out, a.private, a.skip_cnn, a.n_per_class, a.jobs)
