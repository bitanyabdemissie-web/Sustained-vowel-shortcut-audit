"""Step 2: run every experiment and write result tables.

    python scripts/02_run_experiments.py --features features/ --out results/

Experiments
  E1 original protocol   random 70/15/15 split by file (reproduces the notebooks)
  E2 speaker-independent stratified 5-fold CV grouped by speaker
  E3 LPC order sweep     orders 4-20, whole-clip vs frame-wise LPC, MLP, grouped CV
  E4 shortcut check      non-phonetic recording properties only (duration, loudness, silence)
  E5 fixed-length clips  every clip cut to its loudest 0.4 s, removing duration as a cue
  E6 CNN on log-mel      PyTorch port of the original CNN, grouped CV, full vs 0.4 s
  E7 error breakdown     which sub-types (pitch, cough type, misc) are misclassified
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aahdetect.evaluate import grouped_cv, grouped_folds, metrics, random_split_eval  # noqa: E402
from aahdetect.models import make_model  # noqa: E402

ORDERS = (4, 8, 10, 12, 14, 16, 18, 20)
MAIN_FEATURES = ("lpc_whole_8", "lpc_whole_14", "lpc_frame_14", "mfcc")
CLASSIFIERS = ("MLP", "SVM", "RF")
METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1")


def summarise(df, **keys):
    row = dict(keys)
    for m in METRICS:
        row[m] = df[m].mean()
        row[m + "_sd"] = df[m].std(ddof=1) if len(df) > 1 else np.nan
    for c in ("tp", "fp", "tn", "fn"):
        row[c] = int(df[c].sum())
    return row


def run_cnn(Z, y, folds, epochs):
    """E6: CNN on log-mel spectrograms, same speaker-grouped folds, full clips vs 0.4 s."""
    from aahdetect.cnn import train_predict
    rows = []
    for view in ("full", "win"):
        M = Z[f"{view}/logmel"]
        fold_rows = []
        for k, (tr, te) in enumerate(folds):
            t = time.time()
            p = train_predict(M[tr], y[tr], M[te], epochs=epochs)
            fold_rows.append(dict(fold=k, **metrics(y[te], p)))
            print(f"CNN {view} fold {k}: acc={fold_rows[-1]['accuracy']:.4f} ({time.time()-t:.0f}s)", flush=True)
        rows.append(summarise(pd.DataFrame(fold_rows), experiment="E6_cnn",
                              view=view, feature="logmel_64x128", model="CNN"))
    return rows


def main(feat_dir, out_dir, cnn_epochs, skip_cnn):
    feat_dir, out_dir = Path(feat_dir), Path(out_dir)
    (out_dir / "tables").mkdir(parents=True, exist_ok=True)
    man = pd.read_csv(feat_dir / "manifest.csv")
    Z = np.load(feat_dir / "features.npz")
    y, groups = man.label.to_numpy(), man.speaker.to_numpy()
    X = lambda view, name: Z[f"{view}/{name}"].reshape(len(y), -1)  # noqa: E731
    rows = []

    # E1: original protocol (random split by file)
    for f in ("lpc_whole_8", "lpc_whole_14", "mfcc"):
        for c in CLASSIFIERS:
            r = random_split_eval(make_model(c), X("full", f), y)
            rows.append(summarise(pd.DataFrame([r]), experiment="E1_random_split", view="full",
                                  feature=f, model=c))

    # E2 + E5: speaker-grouped CV, full clips and fixed 0.4 s windows
    for view, exp in (("full", "E2_grouped_cv"), ("win", "E5_fixed_0.4s")):
        for f in MAIN_FEATURES:
            for c in CLASSIFIERS:
                cv = grouped_cv(make_model(c), X(view, f), y, groups)
                rows.append(summarise(cv, experiment=exp, view=view, feature=f, model=c))

    # E3: LPC order sweep (MLP)
    for view in ("full", "win"):
        for kind in ("lpc_whole", "lpc_frame"):
            for o in ORDERS:
                cv = grouped_cv(make_model("MLP"), X(view, f"{kind}_{o}"), y, groups)
                rows.append(summarise(cv, experiment="E3_order_sweep", view=view,
                                      feature=f"{kind}_{o}", model="MLP", order=o, kind=kind))

    # E4: shortcut check - recording properties only
    meta = Z["full/meta"]
    for name, cols in (("duration_only", [0]), ("duration+loudness+silence", [0, 1, 2])):
        for c in ("LogReg", "RF"):
            cv = grouped_cv(make_model(c), meta[:, cols], y, groups)
            rows.append(summarise(cv, experiment="E4_shortcut", view="full", feature=name, model=c))

    # E7: per-subtype error rates from out-of-fold predictions
    folds = grouped_folds(y, groups)
    sub_rows = []
    for view, f, c in (("full", "lpc_whole_8", "MLP"), ("full", "mfcc", "SVM"),
                       ("win", "lpc_whole_8", "MLP"), ("win", "lpc_frame_14", "MLP"),
                       ("win", "mfcc", "SVM")):
        pred = np.empty_like(y)
        Xv = X(view, f)
        for tr, te in folds:
            pred[te] = make_model(c).fit(Xv[tr], y[tr]).predict(Xv[te])
        d = man.assign(correct=(pred == y))
        for (src, sub), g in d.groupby(["source", "subtype"]):
            sub_rows.append(dict(view=view, feature=f, model=c, source=src, subtype=sub,
                                 n=len(g), error_rate=1 - g.correct.mean()))
    pd.DataFrame(sub_rows).to_csv(out_dir / "tables" / "E7_errors_by_subtype.csv", index=False)

    if not skip_cnn:
        rows += run_cnn(Z, y, folds, cnn_epochs)

    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "tables" / "all_results.csv", index=False)
    print(f"wrote {len(res)} result rows -> {out_dir/'tables'}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--out", default="results")
    ap.add_argument("--cnn-epochs", type=int, default=10)
    ap.add_argument("--skip-cnn", action="store_true")
    a = ap.parse_args()
    main(a.features, a.out, a.cnn_epochs, a.skip_cnn)
