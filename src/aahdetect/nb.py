"""Small helpers shared by the fixed notebooks in notebooks/fixed/.

They replace code that the original notebooks repeated in every file:
feature loops that hid errors, the 70/15/15 split, metric printing and the
external-folder test loops.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from .evaluate import metrics


def extract_all(paths, featurize, desc="files"):
    """Apply ``featurize(path)`` to every path.

    Returns (X, kept) where ``kept`` are the indices of the files that worked.
    If ``featurize`` returns a dict of features, X is a dict of stacked arrays.
    Every file that fails is printed with its error, instead of being dropped
    silently as in the original notebooks.
    """
    try:
        from tqdm.auto import tqdm
    except ImportError:  # tqdm is optional
        tqdm = lambda it, **_: it  # noqa: E731
    feats, kept, skipped = [], [], []
    for i, p in enumerate(tqdm(list(paths), desc=desc)):
        try:
            f = featurize(p)
            vals = f.values() if isinstance(f, dict) else [f]
            if not all(np.all(np.isfinite(v)) for v in vals):
                raise ValueError("non-finite feature values")
            feats.append(f)
            kept.append(i)
        except Exception as e:  # report, don't hide
            skipped.append((Path(p).name, str(e)))
    print(f"{desc}: {len(kept)} used, {len(skipped)} skipped")
    for name, err in skipped[:20]:
        print(f"  skipped {name}: {err}")
    if len(skipped) > 20:
        print(f"  ... and {len(skipped) - 20} more")
    if not feats:
        raise RuntimeError(f"no usable {desc}; check the folder path")
    if isinstance(feats[0], dict):  # featurize returned several features at once
        return {k: np.stack([f[k] for f in feats]) for k in feats[0]}, np.array(kept)
    return np.stack(feats), np.array(kept)


def split_indices(y, groups=None, mode="random", seed=42):
    """Train / validation / test indices, about 70 / 15 / 15.

    mode="random"  : the original notebooks' stratified split by FILE.
    mode="speaker" : no speaker appears in more than one part (needs groups).
    """
    idx = np.arange(len(y))
    if mode == "random":
        tr, tmp = train_test_split(idx, test_size=0.30, stratify=y, random_state=seed)
        va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=seed)
        return tr, va, te
    if mode != "speaker":
        raise ValueError('mode must be "random" or "speaker"')
    if groups is None:
        raise ValueError('mode="speaker" needs speaker IDs')
    groups = np.asarray(groups)
    rest, te = next(StratifiedGroupKFold(n_splits=7, shuffle=True, random_state=seed)
                    .split(idx, y, groups))
    sub_tr, sub_va = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=seed)
                          .split(rest, y[rest], groups[rest]))
    tr, va = rest[sub_tr], rest[sub_va]
    assert not set(groups[tr]) & set(groups[te]), "speaker leak between train and test"
    return tr, va, te


def report(name, y_true, y_pred, plot=True):
    """Print the metrics the notebooks used plus balanced accuracy; optionally plot the confusion matrix."""
    m = metrics(np.asarray(y_true), np.asarray(y_pred))
    print(f"{name}")
    print("-" * 40)
    for k in ("accuracy", "balanced_accuracy", "precision", "recall", "specificity", "f1"):
        print(f"{k:<18}: {m[k]:.4f}")
    print(classification_report(y_true, y_pred, labels=[0, 1],
                                target_names=["Non_Aah", "Aah"], zero_division=0))
    if plot:
        import matplotlib.pyplot as plt
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        fig, ax = plt.subplots(figsize=(4, 3.5))
        ax.imshow(cm, cmap="Blues")
        for (r, c), v in np.ndenumerate(cm):
            ax.text(c, r, str(v), ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], ["Non_Aah", "Aah"])
        ax.set_yticks([0, 1], ["Non_Aah", "Aah"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)
        fig.tight_layout()
        plt.show()
    return m


def predict_folder(predict, folder, expected, max_files=None, recursive=False, skip_names=()):
    """Classify every .wav in ``folder`` with ``predict(path) -> 0/1``.

    ``expected`` is 1 if the folder holds "aah" recordings, 0 if not. The
    summary counts CORRECT answers for both kinds of folder (the original
    loops counted "Aah" predictions even for cough folders, and printed the
    wrong denominator). ``skip_names`` are file names to leave out, e.g. the
    files the model was trained on (the original loops tested on those too).
    """
    pattern = "**/*.wav" if recursive else "*.wav"
    skip = set(skip_names)
    if not Path(folder).is_dir():
        print(f"{folder}: folder not found, skipped")
        return pd.DataFrame(columns=["file", "prediction", "correct"])
    files = sorted(p for p in Path(folder).glob(pattern)
                   if not p.name.startswith("._") and p.name not in skip)
    if max_files:
        files = files[:max_files]
    rows = []
    for p in files:
        try:
            pred = int(predict(str(p)))
            rows.append((p.name, "Aah" if pred == 1 else "Non_Aah", pred == expected))
        except Exception as e:
            rows.append((p.name, f"skipped: {e}", None))
    df = pd.DataFrame(rows, columns=["file", "prediction", "correct"])
    done = df[df.correct.notna()]
    n_aah = (done.prediction == "Aah").sum()
    what = "aah" if expected == 1 else "not aah"
    print(f"{Path(folder).name} (expected: {what}): called Aah {n_aah}/{len(done)}, "
          f"correct {int(done.correct.sum())}/{len(done)}"
          + (f", {len(df) - len(done)} skipped" if len(df) > len(done) else ""))
    return df
