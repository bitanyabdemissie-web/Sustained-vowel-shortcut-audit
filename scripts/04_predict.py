"""Train one configuration on all training data and classify a folder of .wav files.

    python scripts/04_predict.py --features features/ --folder data/private/recorded_aah \
        --feature lpc_frame_14 --view win --model MLP --save models/lpc_frame_14_win_MLP.joblib

Prints one line per file and the number predicted "Aah". Use it for external
sanity checks (new microphones, new speakers); with only a handful of files the
result is anecdotal, not an accuracy estimate.
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aahdetect.models import make_model  # noqa: E402
import importlib  # noqa: E402

extract = importlib.import_module("01_extract_features").extract


def train(feat_dir, feature, view, model):
    Z = np.load(Path(feat_dir) / "features.npz")
    y = pd.read_csv(Path(feat_dir) / "manifest.csv").label.to_numpy()
    X = Z[f"{view}/{feature}"].reshape(len(y), -1)
    return make_model(model).fit(X, y)


def predict_folder(clf, folder, feature, view):
    rows = []
    for p in sorted(Path(folder).glob("*.wav")):
        f, err = extract(str(p))
        if f is None:
            rows.append((p.name, "skipped: " + err)); continue
        pred = clf.predict(f[f"{view}/{feature}"].reshape(1, -1))[0]
        rows.append((p.name, "Aah" if pred == 1 else "Non_Aah"))
    return pd.DataFrame(rows, columns=["file", "prediction"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="features")
    ap.add_argument("--folder", required=True)
    ap.add_argument("--feature", default="lpc_frame_14")
    ap.add_argument("--view", default="win", choices=["full", "win"])
    ap.add_argument("--model", default="MLP", choices=["MLP", "SVM", "RF", "LogReg"])
    ap.add_argument("--save", default=None, help="optional path to save the fitted pipeline")
    a = ap.parse_args()
    clf = train(a.features, a.feature, a.view, a.model)
    if a.save:
        Path(a.save).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(clf, a.save)
    out = predict_folder(clf, a.folder, a.feature, a.view)
    print(out.to_string(index=False))
    print(f"\nPredicted Aah: {(out.prediction == 'Aah').sum()}/{len(out)}")
