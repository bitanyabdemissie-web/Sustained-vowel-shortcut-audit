"""Evaluation protocols and metrics."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, train_test_split


def metrics(y_true, y_pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    return dict(accuracy=(tp + tn) / (tp + tn + fp + fn), precision=prec, recall=rec,
                specificity=spec, f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                balanced_accuracy=(rec + spec) / 2, tp=tp, fp=fp, tn=tn, fn=fn)


def random_split_eval(model, X, y, seed: int = 42) -> dict:
    """The ORIGINAL protocol: stratified random 70/15/15 split by FILE (test part reported).

    Files of the same speaker can land in both train and test, so this
    overestimates performance on new people.
    """
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=seed)
    _, X_te, _, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=seed)
    m = clone(model).fit(X_tr, y_tr)
    return metrics(y_te, m.predict(X_te))


def grouped_cv(model, X, y, groups, n_splits: int = 5, seed: int = 42) -> pd.DataFrame:
    """Speaker-independent stratified 5-fold CV: no speaker appears in train and test."""
    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    rows = []
    for k, (tr, te) in enumerate(cv.split(X, y, groups)):
        m = clone(model).fit(X[tr], y[tr])
        rows.append(dict(fold=k, **metrics(y[te], m.predict(X[te]))))
    return pd.DataFrame(rows)


def grouped_folds(y, groups, n_splits: int = 5, seed: int = 42):
    return list(StratifiedGroupKFold(n_splits=n_splits, shuffle=True,
                                     random_state=seed).split(np.zeros(len(y)), y, groups))
