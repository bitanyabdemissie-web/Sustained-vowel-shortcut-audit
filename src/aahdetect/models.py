"""Classifiers. Every model is a Pipeline(StandardScaler -> classifier), so the
scaler is always fitted on training data only and applied identically at test
time. (The original Random Forest notebook fitted the forest on unscaled
features and then predicted on scaled ones, which is why it scored 44%.)
"""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_model(name: str, seed: int = 42):
    clf = {
        "MLP": MLPClassifier(hidden_layer_sizes=(64, 32), activation="relu",
                             max_iter=500, random_state=seed),
        "SVM": SVC(kernel="rbf", random_state=seed),
        "RF": RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=seed),
        "LogReg": LogisticRegression(max_iter=1000),
    }[name]
    return make_pipeline(StandardScaler(), clf)
