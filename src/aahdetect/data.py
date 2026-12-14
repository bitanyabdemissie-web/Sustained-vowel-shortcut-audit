"""Build a file manifest with labels and speaker IDs.

Expected layout (see data/README.md):

    data/raw/german_a/        Saarbruecken Voice Database, healthy sustained /a/  (positive)
                              e.g. 1839-a_n.wav  -> speaker 1839, pitch n
    data/raw/coswara_cough/   Coswara cough recordings                            (negative)
                              e.g. <userid>_cough-heavy.wav
    data/raw/misc/            Miscellaneous non-speech clips (AudioSet-style)     (negative)
                              e.g. <youtubeid>_<start>-<end>_misc.wav
    data/raw/coswara_breath/  (optional) Coswara breathing recordings             (negative)

The speaker ID is what makes the evaluation speaker-independent: every file of
one person (all four pitch variants of a German speaker, heavy and shallow
coughs of one Coswara user) is kept in the same fold.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import pandas as pd

SOURCES = {
    # folder name: (label, speaker-id parser, subtype parser)
    "german_a": (1,
                 lambda f: "g" + re.match(r"(\d+)-", f).group(1),
                 lambda f: re.search(r"a_(\w+)\.wav$", f, re.I).group(1)),
    "coswara_cough": (0,
                      lambda f: "c" + f.split("_")[0],
                      lambda f: f.rsplit("_", 1)[1][:-4]),
    "coswara_breath": (0,
                       lambda f: "c" + f.split("_")[0],
                       lambda f: f.rsplit("_", 1)[1][:-4]),
    "misc": (0,
             lambda f: "m" + f[:11],
             lambda f: "misc"),
}


# File names must match these, or the speaker ID (and so the grouped CV) would be wrong.
NAME_PATTERNS = {
    "german_a": re.compile(r"^\d+-a_\w+\.wav$", re.I),
    "coswara_cough": re.compile(r"^[^_]+_.+\.wav$", re.I),    # e.g. <userid>_cough-heavy.wav (some IDs end in "_.")
    "coswara_breath": re.compile(r"^[^_]+_.+\.wav$", re.I),
    "misc": re.compile(r"^.{11}(_.+)?_misc\.wav$", re.I),      # <start>-<end> is missing in some names
}


def build_manifest(raw_dir: str | Path) -> pd.DataFrame:
    """Return one row per readable .wav: path, source, subtype, speaker, label."""
    raw_dir = Path(raw_dir)
    rows, bad = [], []
    for source, (label, spk, sub) in SOURCES.items():
        folder = raw_dir / source
        if not folder.is_dir():
            continue
        for f in sorted(os.listdir(folder)):
            if not f.lower().endswith(".wav") or f.startswith("._"):  # skip macOS resource forks
                continue
            if not NAME_PATTERNS[source].match(f):
                bad.append(f"{source}/{f}")
                continue
            rows.append(dict(path=str(folder / f), source=source, subtype=sub(f),
                             speaker=spk(f), label=label))
    if bad:
        raise ValueError(
            f"{len(bad)} file(s) do not follow the naming pattern of their folder "
            f"(see data/README.md), e.g. {bad[:5]}")
    if not rows:
        raise FileNotFoundError(f"No .wav files found under {raw_dir}; see data/README.md")
    return pd.DataFrame(rows)


def check(raw_dir: str | Path) -> pd.DataFrame:
    """Print a short summary of the dataset (files, speakers, label per folder) and return the manifest."""
    man = build_manifest(raw_dir)
    summary = man.groupby(["source", "label"]).agg(files=("path", "size"),
                                                   speakers=("speaker", "nunique"))
    print(summary.to_string())
    print(f"total: {len(man)} files, {man.speaker.nunique()} speakers")
    return man
