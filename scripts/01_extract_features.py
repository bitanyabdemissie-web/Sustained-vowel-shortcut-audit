"""Step 1: build the manifest and extract every feature set once.

    python scripts/01_extract_features.py --raw data/raw --out features/

Writes features/manifest.csv and features/features.npz. Two views of each clip:
  full  - the whole recording (as in the original notebooks)
  win   - only the loudest 0.4 s, so every clip has the same length
          (0.4 s is just under the shortest German /a/ recording, 0.48 s)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from aahdetect import data, features as F  # noqa: E402

LPC_ORDERS = (4, 8, 10, 12, 14, 16, 18, 20)
WINDOW_S = 0.4


def extract(path):
    try:
        y = F.load(path)
    except Exception as e:  # unreadable or silent file
        return None, f"{path}: {e}"
    out = {}
    for view, sig in (("full", y), ("win", F.loudest_window(y, WINDOW_S))):
        for o in LPC_ORDERS:
            out[f"{view}/lpc_whole_{o}"] = F.lpc_whole(sig, o)
        for o, v in F.lpc_framewise_multi(sig, LPC_ORDERS).items():
            out[f"{view}/lpc_frame_{o}"] = v
        out[f"{view}/mfcc"] = F.mfcc_stats(sig)
        out[f"{view}/logmel"] = F.logmel(sig)
    out["full/meta"] = F.recording_meta(y)
    if not all(np.all(np.isfinite(v)) for v in out.values()):
        return None, f"{path}: non-finite feature"
    return out, None


def main(raw, out_dir, n_jobs):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    man = data.build_manifest(raw)
    res = Parallel(n_jobs=n_jobs, batch_size=16)(delayed(extract)(p) for p in man.path)
    ok = [r is not None for r, _ in res]
    for _, err in res:
        if err:
            print("skipped", err)
    man = man[ok].reset_index(drop=True)
    feats = [r for r, _ in res if r is not None]
    np.savez_compressed(out_dir / "features.npz",
                        **{k: np.stack([f[k] for f in feats]) for k in feats[0]})
    man.to_csv(out_dir / "manifest.csv", index=False)
    print(f"{len(man)} files kept, {sum(not o for o in ok)} skipped -> {out_dir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data/raw")
    ap.add_argument("--out", default="features")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    main(a.raw, a.out, a.jobs)
