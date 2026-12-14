"""Write a tiny synthetic dataset in the data/raw layout, for smoke tests only.

    python tests/make_synthetic_data.py --out /tmp/aah_synth/raw

The audio is fake: positives are short harmonic tones shaped by /a/-like
formants, negatives are longer noise bursts. It only checks that the code runs
end to end; the numbers it produces mean nothing.
"""
import argparse
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import lfilter

SR = 16000


def formant_filter(x, formants, sr=SR, bw=80.0):
    for f in formants:
        r = np.exp(-np.pi * bw / sr)
        a = [1, -2 * r * np.cos(2 * np.pi * f / sr), r * r]
        x = lfilter([1 - r], a, x)
    return x


def vowel(rng, f0, seconds, glide=False):
    n = int(seconds * SR)
    t = np.arange(n) / SR
    f = f0 * (1 + 0.6 * np.sin(np.pi * t / seconds)) if glide else np.full(n, f0)
    phase = 2 * np.pi * np.cumsum(f) / SR
    src = sum(np.sin(k * phase) / k for k in range(1, 30))
    y = formant_filter(src, [rng.normal(750, 40), rng.normal(1200, 60), 2600])
    env = np.minimum(1, np.minimum(t, t[::-1]) / 0.05)
    return env * y + 0.002 * rng.standard_normal(n)


def cough(rng, seconds):
    n = int(seconds * SR)
    y = 0.003 * rng.standard_normal(n)
    for _ in range(rng.integers(1, 4)):
        s, L = rng.integers(0, n - SR // 2), int(rng.uniform(0.15, 0.4) * SR)
        burst = rng.standard_normal(L) * np.exp(-np.arange(L) / (0.08 * SR))
        y[s:s + L] += formant_filter(burst, [rng.uniform(400, 2000)], bw=400)
    return y


def write(path, y):
    sf.write(path, (0.9 * y / (np.abs(y).max() + 1e-9)).astype(np.float32), SR)


def main(out, n_german, n_coswara, n_misc, seed):
    rng = np.random.default_rng(seed)
    out = Path(out)
    for d in ("german_a", "coswara_cough", "coswara_breath", "misc"):
        (out / d).mkdir(parents=True, exist_ok=True)
    for spk in range(1000, 1000 + n_german):
        base = rng.uniform(95, 230)
        for pitch, f0 in (("n", base), ("l", base * 0.8), ("h", base * 1.3), ("lhl", base)):
            y = vowel(rng, f0, rng.uniform(0.6, 1.6), glide=(pitch == "lhl"))
            write(out / "german_a" / f"{spk}-a_{pitch}.wav", y)
    for u in range(n_coswara):
        uid = f"U{u:04d}x{rng.integers(1e6):06d}"
        for kind in ("cough-heavy", "cough-shallow"):
            write(out / "coswara_cough" / f"{uid}_{kind}.wav", cough(rng, rng.uniform(2.5, 5)))
        if u % 3 == 0:
            write(out / "coswara_breath" / f"{uid}_breathing-deep.wav",
                  formant_filter(rng.standard_normal(int(3 * SR)), [600], bw=900))
    for m in range(n_misc):
        yid = "".join(rng.choice(list("abcdefghijkABCDEFGHIJK0123456789_-"), 11))
        write(out / "misc" / f"{yid}_{m * 10}-{m * 10 + 4}_misc.wav", cough(rng, 4.0))
    print(f"synthetic dataset written to {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/aah_synth/raw")
    ap.add_argument("--german", type=int, default=20)
    ap.add_argument("--coswara", type=int, default=30)
    ap.add_argument("--misc", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    main(a.out, a.german, a.coswara, a.misc, a.seed)
