"""Feature extractors.

All extractors take a mono float signal at 16 kHz and return a 1-D vector
(or a 2-D log-mel image for the CNN).

* ``lpc_whole``      - the original pipeline: ONE set of LPC coefficients fitted
                       to the entire recording (librosa.lpc on the whole clip).
* ``lpc_framewise``  - standard speech practice: pre-emphasis, 25 ms Hamming
                       frames every 10 ms, LPC per frame, then mean and std over
                       frames. LPC assumes short-time stationarity, so this is
                       the textbook-correct way to use it.
* ``mfcc_stats``     - the original MFCC pipeline: 13 MFCC + delta + delta-delta,
                       averaged over time (39 values).
* ``logmel``         - 64-band log-mel spectrogram, padded/cropped to 128 frames
                       (the original CNN input).
* ``recording_meta`` - NOT phonetic: duration, loudness and silence fraction.
                       Used only as a shortcut check - if these alone separate
                       the classes, the dataset has a confound.
"""
from __future__ import annotations

import numpy as np
import librosa

from . import SAMPLE_RATE


def load(path: str, sr: int = SAMPLE_RATE) -> np.ndarray:
    y, _ = librosa.load(path, sr=sr, mono=True)
    if y.size == 0 or not np.any(y):
        raise ValueError(f"empty or silent audio: {path}")
    return librosa.util.normalize(y)


def loudest_window(y: np.ndarray, seconds: float, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Return the ``seconds``-long window with the most energy (zero-padded if shorter).

    Cutting every clip to the same length removes duration as a cue, so a model
    has to rely on what the sound is rather than how long the file is.
    """
    n = int(seconds * sr)
    if len(y) <= n:
        return np.pad(y, (0, n - len(y)))
    energy = np.convolve(y ** 2, np.ones(n), mode="valid")
    start = int(np.argmax(energy[:: sr // 100])) * (sr // 100)
    return librosa.util.normalize(y[start:start + n])


def lpc_whole(y: np.ndarray, order: int = 14) -> np.ndarray:
    return librosa.lpc(y, order=order)          # order+1 values, a[0] == 1


def _levinson(r: np.ndarray, orders) -> dict:
    """Levinson-Durbin recursion on many frames at once.

    ``r`` is (n_frames, max_order+1) autocorrelation. Returns {order: (n_frames, order)}
    predictor coefficients a[1..order] (a[0] = 1 omitted). One pass yields every
    lower order, so an order sweep costs the same as the largest order.
    """
    p = max(orders)
    n = r.shape[0]
    a = np.zeros((n, p + 1)); a[:, 0] = 1.0
    err = r[:, 0].copy()
    out = {}
    for i in range(1, p + 1):
        acc = (a[:, :i] * r[:, i:0:-1]).sum(axis=1)
        k = -acc / err
        a_prev = a.copy()
        a[:, 1:i + 1] = a_prev[:, 1:i + 1] + k[:, None] * a_prev[:, i - 1::-1][:, :i]
        a[:, i] = k
        err = err * (1.0 - k ** 2)
        if i in orders:
            out[i] = a[:, 1:i + 1].copy()
    return out


def lpc_framewise_multi(y: np.ndarray, orders=(14,), sr: int = SAMPLE_RATE,
                        frame_ms: float = 25, hop_ms: float = 10) -> dict:
    """Frame-wise LPC (autocorrelation method) for several orders at once.

    Pre-emphasis -> 25 ms Hamming frames every 10 ms -> drop near-silent frames
    -> LPC per frame -> mean and std over frames (2 x order values per order).
    """
    y = librosa.effects.preemphasis(y)
    flen, hop = int(sr * frame_ms / 1000), int(sr * hop_ms / 1000)
    if len(y) < flen:
        y = np.pad(y, (0, flen - len(y)))
    frames = librosa.util.frame(y, frame_length=flen, hop_length=hop).T
    rms = np.sqrt((frames ** 2).mean(axis=1))
    frames = frames[rms > 0.05 * rms.max()] * np.hamming(flen)
    if len(frames) == 0:
        raise ValueError("no usable frames")
    p = max(orders)
    r = np.stack([(frames[:, : flen - l] * frames[:, l:]).sum(axis=1) for l in range(p + 1)], axis=1)
    r[:, 0] *= 1.0 + 1e-9                           # tiny white-noise correction for stability
    coeffs = _levinson(r, set(orders))
    return {o: np.concatenate([c.mean(axis=0), c.std(axis=0)]) for o, c in coeffs.items()}


def lpc_framewise(y: np.ndarray, order: int = 14, **kw) -> np.ndarray:
    return lpc_framewise_multi(y, (order,), **kw)[order]


def mfcc_stats(y: np.ndarray, sr: int = SAMPLE_RATE, n_mfcc: int = 13) -> np.ndarray:
    m = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    return np.concatenate([m.mean(1),
                           librosa.feature.delta(m).mean(1),
                           librosa.feature.delta(m, order=2).mean(1)])


def logmel(y: np.ndarray, sr: int = SAMPLE_RATE, n_mels: int = 64, frames: int = 128) -> np.ndarray:
    m = librosa.power_to_db(librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels), ref=np.max)
    if m.shape[1] < frames:
        m = np.pad(m, ((0, 0), (0, frames - m.shape[1])), constant_values=m.min())
    return m[:, :frames].astype(np.float32)


def recording_meta(y: np.ndarray, sr: int = SAMPLE_RATE) -> np.ndarray:
    rms = librosa.feature.rms(y=y)[0]
    silent = (rms < 0.05 * rms.max()).mean()
    return np.array([len(y) / sr, 20 * np.log10(rms.mean() + 1e-9), silent])
