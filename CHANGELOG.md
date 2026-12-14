# Changelog

## 1.1.0

**Notebooks**
- New `notebooks/fixed/`: corrected, Colab-ready versions of every phase notebook,
  plus `00_run_pipeline_colab.ipynb`, which runs scripts 01–05 in Colab.
  Fixes: Random Forest scaling bug, scaler and model saved as one pipeline,
  CNN padding value, external-test counting and denominators, training files
  left out of external tests, silent error handling, duplicated cells,
  wav2vec save path and checkpoint location. Full list: `notebooks/README.md`.
- `notebooks/original/` is unchanged and kept as history.

**Code**
- `data.build_manifest` checks file names against each folder's pattern and names
  the wrong files, instead of failing with an unclear error; new `data.check()`
  prints files and speakers per folder.
- `scripts/05_explain.py` no longer crashes when the test split has fewer clips
  than `--n-per-class` or 150 negatives (e.g. on a subset of the data).
- `cnn.train_predict(..., return_model=True)` also returns the trained model.
- New `aahdetect.nb` helpers used by the fixed notebooks.
- `data.NAME_PATTERNS` loosened for two real file-name forms that the first
  version of the check rejected: Coswara IDs ending in `_.` (`<id>_._cough-heavy.wav`)
  and misc clips without `<start>-<end>` (`<youtubeid>_misc.wav`). Speaker IDs are
  unchanged; the full dataset gives the same 4,110 clips as before.

**Tests**
- `tests/smoke_test.sh` runs scripts 01–05 on a synthetic dataset
  (`tests/make_synthetic_data.py`).

**Results**
- Unchanged. The tables and figures in `results/` come from the run on the real
  data; none of the code changes above alter how they are computed.
