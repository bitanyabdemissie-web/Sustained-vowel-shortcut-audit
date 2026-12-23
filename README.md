# Sustained-vowel shortcut audit

**Detecting a sustained "aah" in audio with LPC and MFCC, evaluated speaker-independently, and testing what the models actually learn.**

Decide automatically whether a recording is a **sustained /a/ vowel ("aah")** or
something else (cough, background noise). This repository compares hand-crafted
**LPC** and **MFCC** features with four classifiers (MLP, SVM, Random Forest and a
log-mel CNN). Every result comes from **speaker-independent** cross-validation
and a set of control experiments that check *what* the models actually learn.

It is an independent, reproducible extension of work I began during my
internship at Virufy; it is not an official Virufy project.
The full write-up is in [`results/REPORT.md`](results/REPORT.md).

## Key results

4,110 clips: 2,748 sustained /a/ recordings from 687 German speakers
(Saarbruecken Voice Database) vs 1,324 Coswara coughs from 946 people and 38
miscellaneous non-speech clips. Stratified 5-fold CV with **no speaker in both
train and test**. Mean balanced accuracy over folds:

| Feature | MLP | SVM | RF | Same, loudest 0.4 s only (best model) |
|---|---|---|---|---|
| LPC order 8, one fit over the whole clip (original V3_8) | 97.4 % | 95.0 % | 94.4 % | 96.3 % (MLP) |
| LPC order 14, one fit over the whole clip (original V3) | 95.4 % | 84.7 % | 95.3 % | 94.2 % (RF) |
| **LPC order 14, frame-wise** (25 ms frames, mean+std) | **99.5 %** | 99.2 % | 98.9 % | 98.8 % (MLP) |
| MFCC 13 + delta + delta-delta (39) | 99.5 % | 99.1 % | 99.6 % | 99.5 % (SVM) |
| Log-mel spectrogram (64 × 128) + CNN | 99.8 % (CNN) | | | 99.8 % (CNN) |
| *Control: clip duration only, no audio content* | | | *98.6 %* | |

![Feature comparison](results/figures/fig1_feature_comparison.png)

## What the experiments show

1. **Frame-wise LPC does as well as MFCC.** The original pipeline fitted *one*
   LPC model to the whole recording. LPC assumes the signal is stationary over
   about 20–30 ms, so a whole-clip fit blurs everything together. Computing LPC
   per 25 ms frame raises LPC-14 from 95.4 % to 99.5 %, level with MFCC.
2. **That is why order 8 beat order 14 in the notebooks.** With a whole-clip fit,
   accuracy *falls* as the order rises (97.4 % at order 8, 84.2 % at order 20).
   Frame-wise LPC stays between 99.2 % and 99.6 % at every order from 4 to 20.
   ![LPC order](results/figures/fig2_lpc_order.png)
3. **The Random Forest did not fail because of LPC.** The original RF notebook
   trained the forest on unscaled features and then predicted on scaled ones,
   so it predicted "Non-Aah" for every clip (44 % accuracy). Here every model
   is a `StandardScaler -> classifier` pipeline, and the same LPC-14 RF scores
   95.3 %.
4. **Speaker leakage was not inflating the original numbers.** Re-running the
   original random 70/15/15 file split gives accuracies within 2.5 points of
   the speaker-grouped CV, and usually within 1 point.
5. **The dataset has a shortcut, and it is the main limitation.** Every
   positive comes from one corpus (studio recordings, median 1.1 s) and every
   negative from others (phone recordings, median 4.5 s or 10 s). **Clip
   duration alone gives 98.6 %.** Cutting every clip to its loudest 0.4 s
   removes that cue, and frame-wise LPC and MFCC still score about 99 %, so the
   features do capture real acoustic differences. But corpus and recording
   channel are still fully mixed up with the label. The numbers above are
   *within-dataset* results, not a measure of real-world accuracy.
   ![Duration shortcut](results/figures/fig3_duration_shortcut.png)
6. **On new recordings, the whole-recording MFCC model fails.** On 11 "aah"
   recordings from a different source (phone recordings, 3–9 s long, kept
   private), MFCC + SVM trained on whole recordings called only **1 of 11** an
   "aah", and frame-wise LPC 7 of 11. The original whole-clip LPC models
   (orders 8 and 14) called all **11 of 11** "aah", and so did the models
   trained and applied on the loudest 0.4 s. Eleven files are too few to
   measure accuracy, and all of them are "aah", so this tests missed
   detections only: a model that always says "aah" would also score 11 of 11.
   False alarms on new non-"aah" recordings were not tested.
7. **SHAP and LIME did not reveal the silence cue; changing the audio did**
   (`scripts/05_explain.py`). Silence is not one of the models' inputs, so
   attribution methods can only point to the features that carry it, not name
   it. For the whole-recording MFCC models, SHAP's top features (MFCC-0 energy,
   delta-delta coefficients) correlate strongly with how much of the clip is
   silent (|ρ| up to 0.82), but they read like ordinary acoustic features.
   When duration was added as an explicit input, SHAP ranked it 2nd (RF) and
   8th (SVM) of 40. On the 10 private recordings the MFCC + SVM rejected,
   SHAP and LIME blamed different coefficients. Changing the audio was
   clearer: padding German /a/ clips with near-silence flipped the MFCC models
   from 100 % to 0.2 % "aah", while looping the vowel to the same length did
   not (98.6–98.7 %). Cutting negatives to their loudest 1.1 s made the
   MFCC + SVM call 95 % of them "aah", but the MFCC + RF only 18 %.
   Frame-wise LPC and the 0.4 s models were not fooled by padding. The
   log-mel CNN was not fooled by padding either, and Grad-CAM put 10 % of its
   attention on padding that fills 70 % of the image. But looping the vowel to
   4.5 s lowered the CNN's "aah" calls from 100 % to 83 %, so it may still
   respond to clip length or to where the audio ends.
   ![Interventions](results/figures/fig5_interventions.png)

## My contribution

- Wrote the original internship notebooks (phases 1–3): LPC, MFCC, CNN and
  wav2vec experiments and the external tests.
- Chose LPC for sustained vowels from the speech-processing literature.
- Directed the re-analysis in this repository: speaker-independent
  evaluation, the shortcut controls, and the test of whether SHAP, LIME and
  Grad-CAM reveal the shortcut.
- Developed the pipeline code with AI assistance (Claude). I reviewed the
  code and checked the results against the original notebooks.

## Reproduce

```bash
pip install -r requirements.txt
# put the audio in data/raw/ as described in data/README.md
python scripts/01_extract_features.py --raw data/raw --out features      # ~2 min on 2 CPUs
python scripts/02_run_experiments.py --features features --out results   # ~8 min + ~22 min CNN on CPU
python scripts/03_make_figures.py   --features features --results results
# explainability check: SHAP, LIME, Grad-CAM and silence interventions (~8 min)
python scripts/05_explain.py --features features --out results           # add --private path/to/wavs for your own recordings
# optional: classify a folder of new recordings
python scripts/04_predict.py --features features --folder path/to/wavs --feature lpc_frame_14 --view win
```

Use `--skip-cnn` if PyTorch is not installed. All random seeds are fixed (42).

**In Google Colab:** open `notebooks/fixed/00_run_pipeline_colab.ipynb`, set the
paths in its first cell and run all cells. The original phase 1–3 notebooks are
also available in corrected, Colab-ready form in `notebooks/fixed/`
(see [`notebooks/README.md`](notebooks/README.md) for what was fixed).

**Check the code without any data:** `bash tests/smoke_test.sh` runs scripts
01–05 on a tiny synthetic dataset in about 2 minutes.

## Repository layout

```
src/aahdetect/        library code
  data.py             manifest with labels and speaker IDs (used for grouped CV); checks file names
  features.py         whole-clip LPC, frame-wise LPC (vectorised Levinson-Durbin), MFCC, log-mel
  models.py           scaler + classifier pipelines
  evaluate.py         original random split, speaker-grouped CV, metrics
  cnn.py              PyTorch port of the original log-mel CNN
  nb.py               helpers for the fixed notebooks (error reporting, splits, folder tests)
scripts/              01 features -> 02 experiments -> 03 figures -> 04 predict -> 05 explain
tests/                synthetic-data smoke test for scripts 01-05
results/tables/       all_results.csv (every experiment), E7_errors_by_subtype.csv,
                      E8_private_recordings_counts.csv
                      xai_*.csv (explainability check, script 05)
results/figures/      figures used here and in the report
results/REPORT.md     full methods, results and limitations
notebooks/fixed/      corrected, Colab-ready versions of the phase notebooks + a pipeline runner
notebooks/original/   the original Colab notebooks (phase 1: Coswara only;
                      phase 2: German /a/ vs Coswara; phase 3: LPC-8, wav2vec, testing)
data/README.md        where to download each dataset
```

## Limitations and next steps

- **Corpus = label.** Positives and negatives need to come from the same
  recording conditions. Next: add Coswara's own sustained-vowel recordings as
  positives and Saarbruecken /i/ and /u/ as negatives, and test on held-out
  corpora.
- **The negatives are easy.** Coughs and noise sound very different from a
  vowel. The hard negatives (other vowels, normal speech, humming) are missing.
  An earlier pilot test of the V3 (whole-clip LPC-14) model on Saarbruecken
  /i/ and /u/ predicted "aah" for about a third of the files.
- **The wav2vec 2.0 experiment** in `notebooks/original/phase3...` is not re-run
  here because the pretrained model could not be downloaded in this
  environment. It should go through the same speaker-grouped protocol.
- **No new negatives in the external test.** The 11 external recordings
  are all "aah", so the test measures missed detections only. False alarms on
  new non-"aah" recordings (other vowels, speech, coughs from other sources)
  were not tested.
- **Breathing recordings** were among the negatives in the original
  notebooks but are not included in this run.

## Data and acknowledgements

- Saarbruecken Voice Database: M. Pützer & W. J. Barry, Saarland University;
  Zenodo [10.5281/zenodo.16874898](https://zenodo.org/records/16874898), CC BY 4.0.
- Coswara: D. Bhattacharya, N. K. Sharma, et al., "Coswara: A respiratory sounds
  and symptoms dataset for remote screening of SARS-CoV-2 infection",
  *Scientific Data* 10:397 (2023), doi:10.1038/s41597-023-02266-0;
  <https://github.com/iiscleap/Coswara-Data>.

No audio is redistributed in this repository.
