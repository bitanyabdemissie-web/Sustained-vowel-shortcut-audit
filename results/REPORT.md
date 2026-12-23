# Sustained-/a/ detection: re-evaluation of LPC vs MFCC with speaker-independent testing

## 1. Summary

The task is to classify a recording as a **sustained /a/ ("aah")** or **not**
(cough, background noise). The original internship notebooks compared LPC
and MFCC features with several classifiers. This report re-runs that
comparison in one reproducible pipeline, with speaker-independent
cross-validation and control experiments. The main conclusions:

- **Frame-wise LPC matches MFCC** (99.5 % balanced accuracy for both with an
  MLP). The original whole-clip LPC reached 95.4 %, because it fits one
  predictor to a whole non-stationary recording.
- **Whole-clip LPC degrades as the order rises** (97.4 % at order 8, 84.2 % at
  order 20). Frame-wise LPC stays at 99.2–99.6 % for every order from 4 to 20.
  This is why LPC-8 beat LPC-14 in the notebooks.
- **The original Random Forest's 44 % was a preprocessing bug**: it was fit on
  unscaled features and evaluated on scaled ones. Fixed, it scores 95.3 %.
- **Speaker leakage was not the problem.** Random-split and speaker-grouped
  results agree to within 2.5 points.
- **The dataset contains a shortcut.** Clip duration alone separates the
  classes (98.6 %). Cutting every clip to its loudest 0.4 s removes that cue,
  and frame-wise LPC, MFCC and the CNN still reach 98.5–99.8 %. On 11 new
  "aah" recordings, the whole-recording MFCC + SVM rejected 10 and frame-wise
  LPC 4, while the original whole-clip LPC models and the 0.4 s models
  accepted all 11. All 11 are "aah", so this tests missed detections only,
  not false alarms. Every positive comes from one corpus and every
  negative from another, so these numbers measure separation *within this
  dataset*, not real-world accuracy.

## 2. Project history (from the original notebooks)

The numbers below are copied from the outputs saved in the original Colab
notebooks (`notebooks/original/`). They were not recomputed here, and all use a
random 70/15/15 file-level split.

| Phase | Data | Model | Reported test result |
|---|---|---|---|
| 1 | Coswara only: "vowel-a excellent" (2,105) vs a Coswara negative class (641) | LPC-14 + RF | 81.7 % accuracy (Non-Aah recall 0.25) |
| 1 | same | MFCC-39 + SVM | 72.4 % accuracy |
| 1 | same | LPC + MLP | 78.0 % accuracy |
| 1 | same | log-mel CNN | 77.4 % (validation) |
| 2 | German /a/ (2,778) vs Coswara cough + breathing + misc (2,325) | LPC-14 + RF | 44.3 % (all predicted Non-Aah: scaling bug, section 6) |
| 2 | same | MFCC-39 + SVM | 98.9 % |
| 2 | same | LPC-14 + MLP (V3) | 90.4 % |
| 3 | same | LPC-8 + MLP (V3_8) | 97.1 % |
| 3 | same | wav2vec2-base (frozen) + classifier | 99.7 % |

Phase 1 struggled because Coswara recordings vary a lot in quality and the
classes were imbalanced. Phase 2 therefore used consistent studio recordings
(Saarbruecken /a/) as positives and kept Coswara sounds as negatives. That
choice made the task far easier, and it is also the source of the shortcut
analysed in section 5.

## 3. Data used here

| Source | Class | Files | Speakers / users | Median duration |
|---|---|---|---|---|
| Saarbruecken Voice Database, healthy /a/ at normal, low, high and low-high-low pitch | aah (1) | 2,748 | 687 | 1.1 s |
| Coswara cough (625 heavy, 699 shallow) | not aah (0) | 1,324 | 946 | 4.5 s |
| Miscellaneous YouTube non-speech clips | not aah (0) | 38 | 38 | 10.0 s |

82 files were dropped: 81 silent or empty Coswara cough files and one macOS
resource-fork file. Coswara *breathing* recordings, which were negatives in
the original notebooks, were not available for this run. A second upload of
the German folder (`aah_new_wav_files`) has the same file names, and its first
50 files are byte-identical, so it was treated as a duplicate.

## 4. Methods

**Preprocessing.** Every clip is loaded at 16 kHz mono and peak-normalised, as in
the original notebooks. Two versions of each clip are used: the *whole
recording*, and the *loudest 0.4 s* (the 0.4 s window with the most energy;
0.4 s is just under the shortest German clip, 0.48 s).

**Features.**
- *Whole-clip LPC* (original): `librosa.lpc` (Burg method) applied once to the
  entire clip, giving order + 1 coefficients.
- *Frame-wise LPC* (new): pre-emphasis, 25 ms Hamming frames every 10 ms,
  near-silent frames (RMS < 5 % of max) dropped, autocorrelation-method LPC
  per frame via a vectorised Levinson-Durbin recursion (checked against a
  direct Toeplitz solve, max difference 3e-17), then mean and standard
  deviation over frames (2 × order values).
- *MFCC-39* (original): 13 MFCCs plus deltas and delta-deltas, averaged over
  time.
- *Log-mel* (original CNN input): 64 mel bands × 128 frames, padded or cropped.
- *Recording properties* (control only): duration, mean RMS level in dB, and
  fraction of near-silent frames.

**Classifiers.** Each is a `StandardScaler -> classifier` pipeline:
MLP (64-32, ReLU), SVM (RBF), Random Forest (300 trees), and logistic
regression for the control. The CNN is a PyTorch port of the original Keras
model (Conv32-Pool-Conv64-Pool-Dense128-Dropout0.3), trained for 10 epochs
with Adam and a class-balanced loss.

**Evaluation.**
- *E1, original protocol:* a stratified random 70/15/15 split by file, with
  the test part reported.
- *E2–E7:* stratified 5-fold cross-validation **grouped by speaker**, so
  all four pitch variants of a German speaker, and both coughs of a Coswara
  user, stay in the same fold. The same folds are used for every model. The
  reported numbers are the mean ± SD over folds.

The main metric is balanced accuracy (the mean of recall on "aah" and
specificity on "not aah"), because the classes are 2:1. All seeds are 42.

## 5. Results

### E1 – Original protocol (random split by file)

| Feature | Model | Acc. % | Recall (aah) % | Specificity % | F1 % |
|---|---|---|---|---|---|
| LPC-8 whole clip | MLP | 97.2 | 97.6 | 96.6 | 97.9 |
| LPC-8 whole clip | SVM | 97.2 | 99.3 | 93.2 | 98.0 |
| LPC-8 whole clip | RF | 95.8 | 98.1 | 91.2 | 96.9 |
| LPC-14 whole clip | MLP | 95.9 | 97.3 | 93.2 | 97.0 |
| LPC-14 whole clip | SVM | 86.1 | 92.5 | 73.2 | 89.9 |
| LPC-14 whole clip | RF | 96.1 | 97.1 | 94.1 | 97.1 |
| MFCC-39 | MLP | 99.7 | 99.8 | 99.5 | 99.8 |
| MFCC-39 | SVM | 99.0 | 100.0 | 97.1 | 99.3 |
| MFCC-39 | RF | 99.7 | 99.8 | 99.5 | 99.8 |

The original numbers are reproduced closely: LPC-8 + MLP 97.2 % here vs 97.1 %,
and MFCC + SVM 99.0 % vs 98.9 %. LPC-14 + MLP is higher here (95.9 % vs
90.4 %). The likely reason is that the breathing negatives are missing from
this run. With the scaling bug fixed, the Random Forest is in line with the
other models.

### E2 – Speaker-independent 5-fold CV, whole recordings

| Feature | Model | Bal. acc. % | Recall (aah) % | Specificity % | F1 % |
|---|---|---|---|---|---|
| LPC-8 whole clip | MLP | 97.4 ± 0.6 | 98.4 ± 0.9 | 96.4 ± 1.2 | 98.3 ± 0.5 |
| LPC-8 whole clip | SVM | 95.0 ± 0.4 | 99.6 ± 0.2 | 90.5 ± 0.8 | 97.5 ± 0.1 |
| LPC-8 whole clip | RF | 94.4 ± 0.2 | 98.3 ± 0.5 | 90.5 ± 0.5 | 96.8 ± 0.2 |
| LPC-14 whole clip | MLP | 95.4 ± 1.1 | 98.3 ± 0.8 | 92.6 ± 2.5 | 97.3 ± 0.6 |
| LPC-14 whole clip | SVM | 84.7 ± 3.5 | 95.7 ± 0.9 | 73.7 ± 6.3 | 91.7 ± 1.8 |
| LPC-14 whole clip | RF | 95.3 ± 0.9 | 97.9 ± 0.6 | 92.7 ± 2.1 | 97.1 ± 0.4 |
| LPC-14 frame-wise | MLP | 99.5 ± 0.2 | 99.5 ± 0.3 | 99.6 ± 0.3 | 99.7 ± 0.2 |
| LPC-14 frame-wise | SVM | 99.2 ± 0.4 | 99.7 ± 0.4 | 98.8 ± 0.8 | 99.5 ± 0.2 |
| LPC-14 frame-wise | RF | 98.9 ± 0.3 | 99.3 ± 0.5 | 98.6 ± 0.5 | 99.3 ± 0.2 |
| MFCC-39 | MLP | 99.5 ± 0.4 | 99.7 ± 0.6 | 99.3 ± 0.9 | 99.7 ± 0.3 |
| MFCC-39 | SVM | 99.1 ± 0.6 | 99.9 ± 0.3 | 98.3 ± 1.3 | 99.5 ± 0.2 |
| MFCC-39 | RF | 99.6 ± 0.4 | 99.9 ± 0.3 | 99.3 ± 0.9 | 99.7 ± 0.2 |

Grouping by speaker changes little compared with E1, so per-speaker leakage
was not inflating the original results. Whole-clip LPC's weak point is
**specificity**: it calls 4–26 % of coughs and noise "aah", depending on the
classifier.

![Feature comparison](figures/fig1_feature_comparison.png)

*Figure 1.* Mean balanced accuracy over speaker-grouped 5 folds (bars: ±1 SD
over folds). Left: whole recordings. Right: the loudest 0.4 s of each clip.
Dashed line: a Random Forest given only the clip duration. n = 4,110 clips
from 1,671 speakers or sources.

### E3 – LPC order sweep (MLP, speaker-grouped CV)

| Order | Frame-wise, whole recording | Frame-wise, 0.4 s | Whole-clip, whole recording | Whole-clip, 0.4 s |
|---|---|---|---|---|
| 4 | 99.2 ± 0.5 | 98.7 ± 0.7 | 97.2 ± 0.9 | 95.8 ± 0.8 |
| 8 | 99.3 ± 0.3 | 98.6 ± 0.5 | 97.4 ± 0.6 | 96.3 ± 0.6 |
| 10 | 99.6 ± 0.2 | 98.8 ± 0.3 | 97.2 ± 0.5 | 96.2 ± 0.3 |
| 12 | 99.6 ± 0.2 | 99.0 ± 0.2 | 97.2 ± 0.6 | 94.1 ± 1.5 |
| 14 | 99.5 ± 0.2 | 98.8 ± 0.5 | 95.4 ± 1.1 | 88.6 ± 4.6 |
| 16 | 99.5 ± 0.3 | 99.0 ± 0.4 | 87.9 ± 5.2 | 85.1 ± 3.4 |
| 18 | 99.6 ± 0.2 | 99.1 ± 0.3 | 87.1 ± 6.0 | 81.6 ± 1.3 |
| 20 | 99.6 ± 0.3 | 99.1 ± 0.6 | 84.2 ± 1.5 | 58.8 ± 12.5 |

![LPC order](figures/fig2_lpc_order.png)

*Figure 2.* Balanced accuracy (MLP, speaker-grouped 5-fold CV, ±1 SD) against
LPC order.

A single high-order LPC fit over a whole clip mixes the attack, the steady
part and the silence into one all-pole model. The extra coefficients then
model clip-specific detail rather than the vocal-tract shape, so the
classifier gets worse as the order rises. Frame-wise LPC summarises
short-time spectral envelopes, which is what LPC was designed for, so the
order barely matters. Orders 10–12 are a reasonable default at 16 kHz.

### E4 – Shortcut check: recording properties only

| Features | Model | Bal. acc. % | Recall (aah) % | Specificity % |
|---|---|---|---|---|
| duration only | LogReg | 95.3 ± 1.7 | 99.1 ± 0.5 | 91.5 ± 3.4 |
| duration only | RF | 98.6 ± 0.3 | 98.3 ± 0.4 | 98.9 ± 1.0 |
| duration + loudness + silence fraction | LogReg | 99.1 ± 0.5 | 99.9 ± 0.2 | 98.3 ± 1.1 |
| duration + loudness + silence fraction | RF | 99.3 ± 0.5 | 99.8 ± 0.3 | 98.8 ± 1.0 |

Three numbers that say nothing about *what* the sound is score as well as the
acoustic features. This does not prove the acoustic models use these cues, but
it means a high score on this dataset cannot by itself show that they don't.

![Duration](figures/fig3_duration_shortcut.png)

*Figure 3.* Clip duration by source, one point per clip (black tick: median).

### E5 – Fixed 0.4 s windows (duration cue removed)

| Feature | Model | Bal. acc. % | Recall (aah) % | Specificity % | F1 % |
|---|---|---|---|---|---|
| LPC-8 whole clip | MLP | 96.3 ± 0.6 | 98.4 ± 0.8 | 94.1 ± 1.3 | 97.8 ± 0.4 |
| LPC-8 whole clip | SVM | 93.9 ± 0.4 | 99.4 ± 0.4 | 88.3 ± 0.8 | 96.9 ± 0.2 |
| LPC-8 whole clip | RF | 92.9 ± 0.4 | 98.1 ± 0.7 | 87.7 ± 0.7 | 96.1 ± 0.4 |
| LPC-14 whole clip | MLP | 88.6 ± 4.6 | 96.6 ± 1.4 | 80.5 ± 8.2 | 93.7 ± 2.4 |
| LPC-14 whole clip | SVM | 68.8 ± 13.8 | 90.1 ± 5.0 | 47.4 ± 23.1 | 83.5 ± 7.3 |
| LPC-14 whole clip | RF | 94.2 ± 0.5 | 97.6 ± 0.6 | 90.7 ± 1.6 | 96.5 ± 0.2 |
| LPC-14 frame-wise | MLP | 98.8 ± 0.5 | 99.2 ± 0.3 | 98.5 ± 0.9 | 99.2 ± 0.3 |
| LPC-14 frame-wise | SVM | 98.8 ± 0.3 | 99.3 ± 0.3 | 98.3 ± 0.6 | 99.3 ± 0.2 |
| LPC-14 frame-wise | RF | 98.5 ± 0.3 | 99.1 ± 0.3 | 97.8 ± 0.7 | 99.0 ± 0.2 |
| MFCC-39 | MLP | 99.0 ± 0.2 | 99.7 ± 0.5 | 98.3 ± 0.4 | 99.4 ± 0.2 |
| MFCC-39 | SVM | 99.5 ± 0.3 | 99.7 ± 0.4 | 99.3 ± 0.6 | 99.7 ± 0.2 |
| MFCC-39 | RF | 99.1 ± 0.3 | 99.5 ± 0.4 | 98.8 ± 0.8 | 99.4 ± 0.1 |

With duration removed, frame-wise LPC and MFCC lose less than one point, so
they separate the classes on spectral content. Whole-clip LPC-14 loses up to
16 points.

### E6 – Log-mel CNN (speaker-grouped CV)

| Input | Bal. acc. % | Recall (aah) % | Specificity % | F1 % |
|---|---|---|---|---|
| whole recording | 99.8 ± 0.2 | 99.9 ± 0.2 | 99.7 ± 0.5 | 99.9 ± 0.1 |
| loudest 0.4 s | 99.8 ± 0.1 | 99.9 ± 0.2 | 99.8 ± 0.3 | 99.9 ± 0.1 |

The CNN scores highest, but only by 0.2–1.0 points over the best frame-wise
LPC and MFCC models. Its input is about 8,000 values, against 28 for frame-wise LPC-14.

### E7 – Errors by sub-type (% misclassified, out-of-fold)

| Source | Sub-type | n | LPC-14 frame-wise / MLP / 0.4 s | LPC-8 whole clip / MLP / whole rec. | LPC-8 whole clip / MLP / 0.4 s | MFCC / SVM / whole rec. | MFCC / SVM / 0.4 s |
|---|---|---|---|---|---|---|---|
| Coswara | cough-heavy | 625 | 1.9 | 3.2 | 5.0 | 1.6 | 0.3 |
| Coswara | cough-shallow | 699 | 1.0 | 3.6 | 6.3 | 1.9 | 0.7 |
| German /a/ | high pitch | 687 | 0.9 | 2.0 | 2.5 | 0.1 | 0.3 |
| German /a/ | low pitch | 687 | 0.4 | 1.3 | 0.7 | 0.3 | 0.1 |
| German /a/ | low-high-low | 687 | 1.5 | 1.5 | 2.2 | 0.1 | 0.7 |
| German /a/ | normal pitch | 687 | 0.3 | 1.5 | 1.0 | 0.0 | 0.1 |
| Misc. | – | 38 | 5.3 | 10.5 | 13.2 | 0.0 | 5.3 |

The pitch-gliding (low-high-low) and high-pitch /a/ are the hardest positives
for LPC. The rare miscellaneous clips are the hardest negatives, because only
38 of them were available to learn from.

### E8 – Sanity check on 11 new "aah" recordings (private, not in the repository)

These are 11 sustained-"aah" phone recordings collected separately (48 kHz,
3–9 s long). Each model was trained on all 4,110 clips.

| Feature | Input | Model | Called "aah" |
|---|---|---|---|
| LPC-14 whole clip (original V3) | whole recording | MLP | 11 / 11 |
| LPC-8 whole clip (original V3_8) | whole recording | MLP | 11 / 11 |
| LPC-14 frame-wise | whole recording | MLP | 7 / 11 |
| LPC-14 frame-wise | loudest 0.4 s | MLP | 11 / 11 |
| MFCC-39 | whole recording | SVM | 1 / 11 |
| MFCC-39 | loudest 0.4 s | SVM | 11 / 11 |

Eleven files from one source are too few to estimate accuracy. Even so, the
contrast is the clearest sign in this report that the shortcut matters. The
whole-recording MFCC model scores 99.1 % in cross-validation, yet it rejects
10 of 11 genuine "aah" recordings. E9's interventions point to the silence
around the vowel, not its length, as the cause. The 0.4 s versions of the same
features accept all 11, and so do the original whole-clip LPC models. Because
all 11 files are "aah", this shows only that these models do not miss them;
it says nothing about whether they would reject new non-"aah" sounds.

### E9 – Do explanation methods reveal the shortcut? (`scripts/05_explain.py`)

One speaker-grouped split (3,286 training clips, 824 test clips). The
whole-recording models are explained; the same models on the loudest 0.4 s and
the log-mel CNN are the controls.

**SHAP and permutation importance.** KernelSHAP (25 k-means background points,
300 samples) on 200 test clips. For the MFCC + SVM and MFCC + RF the top SHAP
features are MFCC-0, MFCC-1 and the delta-delta coefficients, whose absolute
Spearman correlation with the clip's silent fraction is 0.55–0.82
(`xai_global_importance.csv`). The attribution points at features that carry
the silence information, but presents them as acoustic features.

![SHAP vs silence](figures/fig4_shap_vs_silence.png)

**Positive control.** With duration added as an explicit 40th feature, SHAP
ranks it 2nd of 40 for the RF (20 % of attribution) and 8th of 40 for the SVM
(6 %) (`xai_positive_control.csv`). SHAP finds the cue when it is an input.
In the real models silence is not an input, so SHAP can only point to the
features that carry it and cannot name silence itself. This is a limit of the
test setup as much as of SHAP.

**Interventions** (`xai_interventions.csv`). Share of clips called "aah" after
changing one property of the audio:

| Clips | Change | MFCC + SVM | MFCC + RF | Frame-wise LPC + MLP | MFCC + SVM, 0.4 s | Log-mel CNN |
|---|---|---|---|---|---|---|
| German /a/ (552; CNN 200) | none | 100.0 | 100.0 | 99.5 | 100.0 | 100.0 |
| German /a/ | + near-silence to 4.5 s | **0.2** | **0.2** | 98.9 | 100.0 | 100.0 |
| German /a/ | vowel looped to 4.5 s | 98.7 | 98.6 | 99.5 | 100.0 | 83.0 |
| Negatives (150) | none | 3.3 | 0.7 | 0.0 | 0.0 | – |
| Negatives | cut to loudest 1.1 s | **95.3** | 18.0 | 0.7 | 0.0 | – |

Silence, not length, drives the whole-recording MFCC models. The cropping
effect is strong for the SVM (95.3 %) but much weaker for the RF (18.0 %), so
the two MFCC models rely on the cue to different degrees. Frame-wise LPC
resists padding because near-silent frames are dropped before averaging. On
its own, silent fraction separates the classes with balanced accuracy 0.988
(median 0.00 for German /a/ against 0.61 for negatives), duration 0.986 and
loudness 0.981 (`xai_single_cues.csv`).

**Own recordings** (counts only; `xai_own_recordings_*.csv`). The
whole-recording MFCC + SVM rejects 10 of the 11 private recordings. Counting
the three features that push each one hardest towards "not aah", SHAP names
mostly delta-delta coefficients (ΔΔMFCC-2 in 8 of 10) and LIME mostly
ΔMFCC-0 (10 of 10) and MFCC-3 (8 of 10). The two methods disagree, and
neither can name silence, which is not an input; both point to coefficients
that read as acoustic. LIME is implemented as a weighted local linear
surrogate in the script.

**Grad-CAM on the log-mel CNN** (`xai_gradcam_summary.csv`). Padding covers
70 % of a German clip's spectrogram on average but receives 10 % of the
Grad-CAM mass (median 6 %), and padding does not change the CNN's decisions.
Looping the vowel to 4.5 s, however, lowers its "aah" calls from 100 % to
83 %, so the CNN may still respond to clip length or to where the audio ends.
Grad-CAM's low weight on padding should not be read as proof that the CNN
ignores recording length.

![Interventions](figures/fig5_interventions.png)
![Grad-CAM](figures/fig6_gradcam.png)

**Limits.** One split; KernelSHAP values are approximations; LIME is
implemented directly, so its numbers may differ from the `lime` package; 10
recordings illustrate the problem rather than measure it; padding is
low-level Gaussian noise (σ = 0.001), not real room silence.

## 6. Bugs found in the original notebooks

1. **Random Forest scaling mismatch** (phase 2, `SpeechV1.ipynb`). `rf.fit` ran
   on raw features. The `StandardScaler` was fitted afterwards and only applied
   to the validation and test sets, so the forest saw differently scaled
   inputs at test time and predicted one class for everything (44 %). Fixed by
   putting the scaler and classifier in one `Pipeline`.
2. **Duplicated cells** in several notebooks (the MLP is defined and fit
   twice). This is harmless, but it makes the notebooks hard to follow.
3. **External-test loops** (`ModelTesting_*.ipynb`). The variable `correct`
   counted "Aah" predictions even on negative folders, and the breathing loop
   processed 30 files but printed "/100". Now replaced by `scripts/04_predict.py`.
4. **Errors swallowed silently.** `try/except: pass` around feature extraction
   dropped files without reporting them. Here every skipped file is listed.
5. **CNN padding** (phase 1, `SpeechV4.ipynb`). Short log-mel spectrograms were
   padded with 0 dB, which after `power_to_db(ref=np.max)` is the loudest value,
   so padding looked like loud sound rather than silence. `features.logmel` pads
   with the minimum. The effect on the phase 1 result was not measured.
6. **External tests included training files** (`ModelTesting_*.ipynb`): the
   "German" test folder was the training folder.
7. **wav2vec save path** (`Wav2vec.ipynb`). The folder and file name were joined
   without a `/`, and the best checkpoint was kept only in `/content`.

Corrected, Colab-ready versions of all phase notebooks are in `notebooks/fixed/`;
`notebooks/README.md` lists every change.

## 7. Limitations

- **Corpus and label are confounded.** Every positive is a studio recording
  from one German corpus, and every negative is a phone or YouTube recording.
  Fixed-length windows remove duration but not microphone, room or codec
  differences. E8 shows the models can still be fooled by recording conditions.
- **The negatives are easy.** There are no other vowels, no running speech,
  no humming and no laughter. In an earlier test of the V3 model, Saarbruecken
  /i/ and /u/ files were often called "aah". The present models were not
  tested on them.
- **No new negatives in the external test.** The 11 external recordings are
  all "aah", so E8 measures missed detections only; false alarms on new
  non-"aah" recordings were not tested.
- **Breathing recordings** (original negatives) were not available, and
  **wav2vec 2.0** could not be re-run because the pretrained weights could not
  be downloaded here.
- Speaker grouping uses file-name IDs. Coswara IDs identify a *submission*,
  so one person who submitted twice would appear as two speakers.

## 8. Recommended next steps

1. Add **same-condition positives and hard negatives**: Coswara's own
   sustained-vowel recordings (positive), and Saarbruecken and Coswara /i/,
   /u/ and counting/speech recordings (negative).
2. Evaluate **cross-corpus**: train on one corpus and test on another.
3. Use **fixed-length windows** (or frame-level features with pooling) in any
   deployed model, and report specificity on hard negatives, not only overall
   accuracy.
4. Re-run the **wav2vec 2.0** embedding model under the same speaker-grouped,
   windowed protocol.

## Reproducibility

`scripts/01_extract_features.py` → `02_run_experiments.py` →
`03_make_figures.py` → `05_explain.py` regenerate every table and figure here.
`results/tables/all_results.csv` holds every row: E1–E6 with fold means,
standard deviations and summed confusion counts. Software used: Python 3.13,
scikit-learn 1.9.1, librosa 1.0.1, PyTorch 2.15.0.
