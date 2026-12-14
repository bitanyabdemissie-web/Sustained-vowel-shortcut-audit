# Notebooks

## `fixed/`: run these

Corrected versions of the internship notebooks, ready for Google Colab. Each one
starts with a settings cell: set the paths there, then run all cells.

| Notebook | Replaces | What it does |
|---|---|---|
| `00_run_pipeline_colab.ipynb` | – | Runs `scripts/01`–`05` (experiments E1–E9) in Colab and shows the results |
| `phase1_coswara_only_fixed.ipynb` | `phase1_coswara_only/SpeechV1–V4` | Coswara only: LPC-14 + RF, MFCC + SVM, LPC-14 + MLP, log-mel CNN |
| `phase2_german_vs_coswara_fixed.ipynb` | `phase2_german_vs_coswara/SpeechV1–V3` | German /a/ vs Coswara: LPC-14 + RF (bug fixed), MFCC + SVM, LPC-14 + MLP |
| `phase3_lpc8_and_testing_fixed.ipynb` | `SpeechV3_8`, `ModelTesting_V3_8`, `ModelTesting_V3_14` | LPC-8 vs LPC-14 MLP, then tests on folders of recordings |
| `phase3_wav2vec_fixed.ipynb` | `Wav2vec`, `Testing_Wav2Vec` | Frozen wav2vec 2.0 embeddings + small classifier (use a GPU runtime) |

Phases 2 and 3 and the pipeline notebook read the same `data/raw` folders as the
scripts (see `data/README.md`), so you prepare the data once. Phase 1 needs the
Coswara "vowel-a" folders instead.

By default the phase notebooks use the original split by file (`SPLIT = "random"`),
so their numbers can be compared with the originals. Set `SPLIT = "speaker"` for
the fair, speaker-independent version.

### What was fixed

| Bug in the original | Where | Fix |
|---|---|---|
| Random Forest trained on raw features, then evaluated on scaled ones (44.3 %, every clip "Non_Aah") | phase 2 `SpeechV1` | scaler + model in one `Pipeline` |
| Scaler and model saved as two files that must be paired by hand | all phases | one pipeline file per model |
| CNN padded short spectrograms with 0 dB, the *loudest* value after `ref=np.max` | phase 1 `SpeechV4` | pad with the quietest value (`features.logmel`) |
| Test loops counted "Aah" predictions even in cough folders; breathing loop printed "/100" for 30 files | `ModelTesting_*` | report correct answers per folder |
| Test loops included files the model was trained on | `ModelTesting_*` | training files are left out |
| `try/except` dropped unreadable files without saying so | all | every skipped file is listed |
| MLP training cell duplicated | `SpeechV3`, `SpeechV3_8` | removed |
| Model save path `"path" "wav2vec_aah_classifier.pth"` had no `/` between folder and file | `Wav2vec` | `os.path.join` |
| Best wav2vec checkpoint kept in `/content`, lost when the session ends | `Wav2vec` | saved to Drive |
| `Wav2Vec2Processor` also loads a tokenizer, which the base model does not ship (can fail, depending on the `transformers` version) | `Wav2vec` | `Wav2Vec2FeatureExtractor`, the only part needed |
| Hard-coded `"path"` placeholders in every cell | all | one settings cell per notebook |

## `original/`: history

The internship notebooks as they were (outputs stripped, paths replaced by
`"path"`). They are kept to show how the project developed; the numbers they
produced are listed in `results/REPORT.md`, section 2. Don't run them; use `fixed/`.
