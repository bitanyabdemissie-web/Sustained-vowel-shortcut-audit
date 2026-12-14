#!/usr/bin/env bash
# Run the whole pipeline (scripts 01-05) on a tiny synthetic dataset.
# Checks that the code runs end to end in about 2 minutes; the numbers mean nothing.
#
#     bash tests/smoke_test.sh            # writes to a temporary folder
set -euo pipefail
cd "$(dirname "$0")/.."
T=$(mktemp -d)
echo "working in $T"

python tests/make_synthetic_data.py --out "$T/raw"
python - "$T/raw" <<'EOF'
import sys; sys.path.insert(0, "src")
from aahdetect import data
data.check(sys.argv[1])
EOF
python - "$T/private" <<'EOF'
import sys, os, numpy as np
sys.path.insert(0, "tests")
import make_synthetic_data as m
os.makedirs(sys.argv[1], exist_ok=True)
rng = np.random.default_rng(5)
for i in range(4):  # long "aah" recordings with silence around them
    m.write(f"{sys.argv[1]}/rec{i}.wav",
            np.concatenate([np.zeros(16000), m.vowel(rng, 150, 4), np.zeros(8000)]))
EOF

python scripts/01_extract_features.py --raw "$T/raw" --out "$T/features"
python scripts/02_run_experiments.py --features "$T/features" --out "$T/results" --cnn-epochs 1
python scripts/03_make_figures.py --features "$T/features" --results "$T/results"
python scripts/04_predict.py --features "$T/features" --folder "$T/private" --feature lpc_frame_14 --view win
python scripts/05_explain.py --features "$T/features" --out "$T/results" --private "$T/private" --n-per-class 20

for f in tables/all_results.csv tables/E7_errors_by_subtype.csv tables/xai_interventions.csv \
         figures/fig1_feature_comparison.png figures/fig5_interventions.png; do
    test -s "$T/results/$f" || { echo "MISSING: $f"; exit 1; }
done
echo "smoke test passed ($T)"
