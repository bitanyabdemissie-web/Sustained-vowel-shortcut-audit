# Data

No audio is stored in this repository. Download the public datasets and place
the `.wav` files in the folders below (folder names matter, file names are
used to recover speaker IDs):

```
data/raw/
├── german_a/        positive: sustained /a/, healthy speakers
├── coswara_cough/   negative: coughs (heavy and shallow)
├── coswara_breath/  negative: breathing (optional)
└── misc/            negative: miscellaneous non-speech clips
```

| Folder | Source | Licence | File name pattern -> speaker ID |
|---|---|---|---|
| `german_a` | **Saarbruecken Voice Database** (Pützer & Barry, Saarland University), healthy speakers, vowel /a/ at normal, low, high and low-high-low pitch. Zenodo: https://zenodo.org/records/16874898 (DOI 10.5281/zenodo.16874898). Original files are `.nsp`; convert to 16 kHz mono `.wav`. | CC BY 4.0 | `1839-a_n.wav` -> `1839` |
| `coswara_cough`, `coswara_breath` | **Coswara** crowdsourced respiratory-sound dataset (IISc Bangalore): https://github.com/iiscleap/Coswara-Data | see the Coswara repository | `<userID>_cough-heavy.wav` -> `<userID>` |
| `misc` | short YouTube-sourced non-speech clips (AudioSet-style segments) | per AudioSet / original uploader | `<youtubeID>_<start>-<end>_misc.wav` -> `<youtubeID>` |

Please cite the dataset authors if you use this work.

Files collected privately (e.g. internship recordings) belong in
`data/private/`, which is git-ignored, and are used only by
`scripts/04_predict.py` as an external sanity check.

The notebooks in `notebooks/fixed/` (phases 2 and 3, and the pipeline runner)
read the same `data/raw` folders. The phase 1 notebook instead needs two folders
of Coswara recordings: the "vowel-a excellent" clips and the negative class.

To check the layout and file names before running anything:

```python
import sys; sys.path.insert(0, "src")
from aahdetect import data
data.check("data/raw")      # prints files and speakers per folder, or names the wrong files
```
