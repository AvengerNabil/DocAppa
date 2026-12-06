# Dataset Documentation

> **Note:** Raw and processed training datasets are **not** included in this repository. Only small summary metadata (`scin_split_summary.json`, `scin_duplicate_report.csv`, `scin_excluded_images.csv`) and preparation scripts (`ml/`, `notebooks/`) are tracked.

---

## 1. Primary Training Dataset: SCIN (Official Release 1.0.0)

- **Source:** Skin Condition Image Network (SCIN) — Ward et al., *JAMA Network Open* 2024 (SCIN Data Use License; no re-identification).
- **Target Classes (5):** `Acne`, `Eczema`, `Psoriasis`, `Seborrheic Dermatitis`, `Tinea`.
- **Additional OOD Attribution (from `model_config.json`):**
  - `Imagenette-320` (fastai, Apache 2.0 / non-commercial ImageNet terms) — used for far-OOD evaluation/gate.
  - `FUNSD` (EPFL-LTS5, non-commercial research & educational) — used for document/non-skin OOD evaluation.

---

## 2. Data Cleaning & Leak-Free Splitting (`scin_split_summary.json`)

- **Random Seed:** `42`
- **Perceptual Deduplication Thresholds:** `pHash <= 6`, `dHash <= 10`
- **Excluded Records:** `3` total (`2` shared image paths deduplicated, `1` missing)
- **Verified Clean Counts:**
  - `1,218` unique valid readable images
  - `550` connected components (grouped so related images never cross splits)
  - `0` connected components, case IDs, paths, or SHA-256 hashes crossing train/val/test splits

### Images per Class per Split

| Class | Train | Val | Test | Total | Groups (Train / Val / Test) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Acne | 61 | 14 | 14 | 89 | 29 / 7 / 7 |
| Eczema | 579 | 125 | 124 | 828 | 259 / 55 / 54 |
| Psoriasis | 94 | 21 | 20 | 135 | 46 / 10 / 9 |
| Seborrheic Dermatitis | 20 | 6 | 5 | 31 | 10 / 2 / 2 |
| Tinea | 94 | 21 | 20 | 135 | 43 / 9 / 8 |
| **Total** | **848** | **187** | **183** | **1,218** | **387 / 83 / 80** |

- **Class Imbalance Ratio (`max / min`):** `26.71` (`Eczema` vs `Seborrheic Dermatitis`).
- **Data-Limited Classes:** `Seborrheic Dermatitis` (31 total images) and `Tinea` (135 total images).

---

## 3. Privacy & Usage Considerations

- SCIN images are subject to the SCIN Data Use License; users must not attempt patient re-identification or redistribute raw dataset images.
- Raw images, `data/`, `datasets/`, and `checkpoints/` are excluded via `.gitignore`.
