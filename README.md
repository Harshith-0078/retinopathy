# retinopathy

A diabetic retinopathy screener: grades retina (fundus) photos from 0 to 4 with a model small enough
to run offline on a phone.

> Research prototype. **Not a medical device**, and not for diagnosing real patients.

## Status

| Step | State |
|---|---|
| Data checks, patient-safe splits, training code | Built, tested on made-up images |
| Baseline trained on APTOS 2019 | Not run yet |
| Main model on EyePACS, fine-tuned on APTOS | Planned |
| Final test on Messidor-2 (never used in training) | Planned |
| 8-bit phone model and Android app | Planned |

## Train

Upload `notebooks/01_baseline.ipynb` to Kaggle and follow the steps at its top. It needs no other file.

## Layout

- `src/drscreen/`: the code (`data` → `audit` → `splits` → `train` → `metrics`)
- `configs/`: settings for each model
- `tools/build_notebook.py`: rebuilds the notebook after any change to `src/` or `configs/`
- `tests/`: run with `pip install -r requirements.txt`, then `pytest`

## Rules this project keeps

- **No leakage.** Both eyes of a patient, and near-copies of an image, always stay in the same split.
  APTOS publishes no patient ids, so there only near-copies can be caught.
- **Honest scores.** Quadratic kappa for the grade; sensitivity and specificity for "refer to a doctor"
  (grade 2+), with 95% ranges. The referral threshold comes from validation data only.
- **Locked test set.** It is scored once, at the end.
- **No data in this repository.** The dataset licences forbid redistribution.
