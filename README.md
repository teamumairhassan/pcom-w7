# npm Vulnerability Prediction: PCOM Student Prediction API

FastAPI service (`/health`, `/predict`) for the PCOM prediction competition, built on the course template
(`pcom-course-setup`). Given the version records of **one npm package** it predicts the number of new
GitHub-reviewed security advisories in the **90 days after the latest version**, split by severity.

## Prediction task

- **Input:** CSV with one row per package version of one package (PCOM record schema, no `purl`, no targets).
- **Output:** one row, five float columns:
  `target_ghsa_low_count_90d`, `target_ghsa_moderate_count_90d`, `target_ghsa_high_count_90d`,
  `target_ghsa_critical_count_90d`, `target_ghsa_unknown_count_90d`.
  The headers are defined once in `features.py` (`TARGETS`); change them there if the revised schema renames them.

## Project structure

| File | Purpose |
|---|---|
| `main.py` | FastAPI server (`/health`, `/predict`); `run_model(df)` calls the trained model. |
| `predictor.py` | Loads `model/model.joblib` (retrains from `data/package_table.csv` if it cannot be loaded) and predicts. |
| `features.py` | Turns the version records of one package into one feature row. |
| `build_table.py` | Builds `data/package_table.csv` (one row per package) from `data/merged_dataset.csv`. |
| `train.py` | Trains the final model on all packages and writes `model/model.joblib`. |
| `cv.py` | 5-fold cross-validation split by complete packages, compared with an always-zero baseline. |
| `merge_datasets.py` | Merges several training CSVs and removes duplicate package versions. |
| `data/merged_dataset.csv` | Training data, one row per package version, 224 columns (PCOM record schema). |
| `data/package_table.csv` | Package-level table used for training (1,614 packages). |
| `Dockerfile`, `requirements.txt`, `pyproject.toml` | Deployment setup from the course template (extra dependencies added). |

## Training data

`data/merged_dataset.csv` combines four collected CSVs with the same schema (32,391 rows). Rows were
de-duplicated on `purl`, keeping the first occurrence, which leaves **31,074 unique package versions of
1,614 packages** (npm only). 112 versions appeared in two files with slightly different issue/PR counts; the
copy from `dataset_clean_vul.csv` was kept. Time-series columns run `_M0` (oldest, 2025-07) to `_M11`
(newest, 2026-06).

## Approach

1. The target is identical for all versions of a package, so the model is trained on **one row per package**
   (1,614 rows), not one per version.
2. Features (`features.py`): values of the latest version, release cadence, size and dependency changes across
   versions, last-3-month totals and trends of downloads / issues / pull requests, and current advisory counts.
3. Model: gradient-boosted trees, depth 4, one model per severity, average of 3 seeds. XGBoost is used if
   installed, otherwise scikit-learn's `GradientBoostingRegressor`. `unknown` is always predicted as 0.0
   because it never occurs in the training data.

## Results (5-fold CV, split by complete packages)

| | RMSE | MAE |
|---|---|---|
| Always predict 0 | 0.775 | 0.092 |
| This model | 0.657 | 0.128 |

The model is about 15% better than zero on RMSE but worse on MAE, because only about 6-9% of packages
get any new advisory. Only 19 (low) and 28 (critical) packages have positives, so the numbers are noisy.
Run `python cv.py` to reproduce.

## Known limitations

- The prediction input has no `purl`, so the "latest version" is the one with the latest `published_at`,
  not strictly the highest semantic version.
- Small sample (1,614 packages, npm only); more packages and more history would help most.
- The final model is trained on all packages, so scores on training packages are not meaningful.

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main.py                       # or: uv sync && uv run main.py
curl http://localhost:8000/health    # {"health":"up"}
```

Retrain: `python build_table.py && python train.py`.

## Deploy on your VM

```bash
docker build -t ml-prediction-api .
docker run -d --name ml-api --restart unless-stopped -p 8000:8000 ml-prediction-api
```

Open port 8000 (`sudo ufw allow 8000/tcp`) and register `http://<your-vm-ip>:8000` in the Compy app.
