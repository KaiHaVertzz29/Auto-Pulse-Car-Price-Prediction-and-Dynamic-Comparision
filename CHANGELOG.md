# Changelog

All notable changes to Auto Pulse. Format based on [Keep a Changelog](https://keepachangelog.com/).

## [2.0.0] – 2026-12-17

Rebuild into a reproducible ML pipeline with a new model and a rewritten Streamlit app.

### Results (held-out test set, 4,222 listings)
| Metric | 1.x app as deployed | 1.x model | 2.0 model |
|---|---|---|---|
| Median % error | 17.8% | 4.3% | **3.5%** |
| MAPE | 20.9% | 7.9% | **6.3%** |
| Within 10% | 32.8% | 79.0% | **84.3%** |
| Within 20% | 53.5% | 92.7% | **94.6%** |
| MAE (USD) | $11,027 | $3,505 | **$3,175** |
| R² (log) | 0.874 | 0.977 | **0.984** |
| R² (USD) | 0.850 | 0.976 | **0.979** |

5-fold CV MAPE: 6.73% ± 0.22 (new) vs 8.32% ± 0.24 (old). 80% price range coverage on test: 81.2%.

### Added
- `src/autopulse/` package: `data`, `features`, `model`, `train`, `evaluate`, `metadata`, `report`, `predict`.
- `config.yaml` for paths, split settings and hyperparameters.
- `variant` (trim) feature extracted from the listing title, plus `is_4x4`, `is_turbo`,
  `is_premium_trim`, `is_base_trim`, `is_auto_in_name` flags.
- `log_mileage` and `km_per_year` features.
- `PriceModel`: LightGBM (70%) + CatBoost (30%) blend trained on `log(price)`.
- 80% prediction interval via split conformal on out-of-fold residuals.
- 5-fold cross-validation with early stopping per fold.
- Automatic re-measurement of the original RandomForest on the same split (`evaluate.make_baseline`).
- Simulation of the original app's serving path, to quantify train/serve skew.
- Reports: `reports/metrics.json`, `reports/test_predictions.csv`, `reports/feature_importance.csv`,
  figures (predicted vs actual, error by price band, feature importance).
- `models/metadata.json`: UI options plus per-model and per-trim default values.
- CLI: `python -m autopulse.train`, `python -m autopulse.predict`.
- Tests (`tests/test_pipeline.py`), `Makefile`, `Dockerfile`, `.streamlit/config.toml`, README.
- App: **Model Performance** page.
- App: Predict shows price range, value-by-year curve, comparable listings and a rare-model warning.

### Changed
- Target: raw USD → `log(price)` (prices span $756–$1.93M).
- Model: RandomForest on 400+ one-hot columns → gradient boosting with native categoricals.
- `age` is computed from a fixed reference year instead of `datetime.now()`.
- Evaluation: R² only → median APE, MAPE, within-10/20%, MAE, RMSE, R² (log and USD).
- Labels normalised: `gray`→`Grey` (interior), `Take note`→`Other` (exterior), `4WD or AWD`→`AWD`.
- App: navigation is a sidebar radio with six pages.
- App: model and data are loaded locally and cached (`st.cache_resource`, `st.cache_data`).
- App: Predict inputs are brand → model → optional trim, with extra fields pre-filled.
- App: mileage input appears only for used cars.
- App: charts moved from `plost` to Altair; averages shown as medians.
- App: Model vs Model rebuilt (scatter, summary table, median price by year).
- App: Download page uses multi-select filters.

### Fixed
- **Data leakage:** 1,883 duplicate listings removed before the train/test split.
- **Misleading metric:** MAE was computed on the full dataset, training rows included.
- **Target leakage:** `brand_code` was built from price means over the full dataset; removed.
- **Invalid mileage:** 118 values above 1,000,000 km (up to 4,294,967,295) set to missing.
- **Train/serve skew (app):** engine capacity was fed as "model mean − 0.5 L".
- **Train/serve skew (app):** age drifted one year every calendar year.
- App: `df.brand_code.fillna(3)` had no effect (result not assigned).
- App: the Brand vs Brand second column showed the first brand's data (`plot_1` typo).
- App: Model vs Model called `st.pyplot()` without a figure and plotted violins on text columns (crash).
- App: Download page `NameError` (`grade_filter` undefined) and `DataFrame.unique()` error.
- App: encoders and scaler were re-fitted on every page load.
- Unseen brands or models, and missing fields, no longer crash prediction.

### Removed
- Google Drive model download (`gdown`).
- `brand_code`, KMeans price tiers and MinMax scaling from the model features.
- `fuel_per_100km` from the model features (mostly imputed values).
- Unused imports in the app (`calendar.c`, `email.policy.default`, `logging.PlaceHolder`, `re.S`, …).

### Known limitations
- Cars above $100k: median error 4–6% vs 3.6–4.5% for the old RandomForest.
- Single snapshot of one site, asking prices, fixed VND→USD rate.
- The pipeline starts from the notebook's cleaned `car_data.csv`, not the raw scrape.

## [1.0.0] – original
- Notebook: cleaning, EDA, RandomForest / XGBoost / DecisionTree on raw USD with one-hot features.
- Streamlit app: Predict, Compare (Brand, Model, All data), Insights, Download.
