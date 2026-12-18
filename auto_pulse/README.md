# Auto Pulse – Car Price Prediction & Dynamic Comparison

An end-to-end ML project that prices new and used cars from Vietnamese listings (bonbanh.com,
~30k ads, prices converted to USD). It has a reproducible training pipeline, a saved model artifact
and a Streamlit app.

## Results (held-out test set, 4,222 listings never seen in training)

| Metric | Original app (as deployed) | Original model | **New model** |
|---|---|---|---|
| Median % error | 17.8% | 4.3% | **3.5%** |
| Mean % error (MAPE) | 20.9% | 7.9% | **6.3%** |
| Predictions within 10% of real price | 32.8% | 79.0% | **84.3%** |
| Within 20% | 53.5% | 92.7% | **94.6%** |
| MAE (USD) | $11,027 | $3,505 | **$3,175** |
| R² (log price) | 0.874 | 0.977 | **0.984** |
| R² (USD) | 0.850 | 0.976 | **0.979** |

5-fold cross-validation on the training set confirms the gain: MAPE **6.7% ± 0.2%** for the new model
vs **8.3% ± 0.2%** for the original, so the result does not depend on one lucky split.

The new 80% price range contains the real price for **81%** of test cars, so the range is well calibrated.

* **Original model** = the notebook's RandomForest, retrained here on the same cleaned train split.
* **Original app (as deployed)** = that same model fed the way the old Streamlit app fed it
  (engine size = model average − 0.5 L, and age computed from `datetime.now()` although the model was
  trained with age relative to 2025). Those two serving bugs alone took the live app from ~8% to ~21% error.

Where the new model is *not* better: cars above $100k (about 5% of listings). The median error there is
4–6%, against 3.6–4.5% for the original RandomForest. See `reports/figures/error_by_price_band.png`.

## What changed

### Data / evaluation
| Problem in the original | Fix |
|---|---|
| 1,883 exact duplicate listings (same car re-posted). With a random split, copies land in both train and test, which inflates the score | Duplicates removed before splitting |
| Mileage values up to 4,294,967,295 km | Values > 1,000,000 km set to missing |
| Reported "MAE" was computed on **all data, training rows included** | Metrics on a held-out test set + 5-fold CV |
| Only R² reported; dominated by a handful of $1M+ supercars | Median % error, MAPE, % within 10/20%, R² on log and raw scale |
| `brand_code` built from target means over the full dataset (leak) | Not used; brand/model handled as categorical features inside the model |

### Model
* **Target = log(price).** Prices span $756 to $1.9M. Training on raw dollars made the model chase the
  supercars; log space optimises relative error, which is what matters for pricing.
* **Trim / version feature** extracted from the listing title
  (`"Ford Ranger Wildtrak 3.2L 4x4 AT 2017"` → `"Wildtrak 3.2L 4x4 AT"`). Trim is a strong price
  signal (about 10% of model gain) that the original ignored, and it also recovers the real model name for
  rare cars the notebook grouped into `other`. Flags for 4x4, turbo, premium and base trims are derived from it.
* **LightGBM + CatBoost blend** (70/30) with native categorical handling, instead of 400+ one-hot columns
  in a RandomForest. Early stopping per CV fold; final tree count = mean best iteration.
* **Mileage features:** log mileage and km per year.
* **Fixed reference year** for age, so predictions no longer drift every January 1st.
* **Price range:** split-conformal interval from out-of-fold residuals (80% coverage).

### Pipeline / engineering
* `src/autopulse/` package: `data` (load + clean) → `features` (one transformer shared by training
  and serving) → `model` (`PriceModel`) → `train` (CV, fit, evaluate, save) → `predict`.
* One artifact (`models/price_model.joblib`) holds the feature code, category levels, both models and
  the interval, so the app cannot drift from training. `models/metadata.json` holds the UI options and
  per-model defaults.
* Config in `config.yaml`, tests in `tests/`, `Makefile`, `Dockerfile`.
* No more Google Drive download at runtime. The model and data are cached (`st.cache_resource` /
  `st.cache_data`) instead of re-downloaded and re-fitted on every click.

### App fixes
* Predict: dependent dropdowns (brand → model → trim). Mileage is hidden for new cars, and any field
  you skip is filled with the typical value for that exact model and trim. The page shows a price range,
  a value-by-year curve and comparable real listings.
* Brand vs Brand: the second brand's "models per type" showed the first brand's data (`plot_1` typo).
* Model vs Model: `st.pyplot()` without a figure (broken in current Streamlit) and violin plots on text
  columns that crashed. Rebuilt as an interactive scatter + summary table.
* Download page: `NameError` when no brand was picked (`grade_filter` undefined), and
  `car_data[...].unique()` called on a DataFrame. Replaced with multi-select filters.
* Charts moved from `plost` (unmaintained, breaks on pandas 3) to Altair.
* New **Model Performance** page.

## Project layout
```
config.yaml               hyper-parameters, paths, split settings
src/autopulse/
  data.py                 load (auto-download) + cleaning + trim extraction
  features.py             CarFeatures transformer (train == serve)
  model.py                PriceModel: LightGBM + CatBoost blend, intervals
  train.py                CV → fit → evaluate vs baseline → save artifacts
  evaluate.py             metrics + reproduction of the original model
  metadata.py             lookup tables for the app
  report.py               evaluation figures
  predict.py              inference API + CLI
app/streamlit_app.py      the app
models/                   price_model.joblib, metadata.json
reports/                  metrics.json, test_predictions.csv, figures/
tests/                    unit + smoke tests
notebooks/                original EDA / cleaning notebook
```

## Quick start
```bash
pip install -r requirements.txt
make app                     # streamlit run app/streamlit_app.py
make train                   # retrain (~10 min on 2 CPU cores, downloads data if missing)
make test
make predict                 # CLI example
docker build -t auto-pulse . && docker run -p 8501:8501 auto-pulse
```
Python API:
```python
from autopulse.predict import predict_price
predict_price({"brand": "Toyota", "grade": "Camry", "year_of_manufacture": 2019,
               "condition": "Used car", "mileage": 45000})
# {'price': 35093.0, 'low': 32215.0, 'high': 38364.0, ...}
```

## Limitations & next steps
* The data is one snapshot (scraped ~2023–24) of one Vietnamese site, in USD at a fixed exchange
  rate. Prices are asking prices, not sale prices. Retrain on fresh listings for current values.
* Luxury cars (>$100k) are where the model is weakest. A separate model or sample weights for that
  segment would help.
* The pipeline starts from the notebook's cleaned `car_data.csv`. Porting the notebook's raw
  text-parsing steps (price strings, engine strings) into `data.py` would make it fully raw-to-model.
* Experiments that did not help: combined brand×model×trim×year keys, and adding a log-target
  RandomForest to the blend (+0.2 pp, but a 20× larger artifact).
