# Auto Pulse: how the car price model was improved, step by step

This guide explains what changed in the Auto Pulse project, why each change was made, and how you can
reproduce the reasoning yourself. Read it top to bottom once, then use the sections as a reference.

All numbers come from the actual training run (held-out test set of 4,222 listings unless stated otherwise).

---

## 0. The one-paragraph summary

The original notebook built a reasonable model (RandomForest, about 7.9% average error), but three things
held it back. **First**, the way it was *evaluated* hid problems: duplicate listings leaked between train
and test, and the reported MAE included training rows. **Second**, the *model setup* didn't match the data: it
predicted raw dollars on a heavily skewed price range, ignored the trim/version of the car, and
one-hot encoded 400+ brand/model columns. **Third**, the *app* fed the model different inputs than it was
trained on (a "-0.5 L" engine hack and an age calculation that drifts every year). Fixing evaluation
gave honest numbers. Fixing the setup (log target, trim features, gradient boosting) cut error from 7.9% to
6.3%. Fixing the serving path took the live app from about 21% error to 6.3%.

---

## 1. Where we started

### The original notebook pipeline
1. Load `car_detail_en.csv` (30,652 raw ads scraped from bonbanh.com, a Vietnamese car site).
2. Parse text into numbers: price strings ("1 billion 519 million") → VND → USD at 0.000042,
   mileage "60,000 Km" → 60000, engine "Petrol\t2.0 L" → type + capacity, doors and seats → ints.
3. Fill missing values by lookup (mode of drive type per brand+grade, fuel use per body type, etc.).
4. Group rare brand+grade combos (<0.03% of rows) into `grade = "other"`.
5. Remove price outliers per (name, model, year) with z-score > 2.5.
6. Fill missing engine capacity with a RandomForest.
7. Build features: `age = now - year`, `brand_code` (brand price tier from KMeans + target means),
   one-hot encode everything, MinMax-scale mileage.
8. Train RandomForest, XGBoost and DecisionTree on **raw dollars**. Pick RandomForest.
9. Save the model to Google Drive. The Streamlit app downloads it and rebuilds the encoders at runtime.

The output of steps 1–6 is `car_data.csv` (30,027 rows). **The new pipeline starts from this file.** The
text-parsing work in steps 1–6 was good and is kept.

### What the notebook reported
* RandomForest R² ≈ 0.94 on validation/test, and "MAE 2,246" (computed on the *whole* dataset).
* XGBoost R² 0.96 on test but worse MAE, DecisionTree R² 0.91.

---

## 2. EDA: the checks that found the problems

These are the exact checks to run on `car_data.csv`. Each one led to a change. Do them in this order:
data quality first, then target, then features, then (after a first model) errors.

### Step 1: duplicates (data-leakage check)
```python
feat = ['origin','condition','car_model','mileage','exterior_color','interior_color',
        'num_of_doors','seating_capacity','transmission','drive_type','engine_type',
        'engine_capacity','brand','grade','year_of_manufacture','car_name']
df.duplicated(feat + ['price_dollars']).sum()   # -> 1,874 exact duplicate listings
df.duplicated(feat).sum()                       # -> 5,312 same car, possibly different price
df.ad_id.duplicated().sum(), df.url.duplicated().sum()   # -> 0, 0
```
**What it means:** the same car was posted several times under different ad IDs. If you split randomly,
one copy goes to train and an identical copy goes to test. The model then "predicts" a car it has already
memorised, and the test score is too optimistic.
**Action:** drop exact duplicates *before* splitting (1,883 rows removed, 30,027 → 28,144).

> **Lesson:** always ask "can the same real-world entity appear in both train and test?" Ad IDs being
> unique does not mean the rows are independent.

### Step 2: impossible values
```python
df.mileage.describe()               # max = 4,294,967,295 km
(df.mileage > 1_000_000).sum()      # -> 118 rows
df[df.condition=='Used car'].mileage.eq(0).sum()   # -> 4,262 used cars with 0 km
```
4,294,967,295 is 2³²−1, a classic software overflow value, not a real reading.
**Action:** set mileage > 1,000,000 km to missing (the model handles NaN natively). New cars are forced
to 0 km. Used cars with 0 km are left as-is (the seller didn't fill it in); the model learns what
"0 km used car" means.

### Step 3: target distribution
```python
df.price_dollars.describe()   # min $756, median $26,040, max $1.93M
df.price_dollars.skew()       # strongly right-skewed
np.log(df.price_dollars).hist()   # roughly bell-shaped
```
**What it means:** prices cover more than three orders of magnitude. A $5,000 error on a $15,000 Kia Morning
is a disaster, while the same error on a $400,000 Mercedes is excellent. A model trained on raw dollars
with squared error spends most of its effort on the few expensive cars.
**Action:** train on `log(price)`, then convert back with `exp()`. Errors in log space are *relative*
errors, which is how people judge a price estimate.

> The notebook actually plotted the log histogram (cell 66) and did EDA on `price_log`, but then trained
> on raw dollars anyway. The insight was there; it just wasn't used for modelling.

### Step 4: what is hiding in the car name
```python
df[['car_name','brand','grade']].sample(15)
# "Ford Ranger Wildtrak 3.2L 4x4 AT 2017"   brand=Ford, grade=Ranger
# "Kia Sorento Premium 2.2 AT AWD 2021"     brand=Kia,  grade=Sorento
```
After removing brand, model and year, what remains is the **trim / version**: "Wildtrak 3.2L 4x4 AT",
"Premium 2.2 AT AWD". Within one model, trims differ a lot in price (Ranger XLS vs Wildtrak vs Raptor).
The original model only knew "Ford Ranger", so it predicted the average Ranger for every Ranger.
```python
df.groupby(['brand','grade','variant']).price_dollars.median()  # big spreads within a model
```
**Action:** extract `variant` as a feature (section 4).

Bonus: for the 553 rows the notebook grouped as `grade="other"`, the variant text still contains the real
model name ("Murano SL 3.5 AWD", "AMG GT 53 4Matic"), so information the notebook threw away comes back.

### Step 5: check how the reference columns were built
```python
(df.age + df.year_of_manufacture).value_counts()   # -> 2025 for every row
```
The notebook computed `age = datetime.now().year - year` when it ran in 2025. The app computes the same
formula *at prediction time*. In 2026 every car looks one year older to the model than it was during training;
in 2027 two years, and so on. This is **train/serve skew**.
**Action:** use a fixed reference year (constant `REFERENCE_YEAR`) in one shared feature function used by both training
and the app.

### Step 6: check how the app builds its inputs
Not classic EDA, but just as important: read the serving code and compare it to training.
```python
engine_capcaity = df[df.brand_grade==brand_grade].engine_capacity.mean() - 0.5   # original app
```
The model was trained on real engine sizes; the app feeds it "average minus 0.5 L". Combined with the age
drift, this is why the live app performed far worse than the notebook (section 7).

### Step 7: error analysis after the first model
Once you have predictions on a test set, slice the errors:
```python
t['ape'] = (t.pred - t.y).abs() / t.y
t.groupby(pd.cut(t.y, [0,15e3,30e3,60e3,100e3,200e3,np.inf])).ape.median()
```
This produced `reports/figures/error_by_price_band.png` and showed where the new model wins (all bands
below $100k) and where it loses (above $100k). Always slice errors: a single overall score hides
segments where the model is weak.

---

## 3. Evaluation: making the numbers honest

| Original approach | Problem | New approach |
|---|---|---|
| Random split on data with duplicates | Leakage, so the score is too optimistic | Dedupe first, then 85/15 train/test split |
| `mae(y, forest.predict(X))` on **all** X | Training rows included; RandomForest nearly memorises them | Metrics only on the held-out test set |
| One split only | Score depends on luck | Plus 5-fold cross-validation on the training set (mean ± std) |
| R² only | R² on raw dollars is dominated by a few supercars | Median % error, MAPE, % within 10% / 20%, MAE, R² (log and raw) |
| Original model never re-measured | No fair comparison | Original model retrained on the **same** split and scored the same way |

### Why these metrics
* **Median absolute % error:** "a typical prediction is off by X%". Easy to explain, robust to outliers.
* **MAPE (mean % error):** like the median but sensitive to bad misses.
* **Within 10% / 20%:** the most business-friendly view: "how often is the estimate good enough?"
* **MAE in USD:** intuitive but dominated by expensive cars.
* **R² (log):** goodness of fit on the scale the model optimises. **R² (USD)** is kept for comparison with the notebook.

### Cross-validation results (5 folds, training set)
| Fold | New model MAPE | Original model MAPE |
|---|---|---|
| 0 | 6.60% | 8.16% |
| 1 | 7.08% | 8.60% |
| 2 | 6.87% | 8.61% |
| 3 | 6.49% | 8.07% |
| 4 | 6.59% | 8.15% |
| **Mean ± std** | **6.73% ± 0.22** | **8.32% ± 0.24** |

The new model wins on every fold, by more than six standard deviations, so the improvement is real.

> **Interesting detail:** on R² in raw USD, the original RandomForest is roughly equal to or even
> slightly better than the new model in CV (0.962 vs 0.952), because it optimises squared dollar error and the
> new model optimises relative error. This is a *choice of objective*, not a bug. For a car-pricing app,
> relative error is what users feel.

---

## 4. Feature engineering: what and why

All of this lives in `src/autopulse/features.py` (`CarFeatures`). The **same class** runs in training and
in the app, which removes train/serve skew.

### Kept from the original
`origin, condition, car_model (body type), exterior_color, interior_color, transmission, drive_type,
engine_type, engine_capacity, seating_capacity, mileage, brand + grade`.

### New or changed features
| Feature | How | Why |
|---|---|---|
| `variant` | Listing title minus brand, model, year, "car" | The trim is the biggest missing price driver (about 10% of total model gain) |
| `brand_grade` as a native categorical | String category, handled by LightGBM/CatBoost | Replaces 270+ one-hot columns; trees can group similar models |
| `brand` as a categorical | Native category | Replaces the leaky `brand_code` |
| `year_of_manufacture` + `age` | `age = 2023 − year`, a fixed constant | No drift over time |
| `log_mileage` | `log1p(mileage)` | Depreciation from 0→20k km matters more than 200k→220k km |
| `km_per_year` | `mileage / (age+1)` | High usage for the car's age = lower price |
| `is_4x4` | Regex on the variant: 4x4, AWD, 4Matic, quattro, xDrive… | 4WD trims are pricier |
| `is_turbo` | Regex: turbo, TSI, TFSI, EcoBoost… | Engine upgrade signal |
| `is_premium_trim` | Regex: premium, luxury, limited, AMG, Wildtrak… | Top trims |
| `is_base_trim` | Regex: base, standard, MT, E, deluxe | Entry trims |
| `is_auto_in_name` | Regex: AT, CVT, DCT | Backs up the transmission field |

### Removed
| Feature | Why removed |
|---|---|
| `brand_code` | Built from average prices over the *full* dataset (target leakage) and via KMeans tiers. Native categoricals learn this properly inside each training fold |
| MinMax scaling of mileage | Tree models don't need scaling; the app also re-fitted the scaler at runtime |
| `fuel_per_100km` | 19k of 30k values were imputed by body-type average, so mostly noise |

### Feature importance (LightGBM, share of total gain)
| Feature | % |
|---|---|
| brand_grade | 32.8 |
| brand | 27.2 |
| year_of_manufacture | 17.1 |
| **variant (new)** | **10.1** |
| age | 6.7 |
| engine_capacity | 2.3 |
| drive_type | 1.5 |
| transmission, car_model, mileage, … | < 1 each |

What a car *is* (brand, model, trim) and *how old* it is explain about 94% of the price. Colours barely matter.

### How the trim is extracted
```python
def extract_variant(car_name, brand, grade):
    s = re.sub(r"\b(19|20)\d{2}\b", " ", car_name)       # drop year
    s = re.sub(r"\bcar\b", " ", s, flags=re.I)            # drop "car"
    s = s.replace(brand, " ", 1)                           # drop brand
    if grade != "other":
        s = re.sub(re.escape(grade), " ", s, count=1, flags=re.I)   # drop model
    s = " ".join(s.split())
    return s or "base"
# "Ford Ranger Wildtrak 3.2L 4x4 AT 2017" -> "Wildtrak 3.2L 4x4 AT"
```

### Experiments that did NOT help (also worth learning from)
* **Combined keys** (`brand_grade|variant`, `…|year`) as extra categoricals: slightly *worse*. The trees
  already combine these, and very specific keys overfit.
* **Adding a log-target RandomForest to the blend:** +0.2 pp MAPE but a far larger model file. Not worth it.

---

## 5. Model selection: why LightGBM + CatBoost

### Candidates tried (same train/validation/test split)
| Model | MAPE | Median APE | Within 10% | Notes |
|---|---|---|---|---|
| Original RF, raw $, one-hot | 7.87% | 4.27% | 79.0% | Baseline |
| LightGBM, log target, default-ish (63 leaves, min 10/leaf) | 6.70% | 3.90% | 82.6% | Big jump from log target + trim |
| LightGBM, 127 leaves, min 3/leaf | 6.55% | 3.67% | 83.4% | Chosen LightGBM setting |
| CatBoost, depth 8, lr 0.1 | 7.15% | 4.04% | 81.1% | Weaker alone but makes different errors |
| RandomForest, log target, new features | 6.96% | 3.71% | 81.5% | Good but huge file |
| **LightGBM 0.7 + CatBoost 0.3 (final)** | **6.34%** | **3.55%** | **84.3%** | Best overall |

### Why gradient boosting instead of RandomForest
* **Native categorical handling.** LightGBM and CatBoost split directly on high-cardinality categories
  (240+ models, 1,900+ trims). One-hot encoding gives a RandomForest hundreds of sparse columns, each
  of which rarely gets chosen for a split.
* **Boosting fixes residuals step by step**, so it models fine distinctions (trim, year) better than
  averaging independent deep trees.
* **Early stopping** finds the right number of trees automatically on validation data.
* **Small, fast artifact** (about 9 MB vs hundreds of MB for a big RandomForest).

### Why these two together
* **LightGBM** is fast and very accurate here, but can overfit rare categories.
* **CatBoost** uses *ordered target statistics* for categories, a built-in leak-free target encoding
  that is strong on rare categories. On its own it was weaker, but its errors differ from LightGBM's.
* Averaging two models with different errors reduces variance. The 70/30 weight was chosen on a
  validation split (not the test set).

### Why these hyperparameters
* `min_child_samples=3`, `num_leaves=127`: the data has many small, very specific groups (one trim of
  one model in one year). Small leaves let the model price them; early stopping prevents overfitting.
  Going from 10 → 3 improved MAPE from 6.70% → 6.55%.
* `cat_smooth=1`, `min_data_per_group=3`: less smoothing for categories, for the same reason.
* `learning_rate=0.02` + up to 5,000 trees + early stopping (about 400–700 trees used).
* CatBoost `depth=8, lr=0.1, l2_leaf_reg=1`, early stopped at about 1,000–1,800 iterations.

### Why XGBoost wasn't chosen
In the original notebook XGBoost (raw target, one-hot) had the worst MAE. Its algorithm is similar to
LightGBM's; the gains here come from the log target, native categoricals and the trim feature, which
LightGBM and CatBoost support more conveniently. XGBoost with the same setup would likely land close to LightGBM.

### Price range (prediction interval)
Out-of-fold residuals from cross-validation (`log(actual) − log(predicted)`) give the 10th and 90th percentiles:
−0.0856 and +0.0891. The range shown is `pred × exp(q10) … pred × exp(q90)`, i.e. about −8% / +9%.
This is *split conformal prediction*. On the test set, 81.2% of real prices fall inside the
"80%" range, so it is well calibrated.

---

## 6. The training pipeline

```
python -m autopulse.train
 ├─ load_raw()      read data/car_data.csv (download from GitHub if missing)
 ├─ clean()         normalise labels, fix mileage, extract variant, drop duplicates
 ├─ split           85% train / 15% test (random_state=42)
 ├─ 5-fold CV on train
 │    ├─ fit PriceModel with early stopping on the fold's validation part
 │    ├─ store out-of-fold predictions + best iteration counts
 │    └─ fit the original RF baseline on the same fold (for comparison)
 ├─ final fit on all train data with mean best iterations × 1.1
 ├─ calibrate the price range from out-of-fold residuals
 ├─ evaluate on test: new model, original model, original-app simulation
 └─ save models/price_model.joblib, models/metadata.json, reports/metrics.json,
    reports/test_predictions.csv, reports/figures/*.png
```

### Design principles to learn
1. **One object for inference.** `PriceModel` holds the feature transformer, category levels, both
   models and the interval. The app only calls `model.predict_interval(df)`.
2. **Config, not constants in code.** Hyperparameters, paths and split sizes live in `config.yaml`.
3. **The baseline lives in the pipeline.** Every retrain re-measures the old model on the same split, so
   any claim of improvement is checked automatically.
4. **Artifacts are versionable files**, not a Google Drive link.
5. **Tests** cover the trim parser, the feature output shape, metric maths, sane predictions (new > old,
   low < price < high) and unseen brands not crashing.

---

## 7. Why the deployed app was much worse than the notebook

The pipeline simulates the original app's serving path on the test set:

| Scenario | MAPE | Within 10% |
|---|---|---|
| Original model, correct inputs | 7.9% | 79.0% |
| Only the age drift (1 year, in 2026) | 10.2% | 67.5% |
| Age drift + "engine mean − 0.5 L" (what users actually got) | **20.9%** | **32.8%** |
| New model in the new app | **6.3%** | **84.3%** |

> **Biggest lesson of the project:** a model is only as good as the inputs it receives in production.
> Train/serve skew cost more accuracy than every modelling improvement combined.

Other serving problems in the original app:
* Re-fitted `OneHotEncoder` and `MinMaxScaler` on every page load (slow, and fragile if the data changes).
* `df.brand_code.fillna(3)` without assignment, so it did nothing.
* `brand_code` was a pandas Series, not a number, inside the prediction row.
* Downloaded the model from Google Drive and three CSVs from GitHub on every rerun (no caching).
* Mileage slider allowed 0–1,000,000 km even for new cars.

---

## 8. Streamlit app changes

| Area | Before | After |
|---|---|---|
| Navigation | Selectbox + nested selectbox, intro text overwritten via `st.empty()` | Sidebar radio: Home, Predict, Compare, Insights, Explore & Download, Model Performance |
| Loading | Model from Google Drive via `gdown`; CSVs re-read every interaction | `st.cache_resource` for the model, `st.cache_data` for data; local files |
| Predict inputs | Body type → brand → model; all extras required; mileage for new cars | Brand → model → **trim** (optional); condition; year; mileage only for used cars; extra fields pre-filled from that model/trim's typical values |
| Predict output | One number | Price, 80% range, value-by-year curve with band, real comparable listings, warning for rare models |
| Brand vs Brand | 2nd column showed 1st brand's "models per type" (`plot_1` bug) | Fixed; median-based charts |
| Model vs Model | `st.pyplot()` without a figure (crashes on current Streamlit); violin plots on text columns | Interactive price-vs-year scatter, summary table, median price by year |
| Whole dataset | Seaborn plots, single-column choices | Altair histogram + box plots by group, log-scale toggle |
| Download | `NameError` when no brand selected; `DataFrame.unique()` error | Multi-select filters, safe column selection, CSV download |
| Charts | `plost` (unmaintained, breaks with pandas 3) | Altair (ships with Streamlit) |
| New page | none | Model Performance: metrics table vs old model and old app, error charts, feature importance |
| Averages | Mean prices | Median prices (robust to $1M+ outliers) |

---

## 9. How to practise this yourself

1. Run `make train` and read `reports/train_log.txt` and `reports/metrics.json`.
2. Open `reports/test_predictions.csv`. Find the 20 worst predictions and ask what they have in common.
3. Remove `variant` from `CATEGORICAL` in `features.py`, retrain, and see how much MAPE rises.
4. Set `blend_weights: [1.0, 0.0]` (LightGBM only), retrain, and compare.
5. Try `min_child_samples: 20` and see the trade-off.
6. Try a separate model for cars > $100k, the current weak spot.
7. Port the notebook's raw-text parsing (price strings, engine strings) into `data.py` so the pipeline
   goes from the raw scrape to the model.

### Key concepts to look up
Data leakage · train/serve skew · log-transforming a skewed target · MAPE vs RMSE · native categorical
handling in LightGBM · CatBoost ordered target statistics · early stopping · model blending/ensembling ·
cross-validation · split conformal prediction intervals · `st.cache_data` vs `st.cache_resource`.
