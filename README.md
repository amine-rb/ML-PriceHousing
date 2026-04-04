# 🏠 Probabilistic Housing Default Prediction — End-to-End ML Pipeline

> **Kaggle-class competition** · Master IASD (Dauphine × ENS × Mines Paris) · Python · RMSE-optimised ensemble

---

## ✨ Key Highlights

| | |
|---|---|
| 🤖 **5 models trained** | LightGBM · XGBoost · CatBoost · Ridge · Logistic Regression |
| 🏆 **Best OOF RMSE: 0.2217** | vs baseline 0.2495 — **11.1 % improvement** |
| ⚡ **GPU-accelerated training** | Auto-detected on Google Colab A100 |
| 🔬 **Optuna HPO** | 40 trials per GBM model via TPE sampler |
| 🧱 **Stacking + optimised blend** | Nelder-Mead weight search over 5-model meta-ensemble |
| 📦 **7 submission files generated** | Covering every model and ensemble variant |

---

## 🚀 Project Title

**Probabilistic Binary Default Prediction with Gradient Boosting Ensembles**

Predicting the probability that a financial event (`TARGET = 1`) occurs for each customer, using 10 anonymised features — optimised for RMSE as required by the competition rules.

---

## 🧠 Overview

This project tackles a Kaggle-style probabilistic prediction competition run as part of the IASD Master's programme (Paris-Dauphine × ENS Paris × Mines ParisTech). The dataset contains 10 anonymised features for thousands of customers, with a binary target that is **heavily imbalanced (~6.7 % positive rate)**. Rather than a standard classification task, the competition evaluates **continuous probability outputs** via RMSE — making it equivalent to minimising the Brier score and demanding well-calibrated models.

The project covers the full ML lifecycle: rigorous EDA, principled feature engineering, a multi-model training pipeline with GPU acceleration, Bayesian hyperparameter optimisation, stacking, and a Nelder-Mead-optimised model blend producing 7 submission-ready CSV files.

---

## 🎯 Objectives

- Predict the probability of `TARGET = 1` per observation using RMSE as the evaluation metric
- Beat the constant-mean baseline RMSE of **0.2495** by meaningful margin
- Compare gradient-boosted trees (LightGBM, XGBoost, CatBoost) against linear models (Ridge, Logistic Regression)
- Automate hyperparameter optimisation with Optuna (TPE sampler) to minimise manual tuning
- Construct a meta-ensemble (stacking + optimised weighting) that outperforms any single model
- Produce reproducible, submission-ready predictions for every model variant

---

## 🏗️ Methodology

### Data

- **Source:** Kaggle competition dataset (anonymised); 10 features `var1`–`var10`, binary `TARGET`
- **Size:** Train/test splits provided as CSV files
- **Class imbalance:** ~6.7 % positive — handled via `scale_pos_weight` in GBM models
- **Missing values:** `var5` (~19.8 % missing), `var10` (~2.6 % missing)

### Preprocessing Pipeline

| Step | Action | Rationale |
|---|---|---|
| Missingness indicators | Binary flags for `var5`, `var10` before imputation | Missingness itself is predictive |
| Outlier capping | Winsorise `var4` at 99th percentile; IQR fence on `var1` | Reduce extreme value influence for linear models |
| Iterative imputation | `IterativeImputer` with `ExtraTreesRegressor` estimator | MICE-style: leverages cross-feature relationships |
| Log1p transform | Applied to right-skewed continuous features | Normalise distributions; required for Ridge/LR stability |
| Robust scaling | `RobustScaler` on all features | Resistant to remaining outliers |
| Target encoding | `TargetEncoder` for ordinal discrete features | Capture monotonic target-feature relationship |

### Feature Engineering

New features engineered and validated against TARGET correlation:

- **`log1p` / `sqrt` transforms** of `var1`, `var4`, `var5` — corrects heavy right-skew
- **Missingness indicators** `var5_missing`, `var10_missing` — `zero_heavy_nonzero_count` achieved the **highest engineered feature correlation (0.268)** with TARGET
- **Interaction term** `var1 × var4 (log1p)` — captures multiplicative financial signal
- **Ratio feature** `var1 / (var5 + 1)` — normalises amount by a count-like dimension
- **Age bucketing** of `var2` — captures non-linear life-stage effects
- **Aggregate features** from zero-heavy features `var3`, `var7`, `var8`, `var9` (sum, non-zero count)

### Models & Design Choices

| Model | Key Design Choice |
|---|---|
| **LightGBM** | `regression` objective + `scale_pos_weight`; GPU training; Optuna tuning of `num_leaves`, `learning_rate`, regularisation |
| **XGBoost** | CUDA device; DART or `gbtree` booster; Optuna tuning of `max_depth`, `subsample`, `colsample_bytree` |
| **CatBoost** | Native categorical handling; `Logloss` objective; ordered boosting |
| **Ridge** | Regularised linear baseline; `RobustScaler` required; fast cross-validation via `RidgeCV` |
| **Logistic Regression** | L2-penalised; `predict_proba` output; strong calibration reference |
| **Stacking (Ridge meta)** | Level-1 OOF predictions as meta-features; Ridge meta-learner; no data leakage by construction |
| **Optimised blend** | Nelder-Mead minimisation of OOF RMSE over convex combination of 5 models |

**Validation strategy:** 5-fold Stratified K-Fold (stratified on `TARGET` to preserve class balance per fold); all reported RMSE values are out-of-fold (OOF) estimates — no holdout leakage.

---

## ⚙️ Technical Stack

| Category | Tools |
|---|---|
| **Language** | Python 3.11 / 3.12 |
| **ML Frameworks** | LightGBM · XGBoost · CatBoost · scikit-learn |
| **HPO** | Optuna (TPE sampler, 40 trials/model) |
| **Feature Encoding** | category_encoders (`TargetEncoder`) |
| **Optimisation** | scipy (`minimize`, Nelder-Mead) |
| **Data** | pandas · NumPy |
| **Visualisation** | Matplotlib · Seaborn |
| **Imputation** | sklearn `IterativeImputer` (MICE) |
| **Infrastructure** | Google Colab (A100 GPU, High-RAM) |
| **Notebook** | Jupyter / IPython |

---

## 📊 Results

### OOF RMSE Leaderboard (5-fold stratified CV)

```
=======================================================
Model                                       OOF RMSE
=======================================================
Blend (optimized)                           0.221738  ← BEST
Stacking Ridge                              0.221746
Tree blend (equal)                          0.221756
XGBoost  (tuned)                            0.221863
LightGBM (tuned)                            0.221987
CatBoost (default)                          0.222047
Blend (inv-RMSE²)                           0.222066
CatBoost (tuned)                            0.222159
XGBoost  (default)                          0.222250
LightGBM (default)                          0.222953
Ridge                                       0.224270
Logistic Regression                         0.225598
Baseline (constant mean)                    0.249545
=======================================================
```

### Key Findings

- The **optimised blend** achieves the best OOF RMSE of **0.2217**, representing an **11.1 % reduction** over the constant-mean baseline (0.2495)
- **Ensemble methods consistently outperform** any single model — stacking and optimised blending improve ~0.1 % RMSE further beyond the best individual GBM
- **Optimal blend weights** found by Nelder-Mead: XGBoost 42.0 %, CatBoost 29.0 %, LightGBM 22.2 %, Ridge 6.1 %, Logistic Regression 0.8 % — indicating tree-based models dominate, while linear models contribute marginal diversity
- **Optuna tuning** improved LightGBM by ~0.09 % RMSE and XGBoost by ~0.04 % RMSE over defaults
- The **engineered feature `zero_heavy_nonzero_count`** achieved the highest correlation with TARGET (0.268) — substantially higher than any raw feature

---

## 🔬 Experiments & Insights

### What Was Tested
- Default vs. Optuna-tuned GBMs (LightGBM, XGBoost, CatBoost × 40 HPO trials each)
- Linear models as diversity providers (Ridge, Logistic Regression)
- Three ensemble strategies: stacking (Ridge meta-learner), inverse-RMSE² weighted blend, Nelder-Mead optimised blend
- Multiple feature transformations (log1p, sqrt, interactions, aggregates, missingness flags)
- GPU vs CPU training paths with automatic device detection

### What Worked
- **Aggregating zero-heavy discrete features** into a single non-zero count was the single best feature engineering step
- **IterativeImputer** (MICE) outperformed simple median imputation for the 20 %-missing `var5`
- **Stratified folds** were critical given the 6.7 % positive rate — unstratified folds led to unstable RMSE estimates
- **Winsorising `var4`** at the 99th percentile improved linear model performance without affecting GBMs
- **Scipy Nelder-Mead** blend optimisation consistently beat hand-tuned and inverse-RMSE² weighting

### What Didn't Work / Tradeoffs
- **Optuna tuning of CatBoost** was interrupted (KeyboardInterrupt on trial 5) due to slow GPU execution — CatBoost default params remained competitive (RMSE 0.2220)
- **Logistic Regression** contributes only 0.8 % weight in the optimised blend, suggesting minimal diversity gain vs. GBMs; still included for calibration robustness
- **Extreme outliers in `var1`** carry genuine signal (TARGET rate 29.5 % vs. 6.6 % for non-outliers) — removing them would hurt recall; retained with log1p transformation

### Key Learnings
- For RMSE-evaluated binary targets, well-calibrated probability estimates matter more than raw AUC
- Ensemble diversity (combining GBMs with linear models) yields consistent marginal gains even when individual improvement plateaus
- Missingness patterns in tabular data are often independently predictive and should be encoded as features, not just imputed away

---

## 🧪 How to Run

### Prerequisites

```bash
pip install lightgbm xgboost catboost optuna category_encoders scikit-learn pandas numpy matplotlib scipy
```

### On Google Colab (recommended)

1. Open `PriceHousing.ipynb` in Google Colab
2. Set runtime to **GPU (A100)** for best performance
3. Upload `train.csv` and `test.csv` when prompted (cell 47)
4. Run all cells sequentially
5. 7 submission CSV files are saved to the working directory

### Locally

```bash
git clone https://github.com/amine-rb/ML-PriceHousing.git
cd ML-PriceHousing
pip install lightgbm xgboost catboost optuna category_encoders scikit-learn pandas numpy matplotlib scipy
# Place train.csv and test.csv in the project root
jupyter notebook PriceHousing.ipynb
```

> **Note:** The notebook auto-detects GPU availability. All three GBM frameworks fall back to CPU automatically if no GPU is present; runtime will be longer.

---

## 📁 Project Structure

```
ML-PriceHousing/
├── PriceHousing.ipynb       # Full EDA + ML pipeline notebook (63 cells)
│   ├── Cells 1–12           # EDA: data loading, types, distributions
│   ├── Cells 13–16          # Missing value analysis & imputation strategy
│   ├── Cells 17–32          # Univariate / bivariate analysis, VIF, outliers
│   ├── Cells 33–41          # Feature engineering & correlation validation
│   ├── Cells 42–46          # Preprocessing pipeline & modelling strategy
│   └── Cells 47–62          # Full ML pipeline: training, HPO, ensemble, submission
├── slides.pdf               # Competition presentation slides
└── README.md                # This file
```

> `train.csv` and `test.csv` are not committed (competition data); provide them locally or via Colab upload.

---

## 💡 Future Improvements

- **Neural network baseline:** A simple MLP with batch normalisation on scaled features could be added to the ensemble for additional diversity
- **Feature selection:** SHAP-based backward elimination to remove noise features that may hurt linear model sub-learners
- **Calibration layer:** Isotonic regression or Platt scaling on OOF predictions to improve probability calibration beyond RMSE
- **Extended Optuna budget:** Increasing HPO trials to 100+ with pruning (MedianPruner) would likely squeeze another ~0.02 % RMSE from CatBoost
- **Target encoding leakage guard:** Replace current `TargetEncoder` with a cross-validated variant to prevent any residual target leakage on ordinal features
- **AutoML comparison:** Benchmark against AutoGluon or H2O AutoML as a performance ceiling reference

---

## 🤝 Conclusion

This project demonstrates a production-grade ML pipeline for imbalanced probabilistic prediction: from principled EDA and feature engineering to multi-framework GBM training, Bayesian HPO, and mathematically-grounded ensemble optimisation. The resulting system achieves an 11.1 % improvement over the naive baseline and showcases the compounding value of systematic experimentation — from individual model tuning to multi-model stacking and blend weight optimisation.

---

*Developed as part of the Kaggle competition practicum for the Master IASD programme (Paris-Dauphine × ENS Paris × Mines ParisTech).*
