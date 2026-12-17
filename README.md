# How serious will a road accident be?

Predicts how badly a person is hurt in a road accident in France, from the official accident files (BAAC) of 2021 to
2023.

**Skills shown:** Python, pandas, feature engineering, class imbalance (SMOTE), LightGBM, XGBoost, Optuna, SHAP.

## Results, and an error found afterwards

The report gives an accuracy of 0.738 and an F1 score of 0.737 with LightGBM tuned by Optuna. **These figures do not
measure what we intended.**

In the official files, code 2 means *killed* and code 4 means *slightly injured*. We had read them the other way round.
The "serious" group therefore held the hospitalised and the slightly injured, and people who were killed were counted as
"not serious". The line is now corrected in `03_feature_engineering.py`, but the models have **not been run again**: the
figures and charts of the report still come from the old version.

Lesson kept: check every code against the official documentation before training anything.

## Files

| File | Content |
|---|---|
| `01_data_loading.py` | Joins the four yearly files (accident, place, vehicle, person) |
| `02_eda_analysis.py` | Exploration |
| `03_feature_engineering.py` | New variables and target |
| `04_modeling.py` | First models |
| `05_hyperparameter_tuning.py` | Search with Optuna |
| `06_model_interpretation.py` | Variable importance and SHAP |
| `Rapport_Projet_Accident.pdf` | Full report, in French, written before the correction |

The data is not included: it can be downloaded from data.gouv.fr. The repository name mentions Spark, but the code uses
pandas and scikit-learn.

Team project at CY Tech: Nathan Wohl, Robin Khatib, Alexandru Nitescu.
