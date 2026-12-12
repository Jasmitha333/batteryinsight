# BatteryInsight
Explainable EV battery health and failure risk prediction using supervised machine learning.

## First-time setup (Windows, VS Code, Python 3.12)
1. Extract the zip. In VS Code: File > Open Folder > BatteryInsight_XAI (the folder containing app.py).
2. Terminal > New Terminal, then run ONE line at a time:

       py -3.12 -m venv venv
       Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
       venv\Scripts\activate
       python -m pip install -r requirements.txt
       python run_all.py
       python -m streamlit run app.py

   run_all.py trains every model and can take several minutes.

## Every time after that

    Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
    venv\Scripts\activate
    python -m streamlit run app.py

## Files
| File | Purpose |
|---|---|
| data/cells | 55 real cell files (see data/ATTRIBUTION.txt) |
| common.py | loading, feature engineering, preprocessing, split by cell |
| eda.py | exploration, data quality, PCA, feature selection |
| train.py | classifiers, ensembles, SMOTE, tuning, regressors, cycles-left model |
| xai.py, explain.py | SHAP, LIME, permutation importance |
| app.py | website |

## Definitions and limits
- Health (SOH) = capacity / 2.0 Ah. Risk: Low > 90, Medium 85-90, High <= 85. End of life: 83. These are project choices.
- One cell type, laboratory tests. Not validated on real vehicle packs.
- Live monitoring replays recorded cycles.
- PCA and mutual information are analysis; models use all features.
