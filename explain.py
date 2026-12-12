"""Global explainability: permutation importance and SHAP, plus one LIME example."""
import joblib, numpy as np, pandas as pd, shap, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.inspection import permutation_importance
from common import *
from xai import shap_values, lime_explainer

OUT = ROOT / "outputs"
bundle = joblib.load(ROOT / "models" / "models.joblib"); pipe = bundle["risk"]
train, test = split_cells(load_data())
sample = test.sample(600, random_state=0)

imp = permutation_importance(pipe, sample[FEATURES], risk_label(sample.soh), n_repeats=5,
                             random_state=0, scoring="f1_macro")
pd.DataFrame({"feature": [nice(f) for f in FEATURES], "importance": imp.importances_mean}
             ).sort_values("importance", ascending=False).to_csv(OUT / "permutation_importance.csv", index=False)

values, X, names = shap_values(pipe, sample.head(300))
pd.DataFrame({"feature": names, **{RISK[k]: np.abs(values[:, :, k]).mean(0) for k in range(3)}}
             ).to_csv(OUT / "shap_global.csv", index=False)
shap.summary_plot(values[:, :, 2], X, feature_names=names, show=False)
plt.tight_layout(); plt.savefig(OUT / "shap_high_risk.png", dpi=120); plt.close()

explainer = lime_explainer(pipe, train)
i = int(pipe.predict_proba(sample[FEATURES])[:, 2].argmax())
Xi = pipe.named_steps["pre"].transform(sample.iloc[[i]][FEATURES])
explainer.explain_instance(Xi[0], pipe.named_steps["model"].predict_proba, labels=[2]
                           ).save_to_file(str(OUT / "lime_example.html"))
print("Explanations saved in outputs/")
