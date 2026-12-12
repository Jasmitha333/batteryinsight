"""Shared SHAP and LIME helpers used by explain.py and the website."""
import numpy as np
import pandas as pd
import shap
from lime.lime_tabular import LimeTabularExplainer
from common import FEATURES, RISK, nice, risk_label

def shap_values(pipe, rows):
    """Returns SHAP values shaped (rows, features, classes), the model inputs and names."""
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    X = pre.transform(rows[FEATURES])
    values = shap.TreeExplainer(model).shap_values(X)
    if isinstance(values, list):
        values = np.stack(values, axis=2)
    return values, X, [nice(n) for n in pre.get_feature_names_out()]

def lime_explainer(pipe, train):
    pre = pipe.named_steps["pre"]
    labels = risk_label(train.soh)                     # equal numbers per class, like the balanced model
    n = min(1000, np.bincount(labels).min())
    ref = pd.concat([train[labels == k].sample(n, random_state=0) for k in range(3)])
    X = pre.transform(ref[FEATURES])
    names = [nice(n) for n in pre.get_feature_names_out()]
    categorical = [i for i, n in enumerate(names) if n.startswith("Protocol")]
    return LimeTabularExplainer(X, feature_names=names, class_names=RISK, mode="classification",
                                categorical_features=categorical, discretize_continuous=True,
                                random_state=0)

def lime_weights(explainer, pipe, row, label, n=8):
    pre, model = pipe.named_steps["pre"], pipe.named_steps["model"]
    x = pre.transform(row[FEATURES])[0]
    explainer.random_state.seed(0)
    exp = explainer.explain_instance(x, model.predict_proba, labels=[label], num_features=n, num_samples=2000)
    names = explainer.feature_names
    return [(names[i], w) for i, w in exp.as_map()[label]]
