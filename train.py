"""Trains and compares classifiers, ensembles, tuning methods and regressors."""
import json, time
import joblib, numpy as np, pandas as pd, optuna
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import randint
from sklearn.ensemble import (GradientBoostingClassifier, RandomForestClassifier,
                              RandomForestRegressor, StackingClassifier)
from sklearn.linear_model import (Lasso, LinearRegression, LogisticRegression, Perceptron,
                                  RANSACRegressor, Ridge)
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, GroupKFold, RandomizedSearchCV, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVC, SVR
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from common import *

optuna.logging.set_verbosity(optuna.logging.WARNING)
OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
(ROOT / "models").mkdir(exist_ok=True)
train, test = split_cells(load_data())
Xtr, Xte, groups = train[FEATURES], test[FEATURES], train.cell
ytr, yte = risk_label(train.soh), risk_label(test.soh)
cv = GroupKFold(3)
print(f"Training cells: {train.cell.nunique()}  Test cells: {test.cell.nunique()}")

def classifier(model):                     # SMOTE only ever sees training folds
    return ImbPipeline([("pre", preprocessor()), ("smote", SMOTE(random_state=0)), ("model", model)])

def forest(**kw):
    return RandomForestClassifier(n_estimators=100, random_state=0, n_jobs=-1, **kw)

# ---------- 1. Classification and ensembles ----------
models = {
    "Perceptron": Perceptron(), "Logistic Regression": LogisticRegression(max_iter=5000),
    "k-Nearest Neighbors": KNeighborsClassifier(15),
    "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=0),
    "SVM": SVC(), "Naive Bayes": GaussianNB(),
    "Random Forest (bagging)": forest(min_samples_leaf=3),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=80, random_state=0),
    "Stacking": StackingClassifier([("rf", forest(min_samples_leaf=3)),
                                    ("knn", KNeighborsClassifier(15))],
                                   LogisticRegression(max_iter=5000), cv=3),
}
rows = []
for name, model in models.items():
    start = time.time(); pipe = classifier(model)
    cv_f1 = cross_val_score(pipe, Xtr, ytr, groups=groups, cv=cv, scoring="f1_macro").mean()
    pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
    scores = pipe.predict_proba(Xte) if hasattr(pipe, "predict_proba") else pipe.decision_function(Xte)
    if hasattr(pipe, "predict_proba"):
        auc = roc_auc_score(yte, scores, multi_class="ovr")
    else:                                   # one-vs-rest AUC from decision scores
        auc = np.mean([roc_auc_score(yte == k, scores[:, k]) for k in range(3)])
    rows.append(dict(model=name, cv_f1=cv_f1, accuracy=accuracy_score(yte, pred),
                     precision=precision_score(yte, pred, average="macro"),
                     recall=recall_score(yte, pred, average="macro"),
                     f1=f1_score(yte, pred, average="macro"), roc_auc=auc))
    print(f"{name:26s} cv_f1={cv_f1:.3f}  test_f1={rows[-1]['f1']:.3f}  ({time.time()-start:.0f}s)", flush=True)
pd.DataFrame(rows).round(4).to_csv(OUT / "classification_results.csv", index=False)

# ---------- 2. Hyperparameter tuning of the deployed Random Forest ----------
kw = dict(cv=cv, scoring="f1_macro")
grid = GridSearchCV(classifier(forest()), {"model__max_depth": [8, 14], "model__min_samples_leaf": [3, 10]}, **kw)
grid.fit(Xtr, ytr, groups=groups)
rand = RandomizedSearchCV(classifier(forest()), {"model__max_depth": randint(5, 18),
                          "model__min_samples_leaf": randint(2, 25)}, n_iter=6, random_state=0, **kw)
rand.fit(Xtr, ytr, groups=groups)

def objective(trial):
    pipe = classifier(forest(max_depth=trial.suggest_int("max_depth", 5, 18),
                             min_samples_leaf=trial.suggest_int("min_samples_leaf", 2, 25)))
    return cross_val_score(pipe, Xtr, ytr, groups=groups, **kw).mean()
study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=0))
study.optimize(objective, n_trials=8)
tuning = [("Grid search", grid.best_score_, {k.split("__")[1]: v for k, v in grid.best_params_.items()}),
          ("Random search", rand.best_score_, {k.split("__")[1]: int(v) for k, v in rand.best_params_.items()}),
          ("Bayesian optimisation", study.best_value, study.best_params)]
pd.DataFrame([dict(method=m, cv_f1=round(s, 4), best_settings=str(p)) for m, s, p in tuning]).to_csv(OUT / "tuning_results.csv", index=False)
method, score, params = max(tuning, key=lambda t: t[1])      # chosen by cross validation
risk_model = classifier(forest(**params)).fit(Xtr, ytr)
print(f"Deployed risk model: Random Forest tuned by {method} {params}")

# ---------- 3. Regression: State of Health ----------
def regressor(model, poly=False):
    steps = [("pre", preprocessor())] + ([("poly", PolynomialFeatures(2))] if poly else [])
    return Pipeline(steps + [("model", model)])

def rf_reg():
    return RandomForestRegressor(n_estimators=100, min_samples_leaf=3, max_features=.5, random_state=0, n_jobs=-1)
regs = {"Linear": regressor(LinearRegression()), "RANSAC": regressor(RANSACRegressor(random_state=0)),
        "Polynomial": regressor(Ridge(alpha=10), True), "Ridge": regressor(Ridge()),
        "Lasso": regressor(Lasso(alpha=.01, max_iter=50000)), "SVR": regressor(SVR(C=10)),
        "Decision Tree": regressor(DecisionTreeRegressor(max_depth=10, random_state=0)),
        "Random Forest": regressor(rf_reg())}
rows, cv_rmse = [], {}
for name, pipe in regs.items():
    cv_rmse[name] = -cross_val_score(pipe, Xtr, train.soh, groups=groups, cv=cv, scoring="neg_root_mean_squared_error").mean()
    pred = pipe.fit(Xtr, train.soh).predict(Xte)
    rows.append(dict(model=name, cv_rmse=cv_rmse[name], mae=mean_absolute_error(test.soh, pred),
                     rmse=mean_squared_error(test.soh, pred) ** .5, r2=r2_score(test.soh, pred)))
    print(f"{name:26s} cv_rmse={cv_rmse[name]:.3f}  test_rmse={rows[-1]['rmse']:.3f}", flush=True)
pd.DataFrame(rows).round(4).to_csv(OUT / "regression_results.csv", index=False)
best = min(cv_rmse, key=cv_rmse.get)
soh_model = regs[best]

# ---------- 4. Cycles left until end of useful life ----------
def add_left(d):
    end = d[d.soh <= EOL_SOH].groupby("cell").cycle.min()
    d = d[d.cell.isin(end.index)].copy()
    d["left"] = (d.cell.map(end) - d.cycle).clip(lower=0)
    return d
ltr, lte = add_left(train), add_left(test)
life_model = regressor(rf_reg()).fit(ltr[FEATURES], ltr.left)
pred = life_model.predict(lte[FEATURES])
life = {"mae": mean_absolute_error(lte.left, pred), "r2": r2_score(lte.left, pred),
        "test_cells": int(lte.cell.nunique())}
print("Cycles-left model:", life)

# Keep file names portable and models compact
joblib.dump({"risk": risk_model, "soh": soh_model, "life": life_model, "soh_name": best,
             "tuned_by": method, "life_metrics": life,
             "test_cells": sorted(test.cell.unique())}, ROOT / "models" / "models.joblib", compress=3)
print(f"Saved models/models.joblib (health model: {best})")
