"""Data exploration, data quality checks, PCA and feature selection."""
import json
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.feature_selection import mutual_info_regression
from common import *

OUT = ROOT / "outputs"; OUT.mkdir(exist_ok=True)
df = load_data()
print(df.head()); print(df.describe().T)

low, high = df[NUM].quantile(.25), df[NUM].quantile(.75)
outlier = ((df[NUM] < low - 3 * (high - low)) | (df[NUM] > high + 3 * (high - low))).sum()
quality = {"rows": len(df), "cells": int(df.cell.nunique()), "missing": int(df[SENSOR].isna().sum().sum()),
           "duplicates": int(df.duplicated(SENSOR + ["capacity"]).sum()), "outlier_values": int(outlier.sum())}
print(quality)
(OUT / "data_quality.json").write_text(json.dumps(quality))

def save(name):
    plt.tight_layout(); plt.savefig(OUT / f"{name}.png", dpi=120); plt.close()
plt.figure(figsize=(12, 10)); sns.heatmap(df[NUM + ["soh"]].corr(), cmap="coolwarm", center=0); save("correlation")
plt.figure(figsize=(10, 5)); sns.lineplot(data=df, x="cycle", y="soh", hue="protocol", units="cell", estimator=None, lw=.8); save("soh_fade")
sns.countplot(x=[RISK[i] for i in risk_label(df.soh)], order=RISK); save("class_balance")
plt.figure(figsize=(9, 5)); sns.boxplot(data=df, x="protocol", y="soh"); save("soh_by_protocol")

train, _ = split_cells(df)                      # analysis of training cells only
X = preprocessor().fit_transform(train)
pca = PCA().fit(X)
pd.DataFrame({"component": range(1, len(pca.explained_variance_ratio_) + 1),
              "cumulative_variance": pca.explained_variance_ratio_.cumsum()}).to_csv(OUT / "pca.csv", index=False)
sample = train.sample(4000, random_state=0)
mi = mutual_info_regression(sample[NUM].fillna(sample[NUM].median()), sample.soh, random_state=0)
table = pd.DataFrame({"feature": [nice(c) for c in NUM], "mutual_information": mi})
table.sort_values("mutual_information", ascending=False).to_csv(OUT / "feature_selection.csv", index=False)
print(table.sort_values("mutual_information", ascending=False).to_string(index=False))
print("Exploration results saved in outputs/")
