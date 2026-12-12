"""Data loading, cleaning, feature engineering and splitting."""
import re
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler

ROOT = Path(__file__).resolve().parent
RATED_AH = 2.0                       # rated capacity of each cell
EOL_SOH = 83.0                       # project definition of end of useful life
RISK = ["Low", "Medium", "High"]

SENSOR = ["voltage mean", "voltage std", "voltage kurtosis", "voltage skewness", "CC Q",
          "CC charge time", "voltage slope", "voltage entropy", "current mean", "current std",
          "current kurtosis", "current skewness", "CV Q", "CV charge time", "current slope",
          "current entropy"]
ENGINEERED = ["cv_cc_time_ratio", "cv_charge_share"]
NUM = ["cycle"] + SENSOR + ENGINEERED
CAT = ["protocol"]
FEATURES = NUM + CAT
RAW = ["protocol", "cycle"] + SENSOR     # columns needed for a new prediction

NICE = {c: c[0].upper() + c[1:] for c in SENSOR}
NICE.update({"CC Q": "Constant-current charge (Ah)", "CV Q": "Constant-voltage charge (Ah)",
             "CC charge time": "Constant-current time", "CV charge time": "Constant-voltage time",
             "cycle": "Cycle number", "protocol": "Charging protocol", "cv_cc_time_ratio": "CV / CC time ratio",
             "cv_charge_share": "CV share of charge"})

def nice(name):
    name = name.split("__")[-1]
    if name.startswith("protocol_"):
        return "Protocol: " + name[len("protocol_"):]
    return NICE.get(name, name)

def add_features(df):
    df = df.copy()
    df["cv_cc_time_ratio"] = df["CV charge time"] / df["CC charge time"].replace(0, np.nan)
    df["cv_charge_share"] = df["CV Q"] / (df["CV Q"] + df["CC Q"]).replace(0, np.nan)
    return df.replace([np.inf, -np.inf], np.nan)

def risk_label(soh):
    """0 Low (SOH above 90), 1 Medium (85 to 90), 2 High (85 or below)."""
    return np.where(soh > 90, 0, np.where(soh > 85, 1, 2))

def load_data():
    files = sorted((ROOT / "data" / "cells").glob("*.csv"))
    if not files:
        raise FileNotFoundError("No cell files found in data/cells")
    frames = []
    for f in files:
        match = re.match(r"(.+)_battery-(\d+)", f.stem)
        d = pd.read_csv(f)
        d["protocol"] = match.group(1)
        d["cell"] = f"{match.group(1)} #{int(match.group(2)):02d}"
        d["cycle"] = np.arange(1, len(d) + 1)       # row order = cycle order
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df["soh"] = df["capacity"] / RATED_AH * 100
    return add_features(df)

def split_cells(df, seed=7):
    """Hold out about a quarter of the cells in every protocol (no cell is in both sets)."""
    rng = np.random.default_rng(seed)
    test = []
    for _, g in df.groupby("protocol"):
        cells = np.array(sorted(g.cell.unique()))
        test += list(rng.choice(cells, max(2, round(len(cells) * .25)), replace=False))
    mask = df.cell.isin(test)
    return df[~mask].reset_index(drop=True), df[mask].reset_index(drop=True)

class OutlierClipper(TransformerMixin, BaseEstimator):
    """Caps extreme values at limits learned from the training data only."""
    def __init__(self, q=0.005):
        self.q = q
    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.low_ = np.nanquantile(X, self.q, axis=0)
        self.high_ = np.nanquantile(X, 1 - self.q, axis=0)
        self.n_features_in_ = X.shape[1]
        return self
    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.low_, self.high_)
    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)

def preprocessor():
    numeric = Pipeline([("clip", OutlierClipper()), ("impute", SimpleImputer(strategy="median")), ("scale", RobustScaler())])
    return ColumnTransformer([("num", numeric, NUM),
                              ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CAT)])
