import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import SelectFromModel
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, PowerTransformer, StandardScaler
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from features import COUNTS, INPUT_COLUMNS, OTHER, RATIOS, add_ratios

SEED = 42
HERE = Path(__file__).parent
DATA = HERE.parent / "Customer Churn (1).csv"
OUT = HERE / "model"


def make_pipe():
    prep = ColumnTransformer([
        ("skewed", make_pipeline(SimpleImputer(strategy="median"), PowerTransformer()), COUNTS + RATIOS),
        ("other", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), OTHER),
        ("binary", make_pipeline(SimpleImputer(strategy="most_frequent"), OneHotEncoder(drop="if_binary", sparse_output=False)), ["Tariff Plan", "Status"]),
        ("flag", SimpleImputer(strategy="most_frequent"), ["Complains"]),
    ], verbose_feature_names_out=False).set_output(transform="pandas")
    selector = SelectFromModel(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=3, random_state=SEED, n_jobs=1),
        threshold="0.25*mean",
    ).set_output(transform="pandas")
    model = XGBClassifier(n_estimators=78, max_depth=6, learning_rate=0.2, subsample=1.0, colsample_bytree=1.0,
                          eval_metric="aucpr", random_state=SEED, n_jobs=1)
    return make_pipeline(FunctionTransformer(add_ratios), prep, selector, model)


df = pd.read_csv(DATA, encoding="utf-8-sig")
df.columns = [" ".join(c.split()) for c in df.columns]
X_all, y = df.drop(columns="Churn"), df["Churn"]
groups = pd.factorize(X_all.astype(str).agg("|".join, axis=1))[0]
X = X_all[INPUT_COLUMNS]

train_idx, test_idx = next(StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED).split(X_all, y, groups))
X_train, y_train, g_train = X.iloc[train_idx], y.iloc[train_idx], groups[train_idx]
X_test, y_test = X.iloc[test_idx], y.iloc[test_idx]

pipe = make_pipe().fit(X_train, y_train)
test_pr_auc = average_precision_score(y_test, pipe.predict_proba(X_test)[:, 1])

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = cross_val_predict(make_pipe(), X_train, y_train, groups=g_train, cv=cv, method="predict_proba")[:, 1]
decile_edges = np.quantile(oof, np.linspace(0.1, 0.9, 9)).tolist()
oof_decile = np.searchsorted(decile_edges, oof, side="right") + 1
decile_churn_rate = [float(y_train.values[oof_decile == d].mean()) for d in range(1, 11)]

OUT.mkdir(exist_ok=True)
joblib.dump(pipe, OUT / "churn_pipeline.joblib")
meta = {
    "decile_edges": decile_edges,
    "decile_churn_rate": decile_churn_rate,
    "selected_features": list(pipe[-2].get_feature_names_out()),
    "test_pr_auc": round(float(test_pr_auc), 4),
    "input_ranges": {c: [float(X[c].min()), float(X[c].max())] for c in INPUT_COLUMNS},
    "input_medians": {c: float(X_train[c].median()) for c in INPUT_COLUMNS},
}
(OUT / "meta.json").write_text(json.dumps(meta, indent=2))
print("test PR-AUC:", meta["test_pr_auc"])
print("selected features:", len(meta["selected_features"]), meta["selected_features"])
print("decile edges:", np.round(decile_edges, 4))
print("customers per decile:", np.bincount(oof_decile, minlength=11)[1:].tolist())
print("churn rate per decile:", np.round(decile_churn_rate, 3).tolist())
