"""Machine-learning engine: problem detection, feature selection, CV, model zoo, tuning, SHAP, forecasting."""
from __future__ import annotations

import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor, IsolationForest, RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import mutual_info_classif, mutual_info_regression
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error, mean_squared_error, precision_score, r2_score, recall_score,
                             roc_auc_score, silhouette_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from xgboost import XGBClassifier, XGBRegressor

from ..core.config import get_settings
from ..core.errors import AppError, NotFound
from .profiling import _py, semantic_type

warnings.filterwarnings("ignore")

CLASSIFIERS = {
    "logistic_regression": lambda: LogisticRegression(max_iter=1000, C=1.0),
    "decision_tree": lambda: DecisionTreeClassifier(max_depth=6, min_samples_leaf=5, random_state=0),
    "random_forest": lambda: RandomForestClassifier(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "gradient_boosting": lambda: GradientBoostingClassifier(random_state=0),
    "xgboost": lambda: XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9, eval_metric="logloss", n_jobs=2, random_state=0),
}
REGRESSORS = {
    "ridge_regression": lambda: Ridge(alpha=1.0),
    "decision_tree": lambda: DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=0),
    "random_forest": lambda: RandomForestRegressor(n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=0),
    "gradient_boosting": lambda: GradientBoostingRegressor(random_state=0),
    "xgboost": lambda: XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.1, subsample=0.9, n_jobs=2, random_state=0),
}
GRIDS = {
    "logistic_regression": {"model__C": [0.01, 0.1, 1, 10, 100]},
    "ridge_regression": {"model__alpha": [0.01, 0.1, 1, 10, 100]},
    "decision_tree": {"model__max_depth": [3, 4, 6, 8, 12], "model__min_samples_leaf": [1, 5, 10, 20]},
    "random_forest": {"model__n_estimators": [100, 200, 300], "model__max_depth": [None, 6, 10], "model__min_samples_leaf": [1, 2, 5]},
    "gradient_boosting": {"model__n_estimators": [100, 200], "model__learning_rate": [0.03, 0.1, 0.2], "model__max_depth": [2, 3, 4]},
    "xgboost": {"model__n_estimators": [100, 200, 300], "model__max_depth": [3, 4, 6], "model__learning_rate": [0.03, 0.1, 0.2]},
}


def detect_problem(df: pd.DataFrame, target: str | None) -> dict:
    if not target:
        return {"task": "clustering", "reason": "No target column was given, so this is unsupervised."}
    if target not in df.columns:
        raise AppError(f"Target '{target}' not found", code="unknown_column")
    s = df[target].dropna()
    t = semantic_type(df[target])
    if t in ("binary", "boolean") or s.nunique() == 2:
        return {"task": "classification", "subtype": "binary", "reason": "Target has two distinct values."}
    if not pd.api.types.is_numeric_dtype(s) or (s.nunique() <= 10 and (s % 1 == 0).all() if pd.api.types.is_numeric_dtype(s) else True):
        return {"task": "classification", "subtype": "multiclass", "reason": f"Target has {s.nunique()} distinct classes."}
    return {"task": "regression", "reason": "Target is continuous numeric."}


def select_features(df: pd.DataFrame, target: str, task: str, requested: list[str] | None = None, k: int = 25) -> tuple[list[str], dict]:
    if requested:
        miss = [c for c in requested if c not in df.columns]
        if miss:
            raise AppError(f"Unknown feature columns: {miss}", code="unknown_column")
        return [c for c in requested if c != target], {"method": "user_specified"}
    cand, dropped = [], {}
    for c in df.columns:
        if c == target:
            continue
        t = semantic_type(df[c])
        if t in ("id", "text"):
            dropped[c] = f"{t}-like column"
        elif df[c].isna().mean() > 0.6:
            dropped[c] = "more than 60% missing"
        elif df[c].nunique() <= 1:
            dropped[c] = "constant"
        elif pd.api.types.is_datetime64_any_dtype(df[c]):
            dropped[c] = "raw datetime (use datetime_features)"
        else:
            cand.append(c)
    info = {"method": "all", "dropped": dropped}
    if len(cand) > k:
        X = _encode_for_mi(df[cand])
        y = df[target].loc[X.index]
        mi = (mutual_info_classif if task == "classification" else mutual_info_regression)(X, y, random_state=0)
        scores = pd.Series(mi, index=cand).sort_values(ascending=False)
        cand = list(scores.head(k).index)
        info = {"method": "mutual_information", "k": k, "scores": {c: float(scores[c]) for c in cand}, "dropped": dropped}
    return cand, info


def _encode_for_mi(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in X.columns:
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = X[c].astype("category").cat.codes
        X[c] = X[c].fillna(X[c].median())
    return X


def make_preprocessor(df: pd.DataFrame, features: list[str], scale: bool) -> ColumnTransformer:
    num = [c for c in features if pd.api.types.is_numeric_dtype(df[c])]
    cat = [c for c in features if c not in num]
    steps = [("imp", SimpleImputer(strategy="median"))] + ([("sc", StandardScaler())] if scale else [])
    return ColumnTransformer([
        ("num", Pipeline(steps), num),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")), ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=30))]), cat),
    ])


def _metrics(task, y_true, y_pred, proba=None, classes=None) -> dict:
    if task == "classification":
        avg = "binary" if len(classes) == 2 else "weighted"
        m = {"accuracy": accuracy_score(y_true, y_pred), "precision": precision_score(y_true, y_pred, average=avg, zero_division=0),
             "recall": recall_score(y_true, y_pred, average=avg, zero_division=0), "f1": f1_score(y_true, y_pred, average=avg, zero_division=0)}
        if proba is not None:
            try:
                m["roc_auc"] = roc_auc_score(y_true, proba[:, 1]) if len(classes) == 2 else roc_auc_score(y_true, proba, multi_class="ovr", labels=classes)
            except ValueError:
                m["roc_auc"] = None
        return {k: _py(v) for k, v in m.items()}
    mse = mean_squared_error(y_true, y_pred)
    return {"mae": _py(mean_absolute_error(y_true, y_pred)), "mse": _py(mse), "rmse": _py(np.sqrt(mse)), "r2": _py(r2_score(y_true, y_pred))}


def _pipe(task, algo, df, features):
    zoo = CLASSIFIERS if task == "classification" else REGRESSORS
    if algo not in zoo:
        raise AppError(f"Unknown algorithm '{algo}'. Options: {sorted(zoo)}", code="unknown_algorithm")
    scale = algo in ("logistic_regression", "ridge_regression")
    return Pipeline([("prep", make_preprocessor(df, features, scale)), ("model", zoo[algo]())])


def train_supervised(df: pd.DataFrame, target: str, features: list[str] | None, algorithms: list[str] | None, tune: bool = False,
                     cv_folds: int = 5, test_size: float = 0.2, seed: int = 0, task: str | None = None) -> dict:
    prob = detect_problem(df, target)
    task = task or prob["task"]
    if task not in ("classification", "regression"):
        raise AppError("Supervised training needs a target column", code="bad_task")
    d = df.dropna(subset=[target]).reset_index(drop=True)
    if len(d) < 30:
        raise AppError("Need at least 30 labelled rows to train", code="too_few_rows")
    feats, fs_info = select_features(d, target, task, features)
    if not feats:
        raise AppError("No usable feature columns", code="no_features")
    y = d[target]
    classes = None
    if task == "classification":
        classes = sorted(y.astype(str).unique()) if not pd.api.types.is_numeric_dtype(y) else sorted(y.unique().tolist())
        label_map = {c: i for i, c in enumerate(classes)}
        y = y.map(label_map) if not pd.api.types.is_numeric_dtype(y) else y.astype(int)
        if len(classes) > 1 and pd.Series(y).value_counts().min() < max(cv_folds, 2):
            cv_folds = max(2, min(cv_folds, int(pd.Series(y).value_counts().min())))
    X = d[feats]
    stratify = y if task == "classification" and pd.Series(y).value_counts().min() >= 2 else None
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=seed, stratify=stratify)
    zoo = CLASSIFIERS if task == "classification" else REGRESSORS
    algos = algorithms or list(zoo)
    cv = (StratifiedKFold if task == "classification" else KFold)(n_splits=cv_folds, shuffle=True, random_state=seed)
    main_metric = "roc_auc" if (task == "classification" and len(classes) == 2) else ("f1_weighted" if task == "classification" else "neg_root_mean_squared_error")
    comparison, fitted = [], {}
    for a in algos:
        pipe = _pipe(task, a, d, feats)
        if tune and a in GRIDS:
            search = RandomizedSearchCV(pipe, GRIDS[a], n_iter=min(8, int(np.prod([len(v) for v in GRIDS[a].values()]))), cv=cv,
                                        scoring=main_metric, random_state=seed, n_jobs=1)
            search.fit(Xtr, ytr)
            pipe, best_params = search.best_estimator_, {k.replace("model__", ""): _py(v) for k, v in search.best_params_.items()}
        else:
            pipe.fit(Xtr, ytr)
            best_params = None
        cvres = cross_validate(clone(pipe), Xtr, ytr, cv=cv, scoring=main_metric, n_jobs=1)
        pred = pipe.predict(Xte)
        proba = pipe.predict_proba(Xte) if task == "classification" and hasattr(pipe, "predict_proba") else None
        met = _metrics(task, yte, pred, proba, classes)
        cvm = float(np.mean(cvres["test_score"]))
        comparison.append({"algorithm": a, "cv_metric": main_metric, "cv_mean": _py(cvm if not main_metric.startswith("neg_") else -cvm),
                           "cv_std": _py(np.std(cvres["test_score"])), "test": met, "best_params": best_params,
                           "cv_optimistic": bool(tune)})   # tuned params were chosen on the same folds; trust the held-out test metrics
        fitted[a] = pipe
    higher = not main_metric.startswith("neg_")
    comparison.sort(key=lambda r: r["cv_mean"] if r["cv_mean"] is not None else -1e9, reverse=higher)
    best = comparison[0]["algorithm"]
    # baseline for context
    base = ({"majority_class_accuracy": _py(pd.Series(ytr).value_counts(normalize=True).max())} if task == "classification"
            else {"mean_predictor_rmse": _py(float(np.sqrt(np.mean((yte - ytr.mean()) ** 2))))})
    explanation = explain(fitted[best], Xte, yte, task, feats)
    return {"task": task, "problem": prob, "target": target, "features": feats, "feature_selection": fs_info, "classes": classes,
            "best_algorithm": best, "comparison": comparison, "baseline": base, "explanation": explanation,
            "n_train": len(Xtr), "n_test": len(Xte), "pipeline": fitted[best]}


def explain(pipe, Xte, yte, task, feats) -> dict:
    """SHAP for tree/linear models on a sample; permutation importance as a fallback."""
    out = {"method": None, "importance": []}
    try:
        import shap
        prep, model = pipe.named_steps["prep"], pipe.named_steps["model"]
        Xs = Xte.sample(min(len(Xte), 300), random_state=0)
        Z = prep.transform(Xs)
        names = list(prep.get_feature_names_out())
        treeish = hasattr(model, "tree_") or hasattr(model, "estimators_") or model.__class__.__name__.startswith("XGB")
        if treeish:
            sv = shap.TreeExplainer(model).shap_values(Z)
        else:
            sv = shap.LinearExplainer(model, prep.transform(Xte.sample(min(len(Xte), 300), random_state=1))).shap_values(Z)
        if isinstance(sv, list):
            sv = sv[-1]
        sv = np.asarray(sv)
        if sv.ndim == 3:
            sv = np.abs(sv).mean(axis=2) if sv.shape[2] > 1 else sv[:, :, 0]
        imp = np.abs(sv).mean(axis=0)
        agg = {}
        for n, v in zip(names, imp):
            orig = n.split("__", 1)[1] if "__" in n else n
            base = next((f for f in feats if orig == f or orig.startswith(f + "_")), orig)
            agg[base] = agg.get(base, 0) + float(v)
        out = {"method": "shap", "importance": sorted([{"feature": k, "importance": v} for k, v in agg.items()], key=lambda r: -r["importance"])[:20]}
        return out
    except Exception:
        pass
    try:
        r = permutation_importance(pipe, Xte, yte, n_repeats=5, random_state=0, n_jobs=1)
        out = {"method": "permutation", "importance": sorted([{"feature": f, "importance": float(m)} for f, m in zip(Xte.columns, r.importances_mean)],
                                                              key=lambda r: -r["importance"])[:20]}
    except Exception as e:
        out["error"] = str(e)[:200]
    return out


# ---------------- unsupervised ----------------
def _numeric_matrix(df, features=None):
    cols = features or [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and semantic_type(df[c]) not in ("id",)]
    if not cols:
        raise AppError("No numeric columns available", code="no_features")
    X = df[cols].copy()
    X = X.fillna(X.median())
    return cols, StandardScaler().fit_transform(X)


def cluster(df: pd.DataFrame, features=None, k=None, k_max=8, seed=0) -> dict:
    cols, Z = _numeric_matrix(df, features)
    if len(df) < 10:
        raise AppError("Need at least 10 rows", code="too_few_rows")
    scores = {}
    for kk in ([k] if k else range(2, min(k_max, len(df) - 1) + 1)):
        lab = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit_predict(Z)
        scores[kk] = float(silhouette_score(Z, lab, sample_size=min(len(Z), 3000), random_state=seed))
    best_k = k or max(scores, key=scores.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=seed).fit(Z)
    d = df[cols].copy()
    d["cluster"] = km.labels_
    prof = d.groupby("cluster").mean().round(4)
    sizes = d["cluster"].value_counts().sort_index()
    return {"k": int(best_k), "silhouette_by_k": scores, "silhouette": scores[best_k], "features": cols,
            "clusters": [{"cluster": int(c), "size": int(sizes[c]), "share": float(sizes[c] / len(d)), "means": {f: _py(prof.loc[c, f]) for f in cols}} for c in prof.index]}


def anomalies(df: pd.DataFrame, features=None, contamination=0.02, top=20, seed=0) -> dict:
    cols, Z = _numeric_matrix(df, features)
    iso = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed).fit(Z)
    score = -iso.score_samples(Z)
    flag = iso.predict(Z) == -1
    idx = np.argsort(-score)[:top]
    return {"features": cols, "contamination": contamination, "n_anomalies": int(flag.sum()),
            "top": [{"row": int(i), "score": float(score[i]), "values": {c: _py(df[c].iloc[i]) for c in cols[:8]}} for i in idx]}


def forecast(df: pd.DataFrame, time_col: str, value_col: str, horizon: int = 12, freq: str | None = None, agg: str = "sum") -> dict:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    for c in (time_col, value_col):
        if c not in df.columns:
            raise AppError(f"Unknown column '{c}'", code="unknown_column")
    d = df[[time_col, value_col]].dropna()
    d[time_col] = pd.to_datetime(d[time_col], errors="coerce")
    d = d.dropna()
    if not pd.api.types.is_numeric_dtype(d[value_col]):
        raise AppError("Value column must be numeric", code="bad_column")
    freq = freq or pd.infer_freq(d[time_col].sort_values().drop_duplicates().head(50)) or "D"
    ts = d.set_index(time_col)[value_col].resample(freq).agg(agg).dropna()
    if len(ts) < 8:
        raise AppError("Need at least 8 time periods to forecast", code="too_few_rows")
    holdout = max(2, min(horizon, len(ts) // 4))
    train, test = ts.iloc[:-holdout], ts.iloc[-holdout:]
    season = {"M": 12, "MS": 12, "W": 52, "D": 7, "Q": 4, "QS": 4}.get(freq[:2].rstrip("-") if freq else "D", None)
    use_season = season if season and len(train) >= 2 * season else None

    def fit(y):
        return ExponentialSmoothing(y, trend="add", seasonal="add" if use_season else None, seasonal_periods=use_season, damped_trend=True).fit()
    m = fit(train)
    pred = m.forecast(holdout)
    naive = np.repeat(train.iloc[-1], holdout)
    mae, naive_mae = float(np.mean(np.abs(test.values - pred.values))), float(np.mean(np.abs(test.values - naive)))
    final = fit(ts)
    fc = final.forecast(horizon)
    sd = float(np.std(final.resid, ddof=1))
    return {"frequency": freq, "n_periods": len(ts), "seasonal_periods": use_season,
            "backtest": {"holdout": holdout, "mae": mae, "naive_mae": naive_mae, "mape": _py(float(np.mean(np.abs((test.values - pred.values) / np.where(test.values == 0, np.nan, test.values))) * 100)),
                         "beats_naive": mae < naive_mae},
            "history": [{"t": str(i.date()), "v": float(v)} for i, v in ts.items()],
            "forecast": [{"t": str(i.date()), "v": float(v), "lo": float(v - 1.96 * sd * np.sqrt(h + 1)), "hi": float(v + 1.96 * sd * np.sqrt(h + 1))}
                         for h, (i, v) in enumerate(fc.items())]}


# ---------------- persistence ----------------
def model_path(org_id: int, model_id: int) -> Path:
    p = Path(get_settings().storage_dir) / f"org_{org_id}" / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p / f"model_{model_id}.joblib"


def save_model(org_id, model_id, pipe, meta) -> str:
    path = model_path(org_id, model_id)
    joblib.dump({"pipeline": pipe, "meta": meta}, path)
    return str(path)


def load_model(m):
    root = (Path(get_settings().storage_dir) / f"org_{m.org_id}").resolve()
    p = Path(m.artifact_path).resolve()
    if root not in p.parents or not p.exists():
        raise NotFound("Model artifact not found")
    return joblib.load(p)


def predict(m, rows: list[dict]) -> dict:
    bundle = load_model(m)
    pipe, meta = bundle["pipeline"], bundle["meta"]
    X = pd.DataFrame(rows)
    missing = [f for f in meta["features"] if f not in X.columns]
    if missing:
        raise AppError(f"Missing feature columns: {missing}", code="missing_features")
    X = X[meta["features"]]
    pred = pipe.predict(X)
    out = {"predictions": [], "task": meta["task"]}
    classes = meta.get("classes")
    proba = pipe.predict_proba(X) if meta["task"] == "classification" and hasattr(pipe, "predict_proba") else None
    for i, p in enumerate(pred):
        item = {"prediction": classes[int(p)] if classes is not None and not isinstance(classes[0], (int, float)) else _py(p)}
        if proba is not None:
            item["probabilities"] = {str(classes[j]) if classes else str(j): float(pr) for j, pr in enumerate(proba[i])}
        out["predictions"].append(item)
    return out
