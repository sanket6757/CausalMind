"""Schema detection, missing / duplicate / invalid / outlier detection, and the quality report."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _py(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return None if np.isnan(x) or np.isinf(x) else float(x)
    if isinstance(x, (pd.Timestamp,)):
        return x.isoformat()
    if isinstance(x, (np.bool_,)):
        return bool(x)
    if x is pd.NA or x is pd.NaT:
        return None
    return x


def semantic_type(s: pd.Series) -> str:
    n = len(s.dropna())
    if pd.api.types.is_datetime64_any_dtype(s):
        return "datetime"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_numeric_dtype(s):
        u = s.nunique(dropna=True)
        if u <= 2:
            return "binary"
        if pd.api.types.is_integer_dtype(s) and n and u / n > 0.98 and s.dropna().is_monotonic_increasing:
            return "id"
        return "integer" if pd.api.types.is_integer_dtype(s) or (s.dropna() % 1 == 0).all() else "float"
    u = s.nunique(dropna=True)
    if n and u / n > 0.9 and u > 20:
        avg_len = s.dropna().astype(str).str.len().mean()
        return "text" if avg_len > 30 else "id"
    return "categorical"


def outlier_info(s: pd.Series) -> dict:
    x = s.dropna().astype(float)
    x = x[np.isfinite(x)]
    if len(x) < 8:
        return {"iqr": 0, "zscore": 0, "lower": None, "upper": None}
    q1, q3 = x.quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    sd = x.std(ddof=1)
    z = ((x - x.mean()) / sd).abs() if sd > 0 else pd.Series(0, index=x.index)
    return {"iqr": int(((x < lo) | (x > hi)).sum()), "zscore": int((z > 3).sum()), "lower": _py(lo), "upper": _py(hi)}


def invalid_info(s: pd.Series, raw_type: str) -> list[str]:
    issues = []
    if pd.api.types.is_numeric_dtype(s):
        x = s.dropna().astype(float)
        if np.isinf(x).any():
            issues.append(f"{int(np.isinf(x).sum())} infinite values")
    elif raw_type in ("categorical", "text", "id"):
        blanks = s.dropna().astype(str).str.strip().eq("").sum()
        if blanks:
            issues.append(f"{int(blanks)} blank strings")
        placeholders = s.dropna().astype(str).str.strip().str.lower().isin({"n/a", "na", "null", "none", "nan", "?", "-", "unknown"}).sum()
        if placeholders:
            issues.append(f"{int(placeholders)} placeholder values (N/A, null, ?, ...)")
    if pd.api.types.is_datetime64_any_dtype(s):
        d = s.dropna()
        bad = ((d.dt.year < 1900) | (d.dt.year > 2100)).sum()
        if bad:
            issues.append(f"{int(bad)} implausible dates")
    return issues


def profile(df: pd.DataFrame) -> tuple[dict, dict]:
    """Returns (schema_info, quality_report)."""
    n = len(df)
    cols, total_missing, total_outliers, invalid_total = [], 0, 0, 0
    for c in df.columns:
        s = df[c]
        t = semantic_type(s)
        miss = int(s.isna().sum())
        total_missing += miss
        info = {"name": c, "dtype": str(s.dtype), "type": t, "n_missing": miss,
                "pct_missing": round(miss / n * 100, 2) if n else 0, "n_unique": int(s.nunique(dropna=True))}
        if t in ("integer", "float", "binary") and pd.api.types.is_numeric_dtype(s):
            x = s.dropna().astype(float)
            info.update(min=_py(x.min()), max=_py(x.max()), mean=_py(x.mean()), std=_py(x.std(ddof=1)) if len(x) > 1 else None)
            o = outlier_info(s)
            info["outliers"] = o
            total_outliers += o["iqr"]
        else:
            vc = s.dropna().astype(str).value_counts().head(5)
            info["top_values"] = {str(k): int(v) for k, v in vc.items()}
        info["samples"] = [_py(v) for v in s.dropna().head(3).tolist()]
        inv = invalid_info(s, t)
        info["invalid"] = inv
        invalid_total += len(inv)
        cols.append(info)
    dup = int(df.duplicated().sum())
    cells = max(n * len(df.columns), 1)
    score = 100.0
    score -= min(40, total_missing / cells * 100 * 2)
    score -= min(20, dup / max(n, 1) * 100 * 2)
    score -= min(20, total_outliers / cells * 100 * 4)
    score -= min(20, invalid_total * 4)
    issues = []
    for c in cols:
        if c["pct_missing"] > 20:
            issues.append({"severity": "high", "column": c["name"], "message": f"{c['pct_missing']}% missing"})
        elif c["pct_missing"] > 0:
            issues.append({"severity": "low", "column": c["name"], "message": f"{c['pct_missing']}% missing"})
        for m in c["invalid"]:
            issues.append({"severity": "medium", "column": c["name"], "message": m})
        o = c.get("outliers")
        if o and o["iqr"] > 0 and n and o["iqr"] / n > 0.02:
            issues.append({"severity": "low", "column": c["name"], "message": f"{o['iqr']} IQR outliers"})
    if dup:
        issues.append({"severity": "medium", "column": None, "message": f"{dup} duplicate rows"})
    quality = {"score": round(max(score, 0), 1), "n_rows": n, "n_cols": len(df.columns), "missing_cells": total_missing,
               "duplicate_rows": dup, "outlier_cells_iqr": total_outliers, "issues": issues}
    return {"columns": cols}, quality
