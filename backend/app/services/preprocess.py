"""Reusable preprocessing pipelines: a JSON spec (list of steps) that can be saved and re-applied.

Feature expressions are evaluated by a tiny AST whitelist, never eval()."""
from __future__ import annotations

import ast
import operator

import numpy as np
import pandas as pd

from ..core.errors import AppError

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.Pow: operator.pow, ast.Mod: operator.mod, ast.FloorDiv: operator.floordiv}
_FUN = {"log": np.log, "log1p": np.log1p, "sqrt": np.sqrt, "abs": np.abs, "exp": np.exp, "square": np.square}


def safe_expr(expr: str, df: pd.DataFrame):
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.Name):
            if n.id not in df.columns:
                raise AppError(f"Unknown column '{n.id}' in expression", code="bad_expression")
            return df[n.id]
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            return _BIN[type(n.op)](ev(n.left), ev(n.right))
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.USub, ast.UAdd)):
            return -ev(n.operand) if isinstance(n.op, ast.USub) else ev(n.operand)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUN and len(n.args) == 1 and not n.keywords:
            return _FUN[n.func.id](ev(n.args[0]))
        raise AppError("Expression uses unsupported syntax (allowed: + - * / ** %, log, sqrt, abs, exp, square, columns)",
                       code="bad_expression")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        raise AppError("Invalid expression syntax", code="bad_expression")
    return ev(tree)


def _cols(df, step, default=None):
    cols = step.get("columns") or default or []
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise AppError(f"Unknown columns: {missing}", code="unknown_column")
    return cols


def _numeric(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and df[c].nunique() > 2]


def apply_step(df: pd.DataFrame, step: dict) -> pd.DataFrame:
    op = step.get("op")
    df = df.copy()
    if op == "drop_duplicates":
        return df.drop_duplicates().reset_index(drop=True)
    if op == "drop_columns":
        return df.drop(columns=_cols(df, step))
    if op == "rename":
        return df.rename(columns=step.get("mapping", {}))
    if op == "drop_missing_rows":
        cols = step.get("columns") or list(df.columns)
        return df.dropna(subset=_cols(df, {"columns": cols})).reset_index(drop=True)
    if op == "impute":
        strat = step.get("strategy", "median")
        cols = _cols(df, step, [c for c in df.columns if df[c].isna().any()])
        for c in cols:
            if strat == "constant":
                df[c] = df[c].fillna(step.get("value", 0))
            elif pd.api.types.is_numeric_dtype(df[c]) and strat in ("mean", "median"):
                df[c] = df[c].fillna(df[c].mean() if strat == "mean" else df[c].median())
            else:
                m = df[c].mode(dropna=True)
                if len(m):
                    df[c] = df[c].fillna(m.iloc[0])
        return df
    if op in ("clip_outliers", "remove_outliers"):
        cols = _cols(df, step, _numeric(df))
        keep = pd.Series(True, index=df.index)
        for c in cols:
            q1, q3 = df[c].quantile([0.25, 0.75])
            lo, hi = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
            if op == "clip_outliers":
                df[c] = df[c].clip(lo, hi)
            else:
                keep &= df[c].isna() | df[c].between(lo, hi)
        return df[keep].reset_index(drop=True)
    if op == "encode":
        method, cols = step.get("method", "onehot"), _cols(df, step)
        if method == "onehot":
            return pd.get_dummies(df, columns=cols, drop_first=bool(step.get("drop_first", True)), dtype=int)
        for c in cols:
            cats = sorted(df[c].dropna().astype(str).unique())
            df[c] = df[c].astype(str).map({v: i for i, v in enumerate(cats)}).where(df[c].notna())
        return df
    if op == "scale":
        method, cols = step.get("method", "standard"), _cols(df, step, _numeric(df))
        for c in cols:
            x = df[c].astype(float)
            if method == "minmax":
                rng = x.max() - x.min()
                df[c] = (x - x.min()) / rng if rng else 0.0
            elif method == "robust":
                q1, q3 = x.quantile([0.25, 0.75])
                df[c] = (x - x.median()) / (q3 - q1) if q3 != q1 else 0.0
            else:
                sd = x.std(ddof=0)
                df[c] = (x - x.mean()) / sd if sd else 0.0
        return df
    if op == "derive":
        name = step.get("name")
        if not name:
            raise AppError("'derive' needs a 'name'", code="bad_step")
        df[name] = safe_expr(step["expr"], df)
        return df
    if op == "datetime_features":
        c = _cols(df, step)[0]
        d = pd.to_datetime(df[c], errors="coerce")
        df[f"{c}_year"], df[f"{c}_month"], df[f"{c}_dow"] = d.dt.year, d.dt.month, d.dt.dayofweek
        return df
    if op == "bin":
        c = _cols(df, step)[0]
        df[f"{c}_bin"] = pd.qcut(df[c], q=int(step.get("bins", 4)), duplicates="drop").astype(str)
        return df
    raise AppError(f"Unknown preprocessing op '{op}'", code="bad_step")


def apply_pipeline(df: pd.DataFrame, steps: list[dict]) -> pd.DataFrame:
    if len(steps) > 50:
        raise AppError("Too many steps (max 50)", code="bad_pipeline")
    for st in steps:
        df = apply_step(df, st)
    return df
