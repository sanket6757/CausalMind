"""Automatic EDA: statistics, correlations, relationships, KPIs, summaries and Plotly figures."""
from __future__ import annotations

import json
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from scipy import stats

from .dataio import sample_for_plot
from .profiling import _py, semantic_type

PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]


def fig_json(fig: go.Figure) -> dict:
    fig.update_layout(template="plotly_white", margin=dict(l=48, r=16, t=48, b=40), font=dict(family="system-ui"),
                      colorway=PALETTE)
    return json.loads(pio.to_json(fig))


def num_cols(df):
    return [c for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and semantic_type(df[c]) not in ("id",)]


def cat_cols(df):
    return [c for c in df.columns if semantic_type(df[c]) in ("categorical", "binary", "boolean") and df[c].nunique() <= 30]


def describe(df: pd.DataFrame) -> dict:
    out = {}
    for c in num_cols(df):
        x = df[c].dropna().astype(float)
        if len(x) == 0:
            continue
        mode = x.mode()
        out[c] = {"count": int(len(x)), "mean": _py(x.mean()), "median": _py(x.median()),
                  "mode": _py(mode.iloc[0]) if len(mode) else None, "variance": _py(x.var(ddof=1)) if len(x) > 1 else None,
                  "std": _py(x.std(ddof=1)) if len(x) > 1 else None, "min": _py(x.min()), "max": _py(x.max()),
                  "q25": _py(x.quantile(.25)), "q75": _py(x.quantile(.75)),
                  "skew": _py(stats.skew(x)) if len(x) > 2 else None,
                  "kurtosis": _py(stats.kurtosis(x)) if len(x) > 3 else None}
    return out


def frequencies(df: pd.DataFrame, top=10) -> dict:
    out = {}
    for c in cat_cols(df):
        vc = df[c].value_counts(dropna=False).head(top)
        total = len(df)
        out[c] = [{"value": None if pd.isna(k) else str(k), "count": int(v), "pct": round(v / total * 100, 2)} for k, v in vc.items()]
    return out


def correlation(df: pd.DataFrame, method="pearson") -> dict:
    cols = num_cols(df)[:40]
    if len(cols) < 2:
        return {"columns": cols, "matrix": []}
    m = df[cols].corr(method=method)
    return {"columns": cols, "matrix": [[_py(v) for v in row] for row in m.values]}


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    ct = pd.crosstab(a, b)
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    n = ct.values.sum()
    return float(math.sqrt(chi2 / (n * (min(ct.shape) - 1)))) if n else 0.0


def relationships(df: pd.DataFrame, top=15) -> list[dict]:
    """Strongest pairwise relationships across numeric/categorical combinations, with p-values."""
    rel = []
    nc, cc = num_cols(df)[:25], cat_cols(df)[:15]
    d = sample_for_plot(df, 50000)
    for i, a in enumerate(nc):
        for b in nc[i + 1:]:
            x = d[[a, b]].dropna()
            if len(x) > 10 and x[a].std() > 0 and x[b].std() > 0:
                r, p = stats.pearsonr(x[a], x[b])
                rel.append({"a": a, "b": b, "kind": "numeric-numeric", "measure": "pearson_r", "strength": abs(float(r)),
                            "value": float(r), "p_value": float(p)})
    for a in cc:
        for b in nc:
            if a == b:          # a binary numeric column is both 'categorical' and 'numeric'
                continue
            x = d[[a, b]].dropna()
            groups = [g[b].values for _, g in x.groupby(a) if len(g) > 1]
            if len(groups) >= 2 and x[b].std() > 0:
                f, p = stats.f_oneway(*groups)
                ss_b = sum(len(g) * (g.mean() - x[b].mean()) ** 2 for g in groups)
                ss_t = ((x[b] - x[b].mean()) ** 2).sum()
                eta = float(math.sqrt(ss_b / ss_t)) if ss_t else 0.0
                rel.append({"a": a, "b": b, "kind": "categorical-numeric", "measure": "eta", "strength": eta, "value": eta,
                            "p_value": float(p)})
    for i, a in enumerate(cc):
        for b in cc[i + 1:]:
            x = d[[a, b]].dropna()
            if len(x) > 10:
                v = cramers_v(x[a], x[b])
                ct = pd.crosstab(x[a], x[b])
                p = float(stats.chi2_contingency(ct)[1]) if ct.shape[0] > 1 and ct.shape[1] > 1 else 1.0
                rel.append({"a": a, "b": b, "kind": "categorical-categorical", "measure": "cramers_v", "strength": v, "value": v, "p_value": p})
    rel.sort(key=lambda r: -r["strength"])
    return rel[:top]


def kpis(df: pd.DataFrame, quality: dict | None = None) -> list[dict]:
    out = [{"name": "Rows", "value": len(df)}, {"name": "Columns", "value": df.shape[1]},
           {"name": "Missing cells (%)", "value": round(float(df.isna().mean().mean()) * 100, 2)},
           {"name": "Duplicate rows", "value": int(df.duplicated().sum())}]
    if quality:
        out.append({"name": "Data quality score", "value": quality.get("score")})
    for c in df.columns:
        s = df[c]
        if semantic_type(s) == "binary" and pd.api.types.is_numeric_dtype(s) and s.nunique() == 2:
            out.append({"name": f"{c} rate", "value": round(float(s.dropna().astype(float).mean()) * 100, 2), "unit": "%"})
    for c in num_cols(df)[:6]:
        if semantic_type(df[c]) != "binary":
            out.append({"name": f"Mean {c}", "value": _py(round(float(df[c].mean()), 4))})
    return out


def business_metrics(df: pd.DataFrame) -> dict:
    """Heuristic business metrics: rates for binary outcomes by segment, and a time trend if there's a date column."""
    res = {"segments": [], "trend": None}
    bins = [c for c in df.columns if semantic_type(df[c]) == "binary" and pd.api.types.is_numeric_dtype(df[c])]
    cats = cat_cols(df)
    for b in bins[:3]:
        for c in cats[:4]:
            if c == b:
                continue
            g = df.groupby(c)[b].agg(["mean", "count"]).reset_index()
            g = g[g["count"] >= 5]
            if len(g) >= 2:
                res["segments"].append({"metric": b, "by": c, "rows": [{"segment": str(r[c]), "rate": float(r["mean"]), "n": int(r["count"])}
                                                                     for _, r in g.iterrows()]})
    dts = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if dts and bins:
        d = df[[dts[0], bins[0]]].dropna()
        g = d.groupby(d[dts[0]].dt.to_period("M"))[bins[0]].mean()
        res["trend"] = {"metric": bins[0], "time": dts[0], "points": [{"period": str(k), "value": float(v)} for k, v in g.items()]}
    return res


def charts(df: pd.DataFrame, max_charts=14) -> list[dict]:
    d = sample_for_plot(df)
    out = []
    nc, cc = num_cols(df), cat_cols(df)
    for c in nc[:4]:
        out.append({"id": f"hist_{c}", "type": "histogram", "title": f"Distribution of {c}",
                    "figure": fig_json(go.Figure(go.Histogram(x=d[c].dropna(), nbinsx=30, marker_color=PALETTE[0])).update_layout(title=f"Distribution of {c}"))})
    for c in cc[:3]:
        vc = df[c].value_counts().head(12)
        out.append({"id": f"bar_{c}", "type": "bar", "title": f"{c} counts",
                    "figure": fig_json(go.Figure(go.Bar(x=[str(i) for i in vc.index], y=vc.values, marker_color=PALETTE[0])).update_layout(title=f"{c} counts"))})
    dts = [c for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c])]
    if dts and nc:
        g = df.groupby(df[dts[0]].dt.to_period("M"))[nc[0]].mean()
        out.append({"id": "line", "type": "line", "title": f"Mean {nc[0]} over time",
                    "figure": fig_json(go.Figure(go.Scatter(x=[str(i) for i in g.index], y=g.values, mode="lines+markers", line=dict(color=PALETTE[0], width=2))).update_layout(title=f"Mean {nc[0]} over time"))})
    if len(nc) >= 2:
        out.append({"id": "scatter", "type": "scatter", "title": f"{nc[0]} vs {nc[1]}",
                    "figure": fig_json(go.Figure(go.Scattergl(x=d[nc[0]], y=d[nc[1]], mode="markers", marker=dict(size=4, opacity=.5, color=PALETTE[0]))).update_layout(title=f"{nc[0]} vs {nc[1]}", xaxis_title=nc[0], yaxis_title=nc[1]))})
        cor = correlation(df)
        out.append({"id": "heatmap", "type": "heatmap", "title": "Correlation matrix",
                    "figure": fig_json(go.Figure(go.Heatmap(z=cor["matrix"], x=cor["columns"], y=cor["columns"], zmin=-1, zmax=1, colorscale="RdBu", reversescale=True)).update_layout(title="Correlation matrix"))})
    if nc and cc:
        f = go.Figure()
        for k, g in list(d.groupby(cc[0]))[:8]:
            f.add_trace(go.Box(y=g[nc[0]], name=str(k), boxpoints=False))
        out.append({"id": "box", "type": "distribution", "title": f"{nc[0]} by {cc[0]}", "figure": fig_json(f.update_layout(title=f"{nc[0]} by {cc[0]}"))})
    return out[:max_charts]


def summary_text(df: pd.DataFrame, quality: dict, rel: list[dict]) -> list[str]:
    lines = [f"The dataset has {len(df):,} rows and {df.shape[1]} columns; data-quality score {quality['score']}/100."]
    if quality["missing_cells"]:
        worst = max(quality["issues"], key=lambda i: ("missing" in i["message"], i["severity"] == "high"), default=None)
        lines.append(f"{quality['missing_cells']:,} cells are missing" + (f" (most notably {worst['column']}: {worst['message']})." if worst and worst.get("column") else "."))
    if quality["duplicate_rows"]:
        lines.append(f"{quality['duplicate_rows']:,} duplicate rows were found.")
    for r in rel[:3]:
        lines.append(f"{r['a']} and {r['b']} are related ({r['measure']} = {r['value']:.2f}, p = {r['p_value']:.2g}); this is association, not causation.")
    return lines


def run_eda(df: pd.DataFrame, quality: dict) -> dict:
    rel = relationships(df)
    return {"descriptive": describe(df), "frequencies": frequencies(df), "correlation": correlation(df),
            "relationships": rel, "kpis": kpis(df, quality), "business": business_metrics(df),
            "summary": summary_text(df, quality, rel), "charts": charts(df)}
