"""AI investigation engine.

Two interchangeable planners share ONE tool registry and ONE evidence log:
  * rule-based (default, deterministic, offline)
  * Claude tool-use loop (only when CM_ANTHROPIC_API_KEY is set)
Every tool call becomes numbered evidence (E1, E2, ...). The final answer is then audited: each sentence must cite
evidence, and every number in a cited sentence must be found in that evidence. Failures are reported, not hidden.
Retrieval is TF-IDF (scikit-learn); there is no vector database or LangGraph here (see docs).
"""
from __future__ import annotations

import json
import logging
import math
import re

import httpx
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from ..core.config import get_settings
from . import causal_engine as ce, eda

log = logging.getLogger("causalmind.investigator")
MAX_ROWS = 6000


# ------------------------------------------------------------------ retrieval
def chunk_text(text: str, words=120, overlap=20) -> list[str]:
    w = text.split()
    if not w:
        return []
    step = max(words - overlap, 1)
    return [" ".join(w[i:i + words]) for i in range(0, len(w), step) if w[i:i + words]]


def retrieve(query: str, docs: list, k=3, min_score=0.05) -> list[dict]:
    """docs: Document rows. Returns best chunks by TF-IDF cosine similarity."""
    pool = [(d.id, d.title, c) for d in docs for c in (d.chunks or [])]
    if not pool or not query.strip():
        return []
    vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
    try:
        M = vec.fit_transform([p[2] for p in pool] + [query])
    except ValueError:                       # empty vocabulary
        return []
    sims = linear_kernel(M[-1], M[:-1]).ravel()
    out = []
    for i in np.argsort(-sims)[:k]:
        if sims[i] >= min_score:
            out.append({"document_id": pool[i][0], "title": pool[i][1], "text": pool[i][2], "score": float(sims[i])})
    return out


# ------------------------------------------------------------------ tools
class Evidence:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, tool: str, args: dict, summary: str, data) -> dict:
        e = {"id": f"E{len(self.items) + 1}", "tool": tool, "args": args, "summary": summary, "data": data}
        self.items.append(e)
        return e


def _is_binary(s: pd.Series) -> bool:
    v = set(pd.to_numeric(s, errors="coerce").dropna().unique())
    return len(v) == 2 and v <= {0, 1, 0.0, 1.0} or (s.dtype == bool)


class Tools:
    def __init__(self, df: pd.DataFrame, docs: list, ev: Evidence, seed=0):
        self.df = df if len(df) <= MAX_ROWS else df.sample(MAX_ROWS, random_state=seed)
        self.n_total = len(df)
        self.docs, self.ev, self.seed = docs, ev, seed

    def profile(self, outcome: str | None = None) -> dict:
        d = {"rows": self.n_total, "analysed_rows": len(self.df), "columns": list(self.df.columns),
             "missing_share": {c: round(float(self.df[c].isna().mean()), 4) for c in self.df.columns if self.df[c].isna().any()}}
        if outcome:
            self._col(outcome)
            y = pd.to_numeric(self.df[outcome], errors="coerce")
            d["outcome"] = {"name": outcome, "mean": float(y.mean()), "binary": bool(_is_binary(self.df[outcome]))}
        e = self.ev.add("profile", {"outcome": outcome}, f"{d['rows']} rows, {len(d['columns'])} columns", d)
        return {"evidence_id": e["id"], **d}

    def _col(self, c):
        if c not in self.df.columns:
            raise ValueError(f"unknown column '{c}'")

    def associations(self, outcome: str, top: int = 8) -> dict:
        self._col(outcome)
        rel = [r for r in eda.relationships(self.df, top=400) if outcome in (r["a"], r["b"])][:top]
        rows = [{"variable": r["b"] if r["a"] == outcome else r["a"], "measure": r["measure"], "strength": round(r["strength"], 4), "p_value": r["p_value"]} for r in rel]
        e = self.ev.add("associations", {"outcome": outcome}, "Associations are descriptive, not causal", {"rows": rows})
        return {"evidence_id": e["id"], "rows": rows}

    def rank_causes(self, outcome: str, candidates: list[str] | None = None, covariates: list[str] | None = None) -> dict:
        self._col(outcome)
        df = self.df
        ids = [c for c in df.columns if re.search(r"(^|_)id$", c, re.I)]
        if candidates is None:
            candidates = [c for c in df.columns if c != outcome and c not in ids and _is_binary(df[c])][:5]
        for c in candidates:
            self._col(c)
            if not _is_binary(df[c]):
                raise ValueError(f"candidate '{c}' is not binary")
        covs = covariates if covariates is not None else [c for c in df.columns if c not in candidates and c != outcome and c not in ids]
        r = ce.rank_hypotheses(df.dropna(subset=[outcome]), outcome, candidates, covs, n_boot=30, seed=self.seed, adjust_for_other_candidates=True)
        slim = [{"candidate": h["candidate"], "raw_gap": round(h["raw_gap"], 4), "adjusted": round(h["adjusted"]["point"], 4),
                 "ci_lo": None if h["adjusted"]["lo"] is None else round(h["adjusted"]["lo"], 4),
                 "ci_hi": None if h["adjusted"]["hi"] is None else round(h["adjusted"]["hi"], 4),
                 "verdict": h["verdict"], "rationale": h["rationale"]} for h in r["hypotheses"]]
        e = self.ev.add("rank_causes", {"outcome": outcome, "candidates": candidates},
                        "Competing causal hypotheses; covariates assumed measured BEFORE the candidate cause", {"hypotheses": slim, "adjusted_for": covs})
        return {"evidence_id": e["id"], "hypotheses": slim}

    def search_docs(self, query: str) -> dict:
        hits = retrieve(query, self.docs)
        e = self.ev.add("search_docs", {"query": query}, f"{len(hits)} passage(s) retrieved", {"hits": hits})
        return {"evidence_id": e["id"], "hits": hits}


TOOL_SPECS = [
    {"name": "profile", "description": "Row count, columns, missingness and outcome summary.", "input_schema": {"type": "object", "properties": {"outcome": {"type": "string"}}}},
    {"name": "associations", "description": "Strongest DESCRIPTIVE associations with the outcome. Not causal.", "input_schema": {"type": "object", "properties": {"outcome": {"type": "string"}}, "required": ["outcome"]}},
    {"name": "rank_causes", "description": "Test competing binary candidate causes of the outcome with adjustment, refutations and verdicts (SUPPORTED/FRAGILE/MINOR/REJECTED/NO EVIDENCE).",
     "input_schema": {"type": "object", "properties": {"outcome": {"type": "string"}, "candidates": {"type": "array", "items": {"type": "string"}}}, "required": ["outcome"]}},
    {"name": "search_docs", "description": "Search the organisation's uploaded documents.", "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
]


# ------------------------------------------------------------------ claim audit
_NUM = re.compile(r"(?<![\w.])[-+−]?\d+(?:\.\d+)?%?")


def _numbers_in(obj, acc=None):
    acc = [] if acc is None else acc
    if isinstance(obj, bool) or obj is None:
        return acc
    if isinstance(obj, (int, float)):
        if not (isinstance(obj, float) and math.isnan(obj)):
            acc.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers_in(v, acc)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _numbers_in(v, acc)
    elif isinstance(obj, str):
        acc += [float(x.replace("−", "-").rstrip("%")) for x in _NUM.findall(obj)]
    return acc


def _matches(x: float, pool: list[float], pct: bool) -> bool:
    cands = [x / 100] if pct else [x]
    cands.append(x)                                         # a cited number may be given raw or as a percentage
    for c in cands:
        for p in pool:
            tol = max(abs(p) * 0.02, 0.006 if abs(p) < 5 else 0.06)
            if abs(abs(c) - abs(p)) <= tol:
                return True
    return False


def audit_answer(answer: str, evidence: list[dict]) -> list[dict]:
    """Per sentence: needs a [E#] citation; every number in it must occur in a cited item's data."""
    by_id = {e["id"]: e for e in evidence}
    answer = re.sub(r"«[^»]*»", " ", answer)            # quoted retrieved passages are source text, not claims
    checks = []
    for sent in [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", answer) if s.strip()]:
        refs = re.findall(r"\[(E\d+)\]", sent)
        body = re.sub(r"\[E\d+\]", "", sent)
        nums = [(m, m.endswith("%")) for m in _NUM.findall(body)]
        if not refs:
            checks.append({"sentence": sent, "status": "uncited" if nums or re.search(r"\b(cause|causes|caused|because|drives|due to)\b", body, re.I) else "ok",
                           "detail": "No evidence cited" if nums else ""})
            continue
        missing_ref = [r for r in refs if r not in by_id]
        if missing_ref:
            checks.append({"sentence": sent, "status": "fabricated_reference", "detail": f"Unknown evidence {missing_ref}"})
            continue
        pool = []
        for r in refs:
            _numbers_in(by_id[r]["data"], pool)
        bad = [n for n, pct in nums if not _matches(float(n.replace("−", "-").rstrip("%")), pool, pct)]
        checks.append({"sentence": sent, "status": "unsupported_number" if bad else "ok", "detail": f"Not found in cited evidence: {bad}" if bad else ""})
    return checks


# ------------------------------------------------------------------ rule-based planner
def _find_outcome(question: str, df: pd.DataFrame, hint: str | None) -> str | None:
    if hint:
        return hint
    q = question.lower().replace("_", " ")
    best = None
    for c in df.columns:
        if re.search(rf"(?<![a-z0-9]){re.escape(c.lower().replace('_', ' '))}(?![a-z0-9])", q) and (best is None or len(c) > len(best)):
            best = c
    return best


def run_rule_based(question: str, df: pd.DataFrame, docs: list, outcome: str | None = None, seed=0) -> dict:
    ev = Evidence()
    t = Tools(df, docs, ev, seed)
    steps, lines = [], []
    out = _find_outcome(question, t.df, outcome)
    if out is None:
        t.profile()
        hits = t.search_docs(question)
        steps.append({"tool": "profile", "why": "No column named in the question; profiling instead."})
        lines.append(f"I could not tell which column is the outcome. The data has {t.n_total} rows and {len(t.df.columns)} columns [E1]. Name the outcome column to investigate it.")
        if hits["hits"]:
            lines.append(f"Related document passage: {hits['hits'][0]['text'][:160]} [E2]")
        return _finish(question, lines, ev, steps, "rule-based")
    p = t.profile(out)
    steps.append({"tool": "profile", "why": f"Outcome taken as '{out}'."})
    o = p["outcome"]
    lines.append(f"{out} has a mean of {o['mean']:.4g} across {p['rows']} rows [{p['evidence_id']}].")
    a = t.associations(out)
    steps.append({"tool": "associations", "why": "Find what moves with the outcome (descriptive only)."})
    if a["rows"]:
        top = a["rows"][0]
        lines.append(f"The strongest association with {out} is {top['variable']} ({top['measure']} {top['strength']:.3g}) [{a['evidence_id']}], which by itself says nothing about cause.")
    r = None
    try:
        r = t.rank_causes(out)
    except Exception as exc:                       # no binary candidates, etc.
        steps.append({"tool": "rank_causes", "why": f"Skipped: {exc}"})
    if r:
        steps.append({"tool": "rank_causes", "why": "Adjust for the other measured variables and stress-test each binary candidate."})
        for h in r["hypotheses"]:
            ci = f"CI {h['ci_lo']:+.3g} to {h['ci_hi']:+.3g}" if h["ci_lo"] is not None else "CI n/a"
            verdict = {"SUPPORTED": "has a supported adjusted effect", "FRAGILE": "looks real but is fragile", "MINOR": "is real but small",
                       "REJECTED": "does not survive adjustment", "NO EVIDENCE": "shows no evidence"}[h["verdict"]]
            lines.append(f"{h['candidate']} {verdict}: raw gap {h['raw_gap']:+.3g}, adjusted {h['adjusted']:+.3g} ({ci}) [{r['evidence_id']}].")
        if not any(h["verdict"] == "SUPPORTED" for h in r["hypotheses"]):
            lines.append(f"No candidate has a supported effect on {out} in these data [{r['evidence_id']}].")
        else:
            lines.append(f"These are observational estimates conditional on measured covariates being pre-treatment and sufficient; confirm with an experiment before acting [{r['evidence_id']}].")
    d = t.search_docs(question)
    if d["hits"]:
        steps.append({"tool": "search_docs", "why": "Look for relevant organisational context."})
        lines.append(f"Relevant context from \"{d['hits'][0]['title']}\" [{d['evidence_id']}]: «{d['hits'][0]['text'][:200]}»")
    return _finish(question, lines, ev, steps, "rule-based")


def _finish(question, lines, ev, steps, engine):
    answer = "\n".join(lines)
    checks = audit_answer(answer, ev.items)
    return {"answer": answer, "steps": steps, "evidence": ev.items, "claim_checks": checks, "engine": engine,
            "unsupported": [c for c in checks if c["status"] not in ("ok",)]}


# ------------------------------------------------------------------ Claude tool-use planner
SYSTEM = ("You are CausalMind's investigator. Use the tools to gather evidence; never state a number you did not get from a tool. "
          "Write a short answer in which EVERY sentence containing a number or a causal claim ends with its evidence id like [E2]. "
          "Distinguish association from causal evidence: only call something a cause if rank_causes verdict is SUPPORTED, and say it is observational. "
          "If the evidence is insufficient, say so.")


def run_llm(question: str, df: pd.DataFrame, docs: list, outcome: str | None, transport: httpx.BaseTransport | None = None, seed=0) -> dict:
    s = get_settings()
    ev = Evidence()
    t = Tools(df, docs, ev, seed)
    msgs = [{"role": "user", "content": f"Question: {question}\nColumns: {list(t.df.columns)}" + (f"\nOutcome column: {outcome}" if outcome else "")}]
    steps = []
    with httpx.Client(timeout=60, transport=transport) as cl:
        for _ in range(8):
            r = cl.post("https://api.anthropic.com/v1/messages", headers={"x-api-key": s.anthropic_api_key, "anthropic-version": "2023-06-01"},
                        json={"model": s.llm_model, "max_tokens": 1500, "system": SYSTEM, "tools": TOOL_SPECS, "messages": msgs})
            r.raise_for_status()
            body = r.json()
            msgs.append({"role": "assistant", "content": body["content"]})
            uses = [b for b in body["content"] if b["type"] == "tool_use"]
            if not uses:
                answer = "".join(b.get("text", "") for b in body["content"] if b["type"] == "text").strip()
                return _finish(question, answer.split("\n") if answer else ["(no answer)"], ev, steps, f"llm:{s.llm_model}")
            results = []
            for u in uses:
                steps.append({"tool": u["name"], "why": "chosen by the model", "input": u["input"]})
                try:
                    fn = getattr(t, u["name"])
                    res = fn(**u["input"])
                    content = json.dumps(res, default=str)[:12000]
                    err = False
                except Exception as exc:                  # tool errors go back to the model rather than crashing
                    content, err = f"error: {exc}", True
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": content, "is_error": err})
            msgs.append({"role": "user", "content": results})
    raise RuntimeError("LLM did not finish within 8 turns")


def investigate(question: str, df: pd.DataFrame, docs: list, outcome: str | None = None, transport=None) -> dict:
    s = get_settings()
    if s.anthropic_api_key:
        try:
            return run_llm(question, df, docs, outcome, transport)
        except Exception as exc:
            log.warning("LLM investigator failed, falling back to rule-based: %s", exc)
            r = run_rule_based(question, df, docs, outcome)
            r["steps"].insert(0, {"tool": "llm", "why": f"LLM failed ({type(exc).__name__}); used the rule-based planner."})
            return r
    return run_rule_based(question, df, docs, outcome)
