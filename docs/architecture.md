# Architecture

```mermaid
flowchart LR
  UI[Browser SPA<br/>frontend/] -->|JWT, JSON| API[FastAPI /api/v1]
  API --> SVC[Services: data, ML, causal, experiments, investigator, reports]
  SVC --> LIB[causalmind/ library<br/>planner, simulator]
  API --> DB[(PostgreSQL or SQLite)]
  SVC --> FS[(Parquet + model files)]
  API --> JOBS[Job runner: threads, or Celery + Redis]
  JOBS --> SVC
  SVC -.optional.-> LLM[Anthropic API]
```

Request path: security headers and request-ID middleware, rate limiting, JWT auth, then `org_ctx` (membership, role, per-org quota, usage record), then the service.
Tenancy: every tenant route is nested under `/orgs/{org_id}`; non-members get 404 (not 403) so existence is not leaked. Every query filters on `org_id`.

## Decision flow (the product thesis)
data → profile/clean → causal analysis (8 estimators, diagnostics, refutations, sensitivity) → intervention with prior belief and economics
→ what-if / value of information → experiment (design, assignment, analysis, SRM check) → predicted-vs-observed → belief update → report.

## Deliberate deviations from the 300-step roadmap
| Roadmap | Built | Why |
|---|---|---|
| React/Next frontend | Dependency-free SPA served by FastAPI | No build toolchain needed; fewer moving parts |
| pgvector + embeddings | TF-IDF retrieval (scikit-learn) | pgvector needs a Postgres extension; TF-IDF is adequate for small document sets, weaker on paraphrase |
| LangGraph | Plain tool-calling loop + shared evidence log | The graph is a fixed 4-tool loop; a framework adds no value yet |
| Stripe billing | `plan` field + per-plan quotas | Real billing needs a payment account |
