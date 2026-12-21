# Software Requirements Specification: CausalMind

## 1. Purpose
Help organisations decide which interventions actually improve an outcome, by separating causation from correlation, quantifying uncertainty, and closing the loop with experiments.

## 2. Users
Owner/admin (organisation, members, plan), analyst (data, models, analyses, experiments), viewer (read-only).

## 3. Functional requirements
| ID | Requirement | Implemented in |
|---|---|---|
| FR1 | Register, log in, JWT sessions, password change | `api/v1/auth.py` |
| FR2 | Organisations, role-based membership, invitations | `orgs.py` |
| FR3 | Projects scoping all assets | `orgs.py` |
| FR4 | Upload CSV/XLSX with validation; versioned datasets with lineage | `datasets.py`, `dataio.py` |
| FR5 | Profiling, quality score, cleaning suggestions, preprocessing pipelines | `profiling.py`, `preprocess.py` |
| FR6 | EDA, KPIs, relationships, charts | `eda.py` |
| FR7 | Train, tune, compare, version and serve ML models; SHAP | `ml.py`, `models.py` |
| FR8 | Clustering, anomaly detection, forecasting | `model_ops.py` |
| FR9 | Causal effect estimation with ≥6 methods, diagnostics, sensitivity, assumptions register | `causal_*.py` |
| FR10 | Competing-hypothesis ranking with verdicts | `causal_engine.rank_hypotheses` |
| FR11 | Counterfactual estimates with intervals | `causal.py` |
| FR12 | Interventions with cost/efficacy/value, break-even, value of information | `experiments.py` |
| FR13 | What-if scenarios with uncertainty (causal) and predictive what-if (labelled non-causal) | `experiments.py` |
| FR14 | Experiments: sample size, stable assignment, significance, CI, multiple-comparison correction, SRM check, predicted-vs-observed | `experiments.py` |
| FR15 | Investigator: question to cited, audited answer; document retrieval | `investigator.py` |
| FR16 | Reports (HTML/CSV), scheduled reports, notifications, email outbox | `reports.py` |
| FR17 | Usage metering, plan quotas, audit log | `common.py`, `deps.py` |

## 4. Non-functional requirements
| ID | Requirement | How verified |
|---|---|---|
| NFR1 | Tenant isolation | Cross-org tests return 404 on every resource family |
| NFR2 | Statistical validity | Estimators tested against known-truth simulations; CI coverage measured (38/40 at B=40); experiment power and type-I error simulated |
| NFR3 | Security: bcrypt, JWT, upload validation, rate limiting, CSP, no secrets in prod defaults | Tests + config guard |
| NFR4 | Portability: SQLite and PostgreSQL | Full suite passes on both |
| NFR5 | Reproducibility: seeds, lineage, versioned datasets and models | Tests |
| NFR6 | Honesty: analyses state assumptions; investigator claims audited against evidence | Audit tests |

## 5. Out of scope here
Real-time streaming, SSO, payment processing, native mobile apps, horizontal autoscaling.
