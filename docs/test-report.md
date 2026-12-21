# Test report (2026-12-21)

| Suite | Result | Notes |
|---|---|---|
| Library (`tests/`) | 24 passed | Core simulation, estimators, planner |
| Backend on SQLite | 79 passed | ~70 s |
| Backend on PostgreSQL 16 (UTF-8 DB) | 79 passed | ~48 s |
| Alembic | up/down/up OK, `alembic check` reports no drift | SQLite and Postgres |
| Browser smoke (Chromium) | register, upload, causal, investigate, experiments, reports ran with no JS errors and no failing API calls | Plotly charts NOT rendered: CDN blocked in the sandbox |

## What the tests establish
- Estimators recover known effects (truth 2.0; naive 3.5, adjusted 2.0 to 2.2); DiD and IV recover theirs.
- 95% intervals covered the truth in 38 of 40 simulated datasets.
- Experiment sample-size formula gives ~80% simulated power; false-positive rate stays near 5%; Welch p-values match SciPy.
- Investigator ranks a true cause SUPPORTED and a confounded one not; the audit catches a fabricated number, uncited claim and fake reference.

## Defects found by testing (all fixed)
Binary column paired with itself in EDA; pandas 3 `str` dtype skipped date parsing; stratification crash on constant propensity; percentile bootstrap undercoverage at small B; investigator did not adjust for other candidates (a confounder was excluded as a covariate, so a spurious cause looked supported); investigator matched column `t` inside the word "what"; an earlier "Postgres" run was actually SQLite, and a later one used a SQL_ASCII database that rejected "→".

## Not tested
Celery with a real Redis; SMTP delivery; the Anthropic API with a real key (tested only against a mocked transport); Docker image build and compose; GitHub Actions workflow; load/performance beyond n≈12k rows; penetration testing.
