# CausalMind

**An evidence-to-intervention engine.** Observe a metric move, generate competing causal explanations, estimate each one's effect with uncertainty, decide which fixes are worth testing, run the experiment, update beliefs, roll out with a holdout, and measure what actually happened.

This repository is a complete, runnable prototype of that loop. It runs on a **simulated subscription company whose true causal structure is known**, so every estimate and every decision can be scored against ground truth. That is the part real data can never give you.

```
OBSERVE -> EXPLAIN -> DECIDE -> EXPERIMENT -> ACT -> MEASURE -> SCORE
 churn     competing   rank by     randomized    roll out   holdout    vs ground
 rose      hypotheses  value of    pilots +      with       comparison truth
           + CIs       information Bayesian      holdout
                                   update
```

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                      # 24 tests, ~20 s
python -m causalmind run                 # full loop on one company -> outputs/report.html, results.json
python -m causalmind validate --seeds 12 # many companies -> outputs/monte_carlo.json
python -m causalmind validate --seeds 12 --late-effect 0.25 --start 60 --out outputs/scenario   # stronger hidden confounder
python -m causalmind run --monte-carlo outputs/monte_carlo_main.json --scenario outputs/monte_carlo_scenario.json
```

Open `outputs/report.html` (light/dark aware, works on a phone). To run the *explain* step on your own data, see `examples/analyze_csv.py`.

## The simulated company (the test bed)

| Driver | Truth | Why it is hard |
|---|---|---|
| Price increase | real, +3.7 pts churn | Targeted at loyal high-usage accounts, so the **raw gap understates** harm (+0.9 pts) |
| Late delivery | real, +4.1 pts | An **unmeasured** factor (account attention) lowers both lateness and churn, so even adjusted estimates are biased up (~+6.5 pts) |
| Product defect | real, +9.1 pts | Straightforward once adjusted for segment and tenure |
| Slow support | **zero** | Correlates with churn only because defects create tickets, tickets slow responses |

Churn rises from about 7.5% to 10.0% over 12 months as the price rollout, delivery slippage and a defect spike arrive in turn.

## How it works

| Module | Job |
|---|---|
| `graph.py` | Causal graph, d-separation, backdoor criterion, adjustment-set search. Refuses to run if a needed parent is unobserved. |
| `estimators.py` | Raw gap, outcome regression and **doubly robust AIPW** for the effect on the exposed (ATT); bootstrap CIs; E-value sensitivity; placebo / random-common-cause / subset **refutation tests**. |
| `engine.py` | Turns estimates into verdicts (SUPPORTED / MINOR / REJECTED / FRAGILE) and decomposes the churn rise by driver. |
| `planner.py` | Break-even effect for each fix, **expected value of perfect information**, pilot sizing by power analysis, normal-normal Bayesian update, GO / NO-GO. |
| `simulator.py` | Structural causal model with hidden truth, randomized pilots, rollouts with holdout, and ground-truth plan scoring. |
| `pipeline.py` | The whole loop. `validation.py` repeats it over many seeds. `report.py` writes the HTML report. |

Key design choices:
- Observational estimates are treated as a **prior with extra spread for unmeasured confounding**, never as the answer.
- Whether to run a pilot is a **value-of-information** question, gated by how long the pilot would take.
- GO means the posterior mean exceeds break-even (risk-neutral). `--go-threshold 0.8` encodes risk aversion.
- Effects below a materiality threshold (1.5 pts) are labelled MINOR instead of being funded on statistical significance alone.

## What the results show (honestly)

**Single run (seed 7).** Raw gaps mislead in both directions. Adjustment recovers the price effect (+0.9 → +3.5 pts; truth +3.7). The pilot corrects late delivery (+6.5 observational → +4.0 experimental; truth +4.1), correctly rejects the price rollback as below break-even, and the rollout's measured churn reduction (1.88%, CI 0.97–2.78) is close to the predicted 2.12%.

**Across 12 random companies, base world.** Estimating, then acting on adjusted observational effects alone, essentially matches an oracle (regret about $500 per run). The full pilot loop does *worse* (regret about $44k), because here the confounding bias never flips a decision and each pilot adds sampling noise. Pilots do cut late-delivery error from about 3.0 to 1.0 pts. Correlation-driven playbooks lose about $77k and fund the null driver 33% of the time; "fix everything" funds it every time.

**Stronger-confounder scenario** (post-hoc, 12 other seeds; late delivery's true effect set below break-even while the biased estimate stays above): the pilot loop wins, with mean net value of $202k versus $171k for adjusted-only and regret of $57k versus $88k. It still falls short of the oracle.

Takeaway: **experiments pay when the plausible bias is large enough to cross a break-even line**, which the planner should check before spending on a pilot. They do not pay automatically.

Other findings worth knowing:
- Adjusted 95% intervals **never** covered the truth for late delivery (hidden confounder). Observational CIs are only as good as the graph.
- With the base seed, slow support came out marginally "significant" (+0.8 pts). That is expected about 1 time in 20 for a null effect; the materiality threshold labels it MINOR. Across seeds it was never called SUPPORTED.
- Early versions encoded `ticket_count` linearly, which left residual bias; capped dummies for counts fixed part of it.

## Limits

- All data is synthetic. This shows the method behaves as designed when its assumptions hold, not that it works on any real company.
- Conclusions are conditional on the assumed graph. Unmeasured confounding cannot be tested away; the E-value only quantifies how strong it would need to be.
- Pilots assume the pilot population resembles the rollout population and no spillovers.
- Monte Carlo runs used 12 bootstrap resamples per fit for speed, so CI coverage for well-specified drivers is understated.
- The graph is supplied by hand. Causal discovery or LLM-proposed edges (for human review) are natural extensions, as are continuous treatments, heterogeneous effects, and sequential/bandit experiments.

## Layout

```
causalmind/   package (graph, estimators, engine, planner, simulator, pipeline, validation, report, CLI)
tests/        24 tests (d-separation, backdoor, estimator bias, planner math, end-to-end smoke)
examples/     analyze_csv.py + sample data/graph
outputs/      report.html, results.json, monte_carlo_main.json, monte_carlo_scenario.json
```


---
# CausalMind platform (backend + web app)

The `causalmind/` library above is the research core. `backend/` is a multi-tenant FastAPI service built on it, and `frontend/` is a dependency-free web app served by the backend.

## Run locally
```bash
pip install -r backend/requirements.txt
cd backend
alembic upgrade head          # creates the SQLite database
uvicorn app.main:app --port 8000   # app at http://localhost:8000, API docs at /docs
```
Optional: `CM_ANTHROPIC_API_KEY` enables the LLM investigator (otherwise a deterministic rule-based planner runs). `.env.example` lists the settings. With Docker (untested here): `docker compose -f docker/docker-compose.yml --env-file .env up --build`.

## Tests
`python -m pytest tests` (library, 24) and `cd backend && python -m pytest tests` (79; set `CM_TEST_DATABASE_URL` to run on PostgreSQL).

## Documents
`docs/status-matrix.md` (all 300 roadmap steps, honestly graded), `srs.md`, `architecture.md`, `er-diagram.md`, `test-report.md`.

## Known limits
Causal estimates are observational and conditional on the assumptions recorded with each analysis; confirm with an experiment. Retrieval is TF-IDF, not embeddings. Deployment, Celery/Redis, SMTP, Docker and CI files were written but not run here.
