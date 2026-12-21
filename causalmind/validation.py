"""Monte Carlo validation: does the loop actually beat the alternatives, across many companies?

Each seed is a different random company (same structural equations, different draws).
We score, against ground truth:
  * decision accuracy  - did the strategy fund exactly the interventions that truly pay off?
  * net value / regret - value of each strategy vs the oracle that knows the true effects
  * estimate error     - observational vs experimental error on effect sizes
  * CI coverage        - do the 95% intervals contain the truth at (about) the nominal rate?
  * false positives    - how often is the null driver (slow support) wrongly funded?
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import pipeline as pp


def monte_carlo(seeds, n_boot: int = 15, verbose: bool = False, go_threshold: float = 0.5, **cfg_kwargs) -> dict:
    rows_strat, rows_est, rows_dec = [], [], []
    for s in seeds:
        r = pp.run(pp.PipelineConfig(seed=int(s), n_boot=n_boot, go_threshold=go_threshold, **cfg_kwargs), verbose=False)
        oracle = set(r["strategies"]["Oracle (knows true effects)"]["treatments"])
        oracle_net = r["strategies"]["Oracle (knows true effects)"]["net"]
        for name, v in r["strategies"].items():
            picked = set(v["treatments"])
            rows_strat.append({"seed": s, "strategy": name, "net": v["net"], "regret": oracle_net - v["net"],
                               "exact_match": picked == oracle, "funded_null": "slow_support" in picked})
        for t, tr in r["truth"].items():
            rows_est.append({"seed": s, "treatment": t, "naive_err": tr["naive_error"],
                             "adjusted_err": tr["adjusted_error"], "pilot_err": tr["pilot_error"],
                             "posterior_err": tr["posterior_error"], "covers": tr["ci_covers_truth"]})
        hyp = {h["treatment"]: h for h in r["hypotheses"]}
        for t in hyp:
            rows_dec.append({"seed": s, "treatment": t, "verdict": hyp[t]["verdict"]})
        if verbose:
            print(f"seed {s}: go={r['go']} oracle={sorted(oracle)}")
    S, E, D = pd.DataFrame(rows_strat), pd.DataFrame(rows_est), pd.DataFrame(rows_dec)
    strat = S.groupby("strategy").agg(mean_net=("net", "mean"), mean_regret=("regret", "mean"),
                                      exact_match=("exact_match", "mean"), funded_null=("funded_null", "mean"))
    est = E.groupby("treatment").agg(naive_mae=("naive_err", lambda x: x.abs().mean()),
                                     adjusted_mae=("adjusted_err", lambda x: x.abs().mean()),
                                     pilot_mae=("pilot_err", lambda x: x.abs().mean()),
                                     posterior_mae=("posterior_err", lambda x: x.abs().mean()),
                                     ci_coverage=("covers", "mean"), n_pilots=("pilot_err", "count"))
    null_fp = float((D[(D.treatment == "slow_support")].verdict == "SUPPORTED").mean())
    return {"n_seeds": len(list(seeds)), "n_boot": n_boot, "scenario": cfg_kwargs, "strategies": strat.reset_index().to_dict("records"),
            "estimates": est.reset_index().to_dict("records"), "null_driver_called_supported": null_fp}
