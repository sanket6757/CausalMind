"""Run the CausalMind explain step on your own data (no simulator).

    python examples/analyze_csv.py data.csv graph.json --outcome churned \
        --treatments price_increase late_delivery --boot 100

data.csv   one row per customer; binary treatment columns and a binary outcome column.
           Columns named segment/region are treated as categorical, `month` as a period index,
           `ticket_count` as a count; everything else numeric.
graph.json {"edges": [["segment","price_increase"], ["price_increase","churned"], ...]}
           Your assumed causal graph over OBSERVED variables. Every parent of each treatment
           must be a column in the data, otherwise the backdoor check refuses to run.
"""
import argparse
import json
import sys

import pandas as pd

sys.path.insert(0, __file__.rsplit("/examples", 1)[0])
from causalmind.engine import decompose_rise, evaluate_hypotheses  # noqa: E402
from causalmind.graph import CausalGraph  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("graph")
    ap.add_argument("--outcome", default="churned")
    ap.add_argument("--treatments", nargs="+", required=True)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--pre", nargs="*", type=int, help="months before the change (enables decomposition)")
    ap.add_argument("--post", nargs="*", type=int, help="months after the change")
    a = ap.parse_args()

    df = pd.read_csv(a.csv)
    graph = CausalGraph([tuple(e) for e in json.load(open(a.graph))["edges"]])
    hyps = evaluate_hypotheses(df, graph, a.treatments, outcome=a.outcome, observed=list(df.columns), n_boot=a.boot)
    for h in hyps:
        print(f"{h.label:24s} {h.verdict:11s} raw {h.naive:+.1%} adjusted {h.aipw:+.1%} "
              f"[{h.ci_lo:+.1%},{h.ci_hi:+.1%}]  E-value {h.e_value:.1f}\n    {h.rationale}")
    if a.pre and a.post:
        d = decompose_rise(df, hyps, a.pre, a.post, outcome=a.outcome)
        print(f"\nchurn {d['pre_rate']:.2%} -> {d['post_rate']:.2%}; explained {d['explained']:+.2%}, unexplained {d['unexplained']:+.2%}")
        for r in d["rows"]:
            print(f"  {r['label']:24s} {r['adjusted']:+.2%}")


if __name__ == "__main__":
    main()
