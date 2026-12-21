"""Command line:  python -m causalmind [run|validate] ..."""
import argparse
import json
import os

from . import pipeline as pp
from . import report


def main(argv=None):
    ap = argparse.ArgumentParser(prog="causalmind", description="CausalMind evidence-to-intervention demo")
    sub = ap.add_subparsers(dest="cmd")
    r = sub.add_parser("run", help="run the full loop on one simulated company and write a report")
    r.add_argument("--seed", type=int, default=7)
    r.add_argument("--boot", type=int, default=60, help="bootstrap resamples (more = tighter CIs, slower)")
    r.add_argument("--go-threshold", type=float, default=0.5, help="P(worthwhile) needed for GO (0.5 = risk-neutral)")
    r.add_argument("--out", default="outputs")
    r.add_argument("--monte-carlo", default=None, help="optional path to a monte-carlo JSON to include in the report")
    r.add_argument("--scenario", default=None, help="optional path to a stronger-confounding scenario JSON")
    v = sub.add_parser("validate", help="run the loop across many random companies")
    v.add_argument("--seeds", type=int, default=12)
    v.add_argument("--start", type=int, default=100)
    v.add_argument("--boot", type=int, default=20)
    v.add_argument("--go-threshold", type=float, default=0.5)
    v.add_argument("--late-effect", type=float, default=None, help="scenario: override true late-delivery effect (log-odds)")
    v.add_argument("--out", default="outputs")
    a = ap.parse_args(argv)
    if a.cmd in (None, "run"):
        a = a if a.cmd else ap.parse_args(["run"])
        os.makedirs(a.out, exist_ok=True)
        res = pp.run(pp.PipelineConfig(seed=a.seed, n_boot=a.boot, go_threshold=a.go_threshold))
        pp.save(res, os.path.join(a.out, "results.json"))
        mc = json.load(open(a.monte_carlo)) if a.monte_carlo else None
        scen = json.load(open(a.scenario)) if a.scenario else None
        path = os.path.join(a.out, "report.html")
        open(path, "w").write(report.build(res, mc, scen))
        print(f"\nwrote {path} and results.json")
    elif a.cmd == "validate":
        from .validation import monte_carlo
        os.makedirs(a.out, exist_ok=True)
        mc = monte_carlo(range(a.start, a.start + a.seeds), n_boot=a.boot, go_threshold=a.go_threshold, verbose=True,
                         **({"late_effect": a.late_effect} if a.late_effect is not None else {}))
        p = os.path.join(a.out, "monte_carlo.json")
        json.dump(mc, open(p, "w"), indent=1, default=float)
        print(f"wrote {p}")


if __name__ == "__main__":
    main()
