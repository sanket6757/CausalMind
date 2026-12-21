"""Self-contained HTML report (inline SVG, light/dark aware, no external dependencies)."""
from __future__ import annotations

import html

from .planner import CATALOG

CSS = """
:root{color-scheme:light;--bg:#f6f6f4;--surface:#fff;--ink:#191919;--ink2:#5f5f5f;--line:#e3e3e0;--grid:#ececea;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--good:#0b7a1f;--bad:#c4302b;--warn:#a86a00}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){color-scheme:dark;--bg:#111;--surface:#191919;--ink:#efefef;
--ink2:#9c9c9c;--line:#2e2e2e;--grid:#262626;--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#3fbf55;--bad:#ef6b67;--warn:#e0a030}}
:root[data-theme=dark]{color-scheme:dark;--bg:#111;--surface:#191919;--ink:#efefef;--ink2:#9c9c9c;--line:#2e2e2e;--grid:#262626;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--good:#3fbf55;--bad:#ef6b67;--warn:#e0a030}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,Segoe UI,Roboto,sans-serif}
main{max-width:980px;margin:0 auto;padding:32px 16px 64px}
h1{font-size:28px;margin:0 0 4px;letter-spacing:-.01em}h2{font-size:19px;margin:40px 0 4px}h3{font-size:15px;margin:0 0 6px}
.sub{color:var(--ink2);margin:0 0 12px}.lede{font-size:16px;max-width:70ch}
.card{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:16px;margin:12px 0;overflow-x:auto}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:10px;margin:18px 0}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:12px;padding:12px 14px}
.kpi b{display:block;font-size:22px;letter-spacing:-.01em;line-height:1.25;margin-bottom:2px}.kpi span{color:var(--ink2);font-size:13px}
table{width:100%;min-width:640px;border-collapse:collapse;font-size:13.5px}th,td{text-align:left;padding:7px 8px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--ink2);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.03em}td.n,th.n{text-align:right;font-variant-numeric:tabular-nums}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:12px;font-weight:600;border:1px solid var(--line)}
.t-good{color:var(--good)}.t-bad{color:var(--bad)}.t-warn{color:var(--warn)}.t-mute{color:var(--ink2)}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:13px;color:var(--ink2);margin:6px 0}
.legend i{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px;vertical-align:baseline}
svg{width:100%;min-width:640px;height:auto;display:block}svg text{fill:var(--ink2);font:12px system-ui,sans-serif}svg .v{fill:var(--ink)}
.note{color:var(--ink2);font-size:13px}.warn{border-left:3px solid var(--warn);padding-left:12px}
details{margin-top:8px}summary{cursor:pointer;color:var(--ink2);font-size:13px}
code{font-family:ui-monospace,Menlo,monospace;font-size:12.5px}
"""


def pct(x, d=1, sign=False):
    return f"{x:+.{d}%}" if sign else f"{x:.{d}%}"


def money(x):
    return f"-${abs(x):,.0f}" if x < 0 else f"${x:,.0f}"


def e(s):
    return html.escape(str(s))


VERDICT_CLASS = {"SUPPORTED": "t-good", "REJECTED": "t-bad", "MINOR": "t-warn", "FRAGILE": "t-warn",
                 "NO EVIDENCE": "t-mute", "GO": "t-good", "NO-GO": "t-bad", "PILOT": "t-warn",
                 "DEFER": "t-mute", "MONITOR": "t-mute", "DEPRIORITISE": "t-mute", "ACT WITHOUT PILOT": "t-good"}
VERDICT_ICON = {"SUPPORTED": "✓", "REJECTED": "✕", "MINOR": "–", "FRAGILE": "!", "NO EVIDENCE": "–", "GO": "✓",
                "NO-GO": "✕", "PILOT": "◇", "DEFER": "…", "MONITOR": "◦", "DEPRIORITISE": "–", "ACT WITHOUT PILOT": "✓"}


def tag(v):
    return f'<span class="tag {VERDICT_CLASS.get(v, "")}">{VERDICT_ICON.get(v, "")} {e(v)}</span>'


# ------------------------------------------------------------------------------ charts
def line_chart(monthly, events, w=920, h=250):
    ml, mr, mt, mb = 44, 16, 18, 30
    ks = sorted(monthly)
    ys = [monthly[k] for k in ks]
    lo, hi = 0.0, max(ys) * 1.25
    X = lambda i: ml + i * (w - ml - mr) / (len(ks) - 1)
    Y = lambda v: mt + (1 - (v - lo) / (hi - lo)) * (h - mt - mb)
    g = []
    step = 0.02 if hi > 0.08 else 0.01
    t = 0.0
    while t <= hi:
        g.append(f'<line x1="{ml}" x2="{w - mr}" y1="{Y(t):.1f}" y2="{Y(t):.1f}" stroke="var(--grid)"/>'
                 f'<text x="{ml - 8}" y="{Y(t) + 4:.1f}" text-anchor="end">{t:.0%}</text>')
        t += step
    for i, k in enumerate(ks):
        g.append(f'<text x="{X(i):.1f}" y="{h - 8}" text-anchor="middle">M{k}</text>')
    for k, label in events:
        if k in monthly:
            i = ks.index(k)
            g.append(f'<line x1="{X(i):.1f}" x2="{X(i):.1f}" y1="{mt}" y2="{h - mb}" stroke="var(--line)" stroke-dasharray="3 3"/>'
                     f'<text x="{X(i) + 4:.1f}" y="{mt + 10 + 14 * (events.index((k, label)) % 3)}">{e(label)}</text>')
    pts = " ".join(f"{X(i):.1f},{Y(v):.1f}" for i, v in enumerate(ys))
    g.append(f'<polyline points="{pts}" fill="none" stroke="var(--s1)" stroke-width="2" stroke-linejoin="round"/>')
    for i, (k, v) in enumerate(zip(ks, ys)):
        g.append(f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4" fill="var(--s1)" stroke="var(--surface)" stroke-width="2">'
                 f'<title>Month {k}: churn {v:.2%}</title></circle>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Monthly churn rate">{"".join(g)}</svg>'


def dot_plot(hyps, posteriors, truth, w=920):
    """Per hypothesis: raw gap, adjusted estimate (CI), pilot estimate (CI), true effect."""
    rows = len(hyps)
    rh, ml, mr, mt, mb = 74, 170, 24, 16, 34
    h = mt + rows * rh + mb
    vals = [0.0]
    for x in hyps:
        vals += [x["naive"], x["ci_lo"], x["ci_hi"]]
    for p in posteriors.values():
        vals += [p["pilot_effect"] - 1.96 * p["pilot_se"], p["pilot_effect"] + 1.96 * p["pilot_se"]]
    lo, hi = min(vals) - 0.01, max(vals) + 0.015
    X = lambda v: ml + (v - lo) / (hi - lo) * (w - ml - mr)
    g = []
    t = round(lo / 0.02) * 0.02
    while t <= hi:
        g.append(f'<line x1="{X(t):.1f}" x2="{X(t):.1f}" y1="{mt}" y2="{h - mb}" stroke="{"var(--ink2)" if abs(t) < 1e-9 else "var(--grid)"}"/>'
                 f'<text x="{X(t):.1f}" y="{h - 12}" text-anchor="middle">{"0%" if abs(t) < 1e-9 else format(t, "+.0%")}</text>')
        t += 0.02
    for i, x in enumerate(hyps):
        y0 = mt + i * rh + rh / 2
        g.append(f'<text class="v" x="{ml - 12}" y="{y0 + 4:.1f}" text-anchor="end">{e(x["label"])}</text>')
        # raw
        g.append(f'<circle cx="{X(x["naive"]):.1f}" cy="{y0 - 18:.1f}" r="5" fill="var(--s2)"><title>{e(x["label"])}: raw gap {x["naive"]:+.2%}</title></circle>')
        # adjusted CI
        g.append(f'<line x1="{X(x["ci_lo"]):.1f}" x2="{X(x["ci_hi"]):.1f}" y1="{y0:.1f}" y2="{y0:.1f}" stroke="var(--s1)" stroke-width="2"/>'
                 f'<circle cx="{X(x["aipw"]):.1f}" cy="{y0:.1f}" r="5" fill="var(--s1)"><title>{e(x["label"])}: adjusted {x["aipw"]:+.2%} (95% CI {x["ci_lo"]:+.2%} to {x["ci_hi"]:+.2%})</title></circle>')
        p = posteriors.get(x["treatment"])
        if p:
            a, b = p["pilot_effect"] - 1.96 * p["pilot_se"], p["pilot_effect"] + 1.96 * p["pilot_se"]
            g.append(f'<line x1="{X(a):.1f}" x2="{X(b):.1f}" y1="{y0 + 18:.1f}" y2="{y0 + 18:.1f}" stroke="var(--s3)" stroke-width="2"/>'
                     f'<circle cx="{X(p["pilot_effect"]):.1f}" cy="{y0 + 18:.1f}" r="5" fill="var(--s3)"><title>{e(x["label"])}: pilot {p["pilot_effect"]:+.2%} (95% CI {a:+.2%} to {b:+.2%})</title></circle>')
        tr = truth.get(x["treatment"])
        if tr:
            tx = X(tr["true_att"])
            g.append(f'<path d="M{tx:.1f},{y0 - 28:.1f} l5,5 l-5,5 l-5,-5 z" fill="var(--ink)" transform="translate(0,{0})"><title>Ground truth {tr["true_att"]:+.2%}</title></path>'
                     f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{y0 - 18:.1f}" y2="{y0 + 26:.1f}" stroke="var(--ink)" stroke-dasharray="2 3" opacity=".55"/>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Effect estimates by method">{"".join(g)}</svg>'


def hbars(rows, w=920, fmt=lambda v: f"{v:.1%}", colors=("var(--s2)", "var(--s1)"), ml=190):
    """rows: [(label, [v1, v2...])] grouped horizontal bars with direct value labels."""
    mr = 70
    gh = 14
    n = len(rows[0][1])
    block = n * gh + 14
    h = len(rows) * block + 16
    mx = max(max(v) for _, v in rows) * 1.05 or 1
    X = lambda v: ml + v / mx * (w - ml - mr)
    g = []
    for i, (lab, vs) in enumerate(rows):
        y = 8 + i * block
        g.append(f'<text class="v" x="{ml - 10}" y="{y + n * gh / 2 + 4:.1f}" text-anchor="end">{e(lab)}</text>')
        for j, v in enumerate(vs):
            x1 = X(max(v, 0))
            g.append(f'<rect x="{ml}" y="{y + j * gh:.1f}" width="{max(x1 - ml, 1):.1f}" height="{gh - 3}" rx="3" fill="{colors[j % len(colors)]}">'
                     f'<title>{e(lab)}: {fmt(v)}</title></rect>'
                     f'<text x="{x1 + 6:.1f}" y="{y + j * gh + 10:.1f}">{fmt(v)}</text>')
    return f'<svg viewBox="0 0 {w} {h}" role="img">{"".join(g)}</svg>'


# ------------------------------------------------------------------------------ report
def _mc_section(n, mc, title, sub, reading):
    o = [f"<h2>{n}. {e(title)}</h2><p class='sub'>{e(sub)} ({mc['n_seeds']} seeds, {mc.get('n_boot', '?')} bootstrap resamples per fit.)</p>"]
    o.append("<div class='card'><table><thead><tr><th>Strategy</th><th class='n'>Mean net value</th><th class='n'>Mean regret vs oracle</th><th class='n'>Funded exactly the right set</th><th class='n'>Funded the null driver</th></tr></thead><tbody>")
    for r in sorted(mc["strategies"], key=lambda r: -r["mean_net"]):
        b = "b" if r["strategy"].startswith("CausalMind") else "span"
        o.append(f"<tr><td><{b}>{e(r['strategy'])}</{b}></td><td class='n'>{money(r['mean_net'])}</td><td class='n'>{money(r['mean_regret'])}</td>"
                 f"<td class='n'>{r['exact_match']:.0%}</td><td class='n'>{r['funded_null']:.0%}</td></tr>")
    o.append("</tbody></table></div><div class='card'><table><thead><tr><th>Driver</th><th class='n'>Raw error</th><th class='n'>Adjusted error</th><th class='n'>Pilot error</th>"
             "<th class='n'>Adjusted-CI coverage</th></tr></thead><tbody>")
    for r in mc["estimates"]:
        pe = "–" if r["pilot_mae"] != r["pilot_mae"] else pct(r["pilot_mae"], 2)
        o.append(f"<tr><td>{e(r['treatment'])}</td><td class='n'>{pct(r['naive_mae'], 2)}</td><td class='n'>{pct(r['adjusted_mae'], 2)}</td>"
                 f"<td class='n'>{pe}</td><td class='n'>{r['ci_coverage']:.0%}</td></tr>")
    o.append("</tbody></table><p class='note'>Errors are mean absolute error in churn probability among the exposed. Coverage is the share of seeds where the 95% interval contained the true effect "
             "(understated for well-specified drivers because only a few bootstrap resamples were used here).</p></div>")
    o.append(f"<div class='card warn'><b>Reading this.</b> {e(reading)}</div>")
    return "".join(o)


def build(res: dict, mc: dict | None = None, scen: dict | None = None) -> str:
    hyps = res["hypotheses"]
    dec = res["decomposition"]
    post = res["posteriors"]
    truth = res["truth"]
    roll = res["rollout"]
    strat = res["strategies"]
    cs = res["candidates"]
    cm = strat["CausalMind (pilot, update, roll out)"]
    itt = roll.get("itt")
    econ = roll.get("economics", {})
    pre, postm = res["config"]["pre_months"], res["config"]["post_months"]

    sup = [h["label"] for h in hyps if h["verdict"] == "SUPPORTED"]
    rej = [h["label"] for h in hyps if h["verdict"] in ("REJECTED", "MINOR")]
    kpis = [
        (f"{pct(dec['pre_rate'])} → {pct(dec['post_rate'])}", "monthly churn, before vs after the rise"),
        (f"{len(sup)} of {len(hyps)} supported", "drivers: " + (", ".join(sup) or "none")),
        (f"{len(rej)} rejected or minor", "drivers: " + (", ".join(rej) or "none")),
    ]
    if itt:
        kpis.append((pct(itt["reduction"], 2), f"measured churn reduction vs holdout (predicted {pct(roll['predicted_itt_reduction'], 2)})"))
        kpis.append((money(econ["net_value"]), "measured net value of the rollout"))

    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
           f"<title>CausalMind run report</title><style>{CSS}</style></head><body><main>"]
    out.append("<h1>CausalMind</h1><p class='sub'>Evidence-to-intervention report on a simulated subscription company "
               "(ground truth known, so every claim below is scored)</p>")
    out.append("<p class='lede'>Churn rose. The engine proposed four competing explanations, estimated each one's causal "
               "effect with uncertainty, chose which fixes were worth testing, ran randomized pilots, updated its beliefs, "
               "rolled out the winners with a holdout, and measured what happened.</p>")
    out.append("<div class='kpis'>" + "".join(f"<div class='kpi'><b>{e(a)}</b><span>{e(b)}</span></div>" for a, b in kpis) + "</div>")

    # 1 observe
    out.append("<h2>1. What changed</h2><p class='sub'>Monthly churn across 12 months; dashed lines mark when each operational regime shifted.</p>")
    ev = [(5, "price rollout"), (6, "delivery slips"), (8, "defect spike")]
    out.append("<div class='card'>" + line_chart({int(k): v for k, v in res["monthly_churn"].items()}, ev) + "</div>")

    # 2 explain
    out.append("<h2>2. Competing explanations</h2><p class='sub'>Raw gap versus effect after adjusting for confounders (backdoor set chosen from the causal graph), with a bootstrap 95% interval.</p>")
    out.append("<div class='card'><div class='legend'><span><i style='background:var(--s2)'></i>Raw gap</span>"
               "<span><i style='background:var(--s1)'></i>Adjusted (95% CI)</span>"
               "<span><i style='background:var(--s3)'></i>Randomized pilot (95% CI)</span>"
               "<span><i style='background:var(--ink);border-radius:2px;transform:rotate(45deg)'></i>Ground truth (simulator only)</span></div>"
               + dot_plot(hyps, post, truth) + "</div>")
    out.append("<div class='card'><table><thead><tr><th>Driver</th><th>Verdict</th><th class='n'>Raw</th><th class='n'>Adjusted</th><th>95% CI</th>"
               "<th class='n'>E-value</th><th>Refutation checks</th></tr></thead><tbody>")
    for h in hyps:
        chk = " ".join(("✓ " if v["passed"] else "✕ ") + k.replace("_", " ") for k, v in h["refutations"].items())
        out.append(f"<tr><td><b>{e(h['label'])}</b><br><span class='note'>adjusted for {e(', '.join(h['adjustment_set']))}</span></td>"
                   f"<td>{tag(h['verdict'])}</td><td class='n'>{pct(h['naive'], 1, True)}</td><td class='n'>{pct(h['aipw'], 1, True)}</td>"
                   f"<td>{pct(h['ci_lo'], 1, True)} to {pct(h['ci_hi'], 1, True)}</td><td class='n'>{h['e_value']:.1f}</td><td class='note'>{e(chk)}</td></tr>"
                   f"<tr><td colspan='7' class='note'>{e(h['rationale'])}</td></tr>")
    out.append("</tbody></table></div>")

    rows = [(r["label"], [max(r["naive"], 0), max(r["adjusted"], 0)]) for r in dec["rows"]]
    out.append(f"<h3 style='margin-top:20px'>How much of the {pct(dec['rise'], 2)} rise does each driver explain?</h3>"
               "<p class='sub'>Effect × change in how many customers are exposed (months "
               f"{pre[0]}–{pre[-1]} vs {postm[0]}–{postm[-1]}). Unexplained remainder (season, mix, noise): {pct(dec['unexplained'], 2, True)}.</p>")
    out.append("<div class='card'><div class='legend'><span><i style='background:var(--s2)'></i>Using raw gaps</span>"
               "<span><i style='background:var(--s1)'></i>Using adjusted effects</span></div>"
               + hbars(rows, fmt=lambda v: f"{v:.2%}") + "</div>")

    # 3 decide
    out.append("<h2>3. Which fixes are worth testing first?</h2><p class='sub'>Value of information: how much money the uncertainty could cost per year, "
               "given each fix's cost, efficacy and break-even effect. Observational estimates are treated as a prior with extra spread for unmeasured confounding.</p>")
    out.append("<div class='card'><table><thead><tr><th>Intervention</th><th class='n'>Break-even effect</th><th class='n'>Prior estimate</th>"
               "<th class='n'>P(worthwhile)</th><th class='n'>Value of resolving ($/yr)</th><th>Pilot</th><th>Plan</th></tr></thead><tbody>")
    for c in cs:
        out.append(f"<tr><td><b>{e(c['intervention']['name'])}</b><br><span class='note'>${c['intervention']['cost_per_exposed']:.0f}/customer, "
                   f"{c['intervention']['efficacy']:.0%} efficacy</span></td><td class='n'>{pct(c['breakeven'])}</td>"
                   f"<td class='n'>{pct(c['prior_mean'], 1, True)} ± {pct(1.96 * c['prior_sd'])}</td><td class='n'>{c['p_worthwhile']:.0%}</td>"
                   f"<td class='n'>{money(c['evpi_annual'])}</td><td>{c['pilot_n_per_arm']:,}/arm, ~{c['pilot_months']:.1f} mo</td><td>{tag(c['action'])}</td></tr>")
    out.append("</tbody></table></div>")

    # 4 experiment
    out.append("<h2>4. Experiments and belief updates</h2><p class='sub'>Randomized pilots among exposed customers: remediate vs status quo. "
               "The pilot result is combined with the observational prior (normal–normal update). GO when the posterior says the fix more likely than not pays for itself.</p>")
    out.append("<div class='card'><table><thead><tr><th>Intervention</th><th class='n'>Observational</th><th class='n'>Pilot (±95%)</th><th class='n'>Posterior</th>"
               "<th class='n'>Break-even</th><th class='n'>P(worthwhile)</th><th>Decision</th><th class='n'>Ground truth</th></tr></thead><tbody>")
    for t, p in post.items():
        tr = truth[t]
        cc = " <span class='note'>(close call)</span>" if p.get("close_call") else ""
        out.append(f"<tr><td><b>{e(CATALOG[t].name)}</b></td><td class='n'>{pct(p['prior_mean'], 1, True)}</td>"
                   f"<td class='n'>{pct(p['pilot_effect'], 1, True)} ± {pct(1.96 * p['pilot_se'])}</td><td class='n'>{pct(p['post_mean'], 1, True)}</td>"
                   f"<td class='n'>{pct(p['breakeven'])}</td><td class='n'>{p['p_worthwhile']:.0%}</td><td>{tag(p['decision'])}{cc}</td>"
                   f"<td class='n'>{pct(tr['true_att'], 1, True)}</td></tr>")
    out.append("</tbody></table></div>")

    # 5/6 act + measure
    out.append("<h2>5. Rollout and measurement</h2>")
    if itt:
        out.append(f"<p class='sub'>Rolled out {e(', '.join(CATALOG[t].name for t in res['go']))} in months {roll['months'][0]}–{roll['months'][1]} with a randomized holdout.</p>")
        ex = roll["exposed"]
        out.append("<div class='card'><table><thead><tr><th></th><th class='n'>Holdout churn</th><th class='n'>Treated churn</th><th class='n'>Reduction</th><th>95% CI</th></tr></thead><tbody>"
                   f"<tr><td>All customers (intent-to-treat)</td><td class='n'>{pct(itt['churn_holdout'], 2)}</td><td class='n'>{pct(itt['churn_treated'], 2)}</td>"
                   f"<td class='n'><b>{pct(itt['reduction'], 2)}</b></td><td>{pct(itt['lo'], 2)} to {pct(itt['hi'], 2)}</td></tr>"
                   f"<tr><td>Exposed customers only</td><td class='n'>–</td><td class='n'>–</td><td class='n'><b>{pct(ex['reduction'], 2)}</b></td><td>{pct(ex['lo'], 2)} to {pct(ex['hi'], 2)}</td></tr>"
                   "</tbody></table><p class='note'>Predicted reduction from the posteriors: "
                   f"<b>{pct(roll['predicted_itt_reduction'], 2)}</b>. Net of intervention costs the rollout is worth <b>{money(econ['net_value'])}</b> "
                   f"({econ['avoided_churners']:.0f} churners avoided at ${res['config']['ltv']:,.0f} each, cost {money(econ['cost'])}).</p></div>")
    else:
        out.append("<p class='sub'>No intervention cleared the bar; nothing was rolled out.</p>")

    # 7 score
    out.append("<h2>6. Scoring against ground truth</h2><p class='sub'>Net value of each strategy over the rollout window, computed from the simulator's true effects (this is what only a simulation can tell you). Scored on the full population with no holdout, so it is higher than the sampled, holdout-based figure in section 5.</p>")
    srows = sorted(strat.items(), key=lambda kv: -kv[1]["net"])
    out.append("<div class='card'>" + hbars([(k, [max(v["net"], 0)]) for k, v in srows], fmt=money, colors=("var(--s1)",), ml=330) +
               "<table><thead><tr><th>Strategy</th><th>Funds</th><th class='n'>Net value</th><th class='n'>Churners avoided</th><th class='n'>Cost</th></tr></thead><tbody>")
    for k, v in srows:
        out.append(f"<tr><td>{'<b>' if k.startswith('CausalMind') else ''}{e(k)}{'</b>' if k.startswith('CausalMind') else ''}</td><td>{e(', '.join(v['treatments']) or '–')}</td>"
                   f"<td class='n'>{money(v['net'])}</td><td class='n'>{v['avoided']:.0f}</td><td class='n'>{money(v['cost'])}</td></tr>")
    out.append("</tbody></table></div>")

    n = 7
    if mc:
        out.append(_mc_section(n, mc, "Does it hold up across many different companies?",
            "Same structural equations, different random draws. One run can flatter or punish; this is the honest view.",
            "In this base world, simply using the adjusted observational estimates is as good as an oracle, and the full pilot loop does worse. "
            "Late delivery's true effect (about 4 points) is above its break-even (about 3 points) even though the observational number is inflated, "
            "so the bias never changes the decision, and the pilots only add sampling noise. What the pilots do improve is the size of the estimate: "
            "late-delivery error falls from about 3.0 to 1.0 points."))
        n += 1
    if scen:
        out.append(_mc_section(n, scen, "When does experimenting pay? A stronger hidden confounder",
            "Post-hoc scenario, chosen after seeing the base result: late delivery's true effect is lowered so it sits below break-even while the confounded observational "
            "estimate still sits above it. Same 12-seed protocol, different seeds.",
            "Here the observational estimate recommends a fix that loses money. The pilot loop catches that more often and ends with higher mean net value and lower regret than "
            "adjusted-only, but it is still well short of the oracle because each pilot is a noisy, finite sample. Experiments pay when bias is large enough to cross the break-even line."))

    out.append("<h2>Assumptions and limits</h2><div class='card warn'><ul>"
               "<li>Every causal claim is conditional on the assumed graph. Unmeasured confounding is not testable from observational data; the E-value says how strong it would have to be, and only experiments remove it.</li>"
               "<li>Late delivery shows the failure mode: a hidden factor (account attention) inflates the adjusted estimate, adjusted intervals miss the truth, and the pilot corrects it.</li>"
               "<li>Pilot effects assume the pilot population resembles the rollout population and no spillover between customers.</li>"
               "<li>Bootstrap intervals use a modest number of resamples; effects below the materiality threshold are labelled MINOR rather than acted on.</li>"
               "<li>All data is simulated. Results show the method behaves as designed when its assumptions hold; they are not evidence about any real company.</li></ul></div>")
    out.append("</main></body></html>")
    return "".join(out)
