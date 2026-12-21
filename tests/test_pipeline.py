import json
from causalmind import pipeline as pp


def test_end_to_end_smoke(tmp_path):
    cfg = pp.PipelineConfig(seed=7, n_boot=8, rollout_months=3)
    res = pp.run(cfg, verbose=False)
    for key in ["hypotheses", "decomposition", "candidates", "posteriors", "rollout", "strategies", "truth"]:
        assert key in res
    verdicts = {h["treatment"]: h["verdict"] for h in res["hypotheses"]}
    assert verdicts["product_defect"] == "SUPPORTED"
    assert verdicts["slow_support"] in ("MINOR", "REJECTED", "NO EVIDENCE", "SUPPORTED")
    # strategies are scored against the same oracle: nothing beats the oracle by more than noise
    oracle = res["strategies"]["Oracle (knows true effects)"]["net"]
    assert all(v["net"] <= oracle + 1e-6 for v in res["strategies"].values())
    assert res["strategies"]["Do nothing"]["net"] == 0
    out = tmp_path / "r.json"
    pp.save(res, str(out))
    assert json.loads(out.read_text())["config"]["seed"] == 7


def test_decomposition_sums():
    res = pp.run(pp.PipelineConfig(seed=7, n_boot=6, rollout_months=2), verbose=False)
    d = res["decomposition"]
    assert abs(d["explained"] + d["unexplained"] - d["rise"]) < 1e-9
