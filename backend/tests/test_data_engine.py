import io

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.datasets import load_iris, load_wine

from conftest import register


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def upload(client, h, org, project, df_or_bytes, name="data.csv"):
    raw = csv_bytes(df_or_bytes) if isinstance(df_or_bytes, pd.DataFrame) else df_or_bytes
    return client.post(f"/api/v1/orgs/{org}/projects/{project}/datasets", headers=h, files={"file": (name, raw)})


@pytest.fixture
def proj(client, user):
    p = client.post(f"/api/v1/orgs/{user['org']}/projects", json={"name": "p"}, headers=user["h"]).json()
    return {**user, "project": p["id"]}


def messy():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"age": rng.integers(18, 80, 300).astype(float), "income": rng.lognormal(10, .5, 300),
                       "city": rng.choice(["Pune", "Mumbai", "Delhi"], 300), "joined": pd.date_range("2022-01-01", periods=300).astype(str),
                       "churned": rng.integers(0, 2, 300)})
    df.loc[5:30, "age"] = np.nan
    df.loc[40, "income"] = 1e8                     # extreme outlier
    df.loc[50, "city"] = "?"                      # placeholder pandas does not auto-convert to NaN
    df = pd.concat([df, df.iloc[:7]])               # 7 duplicates
    return df


def test_upload_profiles_schema_and_quality(client, proj):
    r = upload(client, proj["h"], proj["org"], proj["project"], messy())
    assert r.status_code == 201, r.text
    d = r.json()
    cols = {c["name"]: c for c in d["schema_info"]["columns"]}
    assert cols["age"]["type"] in ("integer", "float") and cols["age"]["n_missing"] == 28   # 26 set + 2 more in the duplicated rows
    assert cols["joined"]["type"] == "datetime"                    # string dates auto-detected
    assert cols["churned"]["type"] == "binary" and cols["city"]["type"] == "categorical"
    q = d["quality"]
    assert q["duplicate_rows"] == 7 and q["missing_cells"] == 28 and q["score"] < 100
    assert cols["income"]["outliers"]["iqr"] >= 1
    assert any("placeholder" in m for m in cols["city"]["invalid"])


@pytest.mark.parametrize("name,raw,code", [
    ("x.exe", b"abc", 415), ("x.csv", b"", 400), ("x.xlsx", b"not a zip", 415), ("x.csv", b"a,b\n\x00\x00\x00", 415),
])
def test_upload_rejects_bad_files(client, proj, name, raw, code):
    assert upload(client, proj["h"], proj["org"], proj["project"], raw, name).status_code == code


def test_size_limit_and_filename_sanitised(client, proj, monkeypatch):
    from app.core.config import get_settings
    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    big = b"a,b\n" + b"1,2\n" * 400_000
    assert upload(client, proj["h"], proj["org"], proj["project"], big).status_code == 413
    r = upload(client, proj["h"], proj["org"], proj["project"], b"a,b\n1,2\n3,4\n", "../../etc/passwd.csv")
    assert r.status_code == 201 and "/" not in r.json()["original_filename"]


def test_xlsx_upload_and_export_roundtrip(client, proj):
    buf = io.BytesIO()
    pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]}).to_excel(buf, index=False)
    r = upload(client, proj["h"], proj["org"], proj["project"], buf.getvalue(), "t.xlsx")
    assert r.status_code == 201 and r.json()["n_rows"] == 3
    out = client.get(f"/api/v1/orgs/{proj['org']}/datasets/{r.json()['id']}/export?format=csv", headers=proj["h"])
    assert out.text.splitlines()[0] == "a,b"


def test_transform_creates_new_version_with_lineage(client, proj):
    ds = upload(client, proj["h"], proj["org"], proj["project"], messy()).json()
    steps = [{"op": "drop_duplicates"}, {"op": "impute", "strategy": "median", "columns": ["age"]},
             {"op": "clip_outliers", "columns": ["income"]}, {"op": "encode", "method": "onehot", "columns": ["city"]},
             {"op": "scale", "method": "standard", "columns": ["age"]}, {"op": "derive", "name": "inc_per_age", "expr": "income / (age + 50)"}]
    r = client.post(f"/api/v1/orgs/{proj['org']}/datasets/{ds['id']}/transform", json={"steps": steps}, headers=proj["h"])
    assert r.status_code == 201, r.text
    new = r.json()
    assert new["version"] == 2 and new["parent_id"] == ds["id"] and new["n_rows"] == 300
    assert new["quality"]["duplicate_rows"] == 0 and new["quality"]["missing_cells"] == 0
    assert [l["op"] for l in new["lineage"]] == ["upload", "pipeline"]
    names = [c["name"] for c in new["schema_info"]["columns"]]
    assert "inc_per_age" in names and any(n.startswith("city_") for n in names)
    # original untouched
    assert client.get(f"/api/v1/orgs/{proj['org']}/datasets/{ds['id']}", headers=proj["h"]).json()["n_rows"] == 307


def test_derive_expression_is_sandboxed(client, proj):
    ds = upload(client, proj["h"], proj["org"], proj["project"], messy()).json()
    for bad in ["__import__('os').system('id')", "age.__class__", "open('/etc/passwd')", "[x for x in age]", "age if 1 else 2"]:
        r = client.post(f"/api/v1/orgs/{proj['org']}/datasets/{ds['id']}/transform",
                        json={"steps": [{"op": "derive", "name": "z", "expr": bad}]}, headers=proj["h"])
        assert r.status_code == 400 and r.json()["error"]["code"] == "bad_expression", bad


def test_saved_pipeline_reusable_on_other_dataset(client, proj):
    a = upload(client, proj["h"], proj["org"], proj["project"], messy()).json()
    b = upload(client, proj["h"], proj["org"], proj["project"], messy().assign(age=lambda d: d.age * 2)).json()
    p = client.post(f"/api/v1/orgs/{proj['org']}/projects/{proj['project']}/pipelines",
                    json={"name": "clean", "steps": [{"op": "drop_duplicates"}]}, headers=proj["h"]).json()
    r = client.post(f"/api/v1/orgs/{proj['org']}/datasets/{b['id']}/apply-pipeline/{p['id']}", headers=proj["h"])
    assert r.status_code == 201 and r.json()["quality"]["duplicate_rows"] == 0


def test_datasets_are_tenant_isolated(client, proj):
    ds = upload(client, proj["h"], proj["org"], proj["project"], messy()).json()
    hb, org_b = register(client, "b@x.com", "B", "OrgB")
    assert client.get(f"/api/v1/orgs/{org_b}/datasets/{ds['id']}", headers=hb).status_code == 404
    assert client.get(f"/api/v1/orgs/{org_b}/datasets/{ds['id']}/preview", headers=hb).status_code == 404
    assert client.get(f"/api/v1/orgs/{proj['org']}/datasets/{ds['id']}", headers=hb).status_code == 404
    assert client.post(f"/api/v1/orgs/{org_b}/datasets/{ds['id']}/eda", headers=hb).status_code == 404


# ---------------- benchmark validation (independent reference: numpy / scipy) ----------------
def test_eda_matches_reference_on_iris(client, proj):
    iris = load_iris(as_frame=True).frame
    iris["species"] = iris.target.map({0: "setosa", 1: "versicolor", 2: "virginica"})
    iris = iris.drop(columns="target")
    ds = upload(client, proj["h"], proj["org"], proj["project"], iris).json()
    eda = client.post(f"/api/v1/orgs/{proj['org']}/datasets/{ds['id']}/eda", headers=proj["h"]).json()
    for c in ["sepal length (cm)", "petal width (cm)"]:
        key = c.replace(" ", "_")
        d, x = eda["descriptive"][key], iris[c].to_numpy()
        assert d["mean"] == pytest.approx(np.mean(x)) and d["median"] == pytest.approx(np.median(x))
        assert d["std"] == pytest.approx(np.std(x, ddof=1)) and d["variance"] == pytest.approx(np.var(x, ddof=1))
        assert d["skew"] == pytest.approx(stats.skew(x)) and d["kurtosis"] == pytest.approx(stats.kurtosis(x))
        assert d["mode"] == pytest.approx(stats.mode(x, keepdims=False).mode)
    cor = eda["correlation"]
    i, j = cor["columns"].index("petal_length_(cm)"), cor["columns"].index("petal_width_(cm)")
    assert cor["matrix"][i][j] == pytest.approx(np.corrcoef(iris["petal length (cm)"], iris["petal width (cm)"])[0, 1])
    top = eda["relationships"][0]
    assert top["strength"] > 0.9 and top["p_value"] < 1e-10
    freq = {f["value"]: f["count"] for f in eda["frequencies"]["species"]}
    assert freq == {"setosa": 50, "versicolor": 50, "virginica": 50}
    assert {c["type"] for c in eda["charts"]} >= {"histogram", "bar", "scatter", "heatmap", "distribution"}
    assert all("data" in c["figure"] for c in eda["charts"])


def test_cramers_v_matches_reference(client, proj):
    from app.services.eda import cramers_v
    rng = np.random.default_rng(1)
    a = rng.choice(list("abc"), 2000)
    b = np.where(rng.random(2000) < .6, a, rng.choice(list("abc"), 2000))
    v = cramers_v(pd.Series(a), pd.Series(b))
    ct = pd.crosstab(a, b)
    chi2 = stats.chi2_contingency(ct, correction=False)[0]
    assert v == pytest.approx(np.sqrt(chi2 / (ct.values.sum() * 2)))
    assert 0.4 < v < 0.9


def test_wine_business_metrics_and_kpis(client, proj):
    w = load_wine(as_frame=True).frame
    w["is_class0"] = (w.target == 0).astype(int)
    w["grade"] = pd.cut(w.alcohol, [0, 12, 13, 20], labels=["low", "mid", "high"]).astype(str)
    ds = upload(client, proj["h"], proj["org"], proj["project"], w.drop(columns="target")).json()
    eda = client.post(f"/api/v1/orgs/{proj['org']}/datasets/{ds['id']}/eda", headers=proj["h"]).json()
    kp = {k["name"]: k["value"] for k in eda["kpis"]}
    assert kp["Rows"] == 178 and kp["is_class0 rate"] == pytest.approx(59 / 178 * 100, abs=0.01)
    seg = [s for s in eda["business"]["segments"] if s["metric"] == "is_class0" and s["by"] == "grade"][0]
    assert sum(r["n"] for r in seg["rows"]) == 178
