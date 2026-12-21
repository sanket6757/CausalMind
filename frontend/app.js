"use strict";
const $ = (s, r = document) => r.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const S = { token: sessionStorage.getItem("cm_token"), org: null, project: null, dataset: null, tab: "data" };

function toast(m) { const t = $("#toast"); t.textContent = m; t.className = "on"; setTimeout(() => t.className = "", 3500); }
async function api(path, { method = "GET", body, form } = {}) {
  const h = {}; if (S.token) h.Authorization = "Bearer " + S.token;
  if (body) h["Content-Type"] = "application/json";
  const r = await fetch("/api/v1" + path, { method, headers: h, body: form || (body ? JSON.stringify(body) : undefined) });
  if (r.status === 401) { logout(); throw new Error("Session expired"); }
  const ct = r.headers.get("content-type") || "";
  const data = r.status === 204 ? null : ct.includes("json") ? await r.json() : await r.text();
  if (!r.ok) throw new Error(data?.error?.message || data?.detail?.[0]?.msg || "Request failed (" + r.status + ")");
  return data;
}
const O = p => `/orgs/${S.org}${p}`;
const guard = fn => async (...a) => { try { await fn(...a); } catch (e) { toast(e.message); } };

function logout() { sessionStorage.removeItem("cm_token"); S.token = null; render(); }
$("#logout").onclick = logout;

function table(rows, cols) {
  if (!rows?.length) return "<p class=mut>No rows.</p>";
  cols = cols || Object.keys(rows[0]);
  return `<table><tr>${cols.map(c => `<th>${esc(c)}</th>`).join("")}</tr>${rows.map(r => `<tr>${cols.map(c => `<td>${esc(typeof r[c] === "number" ? +r[c].toPrecision(4) : r[c])}</td>`).join("")}</tr>`).join("")}</table>`;
}
function plot(el, fig) { if (window.Plotly && fig) Plotly.newPlot(el, fig.data, { ...fig.layout, paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: getComputedStyle(document.body).color } }, { responsive: true }); }

// ---------- auth ----------
function authView() {
  $("#app").innerHTML = `<div class=card style="max-width:380px;margin:3rem auto"><h2>CausalMind</h2><p class=mut>Learn which decisions actually improve outcomes.</p>
  <form id=f><label>Email<input name=email type=email required autocomplete=username></label>
  <label>Password (8+ chars)<input name=password type=password minlength=8 required autocomplete=current-password></label>
  <label id=nm hidden>Name<input name=full_name></label><label id=on hidden>Organisation<input name=organization_name></label>
  <div class=row><button>Log in</button><button type=button class=ghost id=reg>Create account</button></div></form></div>`;
  const f = $("#f");
  const go = guard(async (path, extra) => {
    const d = Object.fromEntries(new FormData(f)); const r = await api(path, { method: "POST", body: { ...d, ...extra } });
    S.token = r.access_token; sessionStorage.setItem("cm_token", S.token); await boot();
  });
  f.onsubmit = e => { e.preventDefault(); go("/auth/login"); };
  $("#reg").onclick = () => { if ($("#nm").hidden) { $("#nm").hidden = $("#on").hidden = false; return; } go("/auth/register"); };
}

async function boot() {
  const orgs = await api("/users/me/organizations");
  S.org = orgs[0]?.id; $("#ctx").textContent = orgs[0] ? `${orgs[0].name} · ${orgs[0].role} · ${orgs[0].plan}` : "";
  const ps = await api(O("/projects"));
  S.project = ps[0]?.id || (await api(O("/projects"), { method: "POST", body: { name: "My first project" } })).id;
  render();
}

// ---------- tabs ----------
const TABS = { data: "Data", causal: "Causal", investigate: "Investigate", experiments: "Experiments", reports: "Reports" };
function render() {
  const authed = !!S.token && S.org;
  $("#nav").hidden = $("#logout").hidden = !authed;
  if (!authed) { if (S.token) { boot().catch(logout); return; } return authView(); }
  $("#nav").innerHTML = Object.entries(TABS).map(([k, v]) => `<button data-k=${k} class="${k === S.tab ? "on" : ""}">${v}</button>`).join("");
  $("#nav").onclick = e => { if (e.target.dataset.k) { S.tab = e.target.dataset.k; render(); } };
  ({ data: dataView, causal: causalView, investigate: investigateView, experiments: experimentsView, reports: reportsView })[S.tab]().catch(e => toast(e.message));
}

async function datasets() { return api(O(`/projects/${S.project}/datasets`)); }
function dsPicker(list) {
  if (!list.length) return "<p class=mut>Upload a dataset on the Data tab first.</p>";
  if (!list.find(d => d.id === S.dataset)) S.dataset = list[0].id;
  return `<label>Dataset<select id=ds>${list.map(d => `<option value=${d.id} ${d.id === S.dataset ? "selected" : ""}>${esc(d.name)} (${d.n_rows} rows)</option>`).join("")}</select></label>`;
}
const cols = d => (d.schema_info?.columns || d.schema_info || []).map?.(c => c.name || c) || Object.keys(d.schema_info || {});

async function dataView() {
  const list = await datasets();
  $("#app").innerHTML = `<div class=card><h2>Upload data</h2><div class=row><input type=file id=file accept=".csv,.xlsx"><button id=up>Upload</button></div>
  <p class=mut>CSV or Excel. Files are validated, profiled and stored as Parquet.</p></div>
  <div class=card><h2>Datasets</h2>${list.length ? table(list.map(d => ({ id: d.id, name: d.name, rows: d.n_rows, cols: d.n_cols, quality: d.quality?.score })), null) : "<p class=mut>None yet.</p>"}</div><div id=detail></div>`;
  $("#up").onclick = guard(async () => {
    const f = $("#file").files[0]; if (!f) return toast("Choose a file");
    const fd = new FormData(); fd.append("file", f); await api(O(`/projects/${S.project}/datasets`), { method: "POST", form: fd }); toast("Uploaded"); render();
  });
  if (list[0]) { const d = list[0], pv = await api(O(`/datasets/${d.id}/preview`)); $("#detail").innerHTML = `<div class=card><h2>Preview: ${esc(d.name)}</h2>${table(pv.rows || pv)}</div>`; }
}

async function causalView() {
  const list = await datasets();
  $("#app").innerHTML = `<div class=card><h2>Estimate a causal effect</h2>${dsPicker(list)}
  <div class=row><label>Treatment (0/1)<input id=t></label><label>Outcome<input id=y></label><label>Covariates (comma-separated)<input id=c size=36></label><button id=go>Analyze</button></div>
  <p class=mut>Covariates must be measured <b>before</b> the treatment. Naive and adjusted estimates are shown side by side.</p></div><div id=res></div>`;
  if (!list.length) return;
  $("#ds").onchange = e => S.dataset = +e.target.value;
  $("#go").onclick = guard(async () => {
    $("#res").innerHTML = "<p class=mut>Running 8 estimators…</p>";
    const r = await api(O(`/datasets/${S.dataset}/causal/analyze`), { method: "POST", body: { treatment: $("#t").value.trim(), outcome: $("#y").value.trim(), covariates: $("#c").value.split(",").map(s => s.trim()).filter(Boolean), n_boot: 40 } });
    const v = r.verdict || {};
    $("#res").innerHTML = `<div class=card><h2>Result</h2><p><b>${esc(v.statement || "")}</b></p><div id=fig></div>
    ${table(r.methods.map(m => ({ method: m.method, ATE: m.ate?.point, lo: m.ate?.lo, hi: m.ate?.hi })))}</div>
    <div class=card><h2>Assumptions</h2>${table((r.assumptions || []).map(a => ({ assumption: a.id, status: a.status, note: a.note || a.evidence })))}</div>`;
    plot($("#fig"), r.figures?.forest);
  });
}

async function investigateView() {
  const list = await datasets();
  $("#app").innerHTML = `<div class=card><h2>Ask a question about your data</h2>${dsPicker(list)}
  <div class=row><input id=q size=50 placeholder="Why is churn high?"><button id=go>Investigate</button></div>
  <p class=mut>Every sentence cites evidence; numbers are checked against it. Unsupported statements are flagged.</p></div><div id=res></div>`;
  if (!list.length) return;
  $("#ds").onchange = e => S.dataset = +e.target.value;
  $("#go").onclick = guard(async () => {
    const r = await api(O(`/datasets/${S.dataset}/investigate`), { method: "POST", body: { question: $("#q").value } });
    $("#res").innerHTML = `<div class=card><h2>Answer <span class=tag>${esc(r.engine)}</span></h2><pre>${esc(r.answer)}</pre>
    ${r.unsupported.length ? `<p class=bad>${r.unsupported.length} statement(s) failed the evidence check:</p>${table(r.unsupported, ["sentence", "status", "detail"])}` : `<p class=ok>All statements passed the evidence check.</p>`}</div>
    <div class=card><h2>Evidence</h2>${table(r.evidence.map(e => ({ id: e.id, tool: e.tool, summary: e.summary })))}</div>`;
  });
}

async function experimentsView() {
  const exps = await api(O(`/projects/${S.project}/experiments`));
  $("#app").innerHTML = `<div class=card><h2>Sample-size calculator</h2><div class=row><label>Baseline rate<input id=b value=0.10></label><label>Smallest effect worth detecting (absolute)<input id=m value=0.02></label><button id=go>Calculate</button></div><p id=out></p></div>
  <div class=card><h2>Experiments</h2>${exps.length ? table(exps.map(e => ({ id: e.id, name: e.name, status: e.status, lift: e.result?.comparisons?.[0]?.difference, p: e.result?.comparisons?.[0]?.p_value, prediction_held: e.predicted_vs_observed?.prediction_held }))) : "<p class=mut>None yet. Create them through the API (see docs).</p>"}</div>`;
  $("#go").onclick = guard(async () => {
    const r = await api(O("/experiments/sample-size"), { method: "POST", body: { baseline: +$("#b").value, mde: +$("#m").value } });
    $("#out").textContent = `${r.n_per_control} units per group (${r.total} total) for ${Math.round(r.power * 100)}% power at α=${r.alpha}.`;
  });
}

async function reportsView() {
  const rs = await api(O(`/projects/${S.project}/reports`));
  $("#app").innerHTML = `<div class=card><h2>Reports</h2><div class=row><button id=mk>Generate summary report</button></div>
  ${table(rs.map(r => ({ id: r.id, title: r.title, kind: r.kind, created: r.created_at })))}<p class=mut>Export: <code>/api/v1/orgs/${S.org}/reports/{id}/export?format=html|csv</code> (requires your token).</p></div>`;
  $("#mk").onclick = guard(async () => { await api(O(`/projects/${S.project}/reports`), { method: "POST", body: {} }); toast("Report created"); render(); });
}

render();
