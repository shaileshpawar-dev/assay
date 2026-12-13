/* Release control (docs/hallmarks.md).
 *
 * Hallmarks are the signed decisions that let an artifact serve; routes are the
 * names callers use, and they point at hallmarks, never at artifacts. Both
 * pages read only what the API says -- a hallmark "serves" here only where the
 * API's own verification said so -- and every action goes through the same
 * endpoints, roles and checks as any other caller.
 */

const HALLMARK_TONE = { valid:"ok", pending:"warn", refused:"bad", stale:"warn",
                        revoked:"bad", superseded:"mute" };
const HALLMARK_STATUSES = ["valid", "pending", "refused", "stale", "revoked", "superseded"];

function hallmarkBadge(status){ return badge(status || "unknown", HALLMARK_TONE[status] || "mute", true); }
function stageBadgeOf(stage){ return badge(stage || "—", stage === "production" ? "info" : "mute"); }
function hallmarkLink(id){
  if(!id) return NA;
  return `<a class="mono" href="#/hallmarks/${encodeURIComponent(id)}" title="${esc(id)}">${esc(String(id).slice(0, 11))}…</a>`;
}
function routeHref(name){ return "#/routes/" + String(name).split("/").map(encodeURIComponent).join("/"); }
function routePath(name){ return String(name).split("/").map(encodeURIComponent).join("/"); }
function routeLink(name){ return name ? `<a class="mono" href="${routeHref(name)}">${esc(name)}</a>` : NA; }
function artifactLabel(a){
  if(!a) return NA;
  return `${kindBadge(a.kind)} <span class="mono">${esc(a.name)}</span> <span class="dim">v${esc(String(a.version))}</span>`;
}
function forcedBadge(h){ return h && h.forced ? " " + badge("forced", "bad") : ""; }
/* A check's observed or required value: a number, a word, or -- for the
   holdout comparison -- the candidate against the incumbent on one metric. */
function checkValue(v){
  if(v == null) return NA;
  const f = x => typeof x === "number" ? x.toFixed(4) : String(x);
  if(typeof v === "object" && "candidate" in v && "incumbent" in v){
    return `<span class="mono">${esc(f(v.candidate))}</span> <span class="dim">vs</span>
      <span class="mono">${esc(f(v.incumbent))}</span>${v.metric ? ` <span class="dim">${esc(v.metric)}</span>` : ""}`
      + (v.basis ? ` <span class="dim">(${esc(String(v.basis).replace(/_/g, " "))})</span>` : "");
  }
  if(typeof v === "object"){
    const t = JSON.stringify(v);
    return `<span class="mono" title="${esc(t)}">${esc(t.length > 80 ? t.slice(0, 80) + "…" : t)}</span>`;
  }
  return `<span class="mono">${esc(f(v))}</span>`;
}

/* Usage (docs/gateway.md, Usage per hallmark): read from the traces of the
   calls a prompt hallmark served, over a window kept in the page's query so
   the view stays linkable. Model predictions are not traced as calls; their
   monitoring is on the Observability page. */
const USAGE_WINDOWS = ["1h", "24h", "7d", "30d"];
function usageWindow(){
  const w = hashQuery().get("window");
  return USAGE_WINDOWS.includes(w) ? w : "24h";
}
function windowPicker(current){
  return `<select data-usage-window aria-label="Usage window" style="max-width:96px;padding:2px 6px">
    ${USAGE_WINDOWS.map(w => `<option ${w === current ? "selected" : ""}>${esc(w)}</option>`).join("")}</select>`;
}
function wireUsageWindow(){
  document.querySelectorAll("[data-usage-window]").forEach(s => s.onchange = () => {
    location.hash = location.hash.split("?")[0] + "?window=" + encodeURIComponent(s.value);
  });
}
function usageKpis(u, window){
  if(!u.calls && !u.shadow_calls) return emptyState(`No calls in the last ${window}.`);
  const streamed = u.ttft_p50_ms != null;
  return `<div class="grid g4">
      ${kpi("Calls", int(u.calls), `${pct(u.error_rate)} errors · ${pct(u.invalid_output_rate)} invalid outputs`)}
      ${kpi("Cost per 1,000 calls", usd(u.cost_per_1k_usd), `${usd(u.cost_usd)} in all`)}
      ${kpi("Latency p50", ms(u.latency_p50_ms), `p95 ${ms(u.latency_p95_ms)}`)}
      ${kpi("Time to first token p50", streamed ? ms(u.ttft_p50_ms) : NA,
            streamed ? `p95 ${ms(u.ttft_p95_ms)}` : "no call streamed")}
    </div>
    ${u.blocked || u.masked ? `<p class="dim" style="font-size:12px;margin:8px 0 0">The policy's guardrails
      blocked ${esc(String(u.blocked || 0))} call(s) and masked part of ${esc(String(u.masked || 0))}.</p>` : ""}
    ${u.shadow_calls ? `<p class="dim" style="font-size:12px;margin:8px 0 0">And ${esc(String(u.shadow_calls))}
      shadow call(s), ${usd(u.shadow_cost_usd)}: counted apart, since they answered nobody.</p>` : ""}`;
}
/* A route's spend against the budget of the policy in force, when it gives one. */
function budgetNote(b){
  if(!b) return "";
  const share = b.max_usd ? Math.min(b.spent_usd / b.max_usd, 1) : 0;
  return `<div class="note ${b.exhausted ? "bad" : ""}" style="margin:12px 14px">Budget: ${usd(b.spent_usd)} of
    ${usd(b.max_usd)} this ${esc(b.period)} (UTC), ${pct(share)} spent${b.exhausted
      ? ' &mdash; calls are refused with <span class="mono">budget_exceeded</span>' : ""};
    resets ${when(b.resets_at)}.</div>`;
}
function usageTable(rows){
  return table([
    { label:"Hallmark", sort:x => x.hallmark_id, render:x => hallmarkLink(x.hallmark_id) },
    { label:"Role", sort:x => x.role, render:x => esc(x.role)
        + (x.weight != null ? ` <span class="dim">${esc(Number(x.weight).toFixed(0))}%</span>` : "") },
    { label:"Calls", num:true, sort:x => x.calls, render:x => int(x.calls) },
    { label:"Errors", num:true, sort:x => x.error_rate, render:x => pct(x.error_rate) },
    { label:"Invalid", num:true, sort:x => x.invalid_output_rate, render:x => pct(x.invalid_output_rate) },
    { label:"Per 1,000 calls", num:true, sort:x => x.cost_per_1k_usd, render:x => usd(x.cost_per_1k_usd) },
    { label:"p50", num:true, sort:x => x.latency_p50_ms, render:x => ms(x.latency_p50_ms) },
    { label:"p95", num:true, sort:x => x.latency_p95_ms, render:x => ms(x.latency_p95_ms) },
    { label:"TTFT p95", num:true, sort:x => x.ttft_p95_ms, render:x => ms(x.ttft_p95_ms) },
    { label:"Blocked / masked", num:true, sort:x => (x.blocked || 0) + (x.masked || 0),
      render:x => x.blocked || x.masked ? `${int(x.blocked || 0)} / ${int(x.masked || 0)}` : NA },
    { label:"Shadow calls", num:true, sort:x => x.shadow_calls, render:x => x.shadow_calls ? int(x.shadow_calls) : NA },
  ], rows, { id:"routeusage", empty:"The route names no hallmark." });
}

/* A write as an engineer: the key kept in this tab's memory, or asked for once. */
async function postAsEngineer(path, payload, why){
  let key = "";
  if(await authRequired()){
    if(MEMORY_KEY) key = MEMORY_KEY;
    else {
      const c = await confirmAction({ title:"API key needed", body: why, needsKey:true, confirm:"Continue" });
      if(!c || !c.key) return undefined;
      key = c.key;
    }
  }
  return api.post(path, payload, key);
}

/* ---------------------------------------------------------------- Hallmarks */
PAGES.hallmarks = {
  title: "Hallmarks",
  intro: "Signed release decisions. Nothing serves -- a model version or a prompt -- without a valid one.",
  async render(){
    const id = routeParam();
    if(id) return hallmarkDetail(id);
    const q = hashQuery();
    const status = q.get("status") || "", kind = q.get("kind") || "";
    const params = new URLSearchParams({ limit:"300" });
    if(status) params.set("status", status);
    if(kind) params.set("kind", kind);
    const d = await api.get(`/api/v1/hallmarks?${params}`, 4000);
    const rows = d.hallmarks || [];
    const counts = {};
    rows.forEach(h => { counts[h.status] = (counts[h.status] || 0) + 1; });
    const filters = `<div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center;margin-bottom:12px">
      <select id="hmstatus" aria-label="Status" style="max-width:180px"><option value="">Every status</option>
        ${HALLMARK_STATUSES.map(s => `<option ${s===status?"selected":""}>${esc(s)}</option>`).join("")}</select>
      <select id="hmkind" aria-label="Kind" style="max-width:180px"><option value="">Models and prompts</option>
        ${["model","prompt"].map(k => `<option ${k===kind?"selected":""}>${esc(k)}</option>`).join("")}</select>
      <span class="dim">${rows.length} shown${rows.length ? " · " + Object.entries(counts)
        .map(([s, n]) => `${n} ${esc(s)}`).join(" · ") : ""}</span></div>`;
    return filters + card("Hallmarks", table([
      { label:"Hallmark", sort:h => h.id, render:h => hallmarkLink(h.id) + forcedBadge(h) },
      { label:"Artifact", sort:h => `${h.artifact.kind}/${h.artifact.name}/${h.artifact.version}`,
        render:h => artifactLabel(h.artifact) },
      { label:"Route", sort:h => h.scope.route, render:h => routeLink(h.scope.route) },
      { label:"Stage", sort:h => h.scope.stage, render:h => stageBadgeOf(h.scope.stage) },
      { label:"Status", sort:h => h.status, render:h => hallmarkBadge(h.status) },
      { label:"Issued", sort:h => h.issued_at || h.created_at, render:h => when(h.issued_at || h.created_at) },
      { label:"Expires", sort:h => h.expires_at || "", render:h => h.expires_at ? when(h.expires_at) : NA },
    ], rows, { id:"hallmarks", sortKey:"Issued", sortDir:"desc", filter:true,
               empty: status || kind ? "No hallmark matches these filters."
                 : "No hallmarks yet: the approval gate issues them (POST /api/v1/hallmarks)." }),
      { flush:true, sub:"GET /api/v1/hallmarks" });
  },
  wire(){
    const s = $("#hmstatus"), k = $("#hmkind");
    const go = () => {
      const p = new URLSearchParams();
      if(s && s.value) p.set("status", s.value);
      if(k && k.value) p.set("kind", k.value);
      location.hash = "#/hallmarks" + (p.toString() ? "?" + p : "");
    };
    if(s) s.onchange = go;
    if(k) k.onchange = go;
    wireHallmarkActions();
    wireUsageWindow();
  }
};

async function hallmarkDetail(id){
  const enc = encodeURIComponent(id), win = usageWindow();
  const r = await loadAll({ h:`/api/v1/hallmarks/${enc}`, v:`/api/v1/hallmarks/${enc}/verify`,
                            u:`/api/v1/hallmarks/${enc}/usage?window=${win}` }, 0);
  if(!r.h.ok) return errorState(r.h.error, "hallmarks");
  const h = r.h.data, v = r.v.ok ? r.v.data : null;
  const usage = h.artifact.kind !== "prompt" ? ""
    : card("Usage", sect(r.u, u => usageKpis(u, win), "usage"),
           { sub:`GET /api/v1/hallmarks/{id}/usage · last ${win}`, right: windowPicker(win) });
  const head = `<div class="grid g4">
      ${kpi("Status", hallmarkBadge(h.status), h.status_reason ? esc(h.status_reason) : "&nbsp;")}
      ${kpi("Artifact", artifactLabel(h.artifact), copyable(h.artifact.digest, String(h.artifact.digest).slice(0, 19), { label:"digest" }))}
      ${kpi("Route and stage", routeLink(h.scope.route), stageBadgeOf(h.scope.stage))}
      ${kpi("Decision", esc(h.decision || "—") + forcedBadge(h),
            `requested by <span class="mono">${esc(h.requested_by || "—")}</span>`
            + (h.approved_by ? ` · approved by <span class="mono">${esc(h.approved_by)}</span>` : ""))}
    </div>`;

  const verify = !v ? errorState(`verification: ${r.v.error}`, location.hash)
    : `<div class="grid g4">
        ${kpi("Serves", boolBadge(v.serves, "serves", "does not serve"))}
        ${kpi("Signature", boolBadge(v.signature_valid, "verifies", "does not verify"), esc(h.key_id || ""))}
        ${kpi("Record", boolBadge(v.record_consistent, "matches the signed body", "edited"))}
        ${kpi("Dependencies", boolBadge(v.dependencies_hold, "all hold", "changed"))}
      </div>
      ${(v.problems || []).length ? `<div class="note bad" style="margin-top:12px">${v.problems.map(esc).join("<br>")}</div>` : ""}
      <div style="margin-top:12px">${table([
        { label:"Depends on", render:d => `${esc(d.kind)} <span class="mono">${esc(d.name)}</span>`
            + (d.version != null ? ` <span class="dim">v${esc(String(d.version))}</span>` : "") },
        { label:"Binding", render:d => badge(d.binding, "mute") },
        { label:"Decided on", render:d => d.expected ? `<span class="mono" title="${esc(d.expected)}">${esc(String(d.expected).slice(0, 19))}</span>` : NA },
        { label:"Now", render:d => d.current ? `<span class="mono" title="${esc(d.current)}">${esc(String(d.current).slice(0, 19))}</span>` : NA },
        { label:"Holds", render:d => boolBadge(d.holds, "holds", "changed") },
        { label:"Detail", render:d => d.detail ? `<span class="dim">${esc(d.detail)}</span>` : NA },
      ], v.dependencies || [], { id:"hmdeps", empty:"Nothing to check." })}</div>`;

  const checks = (h.checks || []).length ? table([
      { label:"Check", render:c => `<span class="mono">${esc(c.name)}</span>` },
      { label:"Observed", render:c => checkValue(c.observed) },
      { label:"Required", render:c => checkValue(c.threshold) },
      { label:"Verdict", render:c => c.passed ? badge("pass", "ok") : badge("fail", "bad") },
      { label:"Detail", render:c => c.detail ? `<span class="dim">${esc(c.detail)}</span>` : NA },
    ], h.checks, { id:"hmchecks" }) : emptyState("No checks were recorded.");

  const acts = [];
  if(h.status === "pending"){
    acts.push(`<button class="btn pri" data-hm-approve="${esc(h.id)}">Approve…</button>`);
    acts.push(`<button class="btn danger" data-hm-reject="${esc(h.id)}">Reject…</button>`);
  }
  if(h.status === "valid") acts.push(`<button class="btn danger" data-hm-revoke="${esc(h.id)}">Revoke…</button>`);
  const why = h.status === "pending"
    ? `Approving re-runs every check under the policy in force, and needs an identified approver who is
       not the artifact's author.`
    : `Revoking stops it serving at once; the routes it serves move as the policy's
       <span class="mono">on_stale</span> says.`;
  const actions = acts.length ? `<div class="actions" style="margin-top:12px">${acts.join("")}</div>
      <p class="dim" style="font-size:12px;margin:8px 0 0">${why}</p>` : "";

  let body = "";
  try { body = h.signed_body ? JSON.stringify(JSON.parse(h.signed_body), null, 2) : ""; } catch(e){ body = h.signed_body || ""; }

  return `<p style="margin:0 0 12px"><a href="#/hallmarks">&larr; All hallmarks</a></p>`
    + card(`Hallmark ${h.id}`, head + actions, { sub: h.issued_at ? `issued ${ago(h.issued_at)}` : "not issued" })
    + usage
    + card("Verification", verify, { sub:"GET /api/v1/hallmarks/{id}/verify" })
    + card("Checks", checks, { sub:`policy ${String(h.policy && h.policy.digest || "").slice(0, 19)}` })
    + card("Signed body", body ? `<pre class="jsonview">${esc(body)}</pre>
        <p class="dim" style="font-size:12px;margin:8px 0 0">Verify it outside Assay with the public key from
        <span class="mono">GET /api/v1/hallmarks/keys</span>.</p>` : emptyState("Not signed: it was never issued."));
}

function wireHallmarkActions(){
  document.querySelectorAll("[data-hm-approve]").forEach(b => b.onclick = () => runAction({
    title:"Approve this hallmark?",
    body:"Every check runs again under the policy in force. You may not be the artifact's author.",
    extra:`<label for="hmc">Comment</label><textarea id="hmc" data-field="comment" rows="3"></textarea>`,
    path:`/api/v1/hallmarks/${encodeURIComponent(b.dataset.hmApprove)}/approve`,
    payload: f => ({ comment: f.comment || null }), confirm:"Approve", success:"Hallmark approved.",
  }));
  document.querySelectorAll("[data-hm-reject]").forEach(b => b.onclick = () => runAction({
    title:"Reject this hallmark?", body:"A rejected hallmark never serves. Say why.",
    extra:`<label for="hmr">Comment (required)</label><textarea id="hmr" data-field="comment" rows="3"></textarea>`,
    path:`/api/v1/hallmarks/${encodeURIComponent(b.dataset.hmReject)}/reject`,
    payload: f => ({ comment: f.comment || "" }), confirm:"Reject", danger:true, success:"Hallmark rejected.",
  }));
  document.querySelectorAll("[data-hm-revoke]").forEach(b => b.onclick = () => runAction({
    title:"Revoke this hallmark?",
    body:"It stops serving at once. Its routes fall back to their previous valid hallmark, or refuse, as the policy says.",
    extra:`<label for="hmv">Reason (required)</label><textarea id="hmv" data-field="reason" rows="3"></textarea>`,
    path:`/api/v1/hallmarks/${encodeURIComponent(b.dataset.hmRevoke)}/revoke`,
    payload: f => ({ reason: f.reason || "" }), confirm:"Revoke", danger:true, success:"Hallmark revoked.",
  }));
}

/* ------------------------------------------------------------------- Routes */
function trafficBars(route){
  const hm = route.hallmarks || {};
  const entries = Object.entries(route.traffic || {});
  if(!entries.length) return `<span class="dim">no traffic</span>`;
  return entries.map(([id, w]) => {
    const info = hm[id] || {};
    const tone = info.serves === false ? "bad" : (id === route.current ? "ok" : "warn");
    return `<div style="display:flex;align-items:center;gap:8px;margin:3px 0">
      <span style="flex:0 0 120px;height:8px;border-radius:4px;background:var(--line);overflow:hidden">
        <span style="display:block;height:100%;width:${Math.max(0, Math.min(100, Number(w)))}%;background:var(--${tone === "ok" ? "ok" : tone === "bad" ? "bad" : "warn"})"></span></span>
      <span class="mono">${esc(Number(w).toFixed(0))}%</span> ${hallmarkLink(id)}
      ${info.version != null ? `<span class="dim">v${esc(String(info.version))}</span>` : ""}
      ${info.serves === false ? badge("does not serve", "bad") : ""}</div>`;
  }).join("");
}

PAGES.routes = {
  title: "Routes",
  intro: "The names callers use. A route points at hallmarks, never at artifacts, and moves only by promote and rollback.",
  async render(){
    const parts = routeParams();
    if(parts.length) return routeDetail(parts.join("/"));
    const d = await api.get("/api/v1/routes", 4000);
    const rows = d.routes || [];
    return card("Routes", table([
      { label:"Route", sort:r => r.name, render:r => routeLink(r.name) },
      { label:"Kind", sort:r => r.kind, render:r => kindBadge(r.kind) },
      { label:"Traffic", render:r => trafficBars(r) },
      { label:"Shadow", sort:r => (r.shadow || []).length,
        render:r => (r.shadow || []).length ? (r.shadow || []).map(hallmarkLink).join(" ") : NA },
      { label:"Revision", sort:r => r.revision, render:r => `<span class="mono">${esc(String(r.revision))}</span>` },
      { label:"Changed", sort:r => r.updated_at, render:r => when(r.updated_at) },
    ], rows, { id:"routes", sortKey:"Route", sortDir:"asc",
               empty:"No routes yet: a route is written by the first promotion under a hallmark." }),
      { flush:true, sub:"GET /api/v1/routes" });
  },
  wire(){ wireRouteActions(); wireUsageWindow(); }
};

/* Online quality (docs/online.md): the judge, each hallmark's grades, drift. */
function onlineCard(loaded, win){
  return card("Online quality", sect(loaded, d => {
    const j = d.judge, drift = d.drift || {};
    const judge = !j ? `<p class="dim" style="margin:0">Live calls are not graded: the policy names no judge
        (<span class="mono">gateway.online.judge</span>).</p>`
      : j.problem ? `<div class="note">${esc(j.problem)}</div>`
      : `<p style="margin:0 0 10px">Graded by <span class="mono">${esc(j.judge)}</span> on
          <span class="mono">${esc(j.model)}</span>, ${pct(d.rules.sample_rate)} of calls.</p>` +
        table([
          { label:"Locale", render:x => esc(x.locale) },
          { label:"May gate", render:x => badge(x.may_gate ? "yes" : "no", x.may_gate ? "ok" : "warn") },
          { label:"Agreement with people (κ, 95%)", render:x => x.may_gate
              ? `${x.kappa.toFixed(2)} <span class="dim">${x.kappa_lower.toFixed(2)}–${x.kappa_upper.toFixed(2)}, n=${int(x.n)}</span>`
              : `<span class="dim">${esc(x.why)}</span>` },
        ], Object.entries(j.locales).map(([locale, v]) => ({ locale, ...v })), { id:"judgelocales" });
    const grades = table([
      { label:"Hallmark", render:x => hallmarkLink(x.id) },
      { label:"Graded calls", num:true, render:x => int(x.graded) },
      { label:"Mean grade (0–1)", num:true, render:x => x.mean == null ? NA : x.mean.toFixed(3) },
    ], Object.entries(d.grades || {}).map(([id, v]) => ({ id, ...v })), { id:"onlinegrades", empty:"No hallmark." });
    const moved = drift.status === "drift" ? `<div class="note">Drift in ${esc(drift.alerts.join(", ").replace(/_/g, " "))}:
        the last day differs from the six before it.</div>`
      : drift.status === "stable" ? `<p class="dim">No drift: the last day matches the six before it.</p>`
      : `<p class="dim">Drift needs ${int(drift.min_sample)} calls in the last day and in the six before;
          there are ${int(drift.current_calls)} and ${int(drift.reference_calls)}.</p>`;
    return judge + `<h4 style="margin:18px 0 8px">Grades</h4>` + grades + `<h4 style="margin:18px 0 8px">Drift</h4>` + moved;
  }, "online quality"), { sub:`GET /api/v1/routes/{route}/online · last ${esc(win)}` });
}

async function routeDetail(name){
  const win = usageWindow();
  const res = await loadAll({ r:`/api/v1/routes/${routePath(name)}?history=50`,
                              u:`/api/v1/routes/${routePath(name)}/usage?window=${win}`,
                              c:`/api/v1/routes/${routePath(name)}/canaries?limit=10`,
                              o:`/api/v1/routes/${routePath(name)}/online?window=${win}` }, 0);
  if(!res.r.ok) return errorState(res.r.error, "routes");
  const r = res.r.data;
  const hm = r.hallmarks || {};
  const usage = r.kind !== "prompt" ? ""
    : card("Usage", sect(res.u, d => budgetNote(d.budget) + usageTable(d.hallmarks || []), "usage"),
           { flush:true, sub:`GET /api/v1/routes/{route}/usage · last ${win}`, right: windowPicker(win) });
  const controller = r.kind !== "prompt" ? "" : controllerCard(r, res.c) + onlineCard(res.o, win);
  const head = `<div class="grid g4">
      ${kpi("Kind", kindBadge(r.kind), `revision ${esc(String(r.revision))}`)}
      ${kpi("Current", hallmarkLink(r.current), r.current && hm[r.current] ? `v${esc(String(hm[r.current].version))}` : "nothing serves")}
      ${kpi("Previous", hallmarkLink(r.previous), r.previous && hm[r.previous] ? `v${esc(String(hm[r.previous].version))}` : "&nbsp;")}
      ${kpi("Changed", when(r.updated_at), r.updated_by ? `by <span class="mono">${esc(r.updated_by)}</span>` : "&nbsp;")}
    </div>
    <div style="margin-top:12px">${trafficBars(r)}</div>
    ${(r.shadow || []).length ? `<p style="margin:8px 0 0"><span class="dim">Shadow:</span> ${(r.shadow || []).map(hallmarkLink).join(" ")}</p>` : ""}
    <div class="actions" style="margin-top:12px">
      <button class="btn" data-route-rollback="${esc(r.name)}">Roll back…</button>
      ${r.kind === "prompt" ? `<button class="btn pri" data-route-promote="${esc(r.name)}">Promote a hallmark…</button>` : ""}
      ${r.kind === "model" ? `<a class="btn" href="#/deployments">Deploy a version</a>` : ""}
    </div>`;

  const named = Object.entries(hm).map(([id, info]) => ({ id, ...info }));
  const hallmarks = table([
    { label:"Hallmark", render:x => hallmarkLink(x.id) + forcedBadge(x) },
    { label:"Version", render:x => x.version != null ? `v${esc(String(x.version))}` : NA },
    { label:"Role", render:x => esc(x.id === r.current ? "current" : (r.traffic || {})[x.id] != null ? "traffic"
        : (r.shadow || []).includes(x.id) ? "shadow" : x.id === r.previous ? "previous" : "—") },
    { label:"Stage", render:x => stageBadgeOf(x.stage) },
    { label:"Status", render:x => x.missing ? badge("missing", "bad") : hallmarkBadge(x.status) },
    { label:"Serves", render:x => boolBadge(x.serves, "serves", "does not serve") },
    { label:"Why not", render:x => x.problem ? `<span class="dim">${esc(x.problem)}</span>` : NA },
  ], named, { id:"routehm", empty:"The route names no hallmark." });

  const history = table([
    { label:"Revision", sort:c => c.revision, render:c => `<span class="mono">${esc(String(c.revision))}</span>` },
    { label:"Action", sort:c => c.action, render:c => badge(c.action, c.action === "rollback" ? "warn" : "mute") },
    { label:"Hallmark", render:c => hallmarkLink(c.hallmark_id) },
    { label:"Traffic", render:c => Object.entries(c.traffic || {}).map(([id, w]) =>
        `<span class="mono">${esc(String(id).slice(0, 11))}…=${esc(Number(w).toFixed(0))}</span>`).join(" ") || NA },
    { label:"Actor", render:c => `<span class="mono">${esc(c.actor || "—")}</span>` },
    { label:"Reason", render:c => c.reason ? `<span class="dim">${esc(c.reason)}</span>` : NA },
    { label:"When", sort:c => c.created_at, render:c => when(c.created_at) },
  ], r.history || [], { id:"routehist", sortKey:"Revision", sortDir:"desc" });

  const playground = r.kind !== "prompt" ? "" : card("Invoke", `
      <p class="dim" style="margin:0 0 10px;font-size:12.5px">Calls the route exactly as a caller would:
        the hallmark the key lands on, its prompt version, and the endpoint it was issued for.</p>
      <label for="invvars">Variables (JSON object)</label>
      <textarea id="invvars" rows="5" class="mono">{\n  "ticket_text": ""\n}</textarea>
      <div class="grid g2" style="align-items:end;margin-top:8px">
        <div><label for="invkey">Split key (optional)</label>
          <input id="invkey" type="text" maxlength="200" placeholder="a user or session id"></div>
        <div class="actions"><button class="btn pri" id="invgo" data-route="${esc(r.name)}">Invoke</button>
          <button class="btn" id="invwhere" data-route="${esc(r.name)}">Where does this key land?</button></div>
      </div>
      <div id="invout" style="margin-top:14px"></div>`, { sub:"POST /api/v1/invoke/{route}" });

  return `<p style="margin:0 0 12px"><a href="#/routes">&larr; All routes</a></p>`
    + card(`Route ${r.name}`, head)
    + controller
    + usage
    + playground
    + card("Hallmarks it names", hallmarks, { flush:true })
    + card("History", history, { flush:true, sub:"newest first" });
}

function invokeResult(body){
  const out = typeof body.output === "string" ? body.output : JSON.stringify(body.output, null, 2);
  return `<div class="verdict ${body.valid ? "pass" : "fail"}"><span class="mark" aria-hidden="true">${body.valid ? "&check;" : "!"}</span>
      <span class="txt"><b>${body.valid ? "Valid output" : "Output misses the schema"}</b>
      <span>${esc(body.variant)} · ${hallmarkLink(body.hallmark_id)} · ${esc(body.prompt.name)} v${esc(String(body.prompt.version))}
        · ${esc(body.upstream.endpoint)}/${esc(body.upstream.model)}</span></span></div>
    ${(body.problems || []).length ? `<div class="note bad" style="margin-top:8px">${body.problems.map(esc).join("<br>")}</div>` : ""}
    <pre class="jsonview" style="margin-top:8px">${esc(out)}</pre>
    <p class="dim" style="font-size:12px;margin:6px 0 0">${esc(String(body.usage.total_tokens))} tokens${body.usage.estimated ? " (estimated)" : ""}
      · ${esc(Number(body.latency_ms).toFixed(1))} ms${body.ttft_ms != null
        ? `, first token at ${esc(Number(body.ttft_ms).toFixed(1))} ms` : ""}
      · trace <span class="mono">${esc(body.trace_id || "—")}</span>
      ${(body.shadows || []).length ? ` · mirrored to ${body.shadows.length} shadow(s)` : ""}
      ${maskedNote(body.masked)}</p>`;
}
/* ------------------------------------------------------- Release controller */
/* A stepped canary on a prompt route: the run in progress, if any, with the
   calls its step has had against the calls it needs, and every run before it.
   The controller judges on the job runner's heartbeat, so the figures are as
   of its last tick. */
const CANARY_TONE = { running:"info", settled:"ok", withdrawn:"bad", inconclusive:"warn",
                      cancelled:"mute", interrupted:"warn", failed:"bad" };
const STEP_TONE = { watching:"info", held:"ok", broke:"bad", too_few_calls:"warn", too_few_scores:"warn", stopped:"mute" };
function canaryBadge(status){ return badge(status || "unknown", CANARY_TONE[status] || "mute", status === "running"); }
function stepBadge(outcome){ return badge(String(outcome || "—").replace(/_/g, " "), STEP_TONE[outcome] || "mute"); }
function shareOf(w){ return `${Number(w)}%`; }
function untilText(v){
  const s = Math.round((new Date(v).getTime() - Date.now()) / 1000);
  if(!isFinite(s)) return "";
  if(s <= 0) return "now";
  if(s < 90) return `${s} s`;
  if(s < 5400) return `${Math.round(s / 60)} min`;
  return `${(s / 3600).toFixed(1)} h`;
}
/* What the policy in force holds the canary's calls to. */
function sloNote(slo){
  if(!slo) return "";
  const held = [`error rate at most ${pct(slo.max_error_rate)}`,
                `invalid outputs at most ${pct(slo.max_invalid_output_rate)}`];
  if(slo.max_cost_per_1k_usd != null) held.push(`cost per 1,000 calls at most ${usd(slo.max_cost_per_1k_usd)}`);
  if(slo.max_p95_latency_ms != null) held.push(`p95 latency at most ${ms(slo.max_p95_latency_ms)}`);
  if(slo.online_min_scored != null) held.push(`online quality not shown worse than the baseline's when the step ends, over ${int(slo.online_min_scored)} graded calls a side`);
  return `<p class="dim" style="font-size:12px;margin:10px 0 0">Held to ${held.join(", ")}, once a step has
    ${esc(String(slo.min_calls_per_step))} calls: the policy in force, read again at every judgement.
    A breach withdraws the canary at once.</p>`;
}
function canaryStepsTable(run){
  return table([
    { label:"Step", render:s => `${esc(String(s.step))} <span class="dim">${esc(shareOf(s.weight))}</span>` },
    { label:"Calls", num:true, render:s => int(s.calls) },
    { label:"Errors", num:true, render:s => pct(s.error_rate) },
    { label:"Invalid", num:true, render:s => pct(s.invalid_output_rate) },
    { label:"Per 1,000 calls", num:true, render:s => usd(s.cost_per_1k_usd) },
    { label:"p95", num:true, render:s => ms(s.latency_p95_ms) },
    { label:"Outcome", render:s => stepBadge(s.outcome) + ((s.breaches || []).length
        ? `<div class="dim" style="font-size:12px;margin-top:3px">${s.breaches.map(b => esc(b.text)).join("<br>")}</div>` : "") },
    { label:"Started", render:s => when(s.started_at) },
  ], run.results || [], { id:"canarysteps", empty:"No step has started." });
}
function canaryRunning(run, slo){
  const step = (run.results || [])[run.step_index] || {};
  const need = slo ? slo.min_calls_per_step : null;
  const ends = run.step_ends_at ? new Date(run.step_ends_at).getTime() : NaN;
  const time = !isFinite(ends) ? [NA, "&nbsp;"]
    : Date.now() < ends ? [`${esc(untilText(run.step_ends_at))} left`, `of ${esc(String(run.step_seconds))} s`]
    : [`up`, `waits for calls until ${when(run.waits_until)}`];
  return `<div class="grid g4">
      ${kpi("Step", `${esc(String(run.step))} of ${esc(String(run.of))}`,
            `${esc(shareOf(run.weight))} of the route's calls · ${esc(run.steps.map(shareOf).join(" → "))}`)}
      ${kpi("Canary", hallmarkLink(run.hallmark_id), `against ${hallmarkLink(run.baseline_id)}`)}
      ${kpi("Calls this step", int(step.calls || 0),
            need != null ? `of the ${esc(String(need))} a judgement needs` : "&nbsp;")}
      ${kpi("Step time", time[0], time[1])}
    </div>
    ${sloNote(slo)}
    <div style="margin-top:12px">${canaryStepsTable(run)}</div>
    <div class="actions" style="margin-top:12px">
      <button class="btn danger" data-canary-cancel="${esc(run.route)}">Stop the canary…</button></div>
    <p class="dim" style="font-size:12px;margin:8px 0 0">Started by <span class="mono">${esc(run.requested_by || "—")}</span>
      ${ago(run.created_at)}${run.reason ? ` · ${esc(run.reason)}` : ""}. Stopping leaves the route as this step left it.</p>`;
}
function canaryRuns(runs){
  return table([
    { label:"Run", render:x => `<span class="mono">${esc(x.id)}</span>` },
    { label:"Canary", render:x => hallmarkLink(x.hallmark_id) },
    { label:"Steps", render:x => (x.results || []).map(s => `${esc(shareOf(s.weight))} ${stepBadge(s.outcome)}`).join(" ")
        + (x.steps || []).slice((x.results || []).length).map(w => ` <span class="dim">${esc(shareOf(w))}</span>`).join("") },
    { label:"Status", sort:x => x.status, render:x => canaryBadge(x.status) },
    { label:"Outcome", render:x => x.outcome ? `<span class="dim">${esc(x.outcome)}</span>` : NA },
    { label:"By", render:x => `<span class="mono">${esc(x.requested_by || "—")}</span>` },
    { label:"Started", sort:x => x.created_at, render:x => when(x.created_at) },
  ], runs, { id:"canaryruns", sortKey:"Started", sortDir:"desc",
             empty:"No canary has run on this route." });
}
function controllerCard(route, res){
  return card("Release controller", sect(res, d => {
    const runs = d.runs || [];
    const running = runs.find(x => x.status === "running");
    // A share left with another hallmark (a run stopped where it stood, or one given by hand):
    // the controller takes that hallmark on again, and refuses any other until the split is gone.
    const others = Object.entries(route.traffic || {})
      .filter(([id, w]) => id !== route.current && Number(w) > 0).map(([id]) => id);
    const split = !others.length ? ""
      : `<div class="note warn" style="margin:0 0 10px">The route still splits its calls with
          ${others.map(hallmarkLink).join(", ")}. ${others.length === 1
            ? "A run may take it on again, from its first share; any other hallmark is refused until it is promoted or rolled back."
            : "No run starts until the split is promoted or rolled back."}</div>`;
    const start = others.length > 1 ? ""
      : `<div class="actions"><button class="btn pri" data-canary-start="${esc(route.name)}">Run a canary…</button></div>`;
    const top = running ? canaryRunning(running, d.slo)
      : !route.current ? `<div class="note">Nothing serves this route yet: promote a hallmark directly first,
          so a canary has a current hallmark to be measured against.</div>`
      : `<p class="dim" style="margin:0 0 10px;font-size:12.5px">A canary takes a rising share of the route's
          calls, step by step, and is held to the policy's SLOs at every step: it is withdrawn the moment its own
          calls breach them, and serves the route once the last step, always 100%, holds.</p>${split}${start}`;
    // With nothing running, the last run step by step: what each step saw, and what broke.
    const last = !running && runs.length ? `<h4 style="margin:18px 0 8px">The last run, step by step</h4>
        ${canaryStepsTable(runs[0])}` : "";
    return top + last + `<h4 style="margin:18px 0 8px">Runs</h4>` + canaryRuns(runs);
  }, "release controller"), { sub:"GET /api/v1/routes/{route}/canaries" });
}

/* Which guardrail patterns masked part of the prompt or the answer. */
function maskedNote(masked){
  const m = masked || {};
  const sides = [["prompt", m.input || []], ["answer", m.output || []]].filter(([, names]) => names.length);
  return sides.length ? " · masked " + sides.map(([side, names]) =>
    `${names.map(n => `<span class="mono">${esc(n)}</span>`).join(", ")} in the ${side}`).join("; ") : "";
}

function wireRouteActions(){
  document.querySelectorAll("[data-route-rollback]").forEach(b => b.onclick = () => runAction({
    title:`Roll back ${b.dataset.routeRollback}?`,
    body:"The route returns to its previous hallmark if that still serves, else the newest one in its history that does.",
    extra:`<label for="rbr">Reason</label><input id="rbr" type="text" data-field="reason" value="manual rollback">`,
    path:`/api/v1/routes/${routePath(b.dataset.routeRollback)}/rollback`,
    payload: f => ({ reason: f.reason || "manual rollback" }), confirm:"Roll back", danger:true,
    success:"Route rolled back.",
  }));
  document.querySelectorAll("[data-route-promote]").forEach(b => b.onclick = () => runAction({
    title:`Promote on ${b.dataset.routePromote}`,
    body:"Live traffic needs a valid production hallmark whose dependencies all still hold; a shadow also takes a staging one.",
    extra:`<label for="pmh">Hallmark id</label><input id="pmh" type="text" data-field="hallmark_id" placeholder="hm_…">
      <label for="pms">Strategy</label><select id="pms" data-field="strategy">
        <option value="direct">direct — all traffic at once</option>
        <option value="canary">canary — a share of traffic</option>
        <option value="shadow">shadow — a copy of every call</option></select>
      <label for="pmw">Canary share, percent</label><input id="pmw" type="number" min="1" max="100" data-field="weight" placeholder="10">`,
    path:`/api/v1/routes/${routePath(b.dataset.routePromote)}/promote`,
    payload: f => {
      const p = { hallmark_id: (f.hallmark_id || "").trim(), strategy: f.strategy || "direct" };
      if(p.strategy === "canary" && f.weight) p.weight = Number(f.weight);
      return p;
    },
    confirm:"Promote", success:"Route moved.",
  }));
  document.querySelectorAll("[data-canary-start]").forEach(b => b.onclick = () => runAction({
    title:`Run a canary on ${b.dataset.canaryStart}`,
    body:`The hallmark takes each share in turn for the step's time, and moves on only once its own calls
      held the policy's SLOs. The last step is always 100%: after it, the hallmark serves the route.
      Leave a field empty for the deployment settings' default.`,
    extra:`<label for="cnh">Hallmark id</label><input id="cnh" type="text" data-field="hallmark_id" placeholder="hm_…">
      <label for="cns">Shares, percent</label><input id="cns" type="text" data-field="steps" placeholder="e.g. 10, 50, 100">
      <label for="cnt">Seconds per step</label><input id="cnt" type="number" min="1" max="86400" data-field="step_seconds" placeholder="e.g. 300">
      <label for="cnr">Reason</label><input id="cnr" type="text" data-field="reason" maxlength="500">`,
    path:`/api/v1/routes/${routePath(b.dataset.canaryStart)}/canary`,
    payload: f => {
      const p = { hallmark_id: (f.hallmark_id || "").trim(), reason: (f.reason || "").trim() };
      const steps = String(f.steps || "").split(/[\s,]+/).filter(Boolean).map(Number);
      if(steps.length) p.steps = steps;
      if(f.step_seconds) p.step_seconds = Number(f.step_seconds);
      return p;
    },
    confirm:"Start", success:"Canary started: its first step is live.",
  }));
  document.querySelectorAll("[data-canary-cancel]").forEach(b => b.onclick = () => runAction({
    title:`Stop the canary on ${b.dataset.canaryCancel}?`,
    body:"The run stops where it is. The route keeps the split this step gave it; roll back to take the canary out.",
    extra:`<label for="cnc">Reason</label><input id="cnc" type="text" data-field="reason" maxlength="500" value="stopped from the console">`,
    path:`/api/v1/routes/${routePath(b.dataset.canaryCancel)}/canary/cancel`,
    payload: f => ({ reason: (f.reason || "").trim() }), confirm:"Stop", danger:true,
    success:"Canary stopped.",
  }));
  const go = $("#invgo"), where = $("#invwhere"), out = $("#invout");
  if(go) go.onclick = async () => {
    let variables;
    try { variables = JSON.parse($("#invvars").value || "{}"); }
    catch(e){ out.innerHTML = `<div class="note bad">The variables are not JSON: ${esc(e.message)}</div>`; return; }
    const key = ($("#invkey").value || "").trim();
    go.disabled = true; out.innerHTML = loadingPanel("the call");
    try {
      const body = await postAsEngineer(`/api/v1/invoke/${routePath(go.dataset.route)}`,
        key ? { variables, key } : { variables }, "Invoking a route is an engineer action.");
      out.innerHTML = body ? invokeResult(body) : "";
    } catch(e){
      if(e.status === 401) MEMORY_KEY = "";
      const code = e.body && e.body.error && e.body.error.code;
      out.innerHTML = `<div class="note bad"><b>${esc(code || "refused")}</b> ${esc(e.message)}</div>`;
    } finally { go.disabled = false; }
  };
  if(where) where.onclick = async () => {
    const key = ($("#invkey").value || "").trim();
    if(!key){ out.innerHTML = `<div class="note">Enter a split key first.</div>`; return; }
    try {
      const d = await api.get(`/api/v1/resolve/${routePath(where.dataset.route)}?key=${encodeURIComponent(key)}`, 0);
      out.innerHTML = `<div class="note ${d.serves ? "" : "bad"}">Key <span class="mono">${esc(key)}</span> lands at
        ${esc(Number(d.point).toFixed(2))} of 100, on ${hallmarkLink(d.hallmark_id)} (${esc(d.variant)},
        ${esc(String(d.weight))}% share): ${d.serves ? "it would answer." : `refused — ${esc(d.code)}: ${esc(d.problem)}`}</div>`;
    } catch(e){ out.innerHTML = `<div class="note bad">${esc(e.message)}</div>`; }
  };
}
