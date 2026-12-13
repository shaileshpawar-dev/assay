/* Artifact Registry -- every releasable thing, side by side.
 *
 * One list for every kind: model versions (numbered by the model registry,
 * each with the digest of its file and input signature), prompts, golden sets
 * and policies. The digest is what a release decision binds to, so it is the
 * column that matters; a model version registered before digests existed is
 * shown as pending, never hidden. Everything is read from /api/v1/artifacts --
 * the browser computes nothing it then presents as fact.
 */
const ARTIFACT_KINDS = {
  model:           { label:"Model",           tone:"info" },
  prompt:          { label:"Prompt",          tone:"acc"  },
  golden_set:      { label:"Golden set",      tone:"warn" },
  policy:          { label:"Policy",          tone:"ok"   },
  endpoint_config: { label:"Endpoint config", tone:"mute" },
  judge:           { label:"Judge",           tone:"mute" },
};
function kindBadge(kind){
  const k = ARTIFACT_KINDS[kind] || { label:String(kind), tone:"mute" };
  return badge(k.label, k.tone);
}
/* "sha256:" and the first 12 hex digits on screen; the whole digest copies. */
function digestCell(digest){
  return digest ? copyable(digest, String(digest).slice(0, 19), { label:"digest" })
                : badge("pending", "warn");
}
function artifactHref(kind, name, version){
  return `#/registry/${encodeURIComponent(kind)}/${encodeURIComponent(name)}`
    + (version ? `/${encodeURIComponent(version)}` : "");
}
function jsonBlock(value){
  return `<pre class="jsonview">${esc(JSON.stringify(value, null, 2))}</pre>`;
}

PAGES.registry = {
  title: "Artifact Registry",
  intro: "Every model, prompt, golden set and policy, side by side, each version with "
       + "the digest a release decision binds to.",
  async render(){
    const [kind, name, version] = routeParams();
    if(kind && name) return registryDetail(kind, name, version);

    const r = await loadAll({ list:"/api/v1/artifacts", policies:"/api/v1/policies" }, 6000);
    if(!r.list.ok) return errorState(r.list.error, "registry");
    const d = r.list.data, kinds = d.kinds || {}, rows = d.artifacts || [];
    const active = r.policies.ok ? r.policies.data.active : null;
    const gate = !active ? ""
      : active.source === "registered" ? `the gate decides under ${esc(active.name)} v${int(active.version)}`
      : "the gate uses the profile's thresholds";

    const kpis = `<div class="grid g4">
      ${kpi("Models", int(kinds.model || 0),
        d.pending ? `${int(d.pending)} version(s) pending a digest` : "every version digested")}
      ${kpi("Prompts", int(kinds.prompt || 0), "sandboxed templates")}
      ${kpi("Golden sets", int(kinds.golden_set || 0), "items stored by split digest")}
      ${kpi("Policies", int(kinds.policy || 0), gate)}
    </div>`;

    const list = rows.length ? table([
      { label:"Kind", sort:a => a.kind, render:a => kindBadge(a.kind) },
      { label:"Name", sort:a => a.name,
        render:a => `<a href="${artifactHref(a.kind, a.name)}"><b>${esc(a.name)}</b></a>` },
      { label:"Newest", num:true, sort:a => a.version,
        render:a => `<a class="mono" href="${artifactHref(a.kind, a.name, a.version)}">v${int(a.version)}</a>`
          + (a.versions > 1 ? ` <span class="dim">of ${int(a.versions)}</span>` : "") },
      { label:"Digest", sort:a => a.digest || "", render:a => digestCell(a.digest) },
      { label:"Status", sort:a => a.status, render:a => a.status === "recorded"
          ? badge("recorded", "ok") : badge("pending", "warn") },
      { label:"Author", sort:a => a.author || "",
        render:a => a.author ? `<span class="mono">${esc(a.author)}</span>` : NA },
      { label:"Registered", sort:a => a.created_at || "", render:a => when(a.created_at) },
    ], rows, { id:"registry", filter:"Filter by kind, name or digest", empty:"" })
    : emptyState("Nothing is registered yet. Train or upload a model, or register a prompt, "
      + "golden set or policy with: assay artifacts register <kind> <name> <file>");

    const note = d.pending ? `<p class="dim" style="margin:12px 0 0;font-size:12.5px">
      Pending model versions were registered before digests existed;
      <span class="mono">assay artifacts backfill</span> records them.</p>` : "";
    return kpis + card("Artifacts", list + note,
      { flush: rows.length > 0, sub: `${rows.length} artifact(s), newest version of each` });
  }
};

/* One artifact: a version's digest and content, and every version before it. */
async function registryDetail(kind, name, version){
  const base = `/api/v1/artifacts/${encodeURIComponent(kind)}/${encodeURIComponent(name)}`;
  let versions, record;
  try {
    versions = (await api.get(`${base}/versions`, 6000)).versions || [];
    const newest = versions.length ? versions[versions.length - 1].version : null;
    record = await api.get(`${base}/versions/${encodeURIComponent(version || newest)}`, 6000);
  } catch(e){ return errorState(e.message || String(e), "registry"); }
  const newest = versions.length ? versions[versions.length - 1].version : null;
  const description = (record.metadata || {}).description;

  const back = `<p style="margin:0 0 12px"><a href="#/registry">&larr; All artifacts</a></p>`;
  const summary = card(name, `<dl class="kv">
      <dt>Kind</dt><dd>${kindBadge(kind)}</dd>
      <dt>Version</dt><dd><span class="mono">v${int(record.version)}</span>
        ${record.version === newest ? badge("newest", "ok") : badge("superseded", "mute")}</dd>
      <dt>Digest</dt><dd>${digestCell(record.digest)}</dd>
      <dt>Author</dt><dd>${record.author ? `<span class="mono">${esc(record.author)}</span>` : NA}</dd>
      <dt>Registered</dt><dd>${when(record.created_at)}</dd>
      ${record.storage_uri ? `<dt>Stored at</dt><dd>${copyable(record.storage_uri,
        record.storage_uri.length > 64 ? "…" + record.storage_uri.slice(-63) : record.storage_uri,
        { label:"storage URI" })}</dd>` : ""}
      ${description ? `<dt>Description</dt><dd>${esc(description)}</dd>` : ""}
    </dl>`, { sub: ARTIFACT_KINDS[kind] ? ARTIFACT_KINDS[kind].label : kind });

  const body = await kindBody(kind, name, record);

  const history = card("Versions", table([
    { label:"Version", num:true, sort:v => v.version,
      render:v => `<a class="mono" href="${artifactHref(kind, name, v.version)}">v${int(v.version)}</a>` },
    { label:"Digest", render:v => digestCell(v.digest) },
    { label:"Author", render:v => v.author ? `<span class="mono">${esc(v.author)}</span>` : NA },
    { label:"Registered", sort:v => v.created_at || "", render:v => when(v.created_at) },
  ], versions, { id:`registry-${kind}-${name}`, sortKey:"Version", sortDir:"desc", empty:"" }),
    { flush:true, sub:`${versions.length} version(s); each is immutable` });

  const content = record.content ? card("Content", `<p class="dim" style="margin:0;font-size:12.5px">
      The digest covers this content in canonical form: keys sorted, text in Unicode NFC,
      no insignificant whitespace.</p>${jsonBlock(record.content)}`) : "";
  return back + summary + body + history + content;
}

async function kindBody(kind, name, record){
  if(kind === "model"){
    const link = `<a class="btn sm" href="#/models/${encodeURIComponent(name)}/${record.version}">
      Open the model version</a>`;
    return record.digest ? card("Model version", `<p class="dim" style="margin:0 0 10px">
        The digest covers the model file's SHA-256 and its input signature; stages and
        approvals live with the model.</p>${link}`)
      : card("Model version", `<p style="margin:0 0 10px">This version was registered before
        digests existed. <span class="mono">assay artifacts backfill</span> hashes its file and
        records it.</p>${link}`);
  }
  if(kind === "prompt"){
    const c = record.content || {};
    return card("Prompt", `<dl class="kv">
        <dt>Route</dt><dd class="mono">${esc(c.target_route || "")}</dd>
        <dt>Parameters</dt><dd class="mono">${esc(JSON.stringify(c.parameters || {}))}</dd>
      </dl>
      ${c.system ? `<h4 style="margin:14px 0 0">System</h4><pre class="jsonview">${esc(c.system)}</pre>` : ""}
      <h4 style="margin:14px 0 0">Template</h4><pre class="jsonview">${esc(c.template || "")}</pre>`);
  }
  if(kind === "golden_set") return goldenSetBody(name, record);
  if(kind === "policy"){
    let policy;
    try {
      policy = await api.get(`/api/v1/policies/${encodeURIComponent(name)}?version=${record.version}`, 6000);
    } catch(e){ return card("Policy", unavailable(`The policy could not be read: ${e.message}`)); }
    return card("Policy", `<pre class="jsonview">${esc(policy.yaml || "")}</pre>`, {
      right: policy.in_force ? badge("the gate decides under it", "ok", true)
        : badge(name === "default" ? "superseded" : "not read by the gate", "mute") });
  }
  return "";
}

async function goldenSetBody(name, record){
  const c = record.content || {}, splits = c.splits || {}, meta = record.metadata || {};
  const order = ["calibration", "anchor", "eval"].filter(s => splits[s]);
  const base = `/api/v1/artifacts/golden_set/${encodeURIComponent(name)}/versions/${record.version}/splits/`;
  const spec = {};
  order.forEach(s => { spec[s] = `${base}${s}?limit=3`; });
  const previews = await loadAll(spec, 6000);
  const prov = c.provenance || {};
  const notes = [];
  Object.entries(meta.repeated_items || {}).forEach(([s, n]) =>
    notes.push(`${int(n)} item(s) repeated within ${esc(s)}`));
  Object.entries(meta.shared_items || {}).forEach(([pair, n]) =>
    notes.push(`${int(n)} item(s) shared by ${esc(pair.replace("/", " and "))}`));

  const facts = `<dl class="kv">
      <dt>Licence</dt><dd class="mono">${esc(c.licence || "")}</dd>
      <dt>Languages</dt><dd>${(c.languages || []).map(l => badge(l, "mute")).join(" ") || NA}</dd>
      <dt>Source</dt><dd>${esc(prov.source || "")}</dd>
      ${prov.method ? `<dt>Labelled</dt><dd>${esc(prov.method)}</dd>` : ""}
      ${prov.collected ? `<dt>Collected</dt><dd>${esc(prov.collected)}</dd>` : ""}
    </dl>${notes.length ? `<p style="margin:12px 0 0">${badge("note", "warn")} ${notes.join("; ")}
      -- recorded for Phase 4 to judge, not refused.</p>` : ""}`;

  const table_ = table([
    { label:"Split", render:s => `<b>${esc(s)}</b>` },
    { label:"Items", num:true, render:s => int(splits[s].items) },
    { label:"Digest", render:s => digestCell(splits[s].digest) },
    { label:"First items (checked against the digest)", render:s => {
        const p = previews[s];
        if(!p || !p.ok) return `<span class="dim">${esc(p ? p.error : "not read")}</span>`;
        return p.data.items.map(i => `<div class="mono dim" style="font-size:11.5px;white-space:nowrap;
          overflow:hidden;text-overflow:ellipsis;max-width:56ch">${esc(JSON.stringify(i))}</div>`).join("");
      } },
  ], order, { empty:"" });
  return card("Golden set", facts, { sub:"each split stored under its own digest" })
    + card("Splits", table_, { flush:true, sub:`${order.length} split(s)` });
}
