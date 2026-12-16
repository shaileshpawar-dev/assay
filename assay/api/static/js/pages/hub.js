/* Hub -- find models and datasets on Hugging Face, Kaggle and OpenML, and
 * import them safely.
 *
 *   #/hub?kind=model&q=sentiment     search
 *   #/hub/imp_123                    one import: files, digests, datasets
 *
 * Assay never re-hosts these items: each import downloads with the server's
 * own credentials, keeps only formats that cannot run code, and records the
 * exact revision, licence and a digest of every file.
 */

const HUB_LICENCE_KIND = {
  permissive:"ok", share_alike:"ok", restricted_use:"warn",
  non_commercial:"bad", no_derivatives:"bad", unknown:"mute",
};
const HUB_LICENCE_LABEL = {
  permissive:"permissive", share_alike:"share-alike", restricted_use:"use-restricted",
  non_commercial:"non-commercial", no_derivatives:"no derivatives", unknown:"licence unknown",
};
const HUB_SOURCE_LABEL = { huggingface:"Hugging Face", kaggle:"Kaggle", openml:"OpenML" };

function hubBytes(n){
  if(!has(n) || typeof n !== "number" || n <= 0) return NA;
  const u = ["B","KB","MB","GB","TB"]; let i = 0, v = n;
  while(v >= 1024 && i < u.length - 1){ v /= 1024; i++; }
  return `${v.toFixed(v >= 10 || i === 0 ? 0 : 1)} ${u[i]}`;
}
function hubLicence(cls, name, source){
  if(!name && source === "openml") return badge("checked on import", "mute");
  return `${badge(HUB_LICENCE_LABEL[cls] || cls, HUB_LICENCE_KIND[cls] || "mute")}
    <span class="mono dim" style="font-size:11px">${esc(name || "")}</span>`;
}
function hubStatus(s){
  return badge(s, s === "done" ? "ok" : s === "failed" ? "bad" : "info", s !== "done" && s !== "failed");
}

PAGES.hub = {
  title: "Hub",
  intro: "Search Hugging Face, Kaggle and OpenML, and import models and datasets with their exact "
       + "revision, licence and file digests. Only formats that cannot run code are kept; a licence the "
       + "policy does not allow needs an approver's recorded exception.",
  async render(){
    const id = routeParam();
    if(id) return await hubImportDetail(id);
    const q = hashQuery();
    const kind = q.get("kind") === "dataset" ? "dataset" : "model";
    const text = q.get("q") || "";
    const source = q.get("source") || "";
    const task = q.get("task") || "";

    const spec = { sources:"/api/v1/hub/sources", imports:`/api/v1/hub/imports?limit=50` };
    if(text || task){
      const p = new URLSearchParams({ q:text, kind });
      if(source) p.set("source", source);
      if(task) p.set("task", task);
      spec.search = `/api/v1/hub/search?${p}`;
    }
    const r = await loadAll(spec, 30000);
    const S = r.sources.ok ? r.sources.data : null;

    const srcInfo = !S ? unavailable("Sources could not be read.") : `<div class="idl" style="margin:0">
      ${S.sources.map(s => `<span>${esc(HUB_SOURCE_LABEL[s.name] || s.name)}
        ${s.configured ? badge("ready","ok",true) : badge("needs credentials","warn",true)}</span>`).join("")}
      <span>allowed licences <b>${esc((S.allowed_licence_classes || []).map(c => HUB_LICENCE_LABEL[c] || c).join(", "))}</b></span>
      <span>import cap <b>${int(S.max_import_mb)} MB</b></span></div>`;

    const form = card("Search", `
      <div class="formrow">
        <select id="hubkind" aria-label="What to search for">
          <option value="model" ${kind==="model"?"selected":""}>Models</option>
          <option value="dataset" ${kind==="dataset"?"selected":""}>Datasets</option></select>
        <input type="text" id="hubq" value="${esc(text)}" maxlength="100"
          placeholder="${kind==="model" ? "e.g. sentiment, qwen gguf, resnet" : "e.g. churn, credit, titanic"}" aria-label="Search text">
        <select id="hubsource" aria-label="Source">
          <option value="">All sources</option>
          ${["huggingface","kaggle","openml"].map(s => `<option value="${s}" ${source===s?"selected":""}>${HUB_SOURCE_LABEL[s]}</option>`).join("")}</select>
        <input type="text" id="hubtask" value="${esc(task)}" maxlength="64"
          placeholder="task (optional): text-classification" aria-label="Task filter">
        <button class="btn pri" id="hubgo">${icon("search")} Search</button>
      </div>
      <div style="margin-top:12px">${srcInfo}</div>`);

    let results = "";
    if(spec.search){
      results = sect(r.search, d => {
        const errs = Object.entries(d.errors || {}).map(([s, e]) =>
          `<div class="note warn" style="margin:0 0 8px"><b>${esc(HUB_SOURCE_LABEL[s] || s)}:</b> ${esc(e.message || e.code)}</div>`).join("");
        return card(`Results`, errs + table([
          { label:"Item", sort:x => x.ref, render:x => `<a href="${esc(x.url)}" target="_blank" rel="noopener noreferrer"><b>${esc(x.title)}</b></a>
              ${x.title !== x.ref ? `<div class="mono dim" style="font-size:11px">${esc(x.ref)}</div>` : ""}
              ${x.gated ? badge("gated","warn") : ""}` },
          { label:"Source", sort:x => x.source, render:x => esc(HUB_SOURCE_LABEL[x.source] || x.source) },
          { label:"Task", render:x => x.task ? `<span class="mono">${esc(x.task)}</span>` : NA },
          { label:"Licence", sort:x => x.licence_class, render:x => hubLicence(x.licence_class, x.licence, x.source) },
          { label:"Downloads", num:true, sort:x => x.downloads || 0, render:x => int(x.downloads) },
          { label:"Size", num:true, render:x => hubBytes(x.size_bytes) },
          { label:"Tags", render:x => `<span class="dim" style="font-size:11.5px">${esc((x.tags || []).slice(0,4).join(", "))}</span>` },
          { label:"", render:x => `<button class="btn sm pri" data-hubimport
              data-source="${esc(x.source)}" data-kind="${esc(x.kind)}" data-ref="${esc(x.ref)}">Check &amp; import</button>` },
        ], d.results, { id:"hubresults", filter:"Filter results",
          empty:"Nothing matched. Try a shorter search, another source, or the other kind." }),
          { flush:true, sub:`${d.results.length} result(s) for “${d.query}”` });
      }, "search");
    }

    const imports = sect(r.imports, d => card("Imports", table([
      { label:"Import", render:x => `<a class="mono" href="#/hub/${encodeURIComponent(x.id)}"><b>${esc(x.id)}</b></a>` },
      { label:"Item", sort:x => x.ref, render:x => `<b>${esc(x.title || x.ref)}</b>
          <div class="dim" style="font-size:11px">${esc(HUB_SOURCE_LABEL[x.source] || x.source)} · ${esc(x.kind)}</div>` },
      { label:"Status", sort:x => x.status, render:x => hubStatus(x.status) },
      { label:"Licence", render:x => hubLicence(x.licence_class, x.licence) },
      { label:"Kept", num:true, render:x => `${int((x.files || []).length)} · ${hubBytes(x.total_bytes)}` },
      { label:"Refused", num:true, render:x => (x.refused || []).length ? badge(String(x.refused.length),"warn") : NA },
      { label:"Datasets", render:x => (x.dataset_versions || []).map(v =>
          `<a class="mono" href="#/datasets/${encodeURIComponent(v)}">${esc(v)}</a>`).join(" ") || NA },
      { label:"Requested", sort:x => x.created_at, render:x => when(x.created_at) },
    ], d.imports, { id:"hubimports", sortKey:"Requested", sortDir:"desc",
      empty:"No imports yet. Search above and choose “Check & import”." }),
      { flush:true, sub:"newest first" }), "imports");

    return form + results + `<div id="hubjob"></div>` + imports;
  },
  wire(){
    const go = () => {
      const p = new URLSearchParams({ kind: $("#hubkind").value, q: ($("#hubq").value || "").trim() });
      const s = $("#hubsource").value, t = ($("#hubtask").value || "").trim();
      if(s) p.set("source", s);
      if(t) p.set("task", t);
      if(!p.get("q") && !t){ toast("Type something to search for.", "bad"); return; }
      location.hash = `#/hub?${p}`;
    };
    const btn = $("#hubgo");
    if(btn) btn.onclick = go;
    ["#hubq", "#hubtask"].forEach(sel => { const el = $(sel); if(el) el.onkeydown = e => { if(e.key === "Enter") go(); }; });
    const kind = $("#hubkind");
    if(kind) kind.onchange = go;
    document.querySelectorAll("[data-hubimport]").forEach(b => b.onclick = () => hubImport(b.dataset));
  },
};

async function hubImport(d){
  let plan;
  try {
    plan = await api.get(`/api/v1/hub/items/${encodeURIComponent(d.source)}/${encodeURIComponent(d.kind)}/${d.ref.split("/").map(encodeURIComponent).join("/")}`, 0);
  } catch(e){ toast(`Could not read ${d.ref}: ${e.message}`, "bad"); return; }
  const P = plan.plan || {};
  if(P.error){ toast(`Not importable: ${P.error.message}`, "bad"); return; }
  const total = (P.files || []).reduce((n, f) => n + (f.size || 0), 0);
  const list = (P.files || []).slice(0, 12).map(f => `<li><span class="mono">${esc(f.path)}</span>
      <span class="dim">${hubBytes(f.size)}</span></li>`).join("");
  const extra = `<div style="font-size:12px;margin:0 0 10px">
      <div style="margin-bottom:6px">${hubLicence(plan.entry.licence_class, plan.entry.licence)}
        ${plan.licence_allowed ? "" : `<div class="note bad" style="margin-top:6px">The policy does not allow this
          licence class. The import will be refused unless an approver has recorded an exception.</div>`}</div>
      <div class="eyebrow">Will keep (${int((P.files || []).length)} files, ${hubBytes(total)})</div>
      <ul class="plain" style="max-height:160px;overflow:auto">${list}${(P.files || []).length > 12 ? `<li class="dim">…and ${P.files.length - 12} more</li>` : ""}</ul>
      ${(P.refused || []).length ? `<div class="eyebrow" style="margin-top:8px">Refused — can run code when loaded</div>
        <div class="mono dim">${esc(P.refused.slice(0,8).join(", "))}</div>` : ""}
      ${(P.notes || []).map(n => `<div class="dim" style="margin-top:6px">${esc(n)}</div>`).join("")}
      <label style="display:block;margin-top:10px;font-size:11.5px;color:var(--ink-3)" for="hubinclude">
        Keep only files matching (optional, comma-separated globs)</label>
      <input type="text" id="hubinclude" data-field="include" placeholder="*.onnx, *.json" maxlength="300">
      <div class="dim" style="margin-top:6px">Revision <span class="mono">${esc(String(plan.revision).slice(0, 16))}</span></div></div>`;
  const res = await runAction({
    title: `Import ${plan.entry.title || d.ref}`,
    body: `Download from ${HUB_SOURCE_LABEL[d.source] || d.source} at this exact revision.`,
    extra, confirm: "Import",
    path: "/api/v1/hub/imports",
    payload: f => ({ source: d.source, kind: d.kind, ref: d.ref,
      include: String(f.include || "").split(",").map(s => s.trim()).filter(Boolean) }),
    success: "Import queued.",
    after: async body => {
      if(body.reused){ toast("Already imported at this revision.", "ok"); location.hash = `#/hub/${body.import.id}`; return; }
      const box = $("#hubjob");
      if(box && body.import.job_id){
        box.innerHTML = card("Importing", jobPanel({ id: body.import.job_id, kind: "hub_import", status: "queued" }));
        await followJob(body.import.job_id, async () => { api.bust(); location.hash = `#/hub/${body.import.id}`; });
      }
    },
  });
  return res;
}

async function hubImportDetail(id){
  const r = await loadAll({ rec:`/api/v1/hub/imports/${encodeURIComponent(id)}` }, 0);
  if(!r.rec.ok) return errorState(r.rec.error, "hub");
  const x = r.rec.data;
  const head = `<div class="mhead"><div class="top">
      <div style="min-width:0">
        <h1 style="font-size:22px">${esc(x.title || x.ref)}</h1>
        <div class="idl">
          <span>${hubStatus(x.status)}</span>
          <span>${esc(HUB_SOURCE_LABEL[x.source] || x.source)} · <b>${esc(x.kind)}</b></span>
          <span>revision ${copyable(x.revision, String(x.revision || "").slice(0, 12), { label:"revision" })}</span>
          <span>${hubLicence(x.licence_class, x.licence)}</span>
          ${x.digest ? `<span>digest ${copyable(x.digest, String(x.digest).slice(7, 19), { label:"import digest" })}</span>` : ""}
          <span>requested <b>${esc(String(x.created_at || "").slice(0,19).replace("T"," "))}</b>${x.requested_by ? ` by ${esc(x.requested_by)}` : ""}</span>
        </div>
        ${x.error ? `<div class="note bad" style="margin-top:10px"><b>Failed.</b> ${esc(x.error)}</div>` : ""}
      </div>
      <span class="spacer"></span>
      <a class="btn" href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">Open on ${esc(HUB_SOURCE_LABEL[x.source] || x.source)}</a>
      <a class="btn" href="#/hub">Hub</a>
    </div></div>`;
  const files = card("Files kept", table([
    { label:"Path", sort:f => f.path, render:f => `<span class="mono">${esc(f.path)}</span>` },
    { label:"Size", num:true, sort:f => f.size, render:f => hubBytes(f.size) },
    { label:"SHA-256", render:f => copyable(f.sha256, String(f.sha256).slice(0, 16), { label:"sha256" }) },
  ], x.files || [], { id:"hubfiles", empty: x.status === "done" ? "No files." : "Not downloaded yet." }),
    { flush:true, sub:`${(x.files || []).length} files · ${hubBytes(x.total_bytes)}` });
  const refused = (x.refused || []).length ? card("Refused", `<p class="dim" style="margin:0 0 8px">
      Formats that can run code when loaded (pickle, PyTorch .bin/.pt, Keras, scripts) are never stored.</p>
      <div class="mono" style="font-size:12px">${(x.refused || []).map(esc).join("<br>")}</div>`) : "";
  const ds = (x.dataset_versions || []).length ? card("Registered as datasets", `<ul class="plain">${x.dataset_versions.map(v =>
      `<li><a class="mono" href="#/datasets/${encodeURIComponent(v)}"><b>${esc(v)}</b></a></li>`).join("")}</ul>
      <a class="btn pri" href="#/newproject" style="margin-top:8px">Train a model on it</a>`) : "";
  const notes = ((x.extra || {}).notes || []).length ? `<div class="note" style="margin-bottom:12px">${x.extra.notes.map(esc).join("<br>")}</div>` : "";
  const exc = x.licence_exception_id ? `<div class="note warn" style="margin-bottom:12px">Imported under licence exception
      <span class="mono">${esc(x.licence_exception_id)}</span>.</div>` : "";
  return head + notes + exc + ds + files + refused;
}

/* Assay Zoo -- ready-to-use models, rebuilt from zoo/zoo.yaml by a committed
 * script and served only under a production hallmark, like any other model.
 *
 *   #/zoo            every zoo model, by domain
 */
const ZOO_STATE = {
  serving:   ["serving", "ok"],
  trained:   ["trained, not approved", "warn"],
  not_built: ["not built", "mute"],
};

PAGES.zoo = {
  title: "Assay Zoo",
  intro: "Ready-to-use models: tabular models trained here on openly licensed datasets, and pretrained "
       + "ONNX text models evaluated here on data they were not trained on. Each one passed the same gate "
       + "as any model built here and serves only under a valid production hallmark. Rebuild them all "
       + "with python -m scripts.build_zoo.",
  async render(){
    const r = await loadAll({ zoo:"/api/v1/hub/zoo" }, 15000);
    return sect(r.zoo, z => {
      const c = z.counts || {};
      const kpis = `<div class="grid g4" style="margin-bottom:14px">
        ${kpi("Models", int(z.models.length), "in zoo/zoo.yaml")}
        ${kpi("Serving", int(c.serving || 0), "under a production hallmark")}
        ${kpi("Not approved", int(c.trained || 0), "trained; the gate refused or awaits approval")}
        ${kpi("Domains", int(z.domains.length), esc(z.domains.join(", ")))}</div>`;
      const groups = z.domains.map(domain => {
        const rows = z.models.filter(m => m.domain === domain);
        return card(domain.charAt(0).toUpperCase() + domain.slice(1), table([
          { label:"Model", sort:m => m.title, render:m => `<b>${esc(m.title)}</b>
              <div class="dim" style="font-size:11.5px">${esc(m.description)}</div>
              <div class="mono dim" style="font-size:11px">${esc(m.name)}</div>
              ${m.caveat ? `<div class="dim" style="font-size:11px;margin-top:3px">Caveat: ${esc(m.caveat)}</div>` : ""}` },
          { label:"State", sort:m => m.state, render:m => { const s = ZOO_STATE[m.state] || [m.state, "mute"];
              return badge(s[0], s[1], m.state === "serving"); } },
          { label:"ROC AUC", num:true, sort:m => ((m.model || {}).metrics || {}).roc_auc || 0,
            render:m => num(((m.model || {}).metrics || {}).roc_auc, 3) },
          { label:"F1", num:true, render:m => num(((m.model || {}).metrics || {}).f1, 3) },
          { label:"Algorithm", render:m => m.kind === "onnx_text" && !m.model
              ? `<span class="mono">onnx:${esc(m.model_ref)}</span>` : m.model ? `<span class="mono">${esc(m.model.algorithm || "-")}</span>
              <span class="dim">v${int(m.model.version)}</span>` : NA },
          { label:"Data", render:m => (m.model_ref ? `<div class="dim" style="font-size:11px">evaluated on</div>` : "")
              + `<a href="#/hub?kind=dataset&source=${esc(m.source)}&q=${encodeURIComponent(m.ref)}">${esc(m.source)} ${esc(m.ref)}</a>` },
          { label:"", render:m => m.state === "serving"
              ? `<a class="btn sm pri" href="#/predict?model=${encodeURIComponent(m.name)}">Try it</a>
                 <a class="btn sm" href="#/models/${encodeURIComponent(m.name)}">Evidence</a>`
              : m.model ? `<a class="btn sm" href="#/models/${encodeURIComponent(m.name)}">Why not</a>` : "" },
        ], rows, { id:`zoo-${domain}`, empty:"" }), { flush:true, sub:`${rows.length} model(s)` });
      }).join("");
      return kpis + groups;
    }, "zoo");
  },
};
