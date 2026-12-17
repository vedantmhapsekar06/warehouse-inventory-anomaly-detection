// Plain JavaScript front end for the Flask API. No libraries.
let D = null, PAGE = "overview", SKU = null;
const F = { q: "", band: "", from: "", to: "" };
let SORT = { key: "risk", dir: -1 };
const $ = (id) => document.getElementById(id);
const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const n0 = (v) => (v === null || v === undefined ? "—" : Math.round(v).toLocaleString());
const n1 = (v) => (v === null || v === undefined ? "—" : (+v).toFixed(1));
const money = (v) => (v === null || v === undefined ? "—" : "$" + (+v).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }));
const pct = (v) => (v === null || v === undefined ? "—" : Math.round(v * 100) + "%");
const ANOM = ["shrinkage", "entry_error", "duplicate_receipt", "demand_spike"];
const LABEL = { shrinkage: "Shrinkage", entry_error: "Entry error", duplicate_receipt: "Duplicate receipt",
  demand_spike: "Demand spike", stockout: "Stockout risk", overstock: "Overstock" };
const COLOR = { shrinkage: "#e0413a", entry_error: "#e8890c", duplicate_receipt: "#b7791f", demand_spike: "#0d9488",
  stockout: "#7c3aed", overstock: "#2563eb", High: "#e0413a", Medium: "#e8890c", Low: "#3b82f6" };
const I = {
  grid: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-4-4"/>',
  down: '<path d="M3 7l6 6 4-4 8 8M21 11v6h-6"/>',
  box: '<path d="M3 7l9-4 9 4v10l-9 4-9-4zM3 7l9 4 9-4M12 11v10"/>',
  chart: '<path d="M3 3v18h18M7 15l4-4 3 3 5-6"/>',
  shield: '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/><path d="m9 12 2 2 4-4"/>',
  alert: '<path d="M12 3 2 20h20zM12 10v4M12 17h.01"/>',
  layers: '<path d="m12 3 9 5-9 5-9-5zM3 13l9 5 9-5"/>',
  file: '<path d="M14 3H6v18h12V7z"/><path d="M14 3v4h4"/><path d="m9 14 2 2 4-4"/>',
  check: '<circle cx="12" cy="12" r="9"/><path d="m8 12 3 3 5-6"/>',
  cart: '<path d="M3 4h2l2 11h11l2-8H6"/><circle cx="9" cy="19" r="1.5"/><circle cx="17" cy="19" r="1.5"/>',
  bolt: '<path d="M13 2 4 14h7l-1 8 9-12h-7z"/>',
  pause: '<rect x="6" y="5" width="4" height="14" rx="1"/><rect x="14" y="5" width="4" height="14" rx="1"/>',
  count: '<path d="M9 5h11M9 12h11M9 19h11M4 5l1 1 2-2M4 12l1 1 2-2M4 19l1 1 2-2"/>',
  dl: '<path d="M12 4v12M7 11l5 5 5-5M4 20h16"/>',
};
const svg = (k) => `<svg viewBox="0 0 24 24">${I[k]}</svg>`;

// ======================================================================== upload
const drop = $("drop");
$("file").onchange = () => { if ($("file").files[0]) upload($("file").files[0]); };
["dragenter", "dragover"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((e) => drop.addEventListener(e, (ev) => { ev.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (ev) => { const f = ev.dataTransfer.files[0]; if (f) upload(f); });
$("new-upload").onclick = () => { $("file").value = ""; $("app").hidden = true; $("landing").hidden = false; $("error").hidden = true; };

async function upload(f) {
  $("error").hidden = true;
  if (!/\.csv$/i.test(f.name)) return showError("Please choose a .csv file.");
  const fd = new FormData();
  fd.append("file", f);
  $("loading").hidden = false;
  try {
    const r = await fetch("/api/upload", { method: "POST", body: fd });
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    if (!j.sku_status.some((s) => s.status === "ok") && !j.rejected.length) throw new Error("No SKU has 29 consecutive days of history.");
    D = j; D.file = f.name; SKU = null;
    $("landing").hidden = true; $("app").hidden = false;
    $("file-chip").innerHTML = `${svg("file")}<span>${esc(f.name)}</span>`;
    go(D.sku_status.some((s) => s.status === "ok") ? "overview" : "quality");
  } catch (e) {
    showError(e.message);
  } finally {
    $("loading").hidden = true;
    $("file").value = "";
  }
}
function showError(m) { $("error").textContent = m; $("error").hidden = false; }

// ======================================================================== navigation
const isA = (x) => ANOM.includes(x.alert_type);
const PAGES = {
  overview: { icon: "grid", title: "Overview", sub: "Where the risk is in this file", count: () => null },
  alerts: { icon: "list", title: "All alerts", sub: "Every alert, highest risk first", count: () => D.alerts.length, filter: () => true },
  anomaly: { icon: "search", title: "Anomalies", sub: "Stock discrepancies and unusual activity, each with its reason", count: () => D.alerts.filter(isA).length, filter: isA },
  stockout: { icon: "down", title: "Stockout risk", sub: "Likely to run out within the SKU's lead time", count: () => D.alerts.filter((x) => x.alert_type === "stockout").length, filter: (x) => x.alert_type === "stockout" },
  overstock: { icon: "box", title: "Overstock", sub: "", count: () => D.alerts.filter((x) => x.alert_type === "overstock").length, filter: (x) => x.alert_type === "overstock" },
  skus: { icon: "chart", title: "SKU explorer", sub: "Stock history, forecasts and alerts for one SKU", count: () => D.sku_status.filter((s) => s.status === "ok").length },
  quality: { icon: "shield", title: "Data quality", sub: "Rows that failed validation and SKUs that could not be scored", count: () => D.rejected.length + D.sku_status.filter((s) => s.status !== "ok").length },
};

function go(p) {
  PAGE = p;
  PAGES.overstock.sub = `More stock than ${D.settings.overstock_days} days of forecast demand`;
  const item = (k) => { const c = PAGES[k].count(); return `<button class="nav-item ${k === p ? "on" : ""}" data-p="${k}">${svg(PAGES[k].icon)}${PAGES[k].title}${c === null ? "" : `<span class="n">${c.toLocaleString()}</span>`}</button>`; };
  $("menu").innerHTML = item("overview") + `<div class="nav-sep">Alerts</div>` + ["alerts", "anomaly", "stockout", "overstock"].map(item).join("") +
    `<div class="nav-sep">Explore</div>` + ["skus", "quality"].map(item).join("");
  $("menu").querySelectorAll(".nav-item").forEach((b) => (b.onclick = () => go(b.dataset.p)));
  $("page-title").textContent = PAGES[p].title;
  $("page-sub").textContent = PAGES[p].sub;
  $("page-actions").innerHTML = "";
  window.scrollTo(0, 0);
  if (p === "overview") overview();
  else if (PAGES[p].filter) alertsPage();
  else if (p === "skus") skuPage();
  else qualityPage();
}

// ======================================================================== overview
function overview() {
  const a = D.alerts, cnt = (f) => a.filter(f).length;
  const okSkus = D.sku_status.filter((s) => s.status === "ok").length;
  const kpis = [
    ["layers", okSkus, "SKUs monitored", "#4f46e5", "#eef0ff"],
    ["alert", cnt((x) => x.band === "High"), "High-risk alerts", "#e0413a", "#fdeceb"],
    ["search", cnt(isA), "Anomalies found", "#e8890c", "#fff3e2"],
    ["down", D.latest.filter((r) => r.stockout_flag).length, "SKUs at stockout risk now", "#7c3aed", "#f3edff"],
    ["box", D.latest.filter((r) => r.overstock_flag).length, "SKUs overstocked now", "#2563eb", "#eaf2ff"]];
  const bands = ["High", "Medium", "Low"].map((b) => [b, cnt((x) => x.band === b)]);
  const types = Object.keys(LABEL).map((t) => [t, cnt((x) => x.alert_type === t)]).filter(([, v]) => v).sort((p, q) => q[1] - p[1]);
  const maxT = Math.max(1, ...types.map(([, v]) => v));
  const top = [...a].sort((p, q) => q.risk - p.risk).slice(0, 7);
  const now = [...D.latest].filter((r) => r.stockout_flag || r.overstock_flag)
    .sort((p, q) => (q.stockout_prob ?? 0) - (p.stockout_prob ?? 0)).slice(0, 7);
  $("page").innerHTML = `
    <div class="grid g5">${kpis.map(([ic, v, l, c, s]) => `<div class="card kpi" style="--c:${c};--c-soft:${s}"><div class="ic">${svg(ic)}</div><div class="v">${v.toLocaleString()}</div><div class="l">${l}</div></div>`).join("")}</div>
    <div class="grid g2 mt">
      <div class="card"><h3>Risk mix <span class="muted">${a.length.toLocaleString()} alerts</span></h3>
        <div class="stack">${bands.map(([b, v]) => `<i style="width:${(100 * v) / Math.max(1, a.length)}%;background:${COLOR[b]}"></i>`).join("")}</div>
        <div class="legend-row">${bands.map(([b, v]) => `<div><span class="dot" style="background:${COLOR[b]}"></span><b>${v.toLocaleString()}</b><span>${b}</span></div>`).join("")}</div>
        <p class="muted" style="margin:14px 0 0;font-size:12.5px">Risk = probability × (0.6 × value-at-risk rank + 0.4 × severity). High ≥ 70, Medium ≥ 40.</p></div>
      <div class="card"><h3>Alerts by type</h3>
        ${types.map(([t, v]) => `<div class="hbar"><span>${LABEL[t]}</span><div class="track"><i style="width:${(100 * v) / maxT}%;background:${COLOR[t]}"></i></div><span class="num">${v.toLocaleString()}</span></div>`).join("") || '<p class="muted">No alerts.</p>'}</div>
    </div>
    <div class="grid g3-1 mt">
      <div class="card"><h3>Highest-risk alerts <a data-go="alerts">View all →</a></h3>
        ${top.map((x) => row(x, `${LABEL[x.alert_type]} · ${esc(x.date)}`, `<span class="score" style="background:${COLOR[x.band]}1a;color:${COLOR[x.band]}">${Math.round(x.risk)}</span>`)).join("") || '<p class="muted">No alerts.</p>'}</div>
      <div class="card"><h3>Needs attention on the last day</h3>
        ${now.map((r) => `<div class="list-row" data-sku="${esc(r.sku)}"><span class="bar" style="background:${r.stockout_flag ? COLOR.stockout : COLOR.overstock}"></span>
          <div><div class="t">${esc(r.sku)}</div><div class="s">${r.stockout_flag ? `Stockout risk ${pct(r.stockout_prob)}` : `Cover ${r.fc_days_of_cover === null ? "∞" : n0(r.fc_days_of_cover)} days`}</div></div>
          <span class="muted">${n0(r.recorded_stock)} on hand</span></div>`).join("") || '<p class="muted">Nothing flagged on the last day.</p>'}</div>
    </div>`;
  bindRows();
  $("page").querySelectorAll("[data-go]").forEach((e) => (e.onclick = () => go(e.dataset.go)));
}

function row(x, sub, right) {
  return `<div class="list-row" data-i="${D.alerts.indexOf(x)}"><span class="bar" style="background:${COLOR[x.alert_type]}"></span>
    <div><div class="t">${esc(x.sku)}</div><div class="s">${sub}</div></div>${right}</div>`;
}
function bindRows() {
  $("page").querySelectorAll("[data-i]").forEach((e) => (e.onclick = () => openAlert(D.alerts[+e.dataset.i])));
  $("page").querySelectorAll(".list-row[data-sku]").forEach((e) => (e.onclick = () => { SKU = e.dataset.sku; go("skus"); }));
}

// ======================================================================== alert tables
const COLS = [["band", "Risk band"], ["risk", "Score", 1], ["sku", "SKU"], ["date", "Date"], ["alert_type", "Type"],
  ["probability", "Confidence", 1], ["value_at_risk", "Value at risk", 1], ["action", "Action"]];

function rowsFor() {
  const q = F.q.trim().toLowerCase();
  return D.alerts.filter((x) => PAGES[PAGE].filter(x) && (!q || x.sku.toLowerCase().includes(q)) && (!F.band || x.band === F.band) &&
    (!F.from || x.date >= F.from) && (!F.to || x.date <= F.to))
    .sort((p, q2) => (p[SORT.key] > q2[SORT.key] ? 1 : p[SORT.key] < q2[SORT.key] ? -1 : 0) * SORT.dir);
}

function alertsPage() {
  $("page-actions").innerHTML = `<button class="btn primary" id="export">${svg("dl")}Export CSV</button>`;
  $("export").onclick = exportCsv;
  $("page").innerHTML = `
    <div class="toolbar">
      <label class="search">${svg("search")}<input id="q" placeholder="Search SKU" value="${esc(F.q)}"></label>
      <div class="seg" id="seg">${["", "High", "Medium", "Low"].map((b) => `<button data-b="${b}" class="${F.band === b ? "on" : ""}">${b || "All"}</button>`).join("")}</div>
      <input type="date" id="from" value="${F.from}" title="From"><input type="date" id="to" value="${F.to}" title="To">
      <span class="count" id="count"></span>
    </div>
    <div class="card table-card"><div class="table-wrap"><table id="tbl"></table></div></div>`;
  $("q").oninput = (e) => { F.q = e.target.value; table(); };
  $("from").onchange = (e) => { F.from = e.target.value; table(); };
  $("to").onchange = (e) => { F.to = e.target.value; table(); };
  $("seg").querySelectorAll("button").forEach((b) => (b.onclick = () => {
    F.band = b.dataset.b; $("seg").querySelectorAll("button").forEach((x) => x.classList.toggle("on", x === b)); table();
  }));
  table();
}

function table() {
  const rows = rowsFor();
  $("count").textContent = `${rows.length.toLocaleString()} alert${rows.length === 1 ? "" : "s"}`;
  if (!rows.length) {
    $("tbl").innerHTML = `<tr><td class="empty-state">${svg("check")}<p>No alerts match these filters.</p></td></tr>`;
    return;
  }
  $("tbl").innerHTML = `<thead><tr>${COLS.map(([k, l, num]) => `<th data-k="${k}" class="${num ? "num" : ""}">${l}${SORT.key === k ? (SORT.dir < 0 ? " ↓" : " ↑") : ""}</th>`).join("")}</tr></thead><tbody>` +
    rows.slice(0, 600).map((x) => `<tr data-i="${D.alerts.indexOf(x)}">
      <td><span class="band ${x.band}">${x.band}</span></td>
      <td class="num"><b>${Math.round(x.risk)}</b></td>
      <td class="sku">${esc(x.sku)}</td><td class="muted">${esc(x.date)}</td>
      <td><span class="tag" style="--c:${COLOR[x.alert_type]}">${LABEL[x.alert_type]}</span></td>
      <td class="num">${pct(x.probability)}</td><td class="num">${money(x.value_at_risk)}</td>
      <td>${esc(x.action)}${x.reorder_qty ? ` <span class="muted">· ${x.reorder_qty} units</span>` : ""}</td></tr>`).join("") + "</tbody>" +
    (rows.length > 600 ? `<tr><td colspan="8" class="muted">Showing the 600 highest. Export the CSV for all ${rows.length.toLocaleString()}.</td></tr>` : "");
  $("tbl").querySelectorAll("th").forEach((th) => (th.onclick = () => { SORT = { key: th.dataset.k, dir: SORT.key === th.dataset.k ? -SORT.dir : -1 }; table(); }));
  $("tbl").querySelectorAll("tbody tr[data-i]").forEach((tr) => (tr.onclick = () => openAlert(D.alerts[+tr.dataset.i])));
}

function exportCsv() {
  const rows = rowsFor();
  if (!rows.length) return;
  const cols = Object.keys(rows[0]);
  const q = (v) => { const s = String(v ?? ""); return /[",\n]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s; };
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([[cols.join(","), ...rows.map((r) => cols.map((c) => q(r[c])).join(","))].join("\n")], { type: "text/csv" }));
  a.download = `alerts_${PAGE}.csv`;
  a.click();
}

// ======================================================================== drawer
const ACTION_ICON = { "Reorder": "cart", "Expedite open order": "bolt", "Pause purchasing": "pause", "Recount": "count", "Investigate": "search" };
function openAlert(x) {
  const c = COLOR[x.band], r = Math.round(x.risk);
  $("drawer-body").innerHTML = `
    <div class="d-head">
      <div class="gauge" style="background:conic-gradient(${c} ${r * 3.6}deg, #eef0f5 0)"><div style="color:${c}">${r}</div></div>
      <div><span class="band ${x.band}">${x.band} risk</span><h3 style="margin-top:8px">${LABEL[x.alert_type]}</h3><p>${esc(x.sku)} · ${esc(x.date)}</p></div>
    </div>
    <div class="reason">${esc(x.reason)}.</div>
    <div class="action"><div class="ic">${svg(ACTION_ICON[x.action] || "search")}</div>
      <div><span>Recommended action</span><b>${esc(x.action)}${x.reorder_qty ? ` · ${x.reorder_qty} units` : ""}</b></div></div>
    <div class="kv">
      <div><span>Confidence</span><b>${pct(x.probability)}</b></div><div><span>Severity</span><b>${n1(x.severity)}</b></div>
      <div><span>Recorded stock</span><b>${n0(x.recorded_stock)}</b></div><div><span>Physical count</span><b>${x.physical_count === null ? "Not counted" : n0(x.physical_count)}</b></div>
      <div><span>On order</span><b>${n0(x.on_order)}</b></div><div><span>Lead time</span><b>${n0(x.lead_time_days)} days</b></div>
      <div><span>Units at risk</span><b>${n1(x.units_at_risk)}</b></div><div><span>Value at risk</span><b>${money(x.value_at_risk)}</b></div>
    </div>
    <div class="d-sub">Stock around this day</div>
    <canvas id="d-chart" width="820" height="420"></canvas>
    ${legend()}
    <button class="btn line" style="margin-top:16px" id="to-sku">${svg("chart")}Open in SKU explorer</button>`;
  drawChart($("d-chart"), x.sku, x.date, 30);
  $("to-sku").onclick = () => { closeDrawer(); SKU = x.sku; go("skus"); };
  $("scrim").hidden = false;
  $("drawer").classList.add("open");
  $("drawer").setAttribute("aria-hidden", "false");
}
function closeDrawer() { $("drawer").classList.remove("open"); $("scrim").hidden = true; $("drawer").setAttribute("aria-hidden", "true"); }
$("close").onclick = closeDrawer;
$("scrim").onclick = closeDrawer;
document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeDrawer(); });

// ======================================================================== SKU explorer
function skuPage() {
  const skus = D.sku_status.filter((s) => s.status === "ok").map((s) => s.sku).sort();
  const per = {};
  D.alerts.forEach((x) => (per[x.sku] = (per[x.sku] || 0) + 1));
  if (!SKU || !skus.includes(SKU)) SKU = [...skus].sort((p, q) => (per[q] || 0) - (per[p] || 0))[0];
  $("page").innerHTML = `<div class="sku-layout">
    <div class="card sku-list"><label class="search">${svg("search")}<input id="sq" placeholder="Find SKU"></label><div id="skus"></div></div>
    <div id="sku-detail"></div></div>`;
  const list = (q) => {
    $("skus").innerHTML = skus.filter((s) => s.toLowerCase().includes(q.toLowerCase()))
      .map((s) => `<button class="sku-btn ${s === SKU ? "on" : ""}" data-s="${esc(s)}"><span>${esc(s)}</span><span class="n">${per[s] || 0}</span></button>`).join("");
    $("skus").querySelectorAll(".sku-btn").forEach((b) => (b.onclick = () => { SKU = b.dataset.s; list($("sq").value); detail(); }));
  };
  $("sq").oninput = (e) => list(e.target.value);
  list("");
  detail();
}

function detail() {
  const l = D.latest.find((r) => r.sku === SKU) || {};
  const al = D.alerts.filter((x) => x.sku === SKU).sort((p, q) => (p.date < q.date ? 1 : -1));
  $("sku-detail").innerHTML = `
    <div class="card"><h3>${esc(SKU)} <span class="muted">latest day ${esc(l.date)}</span></h3>
      <div class="mini">
        <div><span>On hand / on order</span><b>${n0(l.recorded_stock)} / ${n0(l.on_order)}</b></div>
        <div><span>Forecast next 7 / 28 days</span><b>${n1(l.fc_7)} / ${n1(l.fc_28)}</b></div>
        <div><span>Stockout risk</span><b style="color:${l.stockout_flag ? COLOR.stockout : "inherit"}">${pct(l.stockout_prob)}</b></div>
        <div><span>Days of cover</span><b style="color:${l.overstock_flag ? COLOR.overstock : "inherit"}">${l.fc_days_of_cover === null && l.recorded_stock > 0 ? "∞" : n0(l.fc_days_of_cover)}</b></div>
      </div>
      <canvas id="s-chart" width="1400" height="440" style="margin-top:16px"></canvas>${legend()}</div>
    <div class="card mt"><h3>Alerts for this SKU <span class="muted">${al.length}</span></h3>
      ${al.map((x) => row(x, `${LABEL[x.alert_type]} · ${esc(x.date)} · ${esc(x.action)}`, `<span class="band ${x.band}">${Math.round(x.risk)}</span>`)).join("") || '<p class="muted">No alerts for this SKU.</p>'}</div>`;
  drawChart($("s-chart"), SKU, null, 0);
  $("sku-detail").querySelectorAll("[data-i]").forEach((e) => (e.onclick = () => openAlert(D.alerts[+e.dataset.i])));
}

// ======================================================================== data quality
function qualityPage() {
  const bad = D.sku_status.filter((s) => s.status !== "ok");
  const gaps = D.sku_status.filter((s) => s.status === "ok" && s.missing_date_gaps > 0);
  let h = "";
  h += D.rejected.length
    ? `<div class="card table-card"><div class="table-wrap"><table><thead><tr><th>Row</th><th>SKU</th><th>Date</th><th>Problem</th></tr></thead><tbody>` +
      D.rejected.map((r) => `<tr><td>${r.row}</td><td class="sku">${esc(r.sku)}</td><td class="muted">${esc(r.date)}</td><td class="bad">${esc(r.reason)}</td></tr>`).join("") + "</tbody></table></div></div>"
    : `<div class="note">${svg("check")}Every row passed validation.</div>`;
  h += bad.length
    ? `<div class="card mt"><h3>SKUs not scored <span class="muted">need ${D.settings.min_history} consecutive days</span></h3>` +
      bad.map((s) => `<div class="list-row" style="cursor:default"><span class="bar" style="background:var(--med)"></span><div><div class="t">${esc(s.sku)}</div><div class="s">${s.last_run_days} consecutive days, ending ${esc(s.last_date)}</div></div><span class="muted">insufficient data</span></div>`).join("") + "</div>"
    : `<div class="note mt">${svg("check")}Every SKU has enough history to be scored.</div>`;
  if (gaps.length) h += `<div class="note warn mt">${svg("alert")}${gaps.length} SKU${gaps.length > 1 ? "s have" : " has"} missing dates; only the most recent unbroken run was scored.</div>`;
  $("page").innerHTML = h;
}

// ======================================================================== chart
function legend() {
  return `<div class="chart-legend"><span><i style="background:#4f46e5"></i>Recorded stock</span><span><i style="background:#1b1f2e;height:7px;width:7px;border-radius:50%"></i>Physical count</span>
    <span><i style="background:#b8c0d4"></i>Sold</span><span><i style="background:#e0413a"></i>Anomaly</span><span><i style="background:#7c3aed"></i>Stockout risk</span><span><i style="background:#2563eb"></i>Overstock</span></div>`;
}

function drawChart(cv, sku, date, around) {
  let s = D.series[sku] || [];
  const at = date ? s.findIndex((r) => r.date === date) : -1;
  if (at >= 0 && around) s = s.slice(Math.max(0, at - around), at + around + 1);
  const ctx = cv.getContext("2d"), W = cv.width, H = cv.height, L = 56, R = 16, T = 16, B = 64;
  ctx.clearRect(0, 0, W, H);
  if (!s.length) return;
  const vals = s.flatMap((r) => [r.recorded_stock, r.physical_count, r.sold]).filter((v) => v !== null);
  const lo = Math.min(0, ...vals), hi = Math.max(1, ...vals) * 1.08;
  const x = (i) => L + (i / Math.max(1, s.length - 1)) * (W - L - R);
  const y = (v) => T + (1 - (v - lo) / (hi - lo)) * (H - T - B);
  ctx.font = "22px Segoe UI, system-ui"; ctx.fillStyle = "#8a90a3"; ctx.strokeStyle = "#eceef4"; ctx.lineWidth = 1.5;
  for (let k = 0; k <= 4; k++) {
    const v = lo + (k / 4) * (hi - lo);
    ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(W - R, y(v)); ctx.stroke();
    ctx.fillText(v.toFixed(0), 4, y(v) + 7);
  }
  const step = Math.max(1, Math.floor(s.length / 5));
  for (let i = 0; i < s.length; i += step) ctx.fillText(s[i].date.slice(5), x(i) - 26, H - 6);
  const si = date ? s.findIndex((r) => r.date === date) : -1;
  if (si >= 0) {
    ctx.fillStyle = "rgba(79,70,229,.08)";
    ctx.fillRect(x(si) - 10, T, 20, H - T - B);
  }
  const marks = [["anomaly_flag", "#e0413a", 0], ["stockout_flag", "#7c3aed", 9], ["overstock_flag", "#2563eb", 18]];
  s.forEach((r, i) => marks.forEach(([k, c, off]) => { if (r[k]) { ctx.fillStyle = c; ctx.fillRect(x(i) - 3, H - B + 8 + off, 6, 6); } }));
  const line = (k, color, w) => {
    ctx.strokeStyle = color; ctx.lineWidth = w; ctx.lineJoin = "round"; ctx.beginPath();
    let on = false;
    s.forEach((r, i) => { if (r[k] === null) { on = false; return; } on ? ctx.lineTo(x(i), y(r[k])) : ctx.moveTo(x(i), y(r[k])); on = true; });
    ctx.stroke();
  };
  line("sold", "#b8c0d4", 2);
  line("recorded_stock", "#4f46e5", 3.5);
  ctx.fillStyle = "#1b1f2e";
  s.forEach((r, i) => { if (r.physical_count !== null) { ctx.beginPath(); ctx.arc(x(i), y(r.physical_count), 5, 0, 7); ctx.fill(); } });
}
