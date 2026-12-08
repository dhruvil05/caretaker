/* Caretaker dashboard — vanilla JS, no external requests.
 * Memory text is untrusted: it is only ever inserted with textContent / text nodes. */
"use strict";

// ── Token handling ──────────────────────────────────────────────────────────
// `caretaker dashboard` opens /#token=…  The fragment never reaches the server
// or the Referer header; we keep it in sessionStorage and remove it from the URL.
const TOKEN_KEY = "caretaker-dashboard-token";
(function captureToken() {
  const m = location.hash.match(/token=([A-Za-z0-9_-]+)/);
  if (m) {
    try { sessionStorage.setItem(TOKEN_KEY, m[1]); } catch (_) { /* storage blocked */ }
    window.__caretakerToken = m[1];
    history.replaceState(null, "", location.pathname + "#/overview");
  }
})();
function token() {
  if (window.__caretakerToken) return window.__caretakerToken;
  try { return sessionStorage.getItem(TOKEN_KEY) || ""; } catch (_) { return ""; }
}

async function api(path, options = {}) {
  const res = await fetch(path, {
    ...options,
    headers: { "Content-Type": "application/json", "X-Caretaker-Token": token(), ...(options.headers || {}) },
  });
  let body = null;
  try { body = await res.json(); } catch (_) { /* empty */ }
  if (!res.ok) {
    const err = new Error((body && body.error) || `Request failed (${res.status})`);
    err.status = res.status;
    throw err;
  }
  return body;
}

// ── DOM helpers ─────────────────────────────────────────────────────────────
function h(tag, props, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "class") el.className = v;
    // CSSOM, not a style attribute: allowed under the page's strict CSP.
    else if (k === "style") el.style.cssText = v;
    else if (k === "dataset") Object.assign(el.dataset, v);
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else if (k === "value") el.value = v;
    else el.setAttribute(k, v === true ? "" : v);
  }
  appendAll(el, children);
  return el;
}
function appendAll(el, children) {
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false) continue;
    el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
}
const SVG_NS = "http://www.w3.org/2000/svg";
function s(tag, attrs, ...children) {
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs || {})) el.setAttribute(k, v);
  for (const c of children.flat()) {
    if (c === null || c === undefined) continue;
    el.appendChild(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

// ── Formatting ──────────────────────────────────────────────────────────────
const nf = new Intl.NumberFormat();
const compact = new Intl.NumberFormat(undefined, { notation: "compact", maximumFractionDigits: 1 });
const fmtNum = (n) => (n >= 10000 ? compact.format(n) : nf.format(n || 0));
function fmtBytes(b) {
  if (!b) return "0 B";
  const u = ["B", "KB", "MB", "GB"]; let i = 0;
  while (b >= 1024 && i < u.length - 1) { b /= 1024; i++; }
  return `${b.toFixed(b >= 10 || i === 0 ? 0 : 1)} ${u[i]}`;
}
function parseDate(v) {
  if (!v) return null;
  const d = new Date(String(v).includes("T") || String(v).includes("+") ? v : String(v).replace(" ", "T") + "Z");
  return isNaN(d) ? null : d;
}
function fmtWhen(v) {
  const d = parseDate(v);
  if (!d) return "—";
  const sec = (Date.now() - d.getTime()) / 1000;
  if (sec < 60 && sec > -60) return "just now";
  if (sec < 3600 && sec > 0) return `${Math.round(sec / 60)} min ago`;
  if (sec < 86400 && sec > 0) return `${Math.round(sec / 3600)} h ago`;
  if (sec < 7 * 86400 && sec > 0) return `${Math.round(sec / 86400)} d ago`;
  return d.toLocaleDateString(undefined, { year: "numeric", month: "short", day: "numeric" });
}
const fmtDateTime = (v) => { const d = parseDate(v); return d ? d.toLocaleString() : "—"; };
const titleCase = (t) => String(t || "").toLowerCase().replace(/_/g, " ").replace(/^\w/, (c) => c.toUpperCase());

const TEMPS = ["PRIORITY_HOT", "HOT", "WARM", "COLD"];
function tempBadge(t) {
  const cls = TEMPS.includes(t) ? `t-${t.toLowerCase().replace("_", "-")}` : "";
  return h("span", { class: "temp" }, h("span", { class: `dot ${cls}` }), titleCase(t || "unknown"));
}
const typeTag = (t) => h("span", { class: "tag" }, titleCase(t || "memory"));

// ── Tooltip ─────────────────────────────────────────────────────────────────
const tip = () => document.getElementById("tooltip");
function showTip(evt, title, line) {
  const t = tip();
  t.replaceChildren(h("strong", {}, title), line ? document.createTextNode(line) : "");
  t.hidden = false;
  const pad = 14;
  let x = evt.clientX + pad, y = evt.clientY + pad;
  const r = t.getBoundingClientRect();
  if (x + r.width > innerWidth - 8) x = evt.clientX - r.width - pad;
  if (y + r.height > innerHeight - 8) y = evt.clientY - r.height - pad;
  t.style.left = `${x}px`; t.style.top = `${y}px`;
}
const hideTip = () => { tip().hidden = true; };

// ── Charts ──────────────────────────────────────────────────────────────────
function tableView(caption, headers, rows) {
  return h("details", { class: "table-view" },
    h("summary", {}, "Show as table"),
    h("table", {},
      h("caption", { class: "visually-hidden" }, caption),
      h("thead", {}, h("tr", {}, headers.map((x, i) => h("th", { class: i ? "num" : null }, x)))),
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c, i) => h("td", { class: i ? "num" : null }, c)))))));
}

function hbarChart(title, rows, unit, labelFn = titleCase) {
  if (!rows.length) return h("p", { class: "empty" }, "No data yet");
  const max = Math.max(...rows.map((r) => r.count), 1);
  const total = rows.reduce((a, r) => a + r.count, 0);
  const bars = h("div", { class: "hbars", role: "list", "aria-label": title },
    rows.map((r) => {
      const label = labelFn(r.key);
      const share = total ? Math.round((r.count / total) * 100) : 0;
      return h("div", {
        class: "hbar", role: "listitem", tabindex: "0",
        "aria-label": `${label}: ${r.count} ${unit} (${share}%)`,
        onmousemove: (e) => showTip(e, label, `${nf.format(r.count)} ${unit} · ${share}%`),
        onmouseleave: hideTip,
      },
        h("span", { class: "hbar-label", title: label }, label),
        h("span", { class: "hbar-track" },
          h("span", { class: "hbar-fill", style: `width:${(r.count / max) * 100}%` },
            h("span", { class: "hbar-value" }, nf.format(r.count)))));
    }));
  return h("div", {}, bars,
    tableView(title, ["Category", unit[0].toUpperCase() + unit.slice(1)], rows.map((r) => [labelFn(r.key), nf.format(r.count)])));
}

// Axis top for whole-number counts: ticks at 0, max/2, max are always integers.
function niceMax(v) {
  if (v <= 4) return 4;
  const pow = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 4, 6, 8, 10]) {
    const top = m * pow;
    if (top >= v && Number.isInteger(top / 2)) return top;
  }
  return 10 * pow;
}

function columnChart(title, points, unit = ["new memory", "new memories"], cls = "col") {
  // Drawn at the container's real pixel width (and redrawn on resize) so text
  // and bar widths are true pixels, never stretched by viewBox scaling.
  const holder = h("div", { class: "col-chart" });
  let lastW = 0;
  const draw = () => {
    const W = Math.max(260, Math.round(holder.clientWidth));
    if (!holder.isConnected || W === lastW) return;
    lastW = W;
    holder.replaceChildren(drawColumns(title, points, W, unit, cls));
  };
  new ResizeObserver(draw).observe(holder);
  return h("div", {}, holder,
    tableView(title, ["Day", titleCase(unit[1])], points.filter((p) => p.count).map((p) => [p.date, nf.format(p.count)])));
}

function drawColumns(title, points, W, unit, cls) {
  const H = 190, L = 30, R = 8, T = 18, B = 24;
  const innerW = W - L - R, innerH = H - T - B;
  const max = niceMax(Math.max(...points.map((p) => p.count), 0));
  const slot = innerW / points.length;
  const barW = Math.min(24, Math.max(4, slot - 4));
  const y = (v) => T + innerH - (v / max) * innerH;
  const svg = s("svg", { class: "chart-svg", width: W, height: H, viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": title });

  for (let i = 0; i <= 2; i++) {
    const v = (max / 2) * i, yy = y(v);
    svg.appendChild(s("line", { class: i === 0 ? "base-line" : "grid-line", x1: L, x2: W - R, y1: yy, y2: yy }));
    svg.appendChild(s("text", { class: "tick", x: L - 6, y: yy + 4, "text-anchor": "end" }, nf.format(v)));
  }
  let maxIdx = -1, maxVal = 0;
  points.forEach((p, i) => { if (p.count > maxVal) { maxVal = p.count; maxIdx = i; } });

  const band = s("rect", { class: "hover-band", x: 0, y: T, width: slot, height: innerH, visibility: "hidden" });
  svg.appendChild(band);
  points.forEach((p, i) => {
    const cx = L + slot * i + slot / 2, x = cx - barW / 2;
    if (p.count > 0) {
      const top = y(p.count), hgt = T + innerH - top, r = Math.min(4, hgt, barW / 2);
      // Rounded data-end (top), square at the baseline.
      const d = `M${x},${T + innerH} V${top + r} Q${x},${top} ${x + r},${top} H${x + barW - r} Q${x + barW},${top} ${x + barW},${top + r} V${T + innerH} Z`;
      svg.appendChild(s("path", { class: cls, d }));
    }
    // Weekly date labels, anchored on today so the last label never collides.
    if ((points.length - 1 - i) % 7 === 0) {
      const d = parseDate(p.date + "T00:00:00Z");
      svg.appendChild(s("text", { class: "tick", x: cx, y: H - 6, "text-anchor": "middle" },
        d.toLocaleDateString(undefined, { month: "short", day: "numeric", timeZone: "UTC" })));
    }
    const hit = s("rect", { class: "hit", x: L + slot * i, y: T, width: slot, height: innerH });
    const label = parseDate(p.date + "T00:00:00Z").toLocaleDateString(undefined, { weekday: "short", month: "short", day: "numeric", timeZone: "UTC" });
    hit.addEventListener("mousemove", (e) => {
      band.setAttribute("x", L + slot * i); band.setAttribute("visibility", "visible");
      showTip(e, label, `${nf.format(p.count)} ${p.count === 1 ? unit[0] : unit[1]}`);
    });
    hit.addEventListener("mouseleave", () => { band.setAttribute("visibility", "hidden"); hideTip(); });
    svg.appendChild(hit);
  });
  if (maxIdx >= 0 && maxVal > 0) {
    svg.appendChild(s("text", { class: "cap-label", x: L + slot * maxIdx + slot / 2, y: y(maxVal) - 5, "text-anchor": "middle" }, nf.format(maxVal)));
  }
  return svg;
}

// ── Views ───────────────────────────────────────────────────────────────────
const view = () => document.getElementById("view");

// ── Live refresh state ──────────────────────────────────────────────────────
// Views re-fetch every REFRESH_MS. A background refresh only redraws when the
// data changed (or once a minute, so "5 min ago" labels stay current), and
// never while you're editing. `gen` makes sure only the newest request draws.
const REFRESH_MS = 10000;
const live = { gen: 0, lastSig: {}, lastRender: {}, lastOk: 0, lastAttempt: 0, busy: false, failed: false, stopped: false, detailDirty: false };

function shouldDraw(key, data, opts = {}) {
  if (opts.gen !== undefined && opts.gen !== live.gen) return false;   // superseded by a newer request
  const sig = JSON.stringify(data), now = Date.now();
  if (opts.background && live.lastSig[key] === sig && now - (live.lastRender[key] || 0) < 60000) return false;
  live.lastSig[key] = sig; live.lastRender[key] = now;
  return true;
}

// ── Project scope (sidebar switcher) ────────────────────────────────────────
// "" = all projects, "__global__" = memories with no project, else one project.
const PROJECT_KEY = "caretaker-dashboard-project";
let currentProject = (() => { try { return sessionStorage.getItem(PROJECT_KEY) || ""; } catch (_) { return ""; } })();
function withProject(path) {
  if (!currentProject) return path;
  return path + (path.includes("?") ? "&" : "?") + "project=" + encodeURIComponent(currentProject);
}
const scopedProject = () => (currentProject && currentProject !== "__global__" ? currentProject : "");

async function refreshProjectSwitcher() {
  const sel = document.getElementById("project-switcher");
  if (!sel) return;
  let list;
  try { list = await api("/api/projects"); } catch (_) { return; }
  const sig = JSON.stringify(list);
  if (sel.dataset.sig === sig) return;
  sel.dataset.sig = sig;
  const opts = [h("option", { value: "" }, "All projects"), h("option", { value: "__global__" }, "Global (no project)")];
  for (const p of list) if (p.project) opts.push(h("option", { value: p.project, title: p.project }, `${p.project} (${nf.format(p.count)})`));
  sel.replaceChildren(...opts);
  sel.value = currentProject;
  if (sel.value !== currentProject) { currentProject = ""; sel.value = ""; }
}

async function refreshNavCounts() {
  let s;
  try { s = await api("/api/summary"); } catch (_) { return; }
  const set = (key, n, label) => {
    const el = document.querySelector(`[data-count="${key}"]`);
    if (!el) return;
    el.hidden = !n;
    el.textContent = n > 999 ? "999+" : String(n || "");
    el.title = label;
  };
  set("review", s.replaced + s.stale, `${s.replaced} replaced · ${s.stale} not used lately`);
  set("privacy", s.privacy_review, `${s.privacy_review} waiting for privacy review`);
  updateDataNote(s.data_flow);
}

// Sidebar note on where memory text goes. It must never claim "on this device
// only" while summaries use a cloud model or cloud backup is switched on.
function updateDataNote(flow) {
  const el = document.getElementById("data-note");
  if (!el || !flow) return;
  const out = [];
  if (!flow.compression_on_device) out.push(`Summaries via ${flow.compression_sent_to}`);
  if (flow.cloud_backup) out.push("Encrypted cloud backup on");
  const local = out.length === 0;
  const title = local ? "Stays on this device" : "Data leaves this device";
  const lines = local ? ["Nothing is sent to a server"] : out;
  el.dataset.state = local ? "local" : "leaves";
  el.querySelector(".dn-title").textContent = title;
  el.querySelector(".dn-sub").replaceChildren(...lines.map((t) => h("span", {}, t)));
  el.title = `${title}: ${lines.join(", ")}. Open Privacy for details.`;
  el.setAttribute("aria-label", el.title);
}

function setProject(value) {
  currentProject = value;
  try { sessionStorage.setItem(PROJECT_KEY, value); } catch (_) { /* storage blocked */ }
  memState.offset = 0;
  memState.checked.clear();
  memState.selected = null;
  ui.shown = {};
  live.lastSig = {};
  userRender();
}

// ── Shared UI building blocks ───────────────────────────────────────────────
// Per-page UI state that survives re-renders (sub-tabs, "show more" counts).
const ui = { shown: {}, review: "replaced", privacy: "queue", activity: "recalls", openRecalls: new Set(), openSnippets: new Set(), appNotice: {} };

const sensitivityBadge = (m) => m.sensitivity === "redacted" ? h("span", { class: "tag tag-redacted", title: "Sensitive text was removed" }, "redacted")
  : m.sensitivity === "flagged" ? h("span", { class: "tag tag-flagged", title: "Needs a privacy review" }, "review") : null;
const projectTag = (p) => (p ? h("span", { class: "tag tag-project", title: p }, p) : null);

function page(title, description, actions, ...body) {
  // replaceChildren() would turn null into the text "null", so drop empty parts.
  return [
    h("header", { class: "page-head" },
      h("div", { class: "page-title" }, h("h1", {}, title), description ? h("p", {}, description) : null),
      actions && [].concat(actions).filter(Boolean).length ? h("div", { class: "page-actions" }, actions) : null),
    ...body.flat().filter((x) => x !== null && x !== undefined && x !== false),
  ];
}

function card(title, sub, ...body) {
  return h("section", { class: "card" },
    title ? h("div", { class: "card-head" }, h("div", {}, h("h2", {}, title), sub ? h("p", { class: "sub" }, sub) : null)) : null,
    ...body);
}

function cardWithAction(title, sub, action, ...body) {
  return h("section", { class: "card" },
    h("div", { class: "card-head" }, h("div", {}, h("h2", {}, title), sub ? h("p", { class: "sub" }, sub) : null), action || null),
    ...body);
}

function segmented(label, options, active, onChange) {
  return h("div", { class: "segmented", role: "tablist", "aria-label": label },
    options.map(([value, text, count]) => h("button", {
      class: "seg", role: "tab", type: "button", "aria-selected": String(value === active),
      onclick: () => { if (value !== active) onChange(value); },
    }, text, count !== undefined && count !== null ? h("span", { class: "seg-count" }, fmtNum(count)) : null)));
}

// Long lists show `step` items, then "Show more" — the page never becomes a wall.
function moreList(key, items, renderItem, step = 20, emptyText = "Nothing here") {
  if (!items.length) return h("p", { class: "empty" }, emptyText);
  const shown = ui.shown[key] || step;
  const rest = items.length - shown;
  return h("div", {},
    h("ul", { class: "list" }, items.slice(0, shown).map(renderItem)),
    rest > 0 ? h("div", { class: "more-row" }, h("button", {
      class: "btn", type: "button", onclick: () => { ui.shown[key] = shown + step; userRender(); },
    }, `Show ${Math.min(step, rest)} more · ${nf.format(rest)} left`)) : null);
}

const tableWrap = (table) => h("div", { class: "table-wrap" }, table);
const chip = (state, text) => h("span", { class: "chip" }, h("span", { class: `dot ${state}` }), text);

// ── Overview ────────────────────────────────────────────────────────────────
// Colour follows the entity, never its rank: each memory type keeps its slot.
const typeColor = (t) => { const i = MEMORY_TYPES.indexOf(t); return i >= 0 ? `var(--cat-${i + 1})` : "var(--axis-muted)"; };
const TEMP_COLOR = { PRIORITY_HOT: "var(--temp-1)", HOT: "var(--temp-2)", WARM: "var(--temp-3)", COLD: "var(--temp-4)" };
const tempColor = (t) => TEMP_COLOR[t] || "var(--axis-muted)";
const pct = (n, total) => (total ? Math.round((n / total) * 100) : 0);

function sparkline(values, label) {
  const W = 100, H = 32, max = Math.max(...values, 1);
  const line = values.map((v, i) => `${i ? "L" : "M"}${((i / Math.max(values.length - 1, 1)) * W).toFixed(1)},${(H - 2 - (v / max) * (H - 4)).toFixed(1)}`).join(" ");
  return s("svg", { class: "spark", viewBox: `0 0 ${W} ${H}`, preserveAspectRatio: "none", role: "img", "aria-label": label },
    s("path", { class: "spark-area", d: `${line} L${W},${H} L0,${H} Z` }),
    s("path", { class: "spark-line", d: line }));
}

function ring(fraction, label) {
  const r = 30, C = 2 * Math.PI * r, f = Math.max(0, Math.min(1, fraction || 0));
  return s("svg", { class: "ring", viewBox: "0 0 76 76", role: "img", "aria-label": label },
    s("circle", { class: "ring-track", cx: 38, cy: 38, r }),
    f > 0 ? s("circle", { class: "ring-fill", cx: 38, cy: 38, r, "stroke-dasharray": `${(f * C).toFixed(1)} ${C.toFixed(1)}`, transform: "rotate(-90 38 38)" }) : null,
    s("text", { class: "ring-text", x: 38, y: 43, "text-anchor": "middle" }, `${Math.round(f * 100)}%`));
}

// Shared by the donut and the stacked bar: identity is never colour alone.
function legendList(rows, colorFor, labelFn, total, unit) {
  return h("ul", { class: "legend" }, rows.map((r) => h("li", {
    tabindex: "0", "aria-label": `${labelFn(r.key)}: ${nf.format(r.count)} ${unit} (${pct(r.count, total)}%)`,
  },
    h("span", { class: "swatch", style: `background:${colorFor(r.key)}` }),
    h("span", { class: "legend-name" }, labelFn(r.key)),
    h("span", { class: "legend-val" }, nf.format(r.count)),
    h("span", { class: "legend-pct" }, `${pct(r.count, total)}%`))));
}

function donutChart(title, rows, colorFor, unit = "memories", labelFn = titleCase) {
  const total = rows.reduce((a, r) => a + r.count, 0);
  if (!total) return h("p", { class: "empty" }, "No data yet");
  const r = 52, C = 2 * Math.PI * r, gap = rows.length > 1 ? 2 : 0;
  const svg = s("svg", { class: "donut", viewBox: "0 0 140 140", role: "img", "aria-label": `${title}: ${nf.format(total)} ${unit}` });
  let at = 0;
  for (const row of rows) {
    const len = (row.count / total) * C;
    const seg = s("circle", { class: "donut-seg", cx: 70, cy: 70, r, "stroke-dasharray": `${Math.max(len - gap, 1).toFixed(2)} ${C.toFixed(2)}`,
      "stroke-dashoffset": (-at).toFixed(2), transform: "rotate(-90 70 70)" });
    seg.style.stroke = colorFor(row.key);   // CSSOM: var() isn't allowed in SVG attributes
    seg.addEventListener("mousemove", (e) => showTip(e, labelFn(row.key), `${nf.format(row.count)} ${unit} · ${pct(row.count, total)}%`));
    seg.addEventListener("mouseleave", hideTip);
    svg.appendChild(seg);
    at += len;
  }
  svg.append(s("text", { class: "donut-total", x: 70, y: 72, "text-anchor": "middle" }, fmtNum(total)),
    s("text", { class: "donut-sub", x: 70, y: 90, "text-anchor": "middle" }, unit));
  return h("div", {}, h("div", { class: "donut-wrap" }, svg, legendList(rows, colorFor, labelFn, total, unit)),
    tableView(title, ["Category", titleCase(unit)], rows.map((x) => [labelFn(x.key), nf.format(x.count)])));
}

function stackBar(title, rows, colorFor, unit = "memories", labelFn = titleCase) {
  const total = rows.reduce((a, r) => a + r.count, 0);
  if (!total) return h("p", { class: "empty" }, "No data yet");
  return h("div", {},
    h("div", { class: "stackbar", role: "img", "aria-label": `${title}: ${rows.map((r) => `${labelFn(r.key)} ${r.count}`).join(", ")}` },
      rows.filter((r) => r.count > 0).map((r) => h("span", {
        class: "stack-seg", style: `flex-grow:${r.count};background:${colorFor(r.key)}`,
        onmousemove: (e) => showTip(e, labelFn(r.key), `${nf.format(r.count)} ${unit} · ${pct(r.count, total)}%`),
        onmouseleave: hideTip,
      }))),
    legendList(rows, colorFor, labelFn, total, unit),
    tableView(title, ["Temperature", titleCase(unit)], rows.map((x) => [labelFn(x.key), nf.format(x.count)])));
}

async function renderOverview(opts = {}) {
  const d = await api(withProject("/api/overview"));
  if (!shouldDraw("overview", [d, ui.ovSeries], opts)) return false;
  const t = d.totals;
  const series = ui.ovSeries || "saved";
  const go = (hash, setup) => () => { if (setup) setup(); location.hash = hash; };

  const status = h("div", { class: "chips", "aria-label": "Where your data goes" },
    chip("good", "Stored on this device"),
    chip(d.privacy.compression_on_device ? "good" : "warn", d.privacy.compression_on_device ? "Summaries made on device" : `Summaries by ${d.privacy.compression_sent_to}`),
    chip(d.privacy.cloud_backup ? "warn" : "", d.privacy.cloud_backup ? "Encrypted cloud backup on" : "Cloud backup off"));

  // ── Top tiles ──
  const change = t.saved_30d - t.saved_prev_30d;
  const trend = t.saved_prev_30d || t.saved_30d
    ? `${change > 0 ? "▲" : change < 0 ? "▼" : "="} ${nf.format(Math.abs(change))} vs the 30 days before` : "Nothing saved in the last 60 days";
  const hero = h("section", { class: "tile tile-hero" },
    h("div", { class: "tile-label" }, "Active memories"),
    h("div", { class: "tile-hero-row" },
      h("div", { class: "tile-big" }, fmtNum(t.active)),
      h("div", { class: "tile-side" },
        h("div", { class: "tile-strong" }, `+${nf.format(t.saved_30d)} in 30 days`),
        h("div", { class: "tile-note" }, trend))),
    h("div", { class: "spark-wrap c-saved" }, sparkline(d.growth.map((p) => p.count), `Memories saved per day, last 30 days: ${nf.format(t.saved_30d)} in total`)),
    h("div", { class: "tile-note" }, `${nf.format(t.total)} saved in total · ${nf.format(t.archived)} archived · ${nf.format(t.outdated)} replaced`));

  const recallsTile = h("section", { class: "tile accent-recall" },
    h("div", { class: "tile-label" }, "Recalls, last 30 days"),
    h("div", { class: "tile-value" }, fmtNum(t.recalls_30d)),
    h("div", { class: "spark-wrap c-recall" }, sparkline(d.growth.map((p) => p.recalls), `Recalls per day, last 30 days: ${nf.format(t.recalls_30d)} in total`)),
    h("div", { class: "tile-note" }, `${nf.format(t.recalls)} memories given to AIs since the start`));

  const share = t.active ? t.recalled / t.active : 0;
  const usefulTile = h("section", { class: "tile accent-useful" },
    h("div", { class: "tile-label" }, "Helping your AIs"),
    h("div", { class: "tile-ring" }, ring(share, `${Math.round(share * 100)}% of active memories recalled at least once`),
      h("div", {}, h("div", { class: "tile-strong" }, `${nf.format(t.recalled)} of ${nf.format(t.active)}`),
        h("div", { class: "tile-note" }, "active memories have been recalled at least once"))));

  const todo = [
    [t.privacy_review, "waiting for a privacy review", "bad", go("#/privacy")],
    [t.outdated, "replaced by newer facts", "warn", go("#/review", () => { ui.review = "replaced"; })],
    [t.stale, `not used in ${d.stale_days} days`, "warn", go("#/review", () => { ui.review = "stale"; })],
    [t.awaiting_compression, "waiting for a summary (automatic)", "", null],
  ].filter(([n]) => n > 0);
  const attentionTile = h("section", { class: "tile accent-attention" },
    h("div", { class: "tile-label" }, "Needs attention"),
    todo.length
      ? h("ul", { class: "todo" }, todo.map(([n, text, state, onclick]) => h("li", {},
          h("span", { class: `dot ${state}` }),
          onclick ? h("button", { class: "linkish", type: "button", onclick }, h("strong", {}, nf.format(n)), ` ${text}`)
            : h("span", {}, h("strong", {}, nf.format(n)), ` ${text}`))))
      : h("div", { class: "all-clear" }, h("span", { class: "dot good" }), "All clear: nothing to review"));

  // ── Activity ──
  const recalledSeries = series === "recalled";
  const activity = cardWithAction("Activity",
    recalledSeries ? `${nf.format(t.recalls_30d)} recalls in the last 30 days` : `${nf.format(t.saved_30d)} memories saved in the last 30 days`,
    segmented("Activity series", [["saved", "Saved"], ["recalled", "Recalled"]], series,
      (v) => { ui.ovSeries = v; userRender(); }),
    recalledSeries
      ? columnChart("Recalls per day, last 30 days", d.growth.map((p) => ({ date: p.date, count: p.recalls })), ["recall", "recalls"], "col col-recall")
      : columnChart("New memories per day, last 30 days", d.growth));

  const temperature = card("Temperature", "Hot memories are recalled first; unused ones cool down",
    stackBar("Active memories by temperature", d.by_temperature, tempColor));

  // ── Journey ──
  const captured = Math.max(d.workflow[0].count, 1);
  const journey = card("Memory journey", "How memories move through Caretaker",
    h("ol", { class: "journey" }, d.workflow.map((w, i) => h("li", { class: "step" },
      h("div", { class: "step-name" }, h("span", { class: "stage-step" }, String(i + 1)), w.stage),
      h("div", { class: "step-count" }, fmtNum(w.count)),
      h("div", { class: "step-bar", "aria-hidden": "true" }, h("span", { style: `width:${Math.min(100, (w.count / captured) * 100)}%` })),
      h("div", { class: "stage-detail" }, w.detail)))));

  // ── Most recalled ──
  const topMax = Math.max(...d.top_recalled.map((m) => m.retrieval_count), 1);
  const top = card("Most recalled", "The memories AIs use most. Select one to open it.",
    d.top_recalled.length
      ? h("ol", { class: "ranked" }, d.top_recalled.map((m, i) => h("li", {},
          h("button", { class: "ranked-item", type: "button", onclick: go("#/memories", () => { memState.status = "ACTIVE"; memState.selected = m.id; }) },
            h("span", { class: "rank" }, String(i + 1)),
            h("span", { class: "ranked-body" },
              h("span", { class: "meta" }, h("span", { class: "swatch", style: `background:${typeColor(m.type)}` }), titleCase(m.type),
                ` · last used ${fmtWhen(m.last_used)}`),
              h("span", { class: "clamp-2" }, m.text),
              h("span", { class: "ranked-bar", "aria-hidden": "true" }, h("span", { style: `width:${(m.retrieval_count / topMax) * 100}%` }))),
            h("span", { class: "ranked-count" }, h("strong", {}, nf.format(m.retrieval_count)), h("span", {}, "recalls"))))))
      : h("p", { class: "empty" }, "Nothing recalled yet"));

  const st = d.storage, mt = d.maintenance;
  const storage = card("Storage & maintenance", null, tableWrap(h("table", { class: "kv" }, h("tbody", {},
    h("tr", {}, h("td", {}, "Data folder"), h("td", { class: "mono" }, st.data_dir)),
    h("tr", {}, h("td", {}, "Config file"), h("td", { class: "mono" }, st.config_file)),
    h("tr", {}, h("td", {}, "Database"), h("td", {}, fmtBytes(st.database_bytes))),
    h("tr", {}, h("td", {}, "Search index"), h("td", {}, fmtBytes(st.vector_index_bytes))),
    h("tr", {}, h("td", {}, "Last maintenance"), h("td", {}, mt.last_run ? fmtWhen(mt.last_run.replace(" UTC", "Z").replace(" ", "T")) : "Not run yet")),
    h("tr", {}, h("td", {}, "Next maintenance"), h("td", {}, mt.next_run ? fmtDateTime(mt.next_run) : "Scheduler off"))))));

  view().replaceChildren(...page("Overview", "What Caretaker remembers and how it's being used.", status,
    h("div", { class: "tiles" }, hero, recallsTile, usefulTile, attentionTile),
    h("div", { class: "grid grid-main-side section-gap" }, activity, temperature),
    h("div", { class: "section-gap" }, journey),
    h("div", { class: "grid grid-2 section-gap" },
      card("By type", "Active memories", donutChart("Active memories by type", d.by_type, typeColor)),
      card("By AI app", "Which app saved them", hbarChart("Active memories by app", d.by_agent.slice(0, 8), "memories", (k) => k))),
    h("div", { class: "grid grid-main-side section-gap" }, top, storage)));
  return true;
}

// ── Memories ────────────────────────────────────────────────────────────────
const memState = { q: "", type: "", temperature: "", status: "ACTIVE", agent: "", sort: "updated", offset: 0, limit: window.matchMedia("(max-width: 1099px)").matches ? 25 : 50, selected: null, checked: new Set() };
const MEMORY_TYPES = ["PROJECT", "PREFERENCE", "PROBLEM", "DECISION", "LEARNING", "PERSONAL", "EMOTION", "CORRECTION"];

function bulkBar() {
  const n = memState.checked.size;
  if (!n) return null;
  const ids = [...memState.checked];
  const notice = h("span", { class: "notice", role: "status" });
  const run = async (action, value) => {
    notice.textContent = "Working…";
    try {
      await api("/api/memories/bulk", { method: "POST", body: JSON.stringify({ ids, action, value }) });
      memState.checked.clear();
      live.lastSig = {};
      await userRender();
    } catch (e) { notice.textContent = e.message; }
  };
  const project = h("input", { class: "field", placeholder: "Project name", "aria-label": "Move to project" });
  const type = h("select", { class: "field", "aria-label": "Set type" }, MEMORY_TYPES.map((t) => h("option", { value: t }, titleCase(t))));
  return h("div", { class: "bulk-bar", role: "region", "aria-label": "Bulk actions" },
    h("strong", {}, `${nf.format(n)} selected`),
    h("button", { class: "btn small danger", type: "button", onclick: () => run("archive") }, "Archive"),
    h("button", { class: "btn small", type: "button", onclick: () => run("restore") }, "Restore"),
    h("span", { class: "bulk-group" }, project, h("button", { class: "btn small", type: "button", onclick: () => run("set_project", project.value) }, "Move")),
    h("span", { class: "bulk-group" }, type, h("button", { class: "btn small", type: "button", onclick: () => run("set_type", type.value) }, "Set type")),
    h("button", { class: "btn small ghost", type: "button", onclick: () => { memState.checked.clear(); userRender(); } }, "Clear"),
    notice);
}

function selectMemory(id) {
  memState.selected = id;
  userRender();
}

async function renderMemories(opts = {}) {
  const params = new URLSearchParams();
  for (const k of ["q", "type", "temperature", "status", "agent", "sort", "offset", "limit"]) {
    if (memState[k] !== "" && memState[k] !== null) params.set(k, memState[k]);
  }
  if (currentProject) params.set("project", currentProject);
  const data = await api(`/api/memories?${params}`);
  let detailMem = null;
  if (memState.selected) {
    try { detailMem = await api(`/api/memories/${encodeURIComponent(memState.selected)}`); }
    catch (e) { if (e.status === 401) throw e; memState.selected = null; }
  }
  if (!shouldDraw("memories", [data, detailMem, [...memState.checked]], opts)) return false;
  if (!opts.background) live.detailDirty = false;

  const filterSelect = (key, label, options, fmt = titleCase) => h("select", {
    class: "field", "aria-label": label,
    onchange: (e) => { memState[key] = e.target.value; memState.offset = 0; userRender(); },
  }, h("option", { value: "" }, `All ${label.toLowerCase()}`),
    options.map((o) => { const opt = h("option", { value: o, title: o }, fmt(o)); if (memState[key] === o) opt.selected = true; return opt; }));

  let searchTimer;
  const search = h("input", {
    class: "field search", type: "search", placeholder: "Search memories…", "aria-label": "Search memories", value: memState.q,
    oninput: (e) => {
      clearTimeout(searchTimer);
      searchTimer = setTimeout(() => { memState.q = e.target.value; memState.offset = 0; userRender(); }, 250);
    },
  });
  const sort = h("select", { class: "field", "aria-label": "Sort",
    onchange: (e) => { memState.sort = e.target.value; memState.offset = 0; userRender(); } },
    [["updated", "Recently updated"], ["created", "Newest"], ["importance", "Most important"], ["recalled", "Most recalled"], ["last_used", "Recently used"]]
      .map(([v, l]) => { const o = h("option", { value: v }, l); if (memState.sort === v) o.selected = true; return o; }));
  const f = data.facets;
  const filtersActive = ["q", "type", "temperature", "agent"].some((k) => memState[k]) || memState.status !== "ACTIVE";
  const filters = h("div", { class: "filters" }, search,
    h("div", { class: "filter-row" },
      filterSelect("type", "Types", f.type), filterSelect("temperature", "Temperatures", f.temperature),
      filterSelect("status", "Statuses", f.status), filterSelect("agent", "Apps", f.agent, (x) => x), sort,
      filtersActive ? h("button", { class: "btn ghost", type: "button", onclick: () => {
        Object.assign(memState, { q: "", type: "", temperature: "", status: "ACTIVE", agent: "", offset: 0 }); userRender();
      } }, "Clear filters") : null));

  const checkbox = (m) => {
    const box = h("input", { type: "checkbox", "aria-label": "Select memory",
      onclick: (e) => e.stopPropagation(),
      onchange: (e) => { if (e.target.checked) memState.checked.add(m.id); else memState.checked.delete(m.id); userRender(); } });
    box.checked = memState.checked.has(m.id);
    return box;
  };
  const rows = data.items.map((m) => h("tr", {
    class: memState.selected === m.id ? "selected" : null, tabindex: "0", "aria-selected": String(memState.selected === m.id),
    onclick: () => selectMemory(m.id),
    onkeydown: (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); selectMemory(m.id); } },
  },
    h("td", {}, checkbox(m)),
    h("td", {},
      h("div", { class: "mem-text clamp-2" }, m.short || m.full),
      h("div", { class: "row-meta" }, typeTag(m.type), !currentProject ? projectTag(m.project) : null, sensitivityBadge(m)),
      h("div", { class: "row-sub" }, `${titleCase(m.temperature)} · ${fmtWhen(m.updated_at)}`)),
    h("td", { class: "c-hide-sm" }, tempBadge(m.temperature)),
    h("td", { class: "num c-hide-sm" }, nf.format(m.retrieval_count || 0)),
    h("td", { class: "c-hide-sm" }, fmtWhen(m.updated_at)),
    h("td", {}, h("span", { class: `status ${String(m.status).toLowerCase()}` }, titleCase(m.status)))));

  const allBox = h("input", { type: "checkbox", "aria-label": "Select all on this page", onchange: (e) => {
    for (const m of data.items) { if (e.target.checked) memState.checked.add(m.id); else memState.checked.delete(m.id); }
    userRender(); } });
  allBox.checked = data.items.length > 0 && data.items.every((m) => memState.checked.has(m.id));
  const table = data.items.length
    ? h("table", { class: "mem-table" },
        h("colgroup", {}, h("col", { class: "c-check" }), h("col", {}), h("col", { class: "c-temp c-hide-sm" }),
          h("col", { class: "c-rec c-hide-sm" }), h("col", { class: "c-upd c-hide-sm" }), h("col", { class: "c-status" })),
        h("thead", {}, h("tr", {}, h("th", {}, allBox), h("th", {}, "Memory"), h("th", { class: "c-hide-sm" }, "Temperature"),
          h("th", { class: "num c-hide-sm" }, "Recalled"), h("th", { class: "c-hide-sm" }, "Updated"), h("th", {}, "Status"))),
        h("tbody", {}, rows))
    : h("p", { class: "empty" }, filtersActive ? "No memories match these filters" : "No memories yet");

  const from = data.total ? data.offset + 1 : 0, to = data.offset + data.items.length;
  const pager = h("div", { class: "pane-foot" },
    h("span", { class: "muted small" }, `${nf.format(from)}–${nf.format(to)} of ${nf.format(data.total)}`),
    h("div", { class: "btn-row" },
      h("button", { class: "btn small", type: "button", disabled: data.offset === 0, onclick: () => { memState.offset = Math.max(0, data.offset - data.limit); userRender(); } }, "Previous"),
      h("button", { class: "btn small", type: "button", disabled: to >= data.total, onclick: () => { memState.offset = data.offset + data.limit; userRender(); } }, "Next")));

  const listPane = h("section", { class: "card pane", "aria-label": "Memory list" },
    h("div", { class: "pane-head" }, filters, bulkBar()),
    h("div", { class: "pane-body" }, table),
    pager);
  const detail = detailMem ? renderDetail(detailMem) : null;
  const focusSearch = document.activeElement && document.activeElement.type === "search";
  view().replaceChildren(...page("Memories", "Search, edit and archive what Caretaker remembers.", null,
    h("div", { class: `mem-layout${detail ? " with-detail" : ""}` }, listPane, detail),
    detail ? h("div", { class: "sheet-backdrop", onclick: () => { memState.selected = null; userRender(); } }) : null));
  if (focusSearch) { search.focus(); search.setSelectionRange(search.value.length, search.value.length); }
  const selectedRow = view().querySelector(".mem-table tr.selected");
  if (selectedRow && !opts.background) selectedRow.scrollIntoView({ block: "nearest" });
  return true;
}

let lastSaveNote = "";

function renderDetail(m) {
  const markDirty = () => { live.detailDirty = true; updateStatus(); };
  const close = () => {
    if (live.detailDirty && !confirm("Discard your unsaved changes?")) return;
    live.detailDirty = false; memState.selected = null; userRender();
  };

  const notice = h("p", { class: "notice", role: "status" });
  const short = h("textarea", { id: "f-short", class: "field", rows: "3", oninput: markDirty }); short.value = m.short || "";
  const full = h("textarea", { id: "f-full", class: "field full-text", rows: "7", oninput: markDirty }); full.value = m.full || "";
  const importance = h("input", { id: "f-imp", class: "field", type: "number", min: "0", max: "1", step: "0.05", value: String(m.importance ?? 0.5), oninput: markDirty });
  const project = h("input", { id: "f-project", class: "field", placeholder: "Global", value: m.project || "", oninput: markDirty });
  const type = h("select", { id: "f-type", class: "field", onchange: markDirty },
    MEMORY_TYPES.map((t) => { const o = h("option", { value: t }, titleCase(t)); if (t === m.type) o.selected = true; return o; }));

  const act = async (fn, okMsg) => {
    notice.className = "notice"; notice.textContent = "Saving…";
    try {
      lastSaveNote = "";
      await fn(); live.detailDirty = false; await renderMemories({ gen: ++live.gen });
      const n = document.querySelector(".detail .notice");
      const msg = typeof okMsg === "function" ? okMsg() : okMsg;
      if (n) { n.className = "notice ok"; n.textContent = msg + (lastSaveNote ? ` Privacy: ${lastSaveNote}.` : ""); }
    }
    catch (e) { notice.className = "notice err"; notice.textContent = e.message; }
  };
  let indexed = null;
  const save = () => act(() => api(`/api/memories/${encodeURIComponent(m.id)}`, {
    method: "PATCH", body: JSON.stringify({ short: short.value, full: full.value, importance: Number(importance.value),
                                           project: project.value, type: type.value }),
  }).then((r) => { lastSaveNote = r.privacy_note || ""; indexed = r.indexed; }),
  // indexed: true = searchable by meaning now; false = model not here yet; null = text unchanged
  () => (indexed === false ? "Saved. Matching by meaning catches up once its model is downloaded." : "Saved."));
  const archived = m.status === "ARCHIVED";
  const toggle = () => act(() => api(`/api/memories/${encodeURIComponent(m.id)}/${archived ? "restore" : "archive"}`, { method: "POST" }),
    archived ? "Restored. It can be recalled again." : "Archived. AIs will no longer recall it.");
  const findings = [...new Set(m.privacy_findings.map((f) => `${f.label}: ${f.action}`))];

  return h("aside", { class: "card pane detail", "aria-label": "Memory details", onkeydown: (e) => { if (e.key === "Escape") close(); } },
    h("div", { class: "pane-head" },
      h("h2", {}, typeTag(m.type), h("span", {}, "Memory")),
      h("button", { class: "icon-btn", type: "button", "aria-label": "Close details", title: "Close", onclick: close },
        s("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" }, s("path", { d: "M6 6l12 12M18 6L6 18" })))),
    h("div", { class: "pane-body" },
      h("label", { class: "lbl", for: "f-short" }, "Short summary (used for search)"), short,
      h("label", { class: "lbl", for: "f-full" }, "Full text"), full,
      h("div", { class: "field-row" },
        h("div", {}, h("label", { class: "lbl", for: "f-imp" }, "Importance"), importance),
        h("div", {}, h("label", { class: "lbl", for: "f-type" }, "Type"), type),
        h("div", {}, h("label", { class: "lbl", for: "f-project" }, "Project"), project)),
      h("dl", {},
        h("dt", {}, "Status"), h("dd", {}, titleCase(m.status)),
        h("dt", {}, "Temperature"), h("dd", {}, tempBadge(m.temperature)),
        h("dt", {}, "Recalled"), h("dd", {}, `${nf.format(m.retrieval_count || 0)} times · last ${fmtWhen(m.last_used)}`),
        h("dt", {}, "Saved by"), h("dd", {}, m.source_agent || "—"),
        h("dt", {}, "Created"), h("dd", {}, fmtDateTime(m.created_at)),
        h("dt", {}, "Updated"), h("dd", {}, fmtDateTime(m.updated_at)),
        m.keywords.length ? [h("dt", {}, "Keywords"), h("dd", { class: "keywords" }, m.keywords.map((k) => h("span", { class: "tag", title: k }, k)))] : null,
        h("dt", {}, "Privacy"), h("dd", {}, findings.length
          ? h("span", { class: "keywords" }, sensitivityBadge(m), findings.map((t) => h("span", { class: "tag", title: t }, t)))
          : "Nothing sensitive found"),
        h("dt", {}, "ID"), h("dd", { class: "mono" }, m.id))),
    h("div", { class: "pane-foot" },
      h("div", { class: "btn-row" },
        h("button", { class: "btn primary", type: "button", onclick: save }, "Save changes"),
        h("button", { class: `btn${archived ? "" : " danger"}`, type: "button", onclick: toggle }, archived ? "Restore" : "Archive")),
      notice));
}

// ── Preview ─────────────────────────────────────────────────────────────────
const previewState = { message: "", agent: "claude", result: null, error: "" };

async function renderPreview(opts = {}) {
  if (opts.background) return false;          // user-driven page: never auto-refresh
  const message = h("textarea", { class: "field", rows: "4", placeholder: "Type a message as you would to your AI…",
    "aria-label": "Message to preview" });
  message.value = previewState.message;
  const agent = h("select", { class: "field", "aria-label": "AI app" },
    [["claude", "Claude"], ["chatgpt", "ChatGPT"], ["gemini", "Gemini"], ["cursor", "Cursor"], ["copilot", "Copilot"], ["other", "Other"]]
      .map(([v, l]) => { const o = h("option", { value: v }, l); if (v === previewState.agent) o.selected = true; return o; }));
  const go = async () => {
    previewState.message = message.value; previewState.agent = agent.value; previewState.error = "";
    try {
      previewState.result = await api(`/api/preview?message=${encodeURIComponent(message.value)}&agent=${encodeURIComponent(agent.value)}&project=${encodeURIComponent(scopedProject())}`);
    } catch (e) { previewState.result = null; previewState.error = e.message; }
    message.blur();
    userRender();
  };
  message.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) go(); });

  const form = card("Message", scopedProject() ? `Project: ${scopedProject()}` : "All projects",
    h("div", { class: "preview-form" }, message),
    h("div", { class: "btn-row section-gap" }, agent, h("button", { class: "btn primary", type: "button", onclick: go }, "Preview"),
      h("span", { class: "muted small" }, "Ctrl+Enter")),
    previewState.error ? h("p", { class: "notice err section-gap" }, previewState.error) : null);

  const r = previewState.result;
  const why = r ? card("Why these memories", `${r.memories.length} picked`,
    moreList("preview-why", r.memories, (m) => h("li", {},
      h("div", { class: "meta" }, typeTag(m.type), projectTag(m.project), m.reason),
      h("div", { class: "clamp-2" }, m.text)), 8, "No memories would be included")) : null;
  const output = r
    ? card("What the AI receives", `About ${nf.format(r.approx_tokens)} tokens · up to ${nf.format(r.budget)} tokens of memories for a message like this`,
        r.note ? h("p", { class: "callout" }, r.note) : null,
        h("pre", { class: "code-block section-gap" }, r.text))
    : card("What the AI receives", null, h("p", { class: "empty" }, "Type a message and press Preview."));

  view().replaceChildren(...page("Preview", "See exactly what Caretaker would give an AI for a message. Nothing is saved or counted.", null,
    h("div", { class: "grid grid-main-side" }, output, h("div", { class: "stack" }, form, why))));
  return true;
}

// ── Review ──────────────────────────────────────────────────────────────────
async function renderReview(opts = {}) {
  const d = await api(withProject("/api/review"));
  if (!shouldDraw("review", [d, ui.review, ui.shown], opts)) return false;
  const act = async (path, body) => {
    await api(path, { method: "POST", body: body ? JSON.stringify(body) : undefined });
    live.lastSig = {};
    userRender();
  };
  const tabs = segmented("Review lists", [
    ["replaced", "Replaced", d.replaced.length],
    ["stale", "Not used lately", d.stale.length],
  ], ui.review, (v) => { ui.review = v; userRender(); });

  let body;
  if (ui.review === "replaced") {
    body = cardWithAction("Replaced memories", "Older facts Caretaker replaced with newer ones, or merged duplicates. Undo if it got it wrong.", null,
      moreList("review-replaced", d.replaced, (m) => h("li", {},
        h("div", { class: "meta" }, typeTag(m.type), projectTag(m.project), `replaced ${fmtWhen(m.updated_at)}`),
        h("div", { class: "old-text clamp-2" }, m.short || m.full),
        m.replaced_by
          ? h("div", { class: "replaced-by" }, h("div", { class: "muted small" }, "Replaced by"), h("div", { class: "clamp-2" }, m.replaced_by.text))
          : h("div", { class: "muted small" }, "Merged as a duplicate"),
        h("div", { class: "item-actions" },
          h("button", { class: "btn small", type: "button", onclick: () => act(`/api/memories/${encodeURIComponent(m.id)}/restore`) }, "Undo — make active"),
          h("button", { class: "btn small danger", type: "button", onclick: () => act(`/api/memories/${encodeURIComponent(m.id)}/archive`) }, "Archive"))),
      10, "Nothing has been replaced"));
  } else {
    const ids = d.stale.map((m) => m.id);
    body = cardWithAction("Not used lately", `Active memories no AI has used in ${d.stale_days} days`,
      ids.length ? h("button", { class: "btn small danger", type: "button", onclick: () => {
        if (confirm(`Archive all ${ids.length} memories not used in ${d.stale_days} days? You can restore them later.`)) act("/api/memories/bulk", { ids, action: "archive" });
      } }, `Archive all ${nf.format(ids.length)}`) : null,
      moreList("review-stale", d.stale, (m) => h("li", {},
        h("div", { class: "meta" }, typeTag(m.type), projectTag(m.project), `last used ${fmtWhen(m.last_used || m.created_at)}`),
        h("div", { class: "clamp-2" }, m.short || m.full),
        h("div", { class: "item-actions" },
          h("button", { class: "btn small danger", type: "button", onclick: () => act(`/api/memories/${encodeURIComponent(m.id)}/archive`) }, "Archive"))),
      10, `Every memory was used in the last ${d.stale_days} days`));
  }
  view().replaceChildren(...page("Review", "Check Caretaker's automatic decisions and tidy up memories nobody uses.", tabs, body));
  return true;
}

// ── Privacy ─────────────────────────────────────────────────────────────────
const privacyState = { scan: null, notice: "" };
const ACTION_LABELS = { redact: "Remove (redact)", mask: "Keep last 4 (mask)", flag: "Keep, mark for review", allow: "Ignore" };
const CATEGORY_LABELS = {
  secret: ["Secrets", "API keys, tokens, passwords, private keys"],
  financial: ["Financial & ID numbers", "Cards, IBAN, SSN, Aadhaar, PAN"],
  contact: ["Contact details", "Email addresses, phone numbers"],
  personal: ["Personal topics", "Health, beliefs, sexuality, money"],
  custom: ["Your patterns", "The custom patterns below"],
};

async function renderPrivacy(opts = {}) {
  const d = await api("/api/privacy");
  if (!shouldDraw("privacy", [d, privacyState, ui.privacy, ui.shown], opts)) return false;
  if (!opts.background) live.detailDirty = false;
  const markDirty = () => { live.detailDirty = true; updateStatus(); };
  const after = async (fn, msg) => {
    try { await fn(); privacyState.notice = msg; } catch (e) { privacyState.notice = e.message; }
    live.detailDirty = false; live.lastSig = {}; userRender();
  };

  const L = d.leaves_device;
  const info = (state, title, text) => h("div", { class: "info" }, h("span", { class: `dot ${state}` }),
    h("div", {}, h("strong", {}, title), h("span", { class: "small" }, text)));
  const strip = h("div", { class: "info-strip" },
    info("good", "Stored on this device", d.data_dir),
    info(L.compression_on_device ? "good" : "warn", L.compression_on_device ? "Summaries made on device" : `Summaries by ${L.compression_sent_to}`,
      L.compression_on_device ? "No memory text is sent anywhere to be summarised." : `Memory text is sent to ${L.compression_sent_to} (${L.compression}).`),
    info(L.cloud_backup ? "warn" : "good", L.cloud_backup ? "Encrypted cloud backup on" : "Cloud backup off",
      L.cloud_backup ? "Encrypted on this device before upload to your Supabase." : "Memories exist only on this computer."));

  const tabs = segmented("Privacy sections", [
    ["queue", "Review queue", d.counts.flagged],
    ["scan", "Scan"],
    ["settings", "Settings"],
    ["redacted", "Redacted", d.counts.redacted],
  ], ui.privacy, (v) => {
    if (live.detailDirty && !confirm("Discard your unsaved settings?")) return;
    ui.privacy = v; live.detailDirty = false; privacyState.notice = ""; userRender();
  });
  const noticeEl = privacyState.notice ? h("p", { class: "notice ok", role: "status" }, privacyState.notice) : null;

  let body;
  if (ui.privacy === "queue") {
    body = card("Review queue", "Kept but marked for review — usually contact details or personal topics.", noticeEl,
      moreList("privacy-queue", d.queue, (m) => h("li", {},
        h("div", { class: "meta" }, typeTag(m.type), projectTag(m.project),
          [...new Set(m.privacy_findings.map((f) => f.label))].map((l) => h("span", { class: "tag tag-flagged" }, l))),
        h("div", { class: "clamp-3" }, m.full),
        h("div", { class: "item-actions" },
          h("button", { class: "btn small primary", type: "button", onclick: () => after(() => api(`/api/memories/${encodeURIComponent(m.id)}/privacy`, { method: "POST", body: JSON.stringify({ action: "redact" }) }), "Removed the sensitive part.") }, "Remove sensitive part"),
          h("button", { class: "btn small", type: "button", onclick: () => after(() => api(`/api/memories/${encodeURIComponent(m.id)}/privacy`, { method: "POST", body: JSON.stringify({ action: "not_sensitive" }) }), "Marked as fine.") }, "It's fine"),
          h("button", { class: "btn small danger", type: "button", onclick: () => after(() => api(`/api/memories/${encodeURIComponent(m.id)}/archive`, { method: "POST" }), "Archived.") }, "Archive"))),
      10, "Nothing waiting for review"));
  } else if (ui.privacy === "scan") {
    const scan = privacyState.scan;
    body = card("Scan your memories", "Checks every stored memory against your settings. Nothing changes until you apply.",
      h("div", { class: "btn-row" },
        h("button", { class: "btn", type: "button", onclick: () => after(async () => { privacyState.scan = await api("/api/privacy/scan", { method: "POST", body: "{}" }); }, "") }, scan ? "Scan again" : "Scan now"),
        scan && !scan.applied && scan.will_change ? h("button", { class: "btn primary", type: "button", onclick: () => after(async () => {
          privacyState.scan = await api("/api/privacy/scan", { method: "POST", body: JSON.stringify({ apply: true }) });
        }, "Applied. Older backups and exports may still contain the original text — delete them if you don't need them.") },
          `Apply to ${nf.format(scan.will_change)} memories`) : null),
      scan ? h("div", { class: "section-gap" },
        h("p", { class: "small" }, `${nf.format(scan.scanned)} scanned · ${nf.format(scan.with_findings)} with findings` + (scan.applied ? ` · ${nf.format(scan.changed)} changed` : "")),
        scan.by_kind.length ? tableWrap(h("table", {},
          h("thead", {}, h("tr", {}, h("th", {}, "Found"), h("th", { class: "num" }, "Memories"), h("th", {}, "What happens"))),
          h("tbody", {}, scan.by_kind.map((k) => h("tr", {}, h("td", {}, k.label), h("td", { class: "num" }, nf.format(k.count)), h("td", {}, ACTION_LABELS[k.action] || k.action)))))) : null) : null,
      noticeEl ? h("div", { class: "section-gap" }, noticeEl) : null);
  } else if (ui.privacy === "settings") {
    const selects = {};
    const rows = Object.entries(CATEGORY_LABELS).map(([cat, [name, hint]]) => {
      selects[cat] = h("select", { class: "field", "aria-label": name, onchange: markDirty },
        Object.entries(ACTION_LABELS).map(([v, l]) => { const o = h("option", { value: v }, l); if (d.policy[cat] === v) o.selected = true; return o; }));
      return h("div", { class: "setting-row" }, h("div", {}, h("strong", {}, name), h("div", { class: "muted small" }, hint)), selects[cat]);
    });
    const patternBox = h("div", {});
    const addPattern = (p = { pattern: "", label: "" }) => {
      const row = h("div", { class: "pattern-row" },
        h("input", { class: "field", placeholder: "Pattern, e.g. ACME-\\d+", value: p.pattern, "aria-label": "Pattern", oninput: markDirty }),
        h("input", { class: "field", placeholder: "Label", value: p.label, "aria-label": "Label", oninput: markDirty }),
        h("button", { class: "btn small", type: "button", onclick: () => { row.remove(); markDirty(); } }, "Remove"));
      patternBox.appendChild(row);
    };
    d.custom_patterns.forEach(addPattern);
    const allow = h("textarea", { class: "field", rows: "4", "aria-label": "Allowlist", placeholder: "One exact text per line, e.g. team@example.com", oninput: markDirty });
    allow.value = d.allowlist.join("\n");
    const save = () => after(() => api("/api/privacy/policy", { method: "PUT", body: JSON.stringify({
      ...Object.fromEntries(Object.entries(selects).map(([k, el]) => [k, el.value])),
      custom_patterns: [...patternBox.querySelectorAll(".pattern-row")].map((r) => {
        const [pat, lab] = r.querySelectorAll("input"); return { pattern: pat.value, label: lab.value };
      }).filter((x) => x.pattern),
      allowlist: allow.value.split("\n").map((x) => x.trim()).filter(Boolean),
    }) }), "Settings saved. They apply to new memories now; run a scan to apply them to existing ones.");
    body = h("div", { class: "grid grid-main-side" },
      card("When sensitive data is found", "Detection runs only on this device and is best-effort.", h("div", {}, rows)),
      h("div", { class: "stack" },
        card("Your patterns", "Extra things to treat as sensitive (regular expressions).", patternBox,
          h("button", { class: "btn small", type: "button", onclick: () => { addPattern(); markDirty(); } }, "Add pattern")),
        card("Never flag these", "Exact text that is fine, one per line.", allow),
        card(null, null, h("div", { class: "btn-row" }, h("button", { class: "btn primary", type: "button", onclick: save }, "Save settings"), noticeEl))));
  } else {
    body = card("Recently redacted", "Already cleaned — shown for reference.",
      moreList("privacy-redacted", d.redacted, (m) => h("li", {},
        h("div", { class: "meta" }, typeTag(m.type), projectTag(m.project), fmtWhen(m.updated_at)),
        h("div", { class: "clamp-2" }, m.short || m.full)), 10, "Nothing redacted yet"));
  }

  view().replaceChildren(...page("Privacy", "What leaves your device, and how Caretaker handles secrets and personal data.", null,
    strip, h("div", { class: "section-gap" }, tabs), h("div", { class: "section-gap" }, body)));
  return true;
}

// ── Activity ────────────────────────────────────────────────────────────────
async function renderActivity(opts = {}) {
  const want = Math.min(100, ui.shown.recalls || 20);
  const [d, r] = await Promise.all([api(withProject("/api/activity")), api(withProject(`/api/recalls?limit=${want}`))]);
  if (!shouldDraw("activity", [d, r, ui.activity, ui.shown], opts)) return false;
  const tabs = segmented("Activity lists", [
    ["recalls", "What AIs received", r.total],
    ["saves", "Recently saved", d.recent_saves.length],
    ["maintenance", "Maintenance", d.maintenance_runs.length],
  ], ui.activity, (v) => { ui.activity = v; userRender(); });

  let body;
  if (ui.activity === "recalls") {
    body = recallHistory(r, want);
  } else if (ui.activity === "saves") {
    body = card("Recently saved", "Newest memories first", moreList("activity-saves", d.recent_saves, (m) => h("li", {},
      h("div", { class: "meta" }, typeTag(m.type), `${fmtWhen(m.created_at)} · via ${m.source_agent || "app"}`),
      h("div", { class: "clamp-2" }, m.text)), 10, "Nothing saved yet"));
  } else {
    body = card("Maintenance runs", "Nightly clean-up: cooling down, archiving, merging duplicates, re-indexing",
      d.maintenance_runs.length ? tableWrap(h("table", {}, h("thead", {}, h("tr", {},
          h("th", {}, "Run"), h("th", { class: "num" }, "Cooled"), h("th", { class: "num" }, "Archived"),
          h("th", { class: "num" }, "Merged"), h("th", { class: "num" }, "Re-indexed"), h("th", { class: "num" }, "Took"))),
        h("tbody", {}, d.maintenance_runs.map((run) => {
          const v = run.values, pick = (...keys) => { for (const k of Object.keys(v)) if (keys.some((x) => k.toLowerCase().startsWith(x))) return v[k]; return "—"; };
          return h("tr", {}, h("td", {}, run.time), h("td", { class: "num" }, pick("decay")), h("td", { class: "num" }, pick("stale", "archiv")),
            h("td", { class: "num" }, pick("dedup", "merge", "duplicate")), h("td", { class: "num" }, pick("reindex")), h("td", { class: "num" }, pick("elapsed")));
        }))))
        : h("p", { class: "empty" }, "Maintenance hasn't run yet. It runs nightly, or with `caretaker maintenance`."));
  }
  view().replaceChildren(...page("Activity", "What AIs received from Caretaker, what it saved, and nightly clean-up.", tabs, body));
  return true;
}

// How a recalled memory was found, in plain words.
const HOW = { "meaning+keywords": "meaning + words", meaning: "by meaning", keywords: "by words", background: "background" };

function recallHistory(r, shown) {
  const clear = r.total ? h("button", {
    class: "btn small", type: "button",
    onclick: async () => {
      if (!confirm(`Delete all ${nf.format(r.total)} entries of recall history? Your memories stay as they are.`)) return;
      await api("/api/recalls", { method: "DELETE" });
      ui.shown.recalls = 0;
      userRender();
    },
  }, "Clear history") : null;
  const sub = r.enabled
    ? `Each time an AI asked for context: what it got and why. Kept for ${r.days} days.`
    : "Recall history is off, so new recalls aren't listed. Turn it on with: caretaker config set recall_log true";
  if (!r.items.length) {
    return cardWithAction("What each AI received", sub, clear, h("p", { class: "empty" },
      r.enabled ? "Nothing yet. Entries appear here when an AI asks Caretaker for context." : "Nothing to show."));
  }
  const entry = (e) => {
    const n = e.memories.length;
    return h("li", { class: "recall" },
      h("div", { class: "meta" }, h("span", { class: "tag tag-app" }, e.agent), h("span", {}, fmtWhen(e.at)),
        projectTag(e.project),
        h("span", {}, `${n ? `${n} memor${n === 1 ? "y" : "ies"}` : "profile only"} · ~${nf.format(e.tokens)} tokens`)),
      e.question ? h("div", { class: "recall-q clamp-2" }, `“${e.question}”`) : null,
      n ? h("details", {
        class: "recall-mems", open: ui.openRecalls.has(e.id),
        ontoggle: (ev) => (ev.target.open ? ui.openRecalls.add(e.id) : ui.openRecalls.delete(e.id)),
      },
        h("summary", {}, "Show memories"),
        h("ul", {}, e.memories.map((m) => h("li", {},
          h("span", { class: `how${m.how.includes("meaning") ? " meaning" : ""}` }, HOW[m.how] || m.how),
          h("span", { class: "clamp-2" }, m.status === "DELETED" ? "(this memory was deleted since)" : m.text)))))
        : null);
  };
  const rest = r.total - r.items.length;
  return cardWithAction("What each AI received", sub, clear,
    h("ul", { class: "list" }, r.items.map(entry)),
    rest > 0 && shown < 100 ? h("div", { class: "more-row" }, h("button", {
      class: "btn", type: "button", onclick: () => { ui.shown.recalls = shown + 20; userRender(); },
    }, `Show ${Math.min(20, rest)} more · ${nf.format(rest)} left`))
      : rest > 0 ? h("p", { class: "muted small more-row" }, `Showing the newest 100 of ${nf.format(r.total)}.`) : null);
}

// ── Setup ───────────────────────────────────────────────────────────────────
// Connect Caretaker to the AI apps found on this computer with one click; the
// copy-paste config stays available for anything that can't be changed here.
const APP_STATE = {
  connected: ["good", "Connected"], not_connected: ["warn", "Not connected"], unreadable: ["bad", "Can't change"],
  not_installed: ["", "Not found"],
};

function copyButton(text) {
  return h("button", { class: "btn small", type: "button", onclick: (e) => {
    const btn = e.currentTarget;
    navigator.clipboard.writeText(text).then(() => { btn.textContent = "Copied"; setTimeout(() => { btn.textContent = "Copy"; }, 1500); },
      () => { btn.textContent = "Copy failed"; });
  } }, "Copy");
}

function appRow(a) {
  const [dot, label] = APP_STATE[a.state];
  const msg = ui.appNotice[a.id];
  const button = a.can_change ? h("button", {
    class: a.connected ? "btn small" : "btn small primary", type: "button",
    onclick: async (e) => {
      e.currentTarget.disabled = true;
      e.currentTarget.textContent = a.connected ? "Disconnecting…" : "Connecting…";
      try {
        const r = await api(`/api/apps/${encodeURIComponent(a.id)}/${a.connected ? "disconnect" : "connect"}`, { method: "POST" });
        ui.appNotice[a.id] = { ok: true, text: r.message };
      } catch (err) {
        ui.appNotice[a.id] = { ok: false, text: err.message };
      }
      live.lastSig = {};
      userRender();
    },
  }, a.connected ? "Disconnect" : "Connect") : null;
  return h("li", { class: "app-row" },
    h("div", { class: "app-main" },
      h("div", { class: "app-name" }, h("strong", {}, a.name),
        h("span", { class: "status-pill" }, h("span", { class: `dot ${dot}` }), label)),
      button),
    a.note ? h("p", { class: "muted small" }, a.note) : null,
    msg ? h("p", { class: `notice ${msg.ok ? "ok" : "err"}`, role: "status" }, msg.text) : null,
    h("details", {
      class: "app-manual", open: ui.openSnippets.has(a.id),
      ontoggle: (ev) => (ev.target.open ? ui.openSnippets.add(a.id) : ui.openSnippets.delete(a.id)),
    },
      h("summary", {}, a.snippet_kind === "command" ? "Or run this yourself" : "Or add it by hand"),
      h("div", { class: "app-manual-body" },
        h("div", { class: "meta" }, h("span", {}, `Where: ${a.where}`), copyButton(a.snippet)),
        h("p", { class: "mono muted small" }, a.path),
        h("pre", { class: "code-block" }, a.snippet))));
}

async function renderSetup(opts = {}) {
  const d = await api("/api/setup");
  if (!shouldDraw("setup", [d, ui.appNotice, [...ui.openSnippets]], opts)) return false;
  const icon = { ok: ["good", "OK"], warn: ["warn", "Suggestion"], error: ["bad", "Problem"] };
  const problems = d.checks.filter((c) => c.status !== "ok").length;
  const checks = card("Health check", problems ? `${problems} suggestion${problems === 1 ? "" : "s"}` : "Everything looks good",
    h("ul", { class: "check-list" }, d.checks.map((c) => h("li", {},
      h("span", { class: `dot ${icon[c.status][0]}`, title: icon[c.status][1] }),
      h("div", {}, h("strong", {}, c.title), h("span", { class: "visually-hidden" }, ` (${icon[c.status][1]})`),
        h("div", { class: "muted small" }, c.detail), c.fix ? h("div", { class: "fix" }, c.fix) : null)))));

  if (d.in_container) {
    // A container can't see or change the apps on this computer: show what to add instead.
    const apps = card("Your AI apps",
      "Caretaker is running in Docker, so it can't change your AI apps' settings. Add this to each app, then restart it.",
      h("ul", { class: "list" }, d.apps.map((a) => h("li", { class: "app-row" },
        h("details", {
          class: "app-manual", open: ui.openSnippets.has(a.id),
          ontoggle: (ev) => (ev.target.open ? ui.openSnippets.add(a.id) : ui.openSnippets.delete(a.id)),
        },
          h("summary", {}, a.name),
          h("div", { class: "app-manual-body" },
            h("div", { class: "meta" }, h("span", {}, `Where: ${a.where}`), copyButton(a.snippet)),
            h("pre", { class: "code-block" }, a.snippet)))))));
    view().replaceChildren(...page("Setup", "Connect Caretaker to your AI apps and check your installation.", null,
      h("div", { class: "grid grid-main-side" }, apps, checks)));
    return true;
  }
  const found = d.apps.filter((a) => a.state !== "not_installed");
  const missing = d.apps.filter((a) => a.state === "not_installed");
  const apps = card("Your AI apps",
    found.length ? "Connect Caretaker so these apps share one memory. Only Caretaker's own entry is added or removed; the app's other settings stay as they are."
      : "No supported AI app was found on this computer.",
    found.length ? h("ul", { class: "list" }, found.map(appRow)) : null,
    missing.length ? h("details", { class: "app-manual section-gap" },
      h("summary", {}, `Not found on this computer: ${missing.map((a) => a.name).join(", ")}`),
      h("ul", { class: "list" }, missing.map(appRow))) : null);

  view().replaceChildren(...page("Setup", "Connect Caretaker to your AI apps and check your installation.", null,
    h("div", { class: "grid grid-main-side" }, apps, checks)));
  return true;
}

// ── Settings ────────────────────────────────────────────────────────────────
// Everyday settings, saved as you change them, plus "Run maintenance now".
const RESTART_NOTE = "Saved. Applies the next time your AI apps start Caretaker.";
let maintenancePoll = null;
let settingsNote = null;          // { ok, text } — survives the redraw after a save

async function saveSetting(key, value, also = {}) {
  try {
    const r = await api("/api/settings", { method: "PUT", body: JSON.stringify({ [key]: value, ...also }) });
    settingsNote = { ok: true, text: r.restart_needed.length ? RESTART_NOTE : "Saved.", key };
  } catch (e) {
    settingsNote = { ok: false, text: e.message, key };
  }
  live.lastSig = {};
  userRender();                   // some switches show or hide other settings
}

function settingRow(name, hint, control) {
  return h("div", { class: "setting-row" },
    h("div", {}, h("strong", {}, name), hint ? h("div", { class: "muted small" }, hint) : null),
    h("div", { class: "setting-control" }, control));
}

function utcToLocal(hhmm) {
  const [hh, mm] = hhmm.split(":").map(Number);
  return new Date(Date.UTC(2000, 0, 1, hh, mm)).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
}

// "2026-11-15 03:44:52 UTC" (maintenance log) or ISO → local date and time.
function localDateTime(value) {
  const d = new Date(String(value).replace(" UTC", "Z").replace(" ", "T"));
  return Number.isNaN(d.getTime()) ? String(value) : d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
}

function maintenanceStatus(m) {
  if (m.running) {
    const pct = m.steps ? Math.round(((m.step - 1) / m.steps) * 100) : 0;
    return h("div", { class: "run-status", "aria-live": "polite" },
      h("div", { class: "progress", role: "progressbar", "aria-valuemin": "0", "aria-valuemax": "100", "aria-valuenow": String(pct) },
        h("span", { style: `width: ${pct}%` })),
      h("div", { class: "muted small" }, m.steps ? `Step ${m.step} of ${m.steps} · ${m.label}…` : "Starting…"));
  }
  const parts = [];
  if (m.error) parts.push(h("p", { class: "notice err" }, `The last run stopped: ${m.error}`));
  const last = m.last_run;
  if (last) {
    const v = last.values || {};
    const pick = (...keys) => { for (const k of Object.keys(v)) if (keys.some((x) => k.toLowerCase().startsWith(x))) return v[k]; return null; };
    const facts = [["cooled", pick("decay")], ["archived", pick("stale", "archiv")], ["merged", pick("dedup")],
      ["indexed", pick("reindex")]].filter(([, n]) => n !== null).map(([what, n]) => `${what} ${n}`);
    parts.push(h("p", { class: "small" }, h("strong", {}, "Last run: "), localDateTime(last.time),
      facts.length ? ` · ${facts.join(" · ")}` : "", pick("elapsed") ? ` · took ${pick("elapsed")}` : ""));
  } else {
    parts.push(h("p", { class: "muted small" }, "Maintenance hasn't run yet."));
  }
  if (m.next_run) parts.push(h("p", { class: "muted small" }, `Next run: ${localDateTime(m.next_run)}`));
  return h("div", { class: "run-status" }, parts);
}

function watchMaintenance() {
  if (maintenancePoll) return;
  maintenancePoll = setInterval(async () => {
    let m;
    try { m = await api("/api/maintenance"); } catch (_) { return; }
    const box = document.querySelector(".run-status");
    if (box) box.replaceWith(maintenanceStatus(m));
    if (!m.running) {
      clearInterval(maintenancePoll);
      maintenancePoll = null;
      live.lastSig = {};
      if (currentRender === renderSettings) userRender();
    }
  }, 700);
}

async function renderSettings(opts = {}) {
  const d = await api("/api/settings");
  if (!shouldDraw("settings", [d], opts)) return false;
  const v = d.values;
  // A key's note shows in its own row (the Keys card is far below the top notice).
  const noteFor = (key) => (settingsNote && settingsNote.key === key ? settingsNote : null);
  const topNote = settingsNote && !(settingsNote.key in d.keys) ? settingsNote : null;
  const notice = h("p", { class: `notice${topNote ? (topNote.ok ? " ok" : " err") : ""}`, role: "status" },
    topNote ? topNote.text : "");
  const lockedHint = (key) => (d.locked[key] ? `Set by ${d.locked[key]}; change it there.` : null);
  const save = (key, value, also) => saveSetting(key, value, also);

  const toggle = (key, label) => h("input", {
    type: "checkbox", class: "switch", role: "switch", "aria-label": label, checked: v[key],
    disabled: Boolean(d.locked[key]), onchange: (e) => save(key, e.target.checked),
  });
  const select = (key, label, options) => h("select", {
    class: "field", "aria-label": label, disabled: Boolean(d.locked[key]),
    onchange: (e) => save(key, typeof v[key] === "number" ? Number(e.target.value) : e.target.value),
  }, options.map(([value, text]) => h("option", { value: String(value), selected: String(value) === String(v[key]) }, text)));

  const name = h("input", {
    class: "field", value: v.user_handle, maxlength: "60", placeholder: "e.g. Sam", "aria-label": "Your name",
    disabled: Boolean(d.locked.user_handle),
    onchange: (e) => save("user_handle", e.target.value),
    onkeydown: (e) => { if (e.key === "Enter") e.target.blur(); },
  });
  const matchOptions = [[0.55, "Loose — more memories"], [0.6, "Balanced (recommended)"], [0.7, "Strict — only close matches"]];
  if (!matchOptions.some(([x]) => x === v.min_relevance)) matchOptions.push([v.min_relevance, `Custom (${v.min_relevance})`]);

  const recall = card("Search and recall", "How Caretaker finds memories for your AI apps.",
    settingRow("Your name", lockedHint("user_handle") || "How AIs refer to you in the notes they get.", name),
    settingRow("Search by meaning",
      lockedHint("semantic_search") || (v.semantic_search
        ? (d.search_model_ready ? "On. Finds memories by what they mean, not only their words. Runs on this device."
          : "On. Its model (~90 MB) downloads the next time an AI app starts Caretaker; keyword search until then.")
        : "Off: memories are found by their words only."),
      toggle("semantic_search", "Search by meaning")),
    settingRow("How closely memories must match", "Applies to search by meaning.",
      select("min_relevance", "How closely memories must match", matchOptions)),
    settingRow("Recall history", lockedHint("recall_log") || "Keep a list of what each AI received (Activity page). Stays on this device.",
      toggle("recall_log", "Recall history")),
    v.recall_log ? settingRow("Keep recall history for", null,
      select("recall_log_days", "Keep recall history for", [[7, "7 days"], [30, "30 days"], [90, "90 days"], [365, "1 year"]])) : null);

  const provider = v.compression_provider;
  const s = d.summaries;
  const textSetting = (key, label, placeholder) => h("input", {
    class: "field", value: v[key], placeholder, "aria-label": label, spellcheck: "false", disabled: Boolean(d.locked[key]),
    onchange: (e) => save(key, e.target.value),
    onkeydown: (e) => { if (e.key === "Enter") e.target.blur(); },
  });
  const summaryHint = provider === "local" ? "On this device. Nothing is sent anywhere."
    : !s.ready ? (provider === "anthropic" ? "Needs an Anthropic API key (add it under Keys below)."
      : "Needs a base URL and a model.") + " Until then summaries are made on this device."
    : s.on_device ? "By a model running on this computer. Nothing leaves it."
    : `Memory text is sent to ${s.sent_to} to summarise it.`;
  const summaries = card("Summaries", "Each memory gets a short summary that is used when recalling it.",
    settingRow("Summaries are made", lockedHint("compression_provider") || summaryHint, h("select", {
      class: "field", "aria-label": "Summaries are made", disabled: Boolean(d.locked.compression_provider),
      // A model name only fits its own provider, so switching starts with the provider's default.
      onchange: (e) => save("compression_provider", e.target.value, d.locked.compression_model ? {} : { compression_model: "" }),
    }, [["local", "On this device (private)"], ["anthropic", "Anthropic (Claude)"],
      ["openai", "OpenAI-compatible API"]].map(([value, text]) => h("option", { value, selected: value === provider }, text)))),
    provider === "openai" ? settingRow("Base URL", lockedHint("compression_base_url") ||
      "OpenAI, OpenRouter, Groq… or a model on this computer: Ollama (http://localhost:11434/v1), LM Studio (http://localhost:1234/v1).",
      textSetting("compression_base_url", "Base URL", "https://api.openai.com/v1")) : null,
    provider !== "local" ? settingRow("Model", lockedHint("compression_model") ||
      (provider === "anthropic" ? "Empty means Claude Haiku." : "The provider's model name."),
      textSetting("compression_model", "Model", provider === "anthropic" ? "claude-haiku-4-5-20251001" : "e.g. gpt-4o-mini or llama3.2")) : null);

  // Write-only: the page never receives a key, only where it is set.
  const keyRow = (key, name, hint, opts = {}) => {
    const from = d.keys[key];
    const note = noteFor(key);
    if (note) hint = h("span", { class: note.ok ? "" : "err-text", role: "status" }, note.text);
    if (from && from !== "file") return settingRow(name, `Set by ${from}; change it there.`, h("span", { class: "tag" }, "Set"));
    if (from) {
      return settingRow(name, hint, h("div", { class: "key-control" }, h("span", { class: "tag tag-redacted" }, "Set"),
        opts.permanent ? null : h("button", { class: "btn", type: "button", onclick: () => save(key, "") }, "Remove")));
    }
    const input = h("input", {
      class: "field", type: opts.type || "password", autocomplete: "off", spellcheck: "false",
      placeholder: opts.placeholder || "", "aria-label": name,
      onkeydown: (e) => { if (e.key === "Enter") saveBtn.click(); },
    });
    const saveBtn = h("button", { class: "btn", type: "button", onclick: () => input.value.trim() && save(key, input.value) }, "Save");
    return settingRow(name, hint, h("div", { class: "key-control" }, input, saveBtn));
  };
  const keys = card("Keys", "Optional. Saved in the settings file on this computer; this page can't show them again.",
    keyRow("anthropic_api_key", "Anthropic API key", "For summaries by Claude. Needs the anthropic extra.", { placeholder: "sk-ant-…" }),
    keyRow("compression_api_key", "Summaries API key", "For the OpenAI-compatible API. Not needed for Ollama or LM Studio."),
    keyRow("supabase_url", "Supabase URL", "Cloud backup (optional, needs the cloud extra). From your Supabase project's API settings.",
      { type: "url", placeholder: "https://….supabase.co" }),
    keyRow("supabase_key", "Supabase key", "The project's service role key."),
    keyRow("encrypt_key", "Encryption passphrase",
      d.keys.encrypt_key ? "Backups are encrypted with it. It can't be changed here, because older backups would become unreadable."
        : "At least 12 characters. Everything is encrypted with it before it leaves this computer. Keep a copy somewhere safe: if you lose it, your backup can't be read.",
      { permanent: true }));

  const time = h("input", {
    type: "time", class: "field", value: v.maintenance_time, "aria-label": "Maintenance time (UTC)",
    disabled: Boolean(d.locked.maintenance_time), onchange: (e) => e.target.value && save("maintenance_time", e.target.value),
  });
  const runBtn = h("button", {
    class: "btn primary", type: "button", disabled: d.maintenance.running,
    onclick: async () => {
      runBtn.disabled = true;
      try { await api("/api/maintenance/run", { method: "POST" }); } catch (e) { settingsNote = { ok: false, text: e.message }; userRender(); return; }
      watchMaintenance();
    },
  }, d.maintenance.running ? "Running…" : "Run now");
  const maintenance = cardWithAction("Maintenance",
    "Cools down unused memories, archives faded ones, merges duplicates and keeps search up to date.", runBtn,
    settingRow("Run every night", lockedHint("scheduler_enabled") || (v.scheduler_enabled
      ? "While an AI app has Caretaker running." : "Off: run it here whenever you like."), toggle("scheduler_enabled", "Run every night")),
    v.scheduler_enabled ? settingRow("At (UTC)", lockedHint("maintenance_time") || `${utcToLocal(v.maintenance_time)} your time`, time) : null,
    maintenanceStatus(d.maintenance));
  if (d.maintenance.running) watchMaintenance();

  const data = card("Your data", "Everything Caretaker keeps is on this computer.",
    h("dl", { class: "paths" },
      h("dt", {}, "Data folder"), h("dd", { class: "mono" }, d.data_dir),
      h("dt", {}, "Settings file"), h("dd", { class: "mono" }, d.config_file)),
    h("p", { class: "muted small" }, "To keep your data somewhere else, set data_dir in the settings file (or CARETAKER_DATA_DIR) and restart your AI apps."));

  view().replaceChildren(...page("Settings", "Changes save as you make them.", null, notice, recall, summaries, keys, maintenance, data));
  return true;
}

// ── Router ──────────────────────────────────────────────────────────────────
const ROUTES = {
  overview: renderOverview, memories: renderMemories, preview: renderPreview, review: renderReview,
  privacy: renderPrivacy, activity: renderActivity, setup: renderSetup, settings: renderSettings,
};

function showError(e) {
  hideTip();
  if (e.status === 401) {
    view().replaceChildren(...page("Open the dashboard from Caretaker", "For your privacy this page only works through the link printed by the command below.", null,
      card(null, null, h("pre", { class: "code-block" }, "caretaker dashboard"))));
    return;
  }
  view().replaceChildren(...page("Something went wrong", e.message, null));
}

let currentRender = renderOverview;

function userRender() {
  return currentRender({ gen: ++live.gen }).then(markOk, (e) => markFailed(e, false));
}

let returningFromCancelledNav = false;

function route() {
  const name = (location.hash.match(/^#\/(\w+)/) || [])[1] || "overview";
  if (returningFromCancelledNav) { returningFromCancelledNav = false; return; }
  if (live.detailDirty && !confirm("Discard your unsaved changes?")) {
    returningFromCancelledNav = true;   // the history.back() below fires hashchange once more
    history.back();
    return;
  }
  currentRender = ROUTES[name] || renderOverview;
  document.querySelectorAll(".nav a").forEach((a) => {
    if (a.dataset.route === name) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  const active = document.querySelector(".nav a[aria-current]");
  if (active) active.scrollIntoView({ block: "nearest", inline: "nearest" });
  hideTip();
  window.scrollTo(0, 0);
  ui.shown = {};
  live.detailDirty = false;
  userRender();
}

function markOk() { live.lastOk = Date.now(); live.failed = false; updateStatus(); refreshProjectSwitcher(); refreshNavCounts(); }
function markFailed(e, background) {
  if (e.status === 401) { live.stopped = true; showError(e); updateStatus(); return; }
  live.failed = true;
  updateStatus();
  if (!background) showError(e);
}

// Typing or unsaved edits pause background refresh; so does hovering a chart (keeps the tooltip).
function isEditing() {
  const a = document.activeElement;
  return live.detailDirty || !!(a && view().contains(a) && /^(INPUT|TEXTAREA|SELECT)$/.test(a.tagName));
}
const isHoveringChart = () => !!document.querySelector(".hbars:hover, .col-chart:hover");

async function backgroundRefresh() {
  if (live.busy || live.stopped) return;
  live.busy = true;
  live.lastAttempt = Date.now();
  const gen = live.gen;
  const y = window.scrollY;
  const open = [...view().querySelectorAll("details")].map((d) => d.open);
  const paneScroll = [...view().querySelectorAll(".pane-body")].map((p) => p.scrollTop);
  try {
    if (await currentRender({ background: true, gen })) {
      view().querySelectorAll("details").forEach((d, i) => { if (open[i]) d.open = true; });
      view().querySelectorAll(".pane-body").forEach((p, i) => { if (paneScroll[i]) p.scrollTop = paneScroll[i]; });
      window.scrollTo(0, y);
    }
    markOk();
  } catch (e) {
    markFailed(e, true);
  } finally {
    live.busy = false;
  }
}

function ago(t) {
  const sec = Math.max(0, Math.round((Date.now() - t) / 1000));
  if (sec < 5) return "just now";
  if (sec < 60) return `${sec}s ago`;
  return `${Math.round(sec / 60)} min ago`;
}

function updateStatus() {
  const el = document.getElementById("live-status");
  if (!el) return;
  let state = "live", label = live.lastOk ? `Live · updated ${ago(live.lastOk)}` : "Connecting…";
  if (live.stopped) { state = "off"; label = "Disconnected"; }
  else if (live.failed) { state = "error"; label = "Can't reach Caretaker · retrying"; }
  else if (isEditing()) { state = "paused"; label = "Paused while you edit"; }
  el.dataset.state = state;
  el.querySelector(".live-text").textContent = label;
  el.title = label;
}

function manualRefresh() {
  if (live.detailDirty && !confirm("Discard your unsaved changes and refresh?")) return;
  const btn = document.getElementById("refresh-btn");
  btn.classList.add("spinning");
  live.lastSig = {};
  live.detailDirty = false;
  if (document.activeElement && view().contains(document.activeElement)) document.activeElement.blur();
  backgroundRefresh().finally(() => setTimeout(() => btn.classList.remove("spinning"), 300));
}

setInterval(() => {
  updateStatus();
  if (document.hidden || live.stopped || isEditing() || isHoveringChart()) return;
  if (Date.now() - live.lastAttempt >= REFRESH_MS) backgroundRefresh();
}, 1000);
document.addEventListener("visibilitychange", () => { if (!document.hidden && !isEditing()) backgroundRefresh(); });
window.addEventListener("hashchange", route);
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape" && memState.selected && currentRender === renderMemories) {
    const closeBtn = document.querySelector(".detail .pane-head .icon-btn");
    if (closeBtn) closeBtn.click();
  }
});
document.addEventListener("DOMContentLoaded", () => {
  document.getElementById("refresh-btn").addEventListener("click", manualRefresh);
  document.getElementById("project-switcher").addEventListener("change", (e) => setProject(e.target.value));
  refreshProjectSwitcher();
  refreshNavCounts();
  route();
});
