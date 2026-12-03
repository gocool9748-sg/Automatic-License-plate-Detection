"use strict";
// Gate ANPR dashboard - talks to dashboard.py (/api/...). No libraries.

const REFRESH_MS = 3000;
const PAGE = 25;
const $ = (s) => document.querySelector(s);

const state = {
  day: new URLSearchParams(location.search).get("day") || today(),
  offset: 0,
  seen: new Set(),       // row ids already shown (new ones flash)
  firstLoad: true,
  lastOk: 0,
  types: new Set(),
  cameras: new Set(),
};

// ------------------------------------------------------------------ helpers

function today() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}
function shiftDay(day, n) {
  const [y, m, d] = day.split("-").map(Number);
  const t = new Date(y, m - 1, d + n);
  return `${t.getFullYear()}-${String(t.getMonth() + 1).padStart(2, "0")}-${String(t.getDate()).padStart(2, "0")}`;
}
function esc(v) {
  return String(v ?? "").replace(/[&<>"']/g, (c) =>
    ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function media(path) {
  return path ? "/media/" + path.split("/").map(encodeURIComponent).join("/") : "";
}
function fmt(n) { return Number(n || 0).toLocaleString(); }
function clock(ev) { return (ev.time_local || "").slice(11); }
const ACRONYMS = new Set(["SUV", "LCV", "HCV", "MUV", "EV"]);
function cap(s) {
  if (!s) return "";
  return ACRONYMS.has(s.toUpperCase()) ? s.toUpperCase() : s[0].toUpperCase() + s.slice(1).toLowerCase();
}
function ago(sec) {
  if (sec == null) return "never";
  if (sec < 60) return `${Math.round(sec)} s ago`;
  if (sec < 3600) return `${Math.round(sec / 60)} min ago`;
  if (sec < 86400) return `${Math.round(sec / 3600)} h ago`;
  return `${Math.round(sec / 86400)} days ago`;
}
async function api(path) {
  const r = await fetch(path, { cache: "no-store" });
  if (r.status === 401) {               // session expired or logged out elsewhere
    location.href = "/login";
    throw new Error("login required");
  }
  if (!r.ok) throw new Error(`${path}: ${r.status}`);
  return r.json();
}
function isRead(ev) { return ev.status !== "unread" && !!ev.plate; }

function plateHtml(ev, big = false) {
  if (!isRead(ev)) {
    // Unread vehicles can still carry a low-confidence guess - searchable, never shown as a read.
    const guess = ev.plate ? `<span class="prov-tag" title="Low-confidence guess, not logged as a read">best guess ${esc(ev.plate)}</span>` : "";
    return `<span class="plate unread${big ? " big" : ""}">Not read</span>${guess}`;
  }
  const t = (ev.plate_type || "").toUpperCase();
  const cls = t === "COMMERCIAL" ? " commercial" : t === "EV" ? " ev" : "";
  let html = `<span class="plate${cls}${big ? " big" : ""}">${esc(ev.plate)}</span>`;
  if (ev.known) html += `<span class="known-tag" title="In config/known_plates.txt">BUS</span>`;
  if (ev.status === "provisional") html += `<span class="prov-tag" title="Still being read - may change">reading…</span>`;
  return html;
}
function dirHtml(d) {
  if (d === "entry") return `<span class="dir entry">↓ Entry</span>`;
  if (d === "exit") return `<span class="dir exit">↑ Exit</span>`;
  return `<span class="muted">—</span>`;
}
function confText(ev) {
  return isRead(ev) && ev.confidence != null ? `${Math.round(ev.confidence)}%` : "—";
}

// ------------------------------------------------------------------ filters

function filterParams(extra = {}) {
  const p = new URLSearchParams();
  p.set("day", state.day);
  for (const [k, v] of new FormData($("#filters"))) if (v) p.set(k, v);
  for (const [k, v] of Object.entries(extra)) p.set(k, v);
  return p;
}
function hasFilters() {
  for (const [, v] of new FormData($("#filters"))) if (v) return true;
  return false;
}
function addOptions(select, values, seen, label = (v) => v) {
  for (const v of values) {
    if (!v || seen.has(v)) continue;
    seen.add(v);
    const o = document.createElement("option");
    o.value = v;
    o.textContent = label(v);
    select.appendChild(o);
  }
}

// ------------------------------------------------------------------ cameras

function renderCameras(data) {
  const el = $("#cameras");
  if (!data.cameras.length) {
    el.innerHTML = `<div class="card cam cam-empty">No cameras yet. Turn them on in config/anpr.yaml and start <code>python anpr.py</code>.</div>`;
    return;
  }
  addOptions($('#filters [name="camera"]'), data.cameras.map((c) => c.camera), state.cameras);
  const label = { online: "Online", "no video": "No video", offline: "Offline", stopped: "Stopped" };
  el.innerHTML = data.cameras.map((c) => {
    const cls = c.health.replace(" ", "");
    const running = c.state === "running";
    const dropped = c.frames_received ? (100 * c.frames_dropped / c.frames_received).toFixed(1) + "%" : "—";
    const stats = running ? `
      <div class="cam-stats">
        <div><b>${c.fps ?? "—"}</b>fps</div>
        <div><b>${c.e2e_p50_ms != null ? Math.round(c.e2e_p50_ms) + " ms" : "—"}</b>delay</div>
        <div><b>${dropped}</b>dropped</div>
        <div><b>${fmt(c.reconnects)}</b>reconnects</div>
      </div>` : `<p class="muted" style="margin-top:8px">Last heard from ${ago(c.age)}</p>`;
    return `<div class="card cam">
      <div class="cam-top"><span class="cam-name">${esc(c.camera)}</span>
        <span class="badge ${cls}">${label[c.health] || esc(c.health)}</span></div>
      ${stats}</div>`;
  }).join("");
}

// ------------------------------------------------------------------ KPIs

function renderKpis(s) {
  const pct = s.total ? Math.round(100 * s.read / s.total) : 0;
  const tiles = [
    ["Vehicles", fmt(s.total), s.day === today() ? "today" : s.day],
    ["Plates read", fmt(s.read), s.total ? `${pct}% of vehicles` : ""],
    ["Unread", fmt(s.unread), "plate not readable"],
    ["Entries", fmt(s.entry), ""],
    ["Exits", fmt(s.exit), ""],
    ["Unique plates", fmt(s.unique_plates), s.known ? `${fmt(s.known)} known bus visits` : ""],
  ];
  $("#kpis").innerHTML = tiles.map(([l, v, sub]) =>
    `<div class="card kpi"><div class="label">${l}</div><div class="value">${v}</div><div class="sub">${esc(sub) || "&nbsp;"}</div></div>`
  ).join("");
}

// ------------------------------------------------------------------ hours chart

function niceMax(v) {
  if (v <= 4) return 4;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function topRounded(x, y, w, h, r) {
  r = Math.min(r, h, w / 2);
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}
function renderHours(s) {
  const W = 960, H = 220, L = 36, R = 8, T = 10, B = 24;
  const pw = W - L - R, ph = H - T - B;
  const totals = s.hours.map(([r, u]) => r + u);
  const max = niceMax(Math.max(1, ...totals));
  const y = (v) => T + ph - (v / max) * ph;
  const slot = pw / 24, bw = Math.max(6, slot * 0.62);
  let g = "";
  for (let i = 0; i <= 4; i++) {
    const v = (max / 4) * i, yy = y(v);
    g += `<line class="gridline" x1="${L}" x2="${W - R}" y1="${yy}" y2="${yy}"/>`;
    g += `<text x="${L - 8}" y="${yy + 4}" text-anchor="end">${Number.isInteger(v) ? v : v.toFixed(1)}</text>`;
  }
  let bars = "", hits = "", labels = "";
  s.hours.forEach(([read, unread], h) => {
    const x = L + h * slot + (slot - bw) / 2;
    const total = read + unread;
    if (read) {
      const top = y(read), hgt = T + ph - top;
      bars += unread
        ? `<rect class="bar-read" x="${x}" y="${top}" width="${bw}" height="${hgt}"/>`
        : `<path class="bar-read" d="${topRounded(x, top, bw, hgt, 4)}"/>`;
    }
    if (unread) {
      const top = y(total), hgt = y(read) - top - (read ? 2 : 0);   // 2px gap between segments
      if (hgt > 0) bars += `<path class="bar-unread" d="${topRounded(x, top, bw, hgt, 4)}"/>`;
    }
    hits += `<rect class="hit" data-h="${h}" x="${L + h * slot}" y="${T}" width="${slot}" height="${ph}"/>`;
    if (h % 3 === 0) labels += `<text x="${x + bw / 2}" y="${H - 6}" text-anchor="middle">${String(h).padStart(2, "0")}:00</text>`;
  });
  $("#hours").innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Vehicles per hour on ${esc(s.day)}">
      <g class="axis">${g}${labels}</g>
      <line class="gridline" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}" style="stroke:var(--text-2);stroke-opacity:.4"/>
      ${bars}${hits}</svg>`;
  $("#hours").querySelectorAll(".hit").forEach((el) => {
    const h = Number(el.dataset.h);
    const [read, unread] = s.hours[h];
    const hh = String(h).padStart(2, "0"), nx = String((h + 1) % 24).padStart(2, "0");
    el.addEventListener("mousemove", (e) => showTip(e,
      `<b>${hh}:00 – ${nx}:00</b>
       <div class="r"><span><i class="sw sw-read"></i>Plate read</span><span>${read}</span></div>
       <div class="r"><span><i class="sw sw-unread"></i>Unread</span><span>${unread}</span></div>
       <div class="r" style="margin-top:4px"><span>Total</span><b style="margin:0">${read + unread}</b></div>`));
    el.addEventListener("mouseleave", hideTip);
  });
}
function showTip(e, html) {
  const tip = $("#tip");
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, yy = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (yy + r.height > innerHeight - 8) yy = e.clientY - r.height - 14;
  tip.style.left = x + "px";
  tip.style.top = yy + "px";
}
function hideTip() { $("#tip").hidden = true; }

// ------------------------------------------------------------------ types

function renderTypes(s) {
  addOptions($('#filters [name="type"]'), s.types.map(([t]) => t).filter((t) => t !== "UNKNOWN"),
             state.types, cap);
  if (!s.types.length) {
    $("#types").innerHTML = `<div class="empty">No vehicles on this day</div>`;
    return;
  }
  const max = Math.max(...s.types.map(([, n]) => n));
  $("#types").innerHTML = s.types.map(([t, n]) => `
    <div class="type-row" title="${esc(cap(t))}: ${n} (${Math.round(100 * n / s.total)}%)">
      <span>${esc(cap(t))}</span>
      <div class="type-track"><div class="type-bar" style="width:${(100 * n / max).toFixed(1)}%"></div></div>
      <span class="num">${fmt(n)}</span>
    </div>`).join("");
}

// ------------------------------------------------------------------ latest

function renderLatest(ev) {
  if (!ev) {
    $("#latest").innerHTML = `<div class="empty">No vehicles on this day</div>`;
    return;
  }
  $("#latest").innerHTML = `
    <div class="latest-body">
      <div>${ev.snapshot_path ? `<img class="photo snap" src="${media(ev.snapshot_path)}" alt="Vehicle photo">`
                              : `<div class="photo snap empty">No photo</div>`}</div>
      <div class="latest-info">
        <div>${plateHtml(ev, true)}</div>
        ${ev.crop_path ? `<img class="photo crop" src="${media(ev.crop_path)}" alt="Plate photo">` : ""}
        <dl class="facts">
          <dt>Time</dt><dd>${esc(ev.time_local)}</dd>
          <dt>Direction</dt><dd>${dirHtml(ev.direction)}</dd>
          <dt>Vehicle</dt><dd>${esc(cap(ev.vehicle_type)) || "—"}</dd>
          <dt>Camera</dt><dd>${esc(ev.cameras || ev.camera)}</dd>
          <dt>Confidence</dt><dd>${confText(ev)}</dd>
        </dl>
        <button class="btn" data-open="${ev.id}" style="justify-self:start">Details</button>
      </div>
    </div>`;
}

// ------------------------------------------------------------------ log table

function renderRows(data) {
  const tbody = $("#rows");
  if (!data.rows.length) {
    tbody.innerHTML = `<tr><td colspan="7" class="empty">${hasFilters() ? "No vehicles match these filters" : "No vehicles on this day"}</td></tr>`;
  } else {
    tbody.innerHTML = data.rows.map((ev) => {
      const fresh = !state.firstLoad && !state.seen.has(ev.id);
      return `<tr data-open="${ev.id}" class="${fresh ? "new" : ""}">
        <td class="num">${esc(clock(ev))}</td>
        <td>${plateHtml(ev)}</td>
        <td>${ev.crop_path ? `<img class="thumb" loading="lazy" src="${media(ev.crop_path)}" alt="">` : ""}</td>
        <td>${esc(cap(ev.vehicle_type)) || "—"}</td>
        <td>${dirHtml(ev.direction)}</td>
        <td>${esc(ev.cameras || ev.camera)}</td>
        <td class="num">${confText(ev)}</td>
      </tr>`;
    }).join("");
  }
  data.rows.forEach((ev) => state.seen.add(ev.id));
  const from = data.total ? state.offset + 1 : 0, to = state.offset + data.rows.length;
  $("#count").textContent = `${fmt(from)}–${fmt(to)} of ${fmt(data.total)} vehicles`;
  $("#prev").disabled = state.offset === 0;
  $("#next").disabled = to >= data.total;
  $("#export").href = "/api/export.csv?" + filterParams().toString();
}

// ------------------------------------------------------------------ detail

async function openDetail(id) {
  const dlg = $("#detail");
  $("#detail-body").innerHTML = `<div class="empty">Loading…</div>`;
  if (!dlg.open) dlg.showModal();
  let data;
  try { data = await api(`/api/event/${id}`); }
  catch { $("#detail-body").innerHTML = `<div class="empty">Could not load this vehicle.</div>`; return; }
  const ev = data.event;
  $("#detail-h").textContent = isRead(ev) ? ev.plate : `Vehicle #${ev.id}`;
  const statusText = { final: "Final", provisional: "Still being read", unread: "Plate not read" }[ev.status] || ev.status;
  const hist = data.history.length ? `
    <div><h3 class="card-h" style="margin-bottom:8px">Other sightings of ${esc(ev.plate)} (${data.history.length}${data.history.length === 50 ? "+" : ""})</h3>
    <table class="history"><tbody>${data.history.map((h) => `
      <tr data-open="${h.id}"><td>${esc(h.time_local)}</td><td>${dirHtml(h.direction)}</td>
      <td>${esc(h.cameras || h.camera)}</td><td class="num">${confText(h)}</td></tr>`).join("")}
    </tbody></table></div>` : isRead(ev) ? `<p class="muted">No other visits of this plate.</p>` : "";
  $("#detail-body").innerHTML = `
    <div class="detail-grid">
      <div>${ev.snapshot_path ? `<img class="photo snap" src="${media(ev.snapshot_path)}" alt="Vehicle photo">`
                              : `<div class="photo snap empty">No photo</div>`}</div>
      <div class="latest-info">
        <div>${plateHtml(ev, true)}</div>
        ${ev.crop_path ? `<img class="photo crop" src="${media(ev.crop_path)}" alt="Plate photo">` : ""}
        <dl class="facts">
          <dt>First seen</dt><dd>${esc(ev.time_local)}</dd>
          <dt>Last seen</dt><dd>${ev.last_seen ? new Date(ev.last_seen * 1000).toLocaleTimeString() : "—"}</dd>
          <dt>Direction</dt><dd>${dirHtml(ev.direction)}</dd>
          <dt>Vehicle</dt><dd>${esc(cap(ev.vehicle_type)) || "—"}</dd>
          <dt>Plate type</dt><dd>${esc(cap(ev.plate_type)) || "—"}</dd>
          <dt>Camera</dt><dd>${esc(ev.cameras || ev.camera)}</dd>
          <dt>Status</dt><dd>${esc(statusText)}</dd>
          <dt>Confidence</dt><dd>${confText(ev)}</dd>
          <dt>Readings</dt><dd>${isRead(ev) ? `${ev.support ?? 0} of ${ev.reads ?? 0} agreed` : "—"}</dd>
          ${ev.speed_kmh != null ? `<dt>Speed</dt><dd>${Math.round(ev.speed_kmh)} km/h</dd>` : ""}
          ${ev.video_time ? `<dt>Video time</dt><dd>${esc(ev.video_time)}</dd>` : ""}
          <dt>Record</dt><dd>#${ev.id}${ev.merged ? ` (seen ${ev.merged + 1} times)` : ""}</dd>
        </dl>
      </div>
    </div>${hist}`;
}

// ------------------------------------------------------------------ refresh

async function refresh() {
  const isToday = state.day === today();
  try {
    const [cams, summary, events, latest] = await Promise.all([
      api("/api/cameras"),
      api("/api/summary?day=" + state.day),
      api("/api/events?" + filterParams({ limit: PAGE, offset: state.offset })),
      api(`/api/events?day=${state.day}&limit=1`),
    ]);
    renderCameras(cams);
    renderKpis(summary);
    renderHours(summary);
    renderTypes(summary);
    renderLatest(latest.rows[0]);
    renderRows(events);
    const notice = $("#notice");
    if (!summary.total && summary.last_day && summary.last_day !== state.day) {
      notice.hidden = false;
      notice.innerHTML = `No vehicles on ${esc(state.day)}. The last vehicle was logged on ${esc(summary.last_day)}.
        <button class="btn" id="goto-last">Show ${esc(summary.last_day)}</button>`;
      $("#goto-last").onclick = () => setDay(summary.last_day);
    } else {
      notice.hidden = true;
    }
    state.firstLoad = false;
    state.lastOk = Date.now();
    $("#live-text").innerHTML = isToday
      ? `<span class="live-dot"></span>Live · updates every ${REFRESH_MS / 1000} s`
      : `Showing ${esc(state.day)}`;
  } catch (e) {
    $("#live-text").textContent = "Cannot reach the dashboard server - retrying…";
    console.warn(e);
  }
}

function setDay(day) {
  state.day = day || today();
  state.offset = 0;
  state.firstLoad = true;
  state.seen.clear();
  $("#day").value = state.day;
  const url = new URL(location.href);
  if (state.day === today()) url.searchParams.delete("day"); else url.searchParams.set("day", state.day);
  history.replaceState(null, "", url);
  refresh();
}

// ------------------------------------------------------------------ wiring

document.addEventListener("click", (e) => {
  const t = e.target.closest("[data-open]");
  if (t) openDetail(t.dataset.open);
});
$("#close-detail").onclick = () => $("#detail").close();
$("#detail").addEventListener("click", (e) => { if (e.target === $("#detail")) $("#detail").close(); });
$("#day").addEventListener("change", (e) => setDay(e.target.value));
$("#prev-day").onclick = () => setDay(shiftDay(state.day, -1));
$("#next-day").onclick = () => setDay(shiftDay(state.day, 1));
$("#today").onclick = () => setDay(today());
$("#prev").onclick = () => { state.offset = Math.max(0, state.offset - PAGE); refresh(); };
$("#next").onclick = () => { state.offset += PAGE; refresh(); };
let typing;
$("#filters").addEventListener("input", () => {
  clearTimeout(typing);
  typing = setTimeout(() => { state.offset = 0; refresh(); }, 250);
});
$("#filters").addEventListener("reset", () => setTimeout(() => { state.offset = 0; refresh(); }));
$("#filters").addEventListener("submit", (e) => e.preventDefault());

$("#day").value = state.day;
api("/api/me").then((me) => {
  if (!me.login) return;
  $("#user-name").textContent = me.user;
  $("#user-box").hidden = false;
}).catch(() => {});
refresh();
setInterval(() => {
  if (document.hidden) return;
  if (state.day === today() || Date.now() - state.lastOk > 60000) refresh();
  else api("/api/cameras").then(renderCameras).catch(() => {});
}, REFRESH_MS);
