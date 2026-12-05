// App shell: sign-in check, sidebar, hash router, watchlist alerts, connection state.

import { api, esc, initials, isAdmin, on, parseHash, prefs, state, timeOf } from "./core.js";
import { emptyState, hideTip, icon, imgHtml, plateHtml, toast, toastError, wireImages, busy } from "./ui.js";
import { openVehicle } from "./vehicle.js";
import live from "./pages/live.js";
import log from "./pages/log.js";
import reports from "./pages/reports.js";
import watchlist from "./pages/watchlist.js";
import users from "./pages/users.js";
import audit from "./pages/audit.js";
import account from "./pages/account.js";
import gates from "./pages/gates.js";

const PAGES = { live, log, reports, watchlist, users, audit, account, gates };
const MON = ["all", "monitor"], ACC = ["all", "accounts"];
// [page, label, icon, admins only, only in mode, on which online sites]
const NAV = [
  ["Monitor", [["live", "Live", "live", false, null, MON], ["log", "Vehicle log", "list", false, null, MON],
               ["reports", "Reports", "chart", false, null, MON]]],
  ["Manage", [["watchlist", "Watchlist", "shield", false, null, MON], ["users", "Users", "users", true, null, ACC],
              ["gates", "Gate sync", "refresh", true, "cloud", MON], ["audit", "Audit log", "audit", true, null, ACC]]],
];
const PAGE_SITES = { live: MON, log: MON, reports: MON, watchlist: MON, gates: MON, users: ACC, audit: ACC };
const onThisSite = (sites) => !sites || state.site === "all" || sites.includes(state.site);
const homePage = () => (state.site === "accounts" ? (isAdmin() ? "users" : "account") : "live");

// ------------------------------------------------------------------ alert sound (no audio file needed)

let audioCtx = null;
export function playAlertSound(force = false) {
  if (!force && !prefs.get("sound", true)) return;
  try {
    audioCtx ||= new (window.AudioContext || window.webkitAudioContext)();
    if (audioCtx.state === "suspended") audioCtx.resume();
    const t0 = audioCtx.currentTime;
    [0, 0.22, 0.44].forEach((dt, i) => {
      const o = audioCtx.createOscillator(), g = audioCtx.createGain();
      o.type = "square";
      o.frequency.value = i === 1 ? 660 : 880;
      g.gain.setValueAtTime(0.0001, t0 + dt);
      g.gain.exponentialRampToValueAtTime(0.18, t0 + dt + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, t0 + dt + 0.18);
      o.connect(g).connect(audioCtx.destination);
      o.start(t0 + dt);
      o.stop(t0 + dt + 0.2);
    });
  } catch { /* no audio on this device */ }
}

// ------------------------------------------------------------------ shell

function otherSiteLink() {
  const l = state.links || {};
  if (state.site === "monitor" && isAdmin() && l.accounts)
    return `<div class="nav-label">Other site</div><nav class="nav"><a href="${esc(l.accounts)}" target="_blank" rel="noopener">${icon("users")}<span>Manage users ↗</span></a></nav>`;
  if (state.site === "accounts" && l.monitor)
    return `<div class="nav-label">Other site</div><nav class="nav"><a href="${esc(l.monitor)}" target="_blank" rel="noopener">${icon("live")}<span>Open monitoring ↗</span></a></nav>`;
  return "";
}

function shell() {
  const me = state.me;
  document.getElementById("app").innerHTML = `
    <div class="app" id="shell">
      <aside class="sidebar" id="sidebar" aria-label="Main">
        <div class="side-brand"><span class="logo">${icon(state.site === "accounts" ? "users" : "scan")}</span><div><b>Gate ANPR</b><small>${
          state.site === "accounts" ? "User accounts" : state.site === "monitor" ? "Monitoring" : state.mode === "cloud" ? "Online dashboard" : "Main gate · vehicle log"}</small></div></div>
        ${NAV.map(([group, items]) => {
          const visible = items.filter(([, , , adminOnly, mode, sites]) => (!adminOnly || isAdmin()) && (!mode || mode === state.mode) && onThisSite(sites));
          return visible.length ? `<div class="nav-label">${group}</div><nav class="nav">${visible.map(([id, label, ic]) =>
            `<a href="#/${id}" data-nav="${id}">${icon(ic)}<span>${label}</span>${id === "live" ? '<span class="count" id="nav-alerts" hidden></span>' : ""}</a>`).join("")}</nav>` : "";
        }).join("")}
        ${otherSiteLink()}
        <div class="side-foot">
          <div class="conn" id="conn"><span class="dot good pulse"></span><span>Connected</span></div>
          <div class="side-user">
            <a href="#/account" class="row" style="flex:1;min-width:0;gap:10px;text-decoration:none;flex-wrap:nowrap" title="My account">
              <span class="avatar">${esc(initials(me.display_name || me.username))}</span>
              <span class="who"><b>${esc(me.display_name || me.username)}</b><small>${esc(me.role)}</small></span></a>
            ${state.login ? `<button class="btn btn-ghost btn-icon btn-sm" id="logout" title="Sign out" aria-label="Sign out">${icon("logout")}</button>` : ""}
          </div>
        </div>
      </aside>
      <div class="scrim" id="scrim"></div>
      <div class="main">
        <header class="topbar"><button class="btn btn-ghost btn-icon" id="menu" aria-label="Open menu">${icon("menu")}</button>
          <span class="logo" style="width:28px;height:28px">${icon("scan", "sm")}</span><b id="top-title">Gate ANPR</b></header>
        <div class="banners" id="banners" aria-live="assertive"></div>
        <main class="content" id="page" tabindex="-1"></main>
      </div>
    </div>`;
  const shellEl = document.getElementById("shell");
  document.getElementById("menu").onclick = () => shellEl.classList.add("nav-open");
  document.getElementById("scrim").onclick = () => shellEl.classList.remove("nav-open");
  document.getElementById("sidebar").addEventListener("click", (e) => { if (e.target.closest("a")) shellEl.classList.remove("nav-open"); });
  const lo = document.getElementById("logout");
  if (lo) lo.onclick = () => busy(lo, async () => {
    try { await api("/api/logout", { method: "POST" }); } catch { /* signed out anyway */ }
    location.href = "/login?bye=1";
  });
}

// ------------------------------------------------------------------ router

let current = null;   // { timers, cleanups, keys }

function mount() {
  const { page: id, params } = parseHash();
  hideTip();
  if (PAGES[id] && !onThisSite(PAGE_SITES[id])) {
    history.replaceState(null, "", `#/${homePage()}`);
    return mount();
  }
  const pg = PAGES[id];
  if (current) {
    current.timers.forEach(clearInterval);
    current.cleanups.forEach((fn) => { try { fn(); } catch { /* ignore */ } });
  }
  const root = document.getElementById("page");
  const ctl = { timers: [], cleanups: [], keys: {} };
  current = ctl;
  document.querySelectorAll("[data-nav]").forEach((a) => {
    if (a.dataset.nav === id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  if (!pg) {
    root.innerHTML = `<div class="card">${emptyState("Page not found", "That page does not exist.", "info", `<a class="btn btn-sm" href="#/live">Go to Live</a>`)}</div>`;
    return;
  }
  if (pg.adminOnly && !isAdmin()) {
    root.innerHTML = `<div class="card">${emptyState("Admins only", "Ask an admin if you need access to this page.", "lock", `<a class="btn btn-sm" href="#/live">Go to Live</a>`)}</div>`;
    return;
  }
  document.title = `${pg.title} · Gate ANPR`;
  document.getElementById("top-title").textContent = pg.title;
  const page = {
    params,
    every(ms, fn) { ctl.timers.push(setInterval(() => { if (!document.hidden) fn(); }, ms)); },
    onCleanup(fn) { ctl.cleanups.push(fn); },
    onKey(key, fn) { ctl.keys[key] = fn; },
  };
  root.innerHTML = "";
  root.classList.remove("fade-in"); void root.offsetWidth; root.classList.add("fade-in");
  try { pg.render(root, page); }
  catch (e) { console.error(e); toastError(e); }
  root.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

// ------------------------------------------------------------------ alerts

let knownAlerts = null;
let dismissed = new Set();

function renderAlerts(open) {
  const box = document.getElementById("banners");
  const badge = document.getElementById("nav-alerts");
  badge.hidden = !open.length;
  badge.textContent = open.length;
  const shown = open.filter((a) => !dismissed.has(a.id)).slice(0, 3);
  box.querySelectorAll(".banner.alert").forEach((b) => b.remove());
  shown.forEach((ev) => {
    const div = document.createElement("div");
    div.className = "banner alert";
    div.setAttribute("role", "alert");
    div.innerHTML = `${icon("alert", "lg blink")}
      ${ev.snapshot_path ? imgHtml(ev.snapshot_path, "thumb", "") : ""}
      <div class="grow"><div class="row" style="gap:10px">${plateHtml(ev)}<b>Watchlist alert</b></div>
        <div style="opacity:.9;font-size:13px;margin-top:2px">${esc(ev.watch_label || "On the alert list")} · ${esc(timeOf(ev))} · ${esc(ev.cameras || ev.camera)}${ev.direction ? " · " + esc(ev.direction) : ""}</div></div>
      <button class="btn btn-sm btn-ghost" data-view>View</button>
      <button class="btn btn-sm" data-ack>${icon("check", "sm")}Acknowledge</button>
      <button class="btn btn-ghost btn-icon btn-sm" data-hide aria-label="Hide on this screen" title="Hide on this screen">${icon("x", "sm")}</button>`;
    wireImages(div);
    div.querySelector("[data-view]").onclick = () => openVehicle(ev.id, open.map((a) => a.id));
    div.querySelector("[data-hide]").onclick = () => { dismissed.add(ev.id); renderAlerts(open); };
    const ack = div.querySelector("[data-ack]");
    ack.onclick = () => busy(ack, async () => {
      try { await api(`/api/alerts/${ev.id}/ack`, { method: "POST" }); toast(`Alert for ${ev.eplate} acknowledged.`); pollAlerts(); }
      catch (e) { toastError(e); }
    });
    box.appendChild(div);
  });
}

async function pollAlerts() {
  let d;
  try { d = await api("/api/alerts", { quiet: true }); } catch { return; }
  const ids = new Set(d.open.map((a) => a.id));
  if (knownAlerts) {
    const fresh = d.open.filter((a) => !knownAlerts.has(a.id));
    if (fresh.length) {
      playAlertSound();
      fresh.forEach((a) => toast(`${a.eplate} — ${a.watch_label || "on the alert list"}`, "alert", { title: "Watchlist alert", timeout: 10000 }));
    }
  }
  knownAlerts = ids;
  renderAlerts(d.open);
}

// ------------------------------------------------------------------ connection banner

function connection(online) {
  const box = document.getElementById("banners");
  const conn = document.getElementById("conn");
  let b = box.querySelector(".banner.offline");
  if (online) {
    if (b) { b.remove(); toast("Connection restored.", "success", { timeout: 2500 }); }
    conn.innerHTML = `<span class="dot good pulse"></span><span>Connected</span>`;
    return;
  }
  conn.innerHTML = `<span class="dot bad"></span><span>Disconnected</span>`;
  if (!b) {
    b = document.createElement("div");
    b.className = "banner offline";
    b.setAttribute("role", "status");
    b.innerHTML = `${icon("wifiOff")}<span>Cannot reach the dashboard server. Showing the last data - retrying automatically…</span>`;
    box.prepend(b);
  }
}

// ------------------------------------------------------------------ boot

async function boot() {
  let me;
  try {
    me = await api("/api/me");
  } catch (e) {
    document.querySelector(".splash-inner").innerHTML = `<span class="logo">${icon("scan")}</span>
      <b>Cannot reach the dashboard</b><span class="muted">${esc(e.message)}</span>
      <button class="btn btn-primary">Try again</button>`;
    document.querySelector(".splash-inner button").onclick = () => location.reload();
    return;
  }
  state.me = me.user;
  state.login = me.login;
  state.categories = me.categories;
  state.accounts = me.accounts || null;
  state.mode = me.mode || "local";
  state.site = me.site || "all";
  state.links = me.links || {};
  const monitoring = state.site !== "accounts";
  if (monitoring) {
    try { state.options = await api("/api/options", { quiet: true }); } catch { /* filters fill in later */ }
  }
  shell();
  if (!location.hash) history.replaceState(null, "", `#/${homePage()}`);
  mount();
  window.addEventListener("hashchange", mount);
  on("online", connection);
  if (monitoring) {          // the accounts site has no cameras, vehicles or alerts
    on("alerts-changed", pollAlerts);
    pollAlerts();
    setInterval(() => { if (!document.hidden) pollAlerts(); }, 4000);
    setInterval(() => { if (!document.hidden) api("/api/options", { quiet: true }).then((o) => { state.options = o; }).catch(() => {}); }, 60000);
  }
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select, [contenteditable]") || e.ctrlKey || e.metaKey || e.altKey) return;
    if (document.querySelector("dialog[open]")) return;
    const fn = current && current.keys[e.key];
    if (fn) { e.preventDefault(); fn(); return; }
    if (e.key === "/") { e.preventDefault(); location.hash = "#/log"; setTimeout(() => current?.keys["/"]?.(), 60); }
  });
  // Browsers only allow sound after the first click/key on the page.
  const unlock = () => { try { audioCtx ||= new (window.AudioContext || window.webkitAudioContext)(); audioCtx.resume(); } catch { /* ignore */ } };
  document.addEventListener("pointerdown", unlock, { once: true });
  document.addEventListener("keydown", unlock, { once: true });
  const splash = document.getElementById("splash");
  splash.classList.add("done");
  setTimeout(() => splash.remove(), 400);
}

boot();
