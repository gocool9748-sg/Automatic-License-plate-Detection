// Account site shell: sidebar, router. Reuses the gate dashboard's styles,
// helpers and its Users + Audit log pages (same API shapes on both servers).

import { api, esc, initials, isAdmin, on, parseHash, state } from "/static/js/core.js";
import { busy, emptyState, hideTip, icon, toast, toastError } from "/static/js/ui.js";
import users from "/static/js/pages/users.js";
import audit from "/static/js/pages/audit.js";
import gates from "./gates.js";
import account from "./account.js";

const PAGES = { users, gates, audit, account };
const NAV = [
  ["users", "Users", "users", true],
  ["gates", "Gate sync", "refresh", true],
  ["audit", "Audit log", "audit", true],
  ["account", "My account", "user", false],
];

function shell() {
  const me = state.me;
  document.getElementById("app").innerHTML = `
    <div class="app" id="shell">
      <aside class="sidebar" id="sidebar" aria-label="Main">
        <div class="side-brand"><span class="logo">${icon("users")}</span><div><b>Gate ANPR</b><small>Accounts</small></div></div>
        <div class="nav-label">Manage</div>
        <nav class="nav">${NAV.filter(([, , , adminOnly]) => !adminOnly || isAdmin()).map(([id, label, ic]) =>
          `<a href="#/${id}" data-nav="${id}">${icon(ic)}<span>${label}</span></a>`).join("")}</nav>
        <div class="side-foot">
          <div class="conn" id="conn"><span class="dot good pulse"></span><span>Connected</span></div>
          <div class="side-user">
            <a href="#/account" class="row" style="flex:1;min-width:0;gap:10px;text-decoration:none;flex-wrap:nowrap" title="My account">
              <span class="avatar">${esc(initials(me.display_name || me.username))}</span>
              <span class="who"><b>${esc(me.display_name || me.username)}</b><small>${esc(me.role)}</small></span></a>
            <button class="btn btn-ghost btn-icon btn-sm" id="logout" title="Sign out" aria-label="Sign out">${icon("logout")}</button>
          </div>
        </div>
      </aside>
      <div class="scrim" id="scrim"></div>
      <div class="main">
        <header class="topbar"><button class="btn btn-ghost btn-icon" id="menu" aria-label="Open menu">${icon("menu")}</button>
          <span class="logo" style="width:28px;height:28px">${icon("users", "sm")}</span><b id="top-title">Accounts</b></header>
        <div class="banners" id="banners"></div>
        <main class="content" id="page" tabindex="-1"></main>
      </div>
    </div>`;
  const shellEl = document.getElementById("shell");
  document.getElementById("menu").onclick = () => shellEl.classList.add("nav-open");
  document.getElementById("scrim").onclick = () => shellEl.classList.remove("nav-open");
  document.getElementById("sidebar").addEventListener("click", (e) => { if (e.target.closest("a")) shellEl.classList.remove("nav-open"); });
  const lo = document.getElementById("logout");
  lo.onclick = () => busy(lo, async () => {
    try { await api("/api/logout", { method: "POST" }); } catch { /* signed out anyway */ }
    location.href = "/login?bye=1";
  });
}

let current = null;
function mount() {
  hideTip();
  let { page: id, params } = parseHash();
  if (!PAGES[id] || (!isAdmin() && id !== "account")) {
    if (!isAdmin() && id !== "account") { history.replaceState(null, "", "#/account"); id = "account"; }
  }
  const pg = PAGES[id];
  if (current) { current.timers.forEach(clearInterval); current.cleanups.forEach((f) => { try { f(); } catch { /* ignore */ } }); }
  const ctl = { timers: [], cleanups: [], keys: {} };
  current = ctl;
  document.querySelectorAll("[data-nav]").forEach((a) => {
    if (a.dataset.nav === id) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current");
  });
  const root = document.getElementById("page");
  if (!pg) { root.innerHTML = `<div class="card">${emptyState("Page not found", "", "info", `<a class="btn btn-sm" href="#/users">Go to Users</a>`)}</div>`; return; }
  document.title = `${pg.title} · Gate ANPR Accounts`;
  document.getElementById("top-title").textContent = pg.title;
  root.innerHTML = "";
  root.classList.remove("fade-in"); void root.offsetWidth; root.classList.add("fade-in");
  try {
    pg.render(root, {
      params,
      every(ms, fn) { ctl.timers.push(setInterval(() => { if (!document.hidden) fn(); }, ms)); },
      onCleanup(fn) { ctl.cleanups.push(fn); },
      onKey(key, fn) { ctl.keys[key] = fn; },
    });
  } catch (e) { console.error(e); toastError(e); }
  root.focus({ preventScroll: true });
  window.scrollTo(0, 0);
}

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
    b.innerHTML = `${icon("wifiOff")}<span>Cannot reach the account site - retrying…</span>`;
    box.prepend(b);
  }
}

async function boot() {
  let me;
  try { me = await api("/api/me"); }
  catch (e) {
    document.querySelector(".splash-inner").innerHTML = `<span class="logo">${icon("users")}</span><b>Cannot reach the account site</b>
      <span class="muted">${esc(e.message)}</span><button class="btn btn-primary" id="retry">Try again</button>`;
    document.getElementById("retry").onclick = () => location.reload();
    return;
  }
  state.me = me.user;
  state.login = true;
  shell();
  if (!location.hash) history.replaceState(null, "", isAdmin() ? "#/users" : "#/account");
  mount();
  window.addEventListener("hashchange", mount);
  on("online", connection);
  document.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select") || e.ctrlKey || e.metaKey || e.altKey || document.querySelector("dialog[open]")) return;
    const fn = current && current.keys[e.key];
    if (fn) { e.preventDefault(); fn(); }
  });
  const splash = document.getElementById("splash");
  splash.classList.add("done");
  setTimeout(() => splash.remove(), 400);
}

boot();
