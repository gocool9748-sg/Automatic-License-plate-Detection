// Core: server calls, formatting, shared state, tiny event bus.

export const state = {
  me: null,            // {id, username, display_name, role}
  login: true,
  categories: ["alert", "staff", "bus", "vip"],
  options: { cameras: [], types: [] },
  online: true,
};

const listeners = {};
export function on(ev, fn) { (listeners[ev] ||= new Set()).add(fn); return () => listeners[ev].delete(fn); }
export function emit(ev, data) { (listeners[ev] || []).forEach((fn) => { try { fn(data); } catch (e) { console.error(e); } }); }

export class ApiError extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

let inflight = 0;
function progress(delta) {
  inflight = Math.max(0, inflight + delta);
  const bar = document.getElementById("progress");
  if (!bar) return;
  if (inflight > 0) { bar.classList.add("on"); bar.style.width = "70%"; }
  else { bar.style.width = "100%"; setTimeout(() => { if (!inflight) { bar.classList.remove("on"); bar.style.width = "0"; } }, 250); }
}

/** fetch JSON. quiet = no top progress bar (background polling). */
export async function api(path, { method = "GET", body, quiet = false } = {}) {
  const opts = { method, cache: "no-store", headers: {} };
  if (method !== "GET") opts.headers["X-Requested-With"] = "anpr";
  if (body !== undefined) {
    opts.headers["Content-Type"] = "application/json";
    opts.body = JSON.stringify(body);
  }
  if (!quiet) progress(+1);
  let r;
  try {
    r = await fetch(path, opts);
  } catch (e) {
    setOnline(false);
    throw new ApiError("Cannot reach the dashboard server.", 0);
  } finally {
    if (!quiet) progress(-1);
  }
  setOnline(true);
  if (r.status === 401 && !path.startsWith("/api/login")) {
    location.href = "/login?expired=1";
    throw new ApiError("Please sign in again.", 401);
  }
  let data = null;
  try { data = await r.json(); } catch { /* empty body */ }
  if (!r.ok) throw new ApiError((data && data.error) || `Request failed (${r.status})`, r.status);
  return data;
}

function setOnline(v) {
  if (state.online === v) return;
  state.online = v;
  emit("online", v);
}

// ------------------------------------------------------------------ formatting

export const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
export const fmt = (n) => Number(n || 0).toLocaleString();
export const pct = (a, b) => (b ? Math.round((100 * a) / b) : 0);

export function ymd(d = new Date()) {
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, "0")}-${String(d.getDate()).padStart(2, "0")}`;
}
export const today = () => ymd();
export function addDays(day, n) {
  const [y, m, d] = day.split("-").map(Number);
  return ymd(new Date(y, m - 1, d + n));
}
export function niceDay(day) {
  if (day === today()) return "Today";
  if (day === addDays(today(), -1)) return "Yesterday";
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d).toLocaleDateString(undefined, { weekday: "short", day: "numeric", month: "short", year: "numeric" });
}
export function shortDay(day) {
  const [y, m, d] = day.split("-").map(Number);
  return new Date(y, m - 1, d).toLocaleDateString(undefined, { day: "numeric", month: "short" });
}
export function timeOf(ev) { return (ev.time_local || "").slice(11, 19); }
export function dateTime(epoch) {
  if (!epoch) return "—";
  const d = new Date(epoch * 1000);
  return `${ymd(d)} ${d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
}
export function ago(sec) {
  if (sec == null) return "never";
  if (sec < 5) return "just now";
  if (sec < 60) return `${Math.round(sec)} s ago`;
  if (sec < 3600) return `${Math.round(sec / 60)} min ago`;
  if (sec < 86400) return `${Math.round(sec / 3600)} h ago`;
  return `${Math.round(sec / 86400)} d ago`;
}
export const agoEpoch = (epoch) => (epoch ? ago(Date.now() / 1000 - epoch) : "never");

const ACRONYMS = new Set(["SUV", "LCV", "HCV", "MUV", "EV"]);
export function cap(s) {
  if (!s) return "";
  return ACRONYMS.has(s.toUpperCase()) ? s.toUpperCase() : s[0].toUpperCase() + s.slice(1).toLowerCase();
}
export function initials(name) {
  const parts = String(name || "?").trim().split(/[\s._-]+/).filter(Boolean);
  return ((parts[0] || "?")[0] + (parts[1] ? parts[1][0] : "")).toUpperCase();
}
export function media(path) {
  return path ? "/media/" + path.split("/").map(encodeURIComponent).join("/") : "";
}
export const normPlate = (s) => String(s || "").toUpperCase().replace(/[^A-Z0-9]/g, "");

export const isAdmin = () => state.me && state.me.role === "admin";

export function debounce(fn, ms) {
  let t;
  return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); };
}

// ------------------------------------------------------------------ preferences (per browser)

export const prefs = {
  get(k, dflt) { try { const v = localStorage.getItem("anpr." + k); return v == null ? dflt : JSON.parse(v); } catch { return dflt; } },
  set(k, v) { try { localStorage.setItem("anpr." + k, JSON.stringify(v)); } catch { /* private mode */ } },
};

export function applyTheme(theme) {
  const root = document.documentElement;
  if (theme === "light" || theme === "dark") root.dataset.theme = theme;
  else delete root.dataset.theme;
}

// ------------------------------------------------------------------ hash routing helpers

export function parseHash() {
  const h = location.hash.replace(/^#\/?/, "");
  const [path, qs] = h.split("?");
  return { page: path || "live", params: new URLSearchParams(qs || "") };
}
export function setHashParams(page, params) {
  const qs = params.toString();
  const target = `#/${page}${qs ? "?" + qs : ""}`;
  if (location.hash !== target) history.replaceState(null, "", target);
}
