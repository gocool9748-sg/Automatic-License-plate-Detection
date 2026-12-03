// UI building blocks: icons, plates, badges, toasts, dialogs, skeletons, tooltips.

import { cap, esc, media, state } from "./core.js";

// ------------------------------------------------------------------ icons (24x24 stroke)

const PATHS = {
  live: '<circle cx="12" cy="12" r="2.5"/><path d="M16.24 7.76a6 6 0 0 1 0 8.49M7.76 16.24a6 6 0 0 1 0-8.49M19.07 4.93a10 10 0 0 1 0 14.14M4.93 19.07a10 10 0 0 1 0-14.14"/>',
  list: '<path d="M8 6h13M8 12h13M8 18h13"/><circle cx="3.5" cy="6" r="1"/><circle cx="3.5" cy="12" r="1"/><circle cx="3.5" cy="18" r="1"/>',
  chart: '<path d="M3 3v18h18"/><rect x="7" y="12" width="3" height="6" rx="1"/><rect x="12" y="8" width="3" height="10" rx="1"/><rect x="17" y="5" width="3" height="13" rx="1"/>',
  shield: '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/><path d="m9 12 2 2 4-4"/>',
  users: '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87M16 3.13a4 4 0 0 1 0 7.75"/>',
  audit: '<path d="M9 5H7a2 2 0 0 0-2 2v12a2 2 0 0 0 2 2h10a2 2 0 0 0 2-2V7a2 2 0 0 0-2-2h-2"/><rect x="9" y="3" width="6" height="4" rx="1"/><path d="M9 12h6M9 16h4"/>',
  user: '<circle cx="12" cy="8" r="4"/><path d="M4 21v-1a7 7 0 0 1 14 0v1"/>',
  logout: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><path d="m16 17 5-5-5-5M21 12H9"/>',
  search: '<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><path d="m7 10 5 5 5-5M12 15V3"/>',
  camera: '<path d="M23 7 16 12l7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/>',
  cameraOff: '<path d="M16 16v1a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h2m5.66 0H14a2 2 0 0 1 2 2v3.34l1 1L23 7v10"/><path d="m1 1 22 22"/>',
  refresh: '<path d="M21 12a9 9 0 1 1-2.64-6.36L21 8"/><path d="M21 3v5h-5"/>',
  x: '<path d="M18 6 6 18M6 6l12 12"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  edit: '<path d="M12 20h9"/><path d="M16.5 3.5a2.12 2.12 0 0 1 3 3L7 19l-4 1 1-4Z"/>',
  trash: '<path d="M3 6h18M8 6V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2m3 0v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6"/><path d="M10 11v6M14 11v6"/>',
  plus: '<path d="M12 5v14M5 12h14"/>',
  left: '<path d="m15 18-6-6 6-6"/>',
  right: '<path d="m9 18 6-6-6-6"/>',
  up: '<path d="m18 15-6-6-6 6"/>',
  down: '<path d="m6 9 6 6 6-6"/>',
  menu: '<path d="M4 6h16M4 12h16M4 18h16"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
  moon: '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>',
  monitor: '<rect x="2" y="3" width="20" height="14" rx="2"/><path d="M8 21h8M12 17v4"/>',
  alert: '<path d="M10.29 3.86 1.82 18a2 2 0 0 0 1.71 3h16.94a2 2 0 0 0 1.71-3L13.71 3.86a2 2 0 0 0-3.42 0z"/><path d="M12 9v4M12 17h.01"/>',
  bell: '<path d="M18 8A6 6 0 0 0 6 8c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.73 21a2 2 0 0 1-3.46 0"/>',
  bellOff: '<path d="M13.73 21a2 2 0 0 1-3.46 0M18.63 13A17.89 17.89 0 0 1 18 8M6.26 6.26A5.86 5.86 0 0 0 6 8c0 7-3 9-3 9h14M18 8a6 6 0 0 0-9.33-5M1 1l22 22"/>',
  eye: '<path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"/><circle cx="12" cy="12" r="3"/>',
  eyeOff: '<path d="M17.94 17.94A10.07 10.07 0 0 1 12 20c-7 0-11-8-11-8a18.45 18.45 0 0 1 5.06-5.94M9.9 4.24A9.12 9.12 0 0 1 12 4c7 0 11 8 11 8a18.5 18.5 0 0 1-2.16 3.19m-6.72-1.07a3 3 0 1 1-4.24-4.24"/><path d="m1 1 22 22"/>',
  lock: '<rect x="3" y="11" width="18" height="11" rx="2"/><path d="M7 11V7a5 5 0 0 1 10 0v4"/>',
  entry: '<path d="M12 5v14M19 12l-7 7-7-7"/>',
  exit: '<path d="M12 19V5M5 12l7-7 7 7"/>',
  calendar: '<rect x="3" y="4" width="18" height="18" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
  image: '<rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><path d="m21 15-5-5L5 21"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
  key: '<circle cx="7.5" cy="15.5" r="4.5"/><path d="m21 2-9.6 9.6M15.5 7.5l3 3L22 7l-3-3"/>',
  info: '<circle cx="12" cy="12" r="10"/><path d="M12 16v-4M12 8h.01"/>',
  car: '<path d="M5 17h14M5 17a2 2 0 1 0 4 0M15 17a2 2 0 1 0 4 0M3 17v-5l2.5-5h13L21 12v5"/><path d="M3 12h18"/>',
  scan: '<path d="M3 7V5a2 2 0 0 1 2-2h2M17 3h2a2 2 0 0 1 2 2v2M21 17v2a2 2 0 0 1-2 2h-2M7 21H5a2 2 0 0 1-2-2v-2"/><rect x="7" y="9" width="10" height="6" rx="1"/>',
  hash: '<path d="M4 9h16M4 15h16M10 3 8 21M16 3l-2 18"/>',
  wifiOff: '<path d="m1 1 22 22M16.72 11.06A10.94 10.94 0 0 1 19 12.55M5 12.55a10.94 10.94 0 0 1 5.17-2.39M10.71 5.05A16 16 0 0 1 22.58 9M1.42 9a15.91 15.91 0 0 1 4.7-2.88M8.53 16.11a6 6 0 0 1 6.95 0M12 20h.01"/>',
  undo: '<path d="M3 7v6h6"/><path d="M21 17a9 9 0 0 0-9-9 9 9 0 0 0-6 2.3L3 13"/>',
  filter: '<path d="M22 3H2l8 9.46V19l4 2v-8.54L22 3z"/>',
  zap: '<path d="M13 2 3 14h9l-1 8 10-12h-9l1-8z"/>',
  bus: '<rect x="4" y="3" width="16" height="15" rx="2"/><path d="M4 11h16M8 18v2M16 18v2M8 15h.01M16 15h.01"/>',
  star: '<path d="m12 2 3.09 6.26L22 9.27l-5 4.87 1.18 6.88L12 17.77l-6.18 3.25L7 14.14 2 9.27l6.91-1.01L12 2z"/>',
  briefcase: '<rect x="2" y="7" width="20" height="14" rx="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/>',
  pause: '<rect x="6" y="4" width="4" height="16" rx="1"/><rect x="14" y="4" width="4" height="16" rx="1"/>',
  play: '<path d="m6 3 14 9-14 9V3z"/>',
  volume: '<path d="M11 5 6 9H2v6h4l5 4V5zM15.54 8.46a5 5 0 0 1 0 7.07M19.07 4.93a10 10 0 0 1 0 14.14"/>',
  more: '<circle cx="12" cy="12" r="1"/><circle cx="19" cy="12" r="1"/><circle cx="5" cy="12" r="1"/>',
};

export function icon(name, cls = "") {
  return `<svg class="icon ${cls}" viewBox="0 0 24 24" aria-hidden="true">${PATHS[name] || PATHS.info}</svg>`;
}

// ------------------------------------------------------------------ domain bits

export const CAT = {
  alert: { label: "Alert", icon: "alert", desc: "Raise an alarm when seen" },
  staff: { label: "Staff", icon: "briefcase", desc: "Faculty and staff vehicles" },
  bus: { label: "Bus", icon: "bus", desc: "College buses" },
  vip: { label: "VIP", icon: "star", desc: "Guests and VIPs" },
};

export function catBadge(cat, label = "") {
  if (!cat) return "";
  const c = CAT[cat] || { label: cap(cat), icon: "info" };
  return `<span class="badge cat-${esc(cat)}" title="${esc(label || c.desc)}">${icon(c.icon)}${esc(c.label)}</span>`;
}

export function plateHtml(ev, size = "") {
  const sz = size ? ` ${size}` : "";
  if (!ev.is_read) {
    const guess = ev.plate ? ` <span class="guess" title="Low-confidence guess - not counted as a read">≈ ${esc(ev.plate)}</span>` : "";
    return `<span class="plate-line"><span class="plate unread${sz}">Not read</span>${guess}</span>`;
  }
  const t = (ev.plate_type || "").toUpperCase();
  const cls = t === "COMMERCIAL" ? " commercial" : t === "EV" ? " ev" : "";
  let html = `<span class="plate${cls}${sz}">${esc(ev.eplate)}</span>`;
  if (ev.corrected_by) html += `<span class="badge info" title="Corrected by ${esc(ev.corrected_by)} (camera read: ${esc(ev.plate || "nothing")})">${icon("edit")}Corrected</span>`;
  if (ev.watch_category) html += catBadge(ev.watch_category, ev.watch_label);
  if (ev.status === "provisional" && !ev.corrected_by) html += `<span class="badge" title="Still being read - may change">Reading…</span>`;
  return `<span class="plate-line">${html}</span>`;
}

export function dirHtml(d) {
  if (d === "entry") return `<span class="dir entry">${icon("entry", "sm")}Entry</span>`;
  if (d === "exit") return `<span class="dir exit">${icon("exit", "sm")}Exit</span>`;
  return `<span class="faint">—</span>`;
}

export function confHtml(ev) {
  if (!ev.is_read) return `<span class="faint">—</span>`;
  if (ev.corrected_by) return `<span class="badge info">Manual</span>`;
  const c = Math.round(ev.confidence || 0);
  const cls = c >= 85 ? "" : c >= 65 ? "mid" : "low";
  return `<span class="conf"><span class="tabular">${c}%</span><span class="bar"><i class="${cls}" style="width:${c}%"></i></span></span>`;
}

export function imgHtml(path, cls, alt = "") {
  if (!path) return "";
  return `<img class="${cls} loaded-fade" src="${media(path)}" alt="${esc(alt)}" loading="lazy">`;
}

// CSP blocks inline onload handlers: fade images in from here instead.
export function wireImages(root) {
  root.querySelectorAll("img.loaded-fade:not(.ok)").forEach((img) => {
    if (img.complete && img.naturalWidth) img.classList.add("ok");
    else {
      img.addEventListener("load", () => img.classList.add("ok"), { once: true });
      img.addEventListener("error", () => { img.classList.add("ok"); img.style.visibility = "hidden"; }, { once: true });
    }
  });
}

// ------------------------------------------------------------------ states

export function skeletonRows(n, cols) {
  return Array.from({ length: n }, () => `<tr>${Array.from({ length: cols }, (_, i) =>
    `<td><div class="skel line" style="width:${[70, 90, 60, 50, 80, 40, 55][i % 7]}%"></div></td>`).join("")}</tr>`).join("");
}
export function skeletonBlock(h = 120) { return `<div class="skel" style="height:${h}px"></div>`; }
export function emptyState(title, text = "", ic = "search", action = "") {
  return `<div class="empty-state fade-in"><div class="ill">${icon(ic)}</div><b>${esc(title)}</b>${text ? `<p>${text}</p>` : ""}${action}</div>`;
}
export function errorState(text, retry = true) {
  return `<div class="empty-state error-state fade-in"><div class="ill">${icon("alert")}</div><b>Something went wrong</b><p>${esc(text)}</p>${retry ? `<button class="btn btn-sm" data-retry>${icon("refresh", "sm")}Try again</button>` : ""}</div>`;
}

// ------------------------------------------------------------------ buttons

/** Run an async action with the button showing a spinner; returns its result. */
export async function busy(btn, fn) {
  if (!btn) return fn();
  btn.classList.add("loading");
  btn.disabled = true;
  try { return await fn(); }
  finally { btn.classList.remove("loading"); btn.disabled = false; }
}

// ------------------------------------------------------------------ toasts

export function toast(message, kind = "success", { title = "", timeout = 4000, html = false } = {}) {
  const box = document.getElementById("toasts");
  const el = document.createElement("div");
  const ic = { success: "check", error: "alert", info: "info", alert: "alert" }[kind] || "info";
  el.className = `toast ${kind}`;
  el.setAttribute("role", kind === "error" || kind === "alert" ? "alert" : "status");
  el.innerHTML = `<div class="t-icon">${icon(ic, "sm")}</div>
    <div class="t-body">${title ? `<b>${esc(title)}</b>` : ""}<span>${html ? message : esc(message)}</span></div>
    <button class="btn btn-ghost btn-icon btn-sm" aria-label="Dismiss">${icon("x", "sm")}</button>`;
  const close = () => { el.classList.add("out"); setTimeout(() => el.remove(), 200); };
  el.querySelector("button").onclick = close;
  box.appendChild(el);
  if (timeout) setTimeout(close, timeout);
  return close;
}
export const toastError = (e) => toast(e.message || String(e), "error", { timeout: 6000 });

// ------------------------------------------------------------------ modal dialogs

/** Open a modal. render(body) fills it; returns {el, close, done(promise)}. */
export function modal({ title, subtitle = "", body = "", foot = "", wide = false, onOpen }) {
  const dlg = document.createElement("dialog");
  dlg.className = "modal";
  if (wide) dlg.style.width = "min(720px, calc(100vw - 32px))";
  dlg.innerHTML = `
    <div class="modal-head"><div><h2>${esc(title)}</h2>${subtitle ? `<p>${subtitle}</p>` : ""}</div>
      <button class="btn btn-ghost btn-icon btn-sm" data-close aria-label="Close">${icon("x")}</button></div>
    <div class="modal-body">${body}</div>
    ${foot ? `<div class="modal-foot">${foot}</div>` : ""}`;
  document.body.appendChild(dlg);
  let resolve;
  const done = new Promise((r) => { resolve = r; });
  const close = (value) => { if (dlg.open) dlg.close(); dlg.remove(); resolve(value); };
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(undefined); });
  dlg.addEventListener("click", (e) => {
    if (e.target === dlg) close(undefined);
    if (e.target.closest("[data-close]")) close(undefined);
  });
  dlg.showModal();
  if (onOpen) onOpen(dlg, close);
  return { el: dlg, close, done };
}

export function confirmDialog({ title, message, confirm = "Confirm", danger = false, icon: ic }) {
  const m = modal({
    title: "",
    body: `<div class="row" style="align-items:flex-start;gap:14px;flex-wrap:nowrap">
      <div class="confirm-icon ${danger ? "" : "info"}">${icon(ic || (danger ? "alert" : "info"))}</div>
      <div><h2 style="font-size:17px">${esc(title)}</h2><p class="muted" style="margin-top:4px">${message}</p></div></div>`,
    foot: `<button class="btn" data-close>Cancel</button>
           <button class="btn ${danger ? "btn-danger" : "btn-primary"}" data-ok>${esc(confirm)}</button>`,
  });
  m.el.querySelector(".modal-head h2").remove();
  m.el.querySelector("[data-ok]").onclick = () => m.close(true);
  setTimeout(() => m.el.querySelector("[data-ok]").focus(), 30);
  return m.done.then((v) => v === true);
}

export function lightbox(src, alt = "") {
  const dlg = document.createElement("dialog");
  dlg.className = "lightbox";
  dlg.innerHTML = `<img src="${esc(src)}" alt="${esc(alt)}"><button class="btn btn-icon" aria-label="Close">${icon("x")}</button>`;
  document.body.appendChild(dlg);
  const close = () => { dlg.close(); dlg.remove(); };
  dlg.addEventListener("click", close);
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  dlg.showModal();
}

// ------------------------------------------------------------------ tooltip

export function showTip(e, html) {
  const tip = document.getElementById("tip");
  tip.innerHTML = html;
  tip.hidden = false;
  const r = tip.getBoundingClientRect();
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + r.width > innerWidth - 8) x = e.clientX - r.width - 14;
  if (y + r.height > innerHeight - 8) y = e.clientY - r.height - 14;
  tip.style.left = `${Math.max(8, x)}px`;
  tip.style.top = `${Math.max(8, y)}px`;
}
export function hideTip() { document.getElementById("tip").hidden = true; }

// ------------------------------------------------------------------ password strength

export function strength(pw) {
  if (!pw) return 0;
  let s = 0;
  if (pw.length >= 8) s++;
  if (pw.length >= 12) s++;
  if (/[a-z]/.test(pw) && /[A-Z]/.test(pw)) s++;
  if (/\d/.test(pw) && /[^A-Za-z0-9]/.test(pw)) s++;
  return Math.max(1, Math.min(4, s));
}
export const strengthText = ["", "Weak", "Fair", "Good", "Strong"];

export function genPassword() {
  const chars = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnpqrstuvwxyz23456789";
  const a = new Uint32Array(14);
  crypto.getRandomValues(a);
  let s = "";
  a.forEach((v, i) => { s += chars[v % chars.length]; if (i === 4 || i === 9) s += "-"; });
  return s;
}

export function wirePasswordField(root) {
  root.querySelectorAll("[data-pw-toggle]").forEach((b) => {
    b.onclick = () => {
      const input = b.parentElement.querySelector("input");
      const show = input.type === "password";
      input.type = show ? "text" : "password";
      b.innerHTML = icon(show ? "eyeOff" : "eye", "sm");
      b.setAttribute("aria-label", show ? "Hide password" : "Show password");
    };
  });
  root.querySelectorAll("[data-strength-for]").forEach((meter) => {
    const input = root.querySelector(`[name="${meter.dataset.strengthFor}"]`);
    const label = meter.nextElementSibling;
    const upd = () => {
      const s = input.value ? strength(input.value) : 0;
      meter.dataset.score = s;
      if (label) label.textContent = s ? `${strengthText[s]} password` : "At least 8 characters";
    };
    input.addEventListener("input", upd);
    upd();
  });
}

export function pwField(name, label, { autocomplete = "new-password", meter = false, value = "" } = {}) {
  return `<div class="field"><label for="f-${name}">${esc(label)}</label>
    <div class="input-wrap">${icon("lock", "sm")}
      <input class="input" id="f-${name}" name="${name}" type="password" autocomplete="${autocomplete}" value="${esc(value)}" required>
      <button type="button" class="btn btn-ghost btn-icon btn-sm input-action" data-pw-toggle aria-label="Show password">${icon("eye", "sm")}</button>
    </div>
    ${meter ? `<div class="strength" data-strength-for="${name}"><i></i><i></i><i></i><i></i></div><span class="hint"></span>` : ""}
  </div>`;
}

/** Read a form's fields into an object. */
export function formData(form) {
  const o = {};
  for (const el of form.elements) {
    if (!el.name) continue;
    o[el.name] = el.type === "checkbox" ? el.checked : el.value;
  }
  return o;
}

export function roleBadge(role) {
  return role === "admin" ? `<span class="badge info">${icon("shield")}Admin</span>` : `<span class="badge">${icon("user")}Operator</span>`;
}

export function camLabel(ev) { return esc(ev.cameras || ev.camera || ""); }

export { state };
