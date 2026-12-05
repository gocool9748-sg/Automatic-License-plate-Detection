// Sign-in page: JSON login, inline errors, lockout countdown, Caps Lock hint.

import { icon } from "./ui.js";

const form = document.getElementById("login-form");
const msg = document.getElementById("login-msg");
const btn = document.getElementById("login-btn");
const pw = document.getElementById("password");
const toggle = document.getElementById("pw-toggle");
const caps = document.getElementById("caps");

function show(kind, text) {
  msg.hidden = false;
  msg.className = kind === "error" ? "form-error" : kind === "warn" ? "form-note warn" : "form-note";
  msg.innerHTML = `${icon(kind === "error" ? "alert" : "info", "sm")}<span></span>`;
  msg.querySelector("span").textContent = text;
  if (kind === "error") { msg.classList.remove("shake"); void msg.offsetWidth; msg.classList.add("shake"); }
}

const qs = new URLSearchParams(location.search);
if (qs.has("expired")) show("warn", "Your session ended. Please sign in again.");
else if (qs.has("bye")) show("info", "You have been signed out.");

toggle.innerHTML = icon("eye", "sm");
toggle.onclick = () => {
  const showPw = pw.type === "password";
  pw.type = showPw ? "text" : "password";
  toggle.innerHTML = icon(showPw ? "eyeOff" : "eye", "sm");
  toggle.setAttribute("aria-label", showPw ? "Hide password" : "Show password");
  pw.focus();
};
const capsCheck = (e) => { if (e.getModifierState) caps.hidden = !e.getModifierState("CapsLock"); };
pw.addEventListener("keydown", capsCheck);
pw.addEventListener("keyup", capsCheck);
pw.addEventListener("blur", () => { caps.hidden = true; });

let lockTimer = null;
function lockout(text) {
  const m = /(\d+) min/.exec(text);
  let left = (m ? Number(m[1]) : 5) * 60;
  btn.disabled = true;
  clearInterval(lockTimer);
  const tick = () => {
    btn.textContent = `Try again in ${Math.floor(left / 60)}:${String(left % 60).padStart(2, "0")}`;
    if (left-- <= 0) { clearInterval(lockTimer); btn.disabled = false; btn.textContent = "Sign in"; }
  };
  tick();
  lockTimer = setInterval(tick, 1000);
}

form.addEventListener("submit", async (e) => {
  e.preventDefault();
  const username = form.username.value.trim();
  const password = pw.value;
  form.username.classList.toggle("invalid", !username);
  pw.classList.toggle("invalid", !password);
  if (!username || !password) { show("error", "Enter your user name and password."); (username ? pw : form.username).focus(); return; }
  btn.classList.add("loading");
  btn.disabled = true;
  try {
    const r = await fetch("/api/login", {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Requested-With": "anpr" },
      body: JSON.stringify({ username, password }),
    });
    const data = await r.json().catch(() => ({}));
    if (r.ok) {
      btn.classList.remove("loading");
      btn.innerHTML = `${icon("check", "sm")} Signed in`;
      location.replace("/" + (location.hash || ""));
      return;
    }
    btn.classList.remove("loading");
    btn.disabled = false;
    show("error", data.error || "Sign-in failed.");
    if (r.status === 429) lockout(data.error || "");
    pw.value = "";
    pw.focus();
  } catch {
    btn.classList.remove("loading");
    btn.disabled = false;
    show("error", "Cannot reach the dashboard server. Check the network and try again.");
  }
});

// Online: say which of the two sites this is (the gate PC's own dashboard has no /api/site).
fetch("/api/site", { cache: "no-store" }).then((r) => (r.ok ? r.json() : null)).then((s) => {
  if (!s || s.site === "all") return;
  const accounts = s.site === "accounts";
  const name = accounts ? "Gate ANPR Accounts" : "Gate ANPR Monitoring";
  document.title = `Sign in · ${name}`;
  document.querySelectorAll(".login-hero .brand b, .mobile-brand b").forEach((b) => { b.textContent = name; });
  const lead = document.querySelector(".login-card .lead");
  if (lead) lead.textContent = accounts ? "Admins: manage who can use the gate dashboard." : "Use the account your admin gave you.";
  const h1 = document.querySelector(".hero-copy h1");
  if (h1 && accounts) h1.textContent = "Manage who can watch the main gate.";
  const p = document.querySelector(".hero-copy p");
  if (p && accounts) p.textContent = "Add guards and staff, reset passwords and see every sign-in. New users can sign in to the monitoring site right away.";
}).catch(() => {});
