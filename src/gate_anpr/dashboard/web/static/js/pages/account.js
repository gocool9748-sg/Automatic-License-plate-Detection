// My account: password, appearance, alert sound, signed-in devices.

import { agoEpoch, api, applyTheme, esc, initials, prefs, state } from "../core.js";
import { busy, formData, icon, pwField, roleBadge, skeletonBlock, toast, toastError, wirePasswordField } from "../ui.js";
import { playAlertSound } from "../app.js";

function device(ua) {
  if (!ua) return "Unknown device";
  const browser = /Edg\//.test(ua) ? "Edge" : /Chrome\//.test(ua) ? "Chrome" : /Firefox\//.test(ua) ? "Firefox" : /Safari\//.test(ua) ? "Safari" : "Browser";
  const os = /Windows/.test(ua) ? "Windows" : /Android/.test(ua) ? "Android" : /iPhone|iPad/.test(ua) ? "iOS" : /Mac OS/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : "";
  return `${browser}${os ? " on " + os : ""}`;
}

export default {
  title: "My account",
  render(root) {
    const me = state.me;
    const theme = prefs.get("theme", "system");
    root.innerHTML = `
      <div class="page-head"><div><h1>My account</h1><p>Your password and how the dashboard looks on this computer.</p></div></div>
      <div class="grid-2">
        <div class="grid">
          <article class="card card-pad"><div class="row" style="flex-wrap:nowrap;gap:14px">
            <span class="avatar" style="width:52px;height:52px;font-size:18px">${esc(initials(me.display_name || me.username))}</span>
            <div><h2 style="font-size:18px">${esc(me.display_name || me.username)}</h2>
              <div class="row" style="margin-top:4px;gap:8px"><span class="muted">${esc(me.username)}</span>${roleBadge(me.role)}</div></div></div></article>
          <article class="card"><div class="card-head"><h2>${icon("key", "sm")}Change password</h2></div>
            <div class="card-body">${state.accounts && state.accounts.managed_by ? `<p class="muted" style="margin-bottom:12px">Your password is managed on the account site.
              A change there works here within a minute.</p><a class="btn btn-primary" href="${esc(state.accounts.managed_by)}/#/account" target="_blank" rel="noopener">${icon("key", "sm")}Change it on the account site</a>`
              : state.login ? `<form class="form-grid" id="ac-pw" autocomplete="on">
              <input type="text" name="username" value="${esc(me.username)}" autocomplete="username" hidden>
              ${pwField("current", "Current password", { autocomplete: "current-password" })}
              ${pwField("new", "New password", { meter: true })}
              ${pwField("confirm", "New password again")}
              <div class="form-error" hidden></div>
              <button class="btn btn-primary" type="submit" style="justify-self:start">${icon("check", "sm")}Change password</button>
              <p class="hint">Other devices you are signed in on will be signed out.</p>
            </form>` : `<p class="muted">Sign-in is turned off (--no-login).</p>`}</div></article>
        </div>
        <div class="grid">
          <article class="card"><div class="card-head"><h2>${icon("monitor", "sm")}Preferences</h2><span class="sub">saved in this browser</span></div>
            <div class="card-body">
              <div class="settings-row"><div><h3>Theme</h3><p>Light, dark, or follow Windows.</p></div>
                <div class="segmented" id="ac-theme">
                  <button data-t="system" aria-pressed="${theme === "system"}">${icon("monitor", "sm")}System</button>
                  <button data-t="light" aria-pressed="${theme === "light"}">${icon("sun", "sm")}Light</button>
                  <button data-t="dark" aria-pressed="${theme === "dark"}">${icon("moon", "sm")}Dark</button></div></div>
              <div class="settings-row"><div><h3>Alert sound</h3><p>Beep when a watchlist alert plate is seen.</p></div>
                <div class="row"><button class="btn btn-sm btn-ghost" id="ac-test">${icon("volume", "sm")}Test</button>
                <label class="switch"><input type="checkbox" id="ac-sound" ${prefs.get("sound", true) ? "checked" : ""}><span class="sr-only">Alert sound</span></label></div></div>
            </div></article>
          <article class="card"><div class="card-head"><h2>${icon("monitor", "sm")}Signed in on</h2>
            <button class="btn btn-sm" id="ac-others">${icon("logout", "sm")}Sign out other devices</button></div>
            <div class="card-body" id="ac-sessions">${skeletonBlock(90)}</div></article>
        </div>
      </div>`;
    const $ = (s) => root.querySelector(s);

    const form = $("#ac-pw");
    if (form) {
      wirePasswordField(form);
      form.onsubmit = (e) => {
        e.preventDefault();
        const d = formData(form);
        const err = form.querySelector(".form-error");
        const fail = (msg) => { err.hidden = false; err.textContent = msg; err.classList.remove("shake"); void err.offsetWidth; err.classList.add("shake"); };
        if (d.new !== d.confirm) return fail("The two new passwords are different.");
        busy(form.querySelector("[type=submit]"), async () => {
          try {
            await api("/api/account/password", { method: "POST", body: { current: d.current, new: d.new } });
            err.hidden = true;
            form.reset();
            form.querySelector("[data-strength-for]").dataset.score = 0;
            toast("Your password was changed.", "success", { title: "Password changed" });
            loadSessions();
          } catch (e2) { fail(e2.message); }
        });
      };
    }

    $("#ac-theme").querySelectorAll("[data-t]").forEach((b) => {
      b.onclick = () => {
        prefs.set("theme", b.dataset.t);
        applyTheme(b.dataset.t);
        $("#ac-theme").querySelectorAll("[data-t]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      };
    });
    $("#ac-sound").onchange = (e) => { prefs.set("sound", e.target.checked); toast(e.target.checked ? "Alert sound on." : "Alert sound off.", "info"); };
    $("#ac-test").onclick = () => playAlertSound(true);

    async function loadSessions() {
      try {
        const { rows } = await api("/api/account/sessions");
        $("#ac-sessions").innerHTML = rows.length ? `<div class="stack" style="gap:0">${rows.map((s) => `
          <div class="settings-row"><div><h3>${esc(device(s.user_agent))} ${s.current ? '<span class="badge good">This device</span>' : ""}</h3>
            <p>${esc(s.ip)} · active ${esc(agoEpoch(s.last_seen))} · signed in ${esc(agoEpoch(s.created_at))}</p></div></div>`).join("")}</div>`
          : `<p class="muted">No sessions.</p>`;
        $("#ac-others").disabled = rows.filter((s) => !s.current).length === 0;
      } catch (e) { $("#ac-sessions").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
    }
    $("#ac-others").onclick = () => busy($("#ac-others"), async () => {
      try { const r = await api("/api/account/logout-others", { method: "POST" }); toast(`Signed out ${r.ended} other device${r.ended === 1 ? "" : "s"}.`); loadSessions(); }
      catch (e) { toastError(e); }
    });
    loadSessions();
  },
};
