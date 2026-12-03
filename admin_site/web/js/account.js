// My account on the account site: password, theme, signed-in devices.

import { agoEpoch, api, applyTheme, esc, initials, prefs, state } from "/static/js/core.js";
import { busy, formData, icon, pwField, roleBadge, skeletonBlock, toast, toastError, wirePasswordField } from "/static/js/ui.js";

function device(ua) {
  if (!ua) return "Unknown device";
  const b = /Edg\//.test(ua) ? "Edge" : /Chrome\//.test(ua) ? "Chrome" : /Firefox\//.test(ua) ? "Firefox" : /Safari\//.test(ua) ? "Safari" : "Browser";
  const os = /Windows/.test(ua) ? "Windows" : /Android/.test(ua) ? "Android" : /iPhone|iPad/.test(ua) ? "iOS" : /Mac OS/.test(ua) ? "macOS" : /Linux/.test(ua) ? "Linux" : "";
  return `${b}${os ? " on " + os : ""}`;
}

export default {
  title: "My account",
  render(root) {
    const me = state.me;
    const theme = prefs.get("theme", "system");
    root.innerHTML = `
      <div class="page-head"><div><h1>My account</h1><p>Your password is the same at the gate: a change here reaches the gate within a minute.</p></div></div>
      <div class="grid-2">
        <div class="grid">
          <article class="card card-pad"><div class="row" style="flex-wrap:nowrap;gap:14px">
            <span class="avatar" style="width:52px;height:52px;font-size:18px">${esc(initials(me.display_name || me.username))}</span>
            <div><h2 style="font-size:18px">${esc(me.display_name || me.username)}</h2>
              <div class="row" style="margin-top:4px;gap:8px"><span class="muted">${esc(me.username)}</span>${roleBadge(me.role)}</div></div></div></article>
          <article class="card"><div class="card-head"><h2>${icon("key", "sm")}Change password</h2></div>
            <div class="card-body"><form class="form-grid" id="ac-pw">
              <input type="text" name="username" value="${esc(me.username)}" autocomplete="username" hidden>
              ${pwField("current", "Current password", { autocomplete: "current-password" })}
              ${pwField("new", "New password", { meter: true })}
              ${pwField("confirm", "New password again")}
              <div class="form-error" hidden></div>
              <button class="btn btn-primary" type="submit" style="justify-self:start">${icon("check", "sm")}Change password</button>
            </form></div></article>
        </div>
        <div class="grid">
          <article class="card"><div class="card-head"><h2>${icon("monitor", "sm")}Theme</h2><span class="sub">saved in this browser</span></div>
            <div class="card-body"><div class="segmented" id="ac-theme">
              <button data-t="system" aria-pressed="${theme === "system"}">${icon("monitor", "sm")}System</button>
              <button data-t="light" aria-pressed="${theme === "light"}">${icon("sun", "sm")}Light</button>
              <button data-t="dark" aria-pressed="${theme === "dark"}">${icon("moon", "sm")}Dark</button></div></div></article>
          <article class="card"><div class="card-head"><h2>${icon("monitor", "sm")}Signed in on</h2>
            <button class="btn btn-sm" id="ac-others">${icon("logout", "sm")}Sign out other devices</button></div>
            <div class="card-body" id="ac-sessions">${skeletonBlock(80)}</div></article>
        </div>
      </div>`;
    const $ = (s) => root.querySelector(s);
    const form = $("#ac-pw");
    wirePasswordField(form);
    form.onsubmit = (e) => {
      e.preventDefault();
      const d = formData(form);
      const err = form.querySelector(".form-error");
      const fail = (m) => { err.hidden = false; err.textContent = m; err.classList.remove("shake"); void err.offsetWidth; err.classList.add("shake"); };
      if (d.new !== d.confirm) return fail("The two new passwords are different.");
      busy(form.querySelector("[type=submit]"), async () => {
        try {
          await api("/api/account/password", { method: "POST", body: { current: d.current, new: d.new } });
          err.hidden = true;
          form.reset();
          form.querySelector("[data-strength-for]").dataset.score = 0;
          toast("Password changed. Use it at the gate from the next sync (within a minute).", "success", { title: "Password changed" });
          loadSessions();
        } catch (e2) { fail(e2.message); }
      });
    };
    $("#ac-theme").querySelectorAll("[data-t]").forEach((b) => {
      b.onclick = () => {
        prefs.set("theme", b.dataset.t);
        applyTheme(b.dataset.t);
        $("#ac-theme").querySelectorAll("[data-t]").forEach((x) => x.setAttribute("aria-pressed", String(x === b)));
      };
    });
    async function loadSessions() {
      try {
        const { rows } = await api("/api/account/sessions");
        $("#ac-sessions").innerHTML = rows.map((s) => `
          <div class="settings-row"><div><h3>${esc(device(s.user_agent))} ${s.current ? '<span class="badge good">This device</span>' : ""}</h3>
            <p>${esc(s.ip)} · active ${esc(agoEpoch(s.last_seen))}</p></div></div>`).join("") || `<p class="muted">No sessions.</p>`;
        $("#ac-others").disabled = !rows.some((s) => !s.current);
      } catch (e) { $("#ac-sessions").innerHTML = `<p class="muted">${esc(e.message)}</p>`; }
    }
    $("#ac-others").onclick = () => busy($("#ac-others"), async () => {
      try { const r = await api("/api/account/logout-others", { method: "POST" }); toast(`Signed out ${r.ended} other device${r.ended === 1 ? "" : "s"}.`); loadSessions(); }
      catch (e) { toastError(e); }
    });
    loadSessions();
  },
};
