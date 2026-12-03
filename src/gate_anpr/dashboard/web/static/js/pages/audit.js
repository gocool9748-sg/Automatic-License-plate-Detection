// Audit log (admin): who did what, when, from which address.

import { api, dateTime, esc, fmt, setHashParams } from "../core.js";
import { emptyState, errorState, icon, skeletonRows } from "../ui.js";

const LABEL = {
  "login": ["Signed in", "good"], "login.failed": ["Failed sign-in", "bad"], "logout": ["Signed out", ""],
  "plate.correct": ["Corrected plate", "info"], "plate.uncorrect": ["Undid correction", "info"],
  "alert.ack": ["Acknowledged alert", "warn"], "export": ["Exported", ""],
  "watchlist.add": ["Watchlist add", "info"], "watchlist.edit": ["Watchlist edit", "info"], "watchlist.remove": ["Watchlist remove", "warn"],
  "watchlist.import": ["Watchlist import", ""], "user.add": ["User added", "info"], "user.edit": ["User changed", "info"],
  "user.delete": ["User deleted", "bad"], "user.password_reset": ["Password reset", "warn"], "user.import": ["Users imported", ""],
  "account.password": ["Changed own password", ""], "account.logout_others": ["Signed out other devices", ""],
  "accounts.link": ["Linked account site", "info"], "accounts.unlink": ["Unlinked account site", "warn"],
  "accounts.sync": ["Accounts synced", "info"], "accounts.sync_failed": ["Account sync problem", "bad"],
  "sync.refused": ["Wrong sync key", "bad"], "gate.linked": ["Gate linked", "info"], "gate.forget": ["Gate forgotten", ""],
};

export default {
  title: "Audit log",
  adminOnly: true,
  render(root, page) {
    let user = page.params.get("user") || "";
    let action = page.params.get("action") || "";
    let offset = 0;
    const size = 50;
    root.innerHTML = `
      <div class="page-head"><div><h1>Audit log</h1><p>Every sign-in, correction, export and change - newest first.</p></div></div>
      <article class="card">
        <div class="filters">
          <div class="input-wrap search">${icon("user", "sm")}<input class="input" id="au-user" placeholder="User name" value="${esc(user)}"></div>
          <select class="input" id="au-action"><option value="">All actions</option></select>
        </div>
        <div class="table-wrap"><table class="table">
          <thead><tr><th>When</th><th>User</th><th>Action</th><th>Details</th><th>Address</th></tr></thead>
          <tbody id="au-rows">${skeletonRows(8, 5)}</tbody></table></div>
        <div class="pager"><span class="muted" id="au-count"></span>
          <div class="btn-group"><button class="btn btn-sm" id="au-prev">${icon("left", "sm")}Newer</button><button class="btn btn-sm" id="au-next">Older${icon("right", "sm")}</button></div></div>
      </article>`;
    const $ = (s) => root.querySelector(s);
    let actionsFilled = false;

    async function load() {
      const q = new URLSearchParams();
      if (user) q.set("user", user);
      if (action) q.set("action", action);
      setHashParams("audit", q);
      q.set("limit", size);
      q.set("offset", offset);
      let d;
      try { d = await api("/api/audit?" + q); }
      catch (e) {
        $("#au-rows").innerHTML = `<tr><td colspan="5">${errorState(e.message)}</td></tr>`;
        $("#au-rows [data-retry]")?.addEventListener("click", load);
        return;
      }
      if (!actionsFilled) {
        $("#au-action").innerHTML += d.actions.map((a) => `<option value="${esc(a)}" ${a === action ? "selected" : ""}>${esc((LABEL[a] || [a])[0])}</option>`).join("");
        actionsFilled = true;
      }
      $("#au-rows").innerHTML = d.rows.length ? d.rows.map((r) => {
        const [label, cls] = LABEL[r.action] || [r.action, ""];
        return `<tr><td class="tabular muted">${esc(dateTime(r.at))}</td><td><b>${esc(r.user || "system")}</b></td>
          <td><span class="badge ${cls}">${esc(label)}</span></td><td class="wrap">${esc(r.detail)}</td><td class="muted tabular">${esc(r.ip)}</td></tr>`;
      }).join("") : `<tr><td colspan="5">${emptyState("Nothing logged", user || action ? "No entries match these filters." : "", "audit")}</td></tr>`;
      $("#au-count").textContent = d.total ? `Showing ${fmt(offset + 1)}–${fmt(offset + d.rows.length)} of ${fmt(d.total)}` : "";
      $("#au-prev").disabled = offset === 0;
      $("#au-next").disabled = offset + d.rows.length >= d.total;
    }
    let t;
    $("#au-user").oninput = (e) => { clearTimeout(t); t = setTimeout(() => { user = e.target.value.trim(); offset = 0; load(); }, 300); };
    $("#au-action").onchange = (e) => { action = e.target.value; offset = 0; load(); };
    $("#au-prev").onclick = () => { offset = Math.max(0, offset - size); load(); };
    $("#au-next").onclick = () => { offset += size; load(); };
    load();
  },
};
