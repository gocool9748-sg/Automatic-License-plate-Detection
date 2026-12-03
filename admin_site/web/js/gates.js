// Gate sync: which gate dashboards pull the accounts, and how to link one.

import { agoEpoch, api, esc, fmt } from "/static/js/core.js";
import { confirmDialog, emptyState, errorState, icon, skeletonBlock, toast, toastError } from "/static/js/ui.js";

const FRESH = 180;     // a gate that synced within 3 minutes is "in sync"

export default {
  title: "Gate sync",
  render(root, page) {
    root.innerHTML = `
      <div class="page-head"><div><h1>Gate sync</h1>
        <p>Gate dashboards fetch these accounts every minute and keep a copy, so sign-in at the gate works even when this site is down.</p></div></div>
      <section class="kpis" id="gs-kpis">${skeletonBlock(96)}${skeletonBlock(96)}${skeletonBlock(96)}</section>
      <article class="card"><div class="card-head"><h2>${icon("monitor", "sm")}Gate computers</h2><span class="sub">refreshes every 10 s</span></div>
        <div class="table-wrap" style="margin-top:12px"><table class="table">
          <thead><tr><th>Gate</th><th>Status</th><th>Last sync</th><th class="num">Accounts</th><th>Address</th><th>Version</th><th></th></tr></thead>
          <tbody id="gs-rows"><tr><td colspan="7">${skeletonBlock(60)}</td></tr></tbody></table></div></article>
      <article class="card"><div class="card-head"><h2>${icon("key", "sm")}Link a gate computer</h2></div>
        <div class="card-body stack" style="gap:12px">
          <p>On the gate (lab) computer, in the project folder, run:</p>
          <div class="panel" style="font-family:var(--mono);font-size:13px;overflow-x:auto;white-space:nowrap">python dashboard.py --link-account-server ${esc(location.origin)}</div>
          <p>It asks for the <b>sync key</b>: copy <code>SYNC_KEY</code> from Render → this web service → <b>Environment</b>.
            It shows the accounts it found and asks before replacing the gate's own accounts. Then restart the dashboard.</p>
          <div class="form-note warn">${icon("alert", "sm")}<span>Keep the sync key secret: with it anyone can download the account list (user names and password hashes).
            To change it, edit SYNC_KEY on Render and link the gate again.</span></div>
        </div></article>`;
    const $ = (s) => root.querySelector(s);

    async function load() {
      let d;
      try { d = await api("/api/gates", { quiet: true }); }
      catch (e) { $("#gs-rows").innerHTML = `<tr><td colspan="7">${errorState(e.message)}</td></tr>`; $("#gs-rows [data-retry]")?.addEventListener("click", load); return; }
      const now = Date.now() / 1000;
      const inSync = d.gates.filter((g) => now - g.last_seen < FRESH).length;
      $("#gs-kpis").innerHTML = `
        <div class="card kpi"><div class="k-label">${icon("users")}Accounts</div><div class="k-value">${fmt(d.users)}</div><div class="k-sub">revision ${fmt(d.revision)}</div></div>
        <div class="card kpi"><div class="k-label">${icon("monitor")}Gates in sync</div><div class="k-value">${inSync} / ${d.gates.length}</div>
          <div class="k-sub">${d.gates.length ? "synced in the last 3 minutes" : "no gate linked yet"}</div></div>
        <div class="card kpi ${d.sync_key_set ? "" : "alerting"}"><div class="k-label">${icon("key")}Sync key</div>
          <div class="k-value" style="font-size:22px">${d.sync_key_set ? "Set" : "Missing"}</div>
          <div class="k-sub">${d.sync_key_set ? "SYNC_KEY is configured" : "add SYNC_KEY on Render"}</div></div>`;
      $("#gs-rows").innerHTML = d.gates.length ? d.gates.map((g) => {
        const fresh = now - g.last_seen < FRESH;
        const current = g.revision === d.revision;
        return `<tr>
          <td><b>${esc(g.name)}</b></td>
          <td>${fresh ? (current ? `<span class="badge good">${icon("check")}In sync</span>` : `<span class="badge warn">${icon("refresh")}Updating</span>`)
                      : `<span class="badge bad">${icon("wifiOff")}Not syncing</span>`}</td>
          <td class="muted">${esc(agoEpoch(g.last_seen))}</td>
          <td class="num tabular">${fmt(g.users)}</td>
          <td class="muted tabular">${esc(g.ip)}</td>
          <td class="muted">${esc(g.version || "—")}</td>
          <td class="num"><button class="btn btn-ghost btn-sm" data-forget="${esc(g.name)}">${icon("trash", "sm")}Forget</button></td></tr>`;
      }).join("") : `<tr><td colspan="7">${emptyState("No gate has synced yet", "Link the gate computer with the command below. It appears here after its first sync.", "monitor")}</td></tr>`;
      root.querySelectorAll("[data-forget]").forEach((b) => {
        b.onclick = async () => {
          const name = b.dataset.forget;
          if (!(await confirmDialog({ title: `Forget ${name}?`, message: "This only removes it from this list. If it still has the sync key it will appear again at its next sync.", confirm: "Forget", danger: true }))) return;
          try { await api(`/api/gates/${encodeURIComponent(name)}`, { method: "DELETE" }); toast(`${name} removed from the list.`); load(); }
          catch (e) { toastError(e); }
        };
      });
    }
    load();
    page.every(10000, load);
  },
};
