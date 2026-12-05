// Gate sync (online dashboard, admin): which gate computers are connected,
// database usage, and how to connect a gate computer + its cameras.

import { agoEpoch, api, esc, fmt } from "../core.js";
import { confirmDialog, emptyState, errorState, icon, skeletonBlock, toast, toastError } from "../ui.js";

const FRESH = 180;     // contacted within 3 minutes = connected

function mb(bytes) { return `${(bytes / 1048576).toFixed(bytes < 10 * 1048576 ? 1 : 0)} MB`; }

export function connectSteps(origin = location.origin) {
  return `<ol class="stack" style="gap:10px;margin:0;padding-left:20px">
    <li>On the gate computer, in the project folder, link it to this site (once):
      <div class="panel" style="font-family:var(--mono);font-size:13px;overflow-x:auto;white-space:nowrap;margin-top:6px">python dashboard.py --link-account-server ${esc(origin)}</div>
      <span class="small muted">It asks for the <b>sync key</b>: SYNC_KEY in Render → gate-anpr-accounts → Environment.</span></li>
    <li>Start the cameras:
      <div class="panel" style="font-family:var(--mono);font-size:13px;overflow-x:auto;white-space:nowrap;margin-top:6px">python anpr.py</div>
      <span class="small muted">Each camera appears here within seconds. Vehicles, plate photos and a live picture every 10 seconds follow.</span></li>
  </ol>`;
}

export default {
  title: "Gate sync",
  adminOnly: true,
  render(root, page) {
    root.innerHTML = `
      <div class="page-head"><div><h1>Gate sync</h1>
        <p>Gate computers connect out to this site: they upload the vehicles and camera pictures, and fetch the accounts every minute.</p></div></div>
      <section class="kpis" id="gs-kpis">${skeletonBlock(96)}${skeletonBlock(96)}${skeletonBlock(96)}${skeletonBlock(96)}</section>
      <article class="card"><div class="card-head"><h2>${icon("monitor", "sm")}Gate computers</h2><span class="sub">refreshes every 10 s</span></div>
        <div class="table-wrap" style="margin-top:12px"><table class="table">
          <thead><tr><th>Gate</th><th>Status</th><th>Last contact</th><th class="num">Accounts</th><th>Address</th><th>Version</th><th></th></tr></thead>
          <tbody id="gs-rows"><tr><td colspan="7">${skeletonBlock(60)}</td></tr></tbody></table></div></article>
      <article class="card"><div class="card-head"><h2>${icon("camera", "sm")}Connect a gate computer</h2></div>
        <div class="card-body stack" style="gap:12px">${connectSteps()}
          <div class="form-note warn">${icon("alert", "sm")}<span>Keep the sync key secret: with it anyone could send vehicles to this site or download the account list.
            To change it, edit SYNC_KEY on Render and link the gate again.</span></div></div></article>`;
    const $ = (s) => root.querySelector(s);

    async function load() {
      let d;
      try { d = await api("/api/gates", { quiet: true }); }
      catch (e) { $("#gs-rows").innerHTML = `<tr><td colspan="7">${errorState(e.message)}</td></tr>`; $("#gs-rows [data-retry]")?.addEventListener("click", load); return; }
      const now = Date.now() / 1000;
      const live = d.gates.filter((g) => now - g.last_seen < FRESH).length;
      const used = d.db_limit ? Math.round((100 * d.db_bytes) / d.db_limit) : 0;
      $("#gs-kpis").innerHTML = `
        <div class="card kpi"><div class="k-label">${icon("monitor")}Gates connected</div><div class="k-value">${live} / ${d.gates.length}</div>
          <div class="k-sub">${d.gates.length ? "in contact in the last 3 minutes" : "no gate connected yet"}</div></div>
        <div class="card kpi"><div class="k-label">${icon("car")}Vehicles stored</div><div class="k-value">${fmt(d.events)}</div>
          <div class="k-sub">${fmt(d.images)} photos · kept ${fmt(d.image_days)} days</div></div>
        <div class="card kpi ${used >= 85 ? "alerting" : ""}"><div class="k-label">${icon("audit")}Database</div><div class="k-value">${used}%</div>
          <div class="meter"><i style="width:${Math.min(100, used)}%"></i></div><div class="k-sub">${mb(d.db_bytes)} of ${mb(d.db_limit)} (free plan)</div></div>
        <div class="card kpi ${d.sync_key_set ? "" : "alerting"}"><div class="k-label">${icon("key")}Sync key</div>
          <div class="k-value" style="font-size:22px">${d.sync_key_set ? "Set" : "Missing"}</div>
          <div class="k-sub">${d.sync_key_set ? "SYNC_KEY is configured" : "add SYNC_KEY on Render"}</div></div>`;
      $("#gs-rows").innerHTML = d.gates.length ? d.gates.map((g) => {
        const fresh = now - g.last_seen < FRESH;
        return `<tr>
          <td><b>${esc(g.name)}</b></td>
          <td>${fresh ? `<span class="badge good">${icon("check")}Connected</span>` : `<span class="badge bad">${icon("wifiOff")}Not in contact</span>`}</td>
          <td class="muted">${esc(agoEpoch(g.last_seen))}</td>
          <td class="num tabular">${fmt(g.users)}</td>
          <td class="muted tabular">${esc(g.ip)}</td>
          <td class="muted">${esc(g.version || "—")}</td>
          <td class="num"><button class="btn btn-ghost btn-sm" data-forget="${esc(g.name)}">${icon("trash", "sm")}Forget</button></td></tr>`;
      }).join("") : `<tr><td colspan="7">${emptyState("No gate computer connected yet", "Follow the two steps below on the gate computer.", "monitor")}</td></tr>`;
      root.querySelectorAll("[data-forget]").forEach((b) => {
        b.onclick = async () => {
          const name = b.dataset.forget;
          if (!(await confirmDialog({ title: `Forget ${name}?`, message: "This only removes it from this list. If it still has the sync key it appears again at its next contact.", confirm: "Forget", danger: true }))) return;
          try { await api(`/api/gates/${encodeURIComponent(name)}`, { method: "DELETE" }); toast(`${name} removed from the list.`); load(); }
          catch (e) { toastError(e); }
        };
      });
    }
    load();
    page.every(10000, load);
  },
};
