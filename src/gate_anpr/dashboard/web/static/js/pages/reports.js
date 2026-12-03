// Reports: traffic over a date range - per day, busiest times, top plates, mix.

import { addDays, agoEpoch, api, cap, esc, fmt, pct, setHashParams, shortDay, today } from "../core.js";
import { heatmap, hbars, stackedBars } from "../charts.js";
import { catBadge, emptyState, errorState, icon, skeletonBlock, toast } from "../ui.js";

export default {
  title: "Reports",
  render(root, page) {
    let to = page.params.get("to") || today();
    let from = page.params.get("from") || addDays(to, -6);

    root.innerHTML = `
      <div class="page-head">
        <div><h1>Reports</h1><p id="rp-sub">Traffic at the gate over a period</p></div>
        <div class="btn-group">
          <a class="btn" id="rp-csv" href="#">${icon("download", "sm")}Daily totals CSV</a>
          <a class="btn" id="rp-all" href="#">${icon("download", "sm")}All vehicles CSV</a>
        </div>
      </div>
      <div class="card"><div class="filters" style="border:0">
        <div class="chips" role="group" aria-label="Period">
          <button class="chip" data-p="7">Last 7 days</button>
          <button class="chip" data-p="30">Last 30 days</button>
          <button class="chip" data-p="month">This month</button>
          <button class="chip" data-p="lastmonth">Last month</button>
        </div>
        <div class="row" style="margin-left:auto">
          <input class="input" type="date" id="rp-from" value="${from}" aria-label="From day" style="width:150px">
          <span class="faint">to</span>
          <input class="input" type="date" id="rp-to" value="${to}" aria-label="To day" style="width:150px">
        </div>
      </div></div>
      <section class="kpis" id="rp-kpis">${Array.from({ length: 5 }, () => `<div class="card kpi"><div class="skel line" style="width:50%"></div><div class="skel title" style="margin-top:6px"></div></div>`).join("")}</section>
      <article class="card"><div class="card-head"><h2>Vehicles per day</h2>
        <div class="legend"><span><i class="sw s1"></i>Plate read</span><span><i class="sw s2"></i>Unread</span></div></div>
        <div class="card-body chart" id="rp-days">${skeletonBlock(240)}</div></article>
      <div class="grid-3-2">
        <article class="card"><div class="card-head"><h2>Busiest times</h2><span class="sub">vehicles by weekday and hour</span></div>
          <div class="card-body" id="rp-heat">${skeletonBlock(220)}</div></article>
        <article class="card"><div class="card-head"><h2>Vehicle types</h2></div>
          <div class="card-body" id="rp-types">${skeletonBlock(220)}</div></article>
      </div>
      <article class="card"><div class="card-head"><h2>Most frequent plates</h2><span class="sub">click a plate to see its visits</span></div>
        <div class="table-wrap" style="margin-top:12px"><table class="table">
          <thead><tr><th>#</th><th>Plate</th><th class="num">Visits</th><th>Watchlist</th><th>Vehicle</th><th>First seen</th><th>Last seen</th></tr></thead>
          <tbody id="rp-top"><tr><td colspan="7">${skeletonBlock(160)}</td></tr></tbody></table></div></article>`;

    const $ = (s) => root.querySelector(s);

    function setRange(a, b) {
      from = a; to = b;
      if (from > to) [from, to] = [to, from];
      $("#rp-from").value = from;
      $("#rp-to").value = to;
      load();
    }
    function monthBounds(offsetMonths) {
      const d = new Date();
      const first = new Date(d.getFullYear(), d.getMonth() + offsetMonths, 1);
      const last = offsetMonths === 0 ? d : new Date(d.getFullYear(), d.getMonth() + offsetMonths + 1, 0);
      const f = (x) => `${x.getFullYear()}-${String(x.getMonth() + 1).padStart(2, "0")}-${String(x.getDate()).padStart(2, "0")}`;
      return [f(first), f(last)];
    }
    root.querySelectorAll("[data-p]").forEach((b) => {
      b.onclick = () => {
        const p = b.dataset.p;
        if (p === "month") setRange(...monthBounds(0));
        else if (p === "lastmonth") setRange(...monthBounds(-1));
        else setRange(addDays(today(), -(Number(p) - 1)), today());
      };
    });
    $("#rp-from").onchange = (e) => e.target.value && setRange(e.target.value, to);
    $("#rp-to").onchange = (e) => e.target.value && setRange(from, e.target.value);
    $("#rp-csv").addEventListener("click", () => toast("Preparing the CSV download…", "info", { timeout: 2500 }));
    $("#rp-all").addEventListener("click", () => toast("Preparing the CSV download…", "info", { timeout: 2500 }));

    function markPreset() {
      const t = today();
      const presets = { 7: [addDays(t, -6), t], 30: [addDays(t, -29), t], month: monthBounds(0), lastmonth: monthBounds(-1) };
      root.querySelectorAll("[data-p]").forEach((b) => {
        const [a, z] = presets[b.dataset.p];
        b.setAttribute("aria-pressed", String(a === from && z === to));
      });
    }

    async function load() {
      setHashParams("reports", new URLSearchParams({ from, to }));
      markPreset();
      $("#rp-csv").href = `/api/report.csv?from=${from}&to=${to}`;
      $("#rp-all").href = `/api/export.csv?from=${from}&to=${to}`;
      root.querySelectorAll(".card-body, #rp-kpis").forEach((el) => { el.style.opacity = ".55"; });
      let r;
      try {
        r = await api(`/api/report?from=${from}&to=${to}`);
      } catch (e) {
        root.querySelectorAll(".card-body, #rp-kpis").forEach((el) => { el.style.opacity = ""; });
        $("#rp-days").innerHTML = errorState(e.message);
        $("#rp-days [data-retry]")?.addEventListener("click", load);
        return;
      }
      root.querySelectorAll(".card-body, #rp-kpis").forEach((el) => { el.style.opacity = ""; });
      const t = r.totals;
      const nDays = r.days.length;
      $("#rp-sub").textContent = `${shortDay(r.from)} – ${shortDay(r.to)} · ${nDays} day${nDays > 1 ? "s" : ""}`;
      const busiest = r.busiest_hour == null ? "—" : `${String(r.busiest_hour).padStart(2, "0")}:00`;
      const kp = [
        ["car", "Vehicles", fmt(t.total), `${fmt(r.avg_per_day)} per day on average`],
        ["scan", "Read rate", `${pct(t.read, t.total)}%`, `${fmt(t.read)} plates read`, `<div class="meter"><i style="width:${pct(t.read, t.total)}%"></i></div>`],
        ["hash", "Unique plates", fmt(r.unique_plates), t.corrected ? `${fmt(t.corrected)} corrected by hand` : "different vehicles read"],
        ["entry", "Entries / exits", `${fmt(t.entry)} / ${fmt(t.exit)}`, `${fmt(t.total - t.entry - t.exit)} direction unknown`],
        ["clock", "Busiest hour", busiest, r.busiest_hour == null ? "" : `${fmt(r.hours[r.busiest_hour])} vehicles in this hour`],
      ];
      $("#rp-kpis").innerHTML = kp.map(([ic, l, v, sub, extra]) =>
        `<div class="card kpi fade-in"><div class="k-label">${icon(ic)}${l}</div><div class="k-value">${v}</div>${extra || ""}<div class="k-sub">${sub}</div></div>`).join("");

      if (!t.total) {
        $("#rp-days").innerHTML = emptyState("No vehicles in this period", "Pick another period above.", "calendar");
        $("#rp-heat").innerHTML = emptyState("Nothing to show", "", "chart");
        $("#rp-types").innerHTML = emptyState("Nothing to show", "", "car");
        $("#rp-top").innerHTML = `<tr><td colspan="7">${emptyState("No plates read in this period", "", "scan")}</td></tr>`;
        return;
      }
      const every = Math.ceil(nDays / Math.max(3, Math.floor(($("#rp-days").clientWidth || 900) / 70)));
      stackedBars($("#rp-days"), r.days.map((d) => [d.read, d.unread]), {
        labels: (i) => (i % every === 0 ? shortDay(r.days[i].day) : ""),
        tip: (i) => { const d = r.days[i]; return `<b>${esc(shortDay(d.day))}</b><div class="r"><span>Entries / exits</span><span>${fmt(d.entry)} / ${fmt(d.exit)}</span></div>`; },
        height: 250,
      });
      heatmap($("#rp-heat"), r.heat);
      hbars($("#rp-types"), r.types, { label: (k) => (k === "UNKNOWN" ? "Unknown" : cap(k)), total: t.total,
        onClick: (k) => { location.hash = `#/log?from=${from}&to=${to}&type=${encodeURIComponent(k)}`; } });
      $("#rp-top").innerHTML = r.top_plates.length ? r.top_plates.map((p, i) => `
        <tr class="clickable" data-plate="${esc(p.plate)}">
          <td class="faint tabular">${i + 1}</td>
          <td><span class="plate">${esc(p.plate)}</span></td>
          <td class="num"><b>${fmt(p.visits)}</b></td>
          <td>${p.category ? catBadge(p.category, p.label) : `<span class="faint">—</span>`}</td>
          <td>${esc(cap(p.type)) || "—"}</td>
          <td class="tabular muted">${esc(new Date(p.first * 1000).toLocaleString([], { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" }))}</td>
          <td class="tabular muted">${esc(agoEpoch(p.last))}</td>
        </tr>`).join("") : `<tr><td colspan="7">${emptyState("No plates read in this period", "", "scan")}</td></tr>`;
      root.querySelectorAll("[data-plate]").forEach((tr) => {
        tr.onclick = () => { location.hash = `#/log?plate=${encodeURIComponent(tr.dataset.plate)}&from=${from}&to=${to}`; };
      });
    }
    load();
  },
};
