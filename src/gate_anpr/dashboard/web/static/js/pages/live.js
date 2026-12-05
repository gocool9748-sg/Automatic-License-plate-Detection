// Live: camera views, today's totals, the newest vehicles, traffic per hour.

import { ago, api, cap, esc, fmt, isAdmin, media, niceDay, on, pct, state, timeOf, today } from "../core.js";
import { hbars, stackedBars } from "../charts.js";
import { dirHtml, emptyState, errorState, icon, imgHtml, plateHtml, skeletonBlock, wireImages } from "../ui.js";
import { openVehicle } from "../vehicle.js";
import { connectSteps } from "./gates.js";

function connectCamera() {
  const online = state.mode === "cloud";
  const how = online
    ? (isAdmin() ? connectSteps()
                 : `<p class="muted">Ask an admin to connect the gate computer. Vehicles and the live picture appear here as soon as the cameras start.</p>`)
    : `<p class="muted">Turn the cameras on in <code>config/anpr.yaml</code> and start <code>python anpr.py</code>. They appear here within a few seconds.</p>`;
  return `<div class="card cam-connect fade-in" style="grid-column:1/-1">
    <div class="cam-connect-view"><div class="cam-connect-icon">${icon("camera", "lg")}</div>
      <b>Connect a camera</b><span>Waiting for the gate camera…</span><span class="dot warn pulse" aria-hidden="true"></span></div>
    <div class="cam-connect-body">
      <h2 style="font-size:17px">No camera is sending to this dashboard yet</h2>
      <p class="muted" style="margin:4px 0 14px">When the gate camera runs, the recognition model reads every vehicle and its plate,
        and the vehicles, photos and a live picture show up here automatically.</p>
      ${how}
    </div></div>`;
}

const HEALTH = {
  online: ["online", "LIVE"], "no video": ["novideo", "NO VIDEO"], offline: ["offline", "OFFLINE"], stopped: ["stopped", "STOPPED"],
};

export default {
  title: "Live",
  render(root, page) {
    root.innerHTML = `
      <div class="page-head">
        <div><h1>Live</h1><p id="lv-sub">${esc(niceDay(today()))} · updates every 3 seconds</p></div>
        <div class="btn-group"><a class="btn" href="#/log">${icon("list", "sm")}Open vehicle log</a></div>
      </div>
      <section aria-label="Cameras"><div class="cams" id="lv-cams">${skeletonBlock(220)}${skeletonBlock(220)}</div></section>
      <section class="kpis" id="lv-kpis" aria-label="Today">${Array.from({ length: 6 }, () => `<div class="card kpi"><div class="skel line" style="width:50%"></div><div class="skel title" style="margin-top:6px"></div><div class="skel line" style="width:70%;margin-top:6px"></div></div>`).join("")}</section>
      <div class="grid-3-2" style="align-items:start">
        <article class="card"><div class="card-head"><h2>${icon("zap", "sm")}Latest vehicle</h2><span class="sub" id="lv-latest-ago"></span></div>
          <div class="card-body" id="lv-latest">${skeletonBlock(240)}</div></article>
        <article class="card"><div class="card-head"><h2>${icon("clock", "sm")}Recent vehicles</h2><a class="small" href="#/log">See all</a></div>
          <div class="feed" id="lv-feed" style="margin-top:10px">${skeletonBlock(300)}</div></article>
      </div>
      <div class="grid-2-1">
        <article class="card"><div class="card-head"><h2>Vehicles per hour</h2>
          <div class="legend"><span><i class="sw s1"></i>Plate read</span><span><i class="sw s2"></i>Unread</span></div></div>
          <div class="card-body chart" id="lv-hours">${skeletonBlock(220)}</div></article>
        <article class="card"><div class="card-head"><h2>Vehicle types</h2><span class="sub">today</span></div>
          <div class="card-body" id="lv-types">${skeletonBlock(200)}</div></article>
      </div>`;

    const $ = (s) => root.querySelector(s);
    let seen = null;          // ids already shown in the feed
    let feedIds = [];

    async function tick() {
      const day = today();
      let cams, sum, ev;
      try {
        [cams, sum, ev] = await Promise.all([
          api("/api/cameras", { quiet: true }),
          api(`/api/summary?day=${day}`, { quiet: true }),
          api(`/api/events?day=${day}&limit=12`, { quiet: true }),
        ]);
      } catch (e) {
        if (seen === null) {
          root.querySelector("#lv-kpis").innerHTML = "";
          $("#lv-cams").innerHTML = `<div class="card" style="grid-column:1/-1">${errorState(e.message)}</div>`;
          $("#lv-cams [data-retry]")?.addEventListener("click", tick);
        }
        return;
      }
      renderCams(cams.cameras);
      renderKpis(sum);
      renderLatest(ev.rows[0]);
      renderFeed(ev.rows);
      stackedBars($("#lv-hours"), sum.hours, {
        labels: (h, crowded) => (h % (crowded ? 6 : 3) === 0 ? `${String(h).padStart(2, "0")}:00` : ""),
        tip: (h) => `<b>${String(h).padStart(2, "0")}:00 – ${String((h + 1) % 24).padStart(2, "0")}:00</b>`,
      });
      if (sum.types.length) hbars($("#lv-types"), sum.types, { label: (t) => (t === "UNKNOWN" ? "Unknown" : cap(t)), total: sum.total,
        onClick: (t) => { location.hash = `#/log?type=${encodeURIComponent(t)}`; } });
      else $("#lv-types").innerHTML = emptyState("No vehicles yet today", "", "car");
    }

    function renderCams(list) {
      const el = $("#lv-cams");
      if (!list.length) {
        if (el.dataset.names !== "") { el.innerHTML = connectCamera(); el.dataset.names = ""; }
        return;
      }
      if (el.dataset.names !== list.map((c) => c.camera).join("|")) {
        el.dataset.names = list.map((c) => c.camera).join("|");
        el.innerHTML = list.map((c) => `<div class="card cam" data-cam="${esc(c.camera)}">
          <div class="cam-view"><div class="no-video">${icon("cameraOff")}<span>No picture yet</span></div><img alt="${esc(c.camera)} view" hidden>
            <div class="overlay"><span class="cam-name">${esc(c.camera)}</span><span class="live-pill"></span></div><span class="ago" hidden></span></div>
          <div class="cam-stats"></div></div>`).join("");
      }
      for (const c of list) {
        const card = el.querySelector(`[data-cam="${CSS.escape(c.camera)}"]`);
        const [cls, label] = HEALTH[c.health] || ["offline", c.health.toUpperCase()];
        const pill = card.querySelector(".live-pill");
        pill.className = `live-pill ${cls}`;
        pill.innerHTML = `<i></i>${label}`;
        const img = card.querySelector("img");
        const agoEl = card.querySelector(".ago");
        const fresh = c.preview && c.preview_age != null && c.preview_age < 30;
        if (c.preview) {
          // Load the new still off-screen, then swap it in: no blank frame.
          const src = `${media(c.preview)}?t=${Math.floor(Date.now() / 1000 - c.preview_age)}`;
          if (img.dataset.src !== src) {
            const next = new Image();
            next.onload = () => { img.src = src; img.hidden = false; card.querySelector(".no-video").hidden = true; };
            next.src = src;
            img.dataset.src = src;
          }
          img.style.filter = fresh ? "" : "grayscale(1) brightness(.6)";
          agoEl.hidden = false;
          agoEl.textContent = `${fresh ? "Updated" : "Last picture"} ${ago(c.preview_age)}`;
        }
        const running = c.state === "running";
        const dropped = c.frames_received ? `${((100 * c.frames_dropped) / c.frames_received).toFixed(1)}%` : "—";
        const stats = card.querySelector(".cam-stats");
        stats.style.gridTemplateColumns = running ? "" : "1fr";
        stats.innerHTML = running ? `
          <div><b>${c.fps ?? "—"}</b>fps</div>
          <div><b>${c.e2e_p50_ms != null ? Math.round(c.e2e_p50_ms) + " ms" : "—"}</b>delay</div>
          <div><b>${dropped}</b>dropped</div>
          <div><b>${fmt(c.vehicles_logged)}</b>logged</div>`
          : `<div>${c.health === "stopped" ? "Stopped" : "Not running"} · last heard from ${esc(ago(c.age))}</div>`;
      }
    }

    function delta(now, prev, partial) {
      if (!prev) return `<span class="faint">no data yesterday</span>`;
      const d = Math.round(((now - prev) / prev) * 100);
      const cls = d > 0 ? "up" : d < 0 ? "down" : "";
      const arrow = d > 0 ? "▲" : d < 0 ? "▼" : "";
      return `<span class="delta ${cls}">${arrow} ${Math.abs(d)}%</span> vs ${partial ? "this time " : ""}yesterday`;
    }

    function renderKpis(s) {
      const rate = pct(s.read, s.total);
      const alerts = s.watch.alert || 0;
      const watched = Object.values(s.watch).reduce((a, b) => a + b, 0);
      const tiles = [
        ["car", "Vehicles today", fmt(s.total), delta(s.total, s.prev?.total, s.prev?.partial)],
        ["scan", "Plates read", fmt(s.read), `<span>${rate}% read rate</span>`, `<div class="meter"><i style="width:${rate}%"></i></div>`],
        ["eyeOff", "Unread", fmt(s.unread), s.corrected ? `${fmt(s.corrected)} corrected by hand` : "plate not readable"],
        ["entry", "Entries", fmt(s.entry), "came in"],
        ["exit", "Exits", fmt(s.exit), "went out"],
        ["shield", "Watchlist", fmt(watched), alerts ? `<b style="color:var(--bad)">${alerts} alert${alerts > 1 ? "s" : ""}</b>` : `${fmt(s.unique_plates)} unique plates`],
      ];
      $("#lv-kpis").innerHTML = tiles.map(([ic, l, v, sub, extra], i) =>
        `<div class="card kpi ${i === 5 && alerts ? "alerting" : ""}"><div class="k-label">${icon(ic)}${l}</div>
         <div class="k-value">${v}</div>${extra || ""}<div class="k-sub">${sub}</div></div>`).join("");
    }

    function renderLatest(ev) {
      const el = $("#lv-latest");
      if (!ev) {
        el.innerHTML = emptyState("No vehicles yet today", "The newest vehicle appears here as soon as a camera logs it.", "car");
        $("#lv-latest-ago").textContent = "";
        return;
      }
      $("#lv-latest-ago").textContent = ago(Date.now() / 1000 - ev.first_seen);
      if (el.dataset.id === String(ev.id) && el.dataset.v === `${ev.eplate}|${ev.watch_category}|${ev.status}`) return;
      el.dataset.id = ev.id;
      el.dataset.v = `${ev.eplate}|${ev.watch_category}|${ev.status}`;
      el.innerHTML = `<div class="latest fade-in">
        <div>${ev.snapshot_path ? imgHtml(ev.snapshot_path, "photo snap", "Vehicle photo") : `<div class="photo-empty">${icon("image")}</div>`}</div>
        <div class="stack" style="gap:12px">
          <div>${plateHtml(ev, "lg")}</div>
          ${ev.crop_path ? imgHtml(ev.crop_path, "photo crop", "Plate photo") : ""}
          <dl class="facts">
            <dt>Time</dt><dd class="tabular">${esc(timeOf(ev))}</dd>
            <dt>Direction</dt><dd>${dirHtml(ev.direction)}</dd>
            <dt>Vehicle</dt><dd>${esc(cap(ev.vehicle_type)) || "—"}</dd>
            <dt>Camera</dt><dd>${esc(ev.cameras || ev.camera)}</dd>
          </dl>
          <button class="btn btn-sm" data-open="${ev.id}" style="justify-self:start">${icon("info", "sm")}Details</button>
        </div></div>`;
      wireImages(el);
      el.querySelectorAll(".photo").forEach((img) => { img.onclick = () => openVehicle(ev.id, feedIds); });
    }

    function renderFeed(rows) {
      const el = $("#lv-feed");
      feedIds = rows.map((r) => r.id);
      const sig = rows.map((r) => `${r.id}:${r.eplate}:${r.status}:${r.watch_category}:${r.crop_path}`).join("|");
      if (el.dataset.sig === sig) return;
      el.dataset.sig = sig;
      if (!rows.length) { el.innerHTML = emptyState("Nothing yet", "Vehicles logged today will stream in here.", "clock"); seen = new Set(); return; }
      const first = seen === null;
      el.innerHTML = rows.map((ev) => `
        <div class="feed-item ${!first && !seen.has(ev.id) ? "new" : ""}" data-open="${ev.id}" role="button" tabindex="0">
          ${ev.crop_path ? imgHtml(ev.crop_path, "thumb", "") : `<div class="thumb"></div>`}
          <div><div>${plateHtml(ev)}</div><div class="meta">${dirHtml(ev.direction)}<span>${esc(cap(ev.vehicle_type))}</span><span>${esc(ev.cameras || ev.camera)}</span></div></div>
          <time>${esc(timeOf(ev))}</time>
        </div>`).join("");
      wireImages(el);
      seen = new Set(rows.map((r) => r.id));
    }

    root.addEventListener("click", (e) => {
      const t = e.target.closest("[data-open]");
      if (t) openVehicle(t.dataset.open, feedIds);
    });
    root.addEventListener("keydown", (e) => {
      const t = e.target.closest(".feed-item[data-open]");
      if (t && (e.key === "Enter" || e.key === " ")) { e.preventDefault(); openVehicle(t.dataset.open, feedIds); }
    });
    page.onCleanup(on("vehicle-changed", tick));
    page.onCleanup(on("alerts-changed", tick));
    tick();
    page.every(3000, tick);
  },
};
