// Vehicle log: search + filters (kept in the URL), sortable, paged, CSV export.

import { addDays, api, cap, debounce, esc, fmt, niceDay, on, setHashParams, shortDay, state, today } from "../core.js";
import { confHtml, dirHtml, emptyState, errorState, icon, imgHtml, plateHtml, skeletonRows, toast, wireImages, CAT } from "../ui.js";
import { openVehicle } from "../vehicle.js";

const FILTER_KEYS = ["plate", "from", "to", "camera", "direction", "status", "watch", "type", "sort"];

export default {
  title: "Vehicle log",
  render(root, page) {
    const p = page.params;
    const f = Object.fromEntries(FILTER_KEYS.map((k) => [k, p.get(k) || ""]));
    if (!f.from && !f.to) { f.from = today(); f.to = today(); }
    if (!f.sort) f.sort = "new";
    let offset = Number(p.get("offset") || 0);
    let size = Number(p.get("size") || 25);
    let ids = [];
    let lastSig = "";
    let seen = null;

    const opt = (v, label, cur) => `<option value="${esc(v)}" ${v === cur ? "selected" : ""}>${esc(label)}</option>`;
    root.innerHTML = `
      <div class="page-head">
        <div><h1>Vehicle log</h1><p id="lg-sub">Every vehicle the cameras logged</p></div>
        <div class="btn-group"><a class="btn" id="lg-export" href="#">${icon("download", "sm")}Export CSV</a></div>
      </div>
      <article class="card">
        <form class="filters" id="lg-filters" autocomplete="off">
          <div class="input-wrap search">${icon("search", "sm")}
            <input class="input" name="plate" type="search" placeholder="Search plate - any part, e.g. 2113" value="${esc(f.plate)}" aria-label="Search plate">
            <kbd title="Press / to search">/</kbd></div>
          <div class="chips" id="lg-presets" role="group" aria-label="Date range">
            <button type="button" class="chip" data-preset="today">Today</button>
            <button type="button" class="chip" data-preset="yesterday">Yesterday</button>
            <button type="button" class="chip" data-preset="7">7 days</button>
            <button type="button" class="chip" data-preset="30">30 days</button>
            <button type="button" class="chip" data-preset="all">All</button>
          </div>
          <input class="input" type="date" name="from" value="${esc(f.from)}" aria-label="From day">
          <span class="faint">to</span>
          <input class="input" type="date" name="to" value="${esc(f.to)}" aria-label="To day">
        </form>
        <div class="filters" style="padding-top:12px" id="lg-filters2">
          <select class="input" name="camera" aria-label="Camera">${opt("", "All cameras", f.camera)}${state.options.cameras.map((c) => opt(c, c, f.camera)).join("")}</select>
          <select class="input" name="direction" aria-label="Direction">${opt("", "Entry + exit", f.direction)}${opt("entry", "Entry", f.direction)}${opt("exit", "Exit", f.direction)}${opt("unknown", "Direction unknown", f.direction)}</select>
          <select class="input" name="status" aria-label="Plate">${opt("", "All vehicles", f.status)}${opt("read", "Plate read", f.status)}${opt("unread", "Unread", f.status)}${opt("corrected", "Corrected by hand", f.status)}</select>
          <select class="input" name="watch" aria-label="Watchlist">${opt("", "Any plate", f.watch)}${opt("any", "On the watchlist", f.watch)}${state.categories.map((c) => opt(c, `Watchlist: ${CAT[c]?.label || c}`, f.watch)).join("")}</select>
          <select class="input" name="type" aria-label="Vehicle type">${opt("", "All types", f.type)}${state.options.types.map((t) => opt(t, cap(t), f.type)).join("")}</select>
          <select class="input" name="sort" aria-label="Sort">${opt("new", "Newest first", f.sort)}${opt("old", "Oldest first", f.sort)}${opt("conf", "Most confident", f.sort)}${opt("lowconf", "Least confident", f.sort)}</select>
          <button type="button" class="btn btn-ghost btn-sm" id="lg-clear">${icon("x", "sm")}Clear filters</button>
        </div>
        <div class="table-wrap">
          <table class="table">
            <thead><tr><th>Time</th><th>Plate</th><th>Photo</th><th>Vehicle</th><th>Direction</th><th>Camera</th><th class="num">Confidence</th></tr></thead>
            <tbody id="lg-rows">${skeletonRows(8, 7)}</tbody>
          </table>
        </div>
        <div class="pager">
          <span class="muted" id="lg-count">Loading…</span>
          <div class="btn-group">
            <label class="small muted row" style="gap:6px">Rows
              <select class="input" id="lg-size" style="height:30px;width:auto;min-width:0">${[25, 50, 100].map((n) => `<option ${n === size ? "selected" : ""}>${n}</option>`).join("")}</select></label>
            <button class="btn btn-sm" id="lg-prev">${icon("left", "sm")}Newer</button>
            <span class="small muted tabular" id="lg-page"></span>
            <button class="btn btn-sm" id="lg-next">Older${icon("right", "sm")}</button>
          </div>
        </div>
      </article>`;

    const $ = (s) => root.querySelector(s);
    const form1 = $("#lg-filters"), form2 = $("#lg-filters2");

    function read() {
      for (const el of [...form1.elements, ...form2.querySelectorAll("select")]) if (el.name) f[el.name] = el.value;
      if (f.from && f.to && f.from > f.to) [f.from, f.to] = [f.to, f.from];
    }
    function query(extra = {}) {
      const q = new URLSearchParams();
      for (const k of FILTER_KEYS) if (f[k]) q.set(k, f[k]);
      for (const [k, v] of Object.entries(extra)) q.set(k, v);
      return q;
    }
    function presetMatch() {
      const t = today();
      const m = { today: [t, t], yesterday: [addDays(t, -1), addDays(t, -1)], 7: [addDays(t, -6), t], 30: [addDays(t, -29), t], all: ["", ""] };
      root.querySelectorAll("[data-preset]").forEach((b) => {
        const [a, z] = m[b.dataset.preset];
        b.setAttribute("aria-pressed", String(f.from === a && f.to === z));
      });
    }
    function subtitle(total) {
      let span;
      if (!f.from && !f.to) span = "all days";
      else if (f.from === f.to) span = niceDay(f.from);
      else span = `${f.from ? shortDay(f.from) : "start"} – ${f.to ? shortDay(f.to) : "now"}`;
      return `${fmt(total)} vehicle${total === 1 ? "" : "s"} · ${span}`;
    }

    async function load({ quiet = false } = {}) {
      const q = query({ limit: size, offset });
      const keep = new URLSearchParams(query());
      if (offset) keep.set("offset", offset);
      if (size !== 25) keep.set("size", size);
      setHashParams("log", keep);
      $("#lg-export").href = "/api/export.csv?" + query().toString();
      presetMatch();
      const tbody = $("#lg-rows");
      if (!quiet) tbody.style.opacity = ".55";
      let data;
      try {
        data = await api("/api/events?" + q.toString(), { quiet });
      } catch (e) {
        if (!quiet) {
          tbody.innerHTML = `<tr><td colspan="7">${errorState(e.message)}</td></tr>`;
          tbody.querySelector("[data-retry]")?.addEventListener("click", () => load());
          tbody.style.opacity = "";
        }
        return;
      }
      tbody.style.opacity = "";
      ids = data.rows.map((r) => r.id);
      const sig = data.total + "|" + data.rows.map((r) => `${r.id}:${r.eplate}:${r.status}:${r.watch_category}`).join(",");
      $("#lg-sub").textContent = subtitle(data.total);
      const from = data.total ? offset + 1 : 0, to = offset + data.rows.length;
      $("#lg-count").textContent = data.total ? `Showing ${fmt(from)}–${fmt(to)} of ${fmt(data.total)}` : "No vehicles";
      const pages = Math.max(1, Math.ceil(data.total / size));
      $("#lg-page").textContent = `Page ${Math.floor(offset / size) + 1} of ${pages}`;
      $("#lg-prev").disabled = offset === 0;
      $("#lg-next").disabled = to >= data.total;
      if (sig === lastSig) return;
      lastSig = sig;
      if (!data.rows.length) {
        const filtered = f.plate || f.camera || f.direction || f.status || f.watch || f.type;
        tbody.innerHTML = `<tr><td colspan="7">${filtered
          ? emptyState("No vehicles match", "Try a shorter part of the plate, or clear some filters.", "search", `<button class="btn btn-sm" data-clear>${icon("x", "sm")}Clear filters</button>`)
          : emptyState("No vehicles in this period", "Pick another day, or choose “All”.", "calendar")}</td></tr>`;
        tbody.querySelector("[data-clear]")?.addEventListener("click", clear);
        seen = new Set();
        return;
      }
      const multiDay = f.from !== f.to;
      tbody.innerHTML = data.rows.map((ev) => `
        <tr class="clickable ${seen && !seen.has(ev.id) && quiet ? "new" : ""}" data-open="${ev.id}" tabindex="0">
          <td class="tabular">${multiDay ? `<span class="faint">${esc(shortDay(ev.time_local.slice(0, 10)))}</span> ` : ""}${esc(ev.time_local.slice(11, 19))}</td>
          <td>${plateHtml(ev)}</td>
          <td>${ev.crop_path ? imgHtml(ev.crop_path, "thumb", "") : ""}</td>
          <td>${esc(cap(ev.vehicle_type)) || "—"}</td>
          <td>${dirHtml(ev.direction)}</td>
          <td>${esc(ev.cameras || ev.camera)}</td>
          <td class="num">${confHtml(ev)}</td>
        </tr>`).join("");
      wireImages(tbody);
      seen = new Set([...(seen || []), ...ids]);
    }

    const reload = () => { offset = 0; lastSig = ""; seen = null; load(); };
    function clear() {
      Object.assign(f, { plate: "", camera: "", direction: "", status: "", watch: "", type: "", sort: "new" });
      form1.plate.value = "";
      form2.querySelectorAll("select").forEach((s) => { s.value = s.name === "sort" ? "new" : ""; });
      reload();
    }

    form1.addEventListener("input", debounce((e) => { if (e.target.name === "plate") { read(); reload(); } }, 250));
    form1.addEventListener("change", (e) => { if (e.target.type === "date") { read(); reload(); } });
    form1.addEventListener("submit", (e) => e.preventDefault());
    form2.addEventListener("change", () => { read(); reload(); });
    $("#lg-clear").onclick = clear;
    root.querySelectorAll("[data-preset]").forEach((b) => {
      b.onclick = () => {
        const t = today();
        const m = { today: [t, t], yesterday: [addDays(t, -1), addDays(t, -1)], 7: [addDays(t, -6), t], 30: [addDays(t, -29), t], all: ["", ""] };
        [f.from, f.to] = m[b.dataset.preset];
        form1.from.value = f.from;
        form1.to.value = f.to;
        reload();
      };
    });
    $("#lg-prev").onclick = () => { offset = Math.max(0, offset - size); lastSig = ""; load(); root.querySelector(".table-wrap").scrollIntoView({ block: "nearest" }); };
    $("#lg-next").onclick = () => { offset += size; lastSig = ""; load(); root.querySelector(".table-wrap").scrollIntoView({ block: "nearest" }); };
    $("#lg-size").onchange = (e) => { size = Number(e.target.value); reload(); };
    $("#lg-export").addEventListener("click", () => toast("Preparing the CSV download…", "info", { timeout: 2500 }));
    $("#lg-rows").addEventListener("click", (e) => {
      const tr = e.target.closest("[data-open]");
      if (tr) openVehicle(tr.dataset.open, ids);
    });
    $("#lg-rows").addEventListener("keydown", (e) => {
      const tr = e.target.closest("[data-open]");
      if (tr && e.key === "Enter") openVehicle(tr.dataset.open, ids);
    });
    page.onCleanup(on("vehicle-changed", () => { lastSig = ""; load({ quiet: true }); }));
    page.onKey("/", () => { form1.plate.focus(); form1.plate.select(); });

    load();
    // Keep the first page fresh while it shows today.
    page.every(5000, () => {
      if (offset === 0 && (!f.to || f.to >= today()) && f.sort === "new") load({ quiet: true });
    });
  },
};
