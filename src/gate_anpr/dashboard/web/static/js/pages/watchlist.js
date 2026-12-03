// Watchlist: plates to alert on, staff, buses, VIPs. Admins edit, operators view.

import { agoEpoch, api, emit, esc, fmt, isAdmin, normPlate, setHashParams, state } from "../core.js";
import { busy, CAT, catBadge, confirmDialog, emptyState, errorState, formData, icon, modal, skeletonRows, toast, toastError } from "../ui.js";

/** Add / edit form. Resolves to the saved entry, or undefined when cancelled. */
export function openWatchForm(entry = {}) {
  const editing = !!entry.id;
  const cat = entry.category || "alert";
  const m = modal({
    title: editing ? `Edit ${entry.plate}` : "Add a plate to the watchlist",
    subtitle: editing ? "" : "Alert plates raise an alarm on every open dashboard when a camera reads them.",
    body: `<form class="form-grid" id="wf" autocomplete="off" novalidate>
      <div class="field"><label for="wf-plate">Plate number</label>
        <input class="input plate-input" id="wf-plate" name="plate" value="${esc(entry.plate || "")}" placeholder="TN48BK2113" maxlength="14" required>
        <span class="hint">Spaces and dashes are ignored.</span></div>
      <div class="field"><span class="label">Category</span>
        <div class="chips" id="wf-cat" role="radiogroup">${state.categories.map((c) => `
          <button type="button" class="chip" role="radio" data-cat="${c}" aria-pressed="${c === cat}" aria-checked="${c === cat}">${icon(CAT[c].icon, "sm")}${CAT[c].label}</button>`).join("")}</div>
        <span class="hint" id="wf-cat-hint">${esc(CAT[cat].desc)}</span></div>
      <div class="field"><label for="wf-label">Name / label</label>
        <input class="input" id="wf-label" name="label" value="${esc(entry.label || "")}" placeholder="e.g. Bus 91, Dr. Kumar, Stolen bike report" maxlength="80"></div>
      <div class="field"><label for="wf-note">Note</label>
        <textarea class="input" id="wf-note" name="note" maxlength="500" placeholder="Anything the guard should know">${esc(entry.note || "")}</textarea></div>
      ${editing ? `<label class="switch"><input type="checkbox" name="active" ${entry.active ? "checked" : ""}>Active (paused entries never match)</label>` : ""}
      <div class="form-error" id="wf-err" hidden></div>
    </form>`,
    foot: `<button class="btn" data-close>Cancel</button><button class="btn btn-primary" id="wf-save">${icon("check", "sm")}${editing ? "Save changes" : "Add to watchlist"}</button>`,
  });
  const form = m.el.querySelector("#wf");
  let category = cat;
  m.el.querySelectorAll("[data-cat]").forEach((b) => {
    b.onclick = () => {
      category = b.dataset.cat;
      m.el.querySelectorAll("[data-cat]").forEach((x) => { x.setAttribute("aria-pressed", String(x === b)); x.setAttribute("aria-checked", String(x === b)); });
      m.el.querySelector("#wf-cat-hint").textContent = CAT[category].desc;
    };
  });
  setTimeout(() => (entry.plate ? form.label : form.plate).focus(), 30);
  const save = async () => {
    const d = formData(form);
    const err = m.el.querySelector("#wf-err");
    const plate = normPlate(d.plate);
    if (plate.length < 4) {
      form.plate.classList.add("invalid");
      err.hidden = false;
      err.textContent = "Enter the plate number (at least 4 letters and digits).";
      return;
    }
    await busy(m.el.querySelector("#wf-save"), async () => {
      try {
        const body = { plate, category, label: d.label, note: d.note, active: editing ? d.active : true };
        const saved = await api(editing ? `/api/watchlist/${entry.id}` : "/api/watchlist", { method: editing ? "PUT" : "POST", body });
        toast(editing ? `${saved.plate} updated.` : `${saved.plate} added to the watchlist.`);
        emit("vehicle-changed");
        emit("alerts-changed");
        m.close(saved);
      } catch (e) {
        err.hidden = false;
        err.textContent = e.message;
        err.classList.remove("shake"); void err.offsetWidth; err.classList.add("shake");
      }
    });
  };
  m.el.querySelector("#wf-save").onclick = save;
  form.onsubmit = (e) => { e.preventDefault(); save(); };
  form.addEventListener("keydown", (e) => { if (e.key === "Enter" && e.target.tagName === "INPUT") { e.preventDefault(); save(); } });
  return m.done;
}

export default {
  title: "Watchlist",
  render(root, page) {
    const admin = isAdmin();
    let rows = [];
    let cat = page.params.get("cat") || "";
    let q = page.params.get("q") || "";
    root.innerHTML = `
      <div class="page-head">
        <div><h1>Watchlist</h1><p>Plates the gate should recognise. <b>Alert</b> plates sound an alarm on every open screen.</p></div>
        ${admin ? `<button class="btn btn-primary" id="wl-add">${icon("plus", "sm")}Add plate</button>` : ""}
      </div>
      ${admin ? "" : `<div class="form-note">${icon("info", "sm")}<span>Only an admin can change the watchlist.</span></div>`}
      <article class="card">
        <div class="filters">
          <div class="input-wrap search">${icon("search", "sm")}<input class="input" id="wl-q" type="search" placeholder="Search plate, name or note" value="${esc(q)}"></div>
          <div class="chips" id="wl-cats"></div>
        </div>
        <div class="table-wrap"><table class="table">
          <thead><tr><th>Plate</th><th>Category</th><th>Name / label</th><th>Seen</th><th>Last seen</th><th>Added</th>${admin ? "<th></th>" : ""}</tr></thead>
          <tbody id="wl-rows">${skeletonRows(5, admin ? 7 : 6)}</tbody></table></div>
      </article>`;
    const $ = (s) => root.querySelector(s);

    function renderChips() {
      const counts = {};
      rows.forEach((r) => { counts[r.category] = (counts[r.category] || 0) + 1; });
      $("#wl-cats").innerHTML = `<button class="chip" data-c="" aria-pressed="${!cat}">All <span class="n">${rows.length}</span></button>` +
        state.categories.map((c) => `<button class="chip" data-c="${c}" aria-pressed="${cat === c}">${icon(CAT[c].icon, "sm")}${CAT[c].label} <span class="n">${counts[c] || 0}</span></button>`).join("");
      $("#wl-cats").querySelectorAll("[data-c]").forEach((b) => { b.onclick = () => { cat = b.dataset.c; draw(); }; });
    }

    function draw() {
      const params = new URLSearchParams();
      if (cat) params.set("cat", cat);
      if (q) params.set("q", q);
      setHashParams("watchlist", params);
      renderChips();
      const needle = q.trim().toUpperCase();
      const np = normPlate(q);
      const list = rows.filter((r) => (!cat || r.category === cat) && (!needle ||
        (np && r.plate.includes(np)) || r.label.toUpperCase().includes(needle) || r.note.toUpperCase().includes(needle)));
      const tbody = $("#wl-rows");
      if (!rows.length) {
        tbody.innerHTML = `<tr><td colspan="7">${emptyState("The watchlist is empty",
          admin ? "Add the plates of college buses, staff, VIPs - or vehicles security should be told about." : "An admin can add plates here.",
          "shield", admin ? `<button class="btn btn-primary btn-sm" data-add>${icon("plus", "sm")}Add the first plate</button>` : "")}</td></tr>`;
        tbody.querySelector("[data-add]")?.addEventListener("click", add);
        return;
      }
      if (!list.length) { tbody.innerHTML = `<tr><td colspan="7">${emptyState("No matches", "Try another search or category.")}</td></tr>`; return; }
      tbody.innerHTML = list.map((r) => `
        <tr class="${r.active ? "" : "faint"}">
          <td><span class="plate" style="${r.active ? "" : "opacity:.5"}">${esc(r.plate)}</span></td>
          <td>${catBadge(r.category)}${r.active ? "" : ` <span class="badge">${icon("pause")}Paused</span>`}</td>
          <td class="wrap"><b>${esc(r.label) || '<span class="faint">—</span>'}</b>${r.note ? `<div class="small muted">${esc(r.note)}</div>` : ""}</td>
          <td class="tabular">${r.visits ? `<a href="#/log?plate=${encodeURIComponent(r.plate)}&from=&to=">${fmt(r.visits)}×</a>` : '<span class="faint">never</span>'}</td>
          <td class="muted">${r.last_seen ? esc(agoEpoch(r.last_seen)) : "—"}</td>
          <td class="small muted">${esc(r.added_by || "—")}<br>${esc(agoEpoch(r.added_at))}</td>
          ${admin ? `<td class="num"><div class="btn-group" style="justify-content:flex-end;flex-wrap:nowrap">
            <button class="btn btn-ghost btn-icon btn-sm" data-edit="${r.id}" title="Edit" aria-label="Edit ${esc(r.plate)}">${icon("edit", "sm")}</button>
            <button class="btn btn-ghost btn-icon btn-sm" data-del="${r.id}" title="Remove" aria-label="Remove ${esc(r.plate)}">${icon("trash", "sm")}</button></div></td>` : ""}
        </tr>`).join("");
      tbody.querySelectorAll("[data-edit]").forEach((b) => {
        b.onclick = async () => { if (await openWatchForm(rows.find((r) => r.id === Number(b.dataset.edit)))) load(); };
      });
      tbody.querySelectorAll("[data-del]").forEach((b) => {
        b.onclick = async () => {
          const r = rows.find((x) => x.id === Number(b.dataset.del));
          if (!(await confirmDialog({ title: `Remove ${r.plate}?`, message: "It will no longer be recognised or raise alerts. Past sightings stay in the log.", confirm: "Remove", danger: true }))) return;
          try { await api(`/api/watchlist/${r.id}`, { method: "DELETE" }); toast(`${r.plate} removed.`); emit("vehicle-changed"); emit("alerts-changed"); load(); }
          catch (e) { toastError(e); }
        };
      });
    }

    async function load() {
      try {
        rows = (await api("/api/watchlist")).rows;
        draw();
      } catch (e) {
        $("#wl-rows").innerHTML = `<tr><td colspan="7">${errorState(e.message)}</td></tr>`;
        $("#wl-rows [data-retry]")?.addEventListener("click", load);
      }
    }
    async function add() { if (await openWatchForm({})) load(); }

    $("#wl-add")?.addEventListener("click", add);
    $("#wl-q").addEventListener("input", (e) => { q = e.target.value; draw(); });
    page.onKey("/", () => $("#wl-q").focus());
    load();
  },
};
