// The vehicle side panel: photos, details, correction, watchlist, history.

import { agoEpoch, api, cap, dateTime, emit, esc, isAdmin, media, normPlate } from "./core.js";
import { busy, catBadge, confHtml, dirHtml, icon, lightbox, plateHtml, skeletonBlock, toast, toastError, wireImages } from "./ui.js";
import { openWatchForm } from "./pages/watchlist.js";

let dlg = null;
let ctx = { ids: [], id: null };

function ensure() {
  if (dlg) return dlg;
  dlg = document.createElement("dialog");
  dlg.className = "drawer";
  dlg.setAttribute("aria-label", "Vehicle details");
  dlg.innerHTML = `
    <div class="drawer-head">
      <div class="grow" id="vh-title"></div>
      <button class="btn btn-ghost btn-icon btn-sm" id="vh-prev" title="Newer (←)" aria-label="Previous vehicle">${icon("left")}</button>
      <button class="btn btn-ghost btn-icon btn-sm" id="vh-next" title="Older (→)" aria-label="Next vehicle">${icon("right")}</button>
      <button class="btn btn-ghost btn-icon btn-sm" id="vh-close" title="Close (Esc)" aria-label="Close">${icon("x")}</button>
    </div>
    <div class="drawer-body" id="vh-body"></div>`;
  document.body.appendChild(dlg);
  dlg.querySelector("#vh-close").onclick = close;
  dlg.querySelector("#vh-prev").onclick = () => step(-1);
  dlg.querySelector("#vh-next").onclick = () => step(1);
  dlg.addEventListener("click", (e) => { if (e.target === dlg) close(); });
  dlg.addEventListener("cancel", (e) => { e.preventDefault(); close(); });
  dlg.addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select")) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
  });
  return dlg;
}

function close() {
  if (dlg && dlg.open) dlg.close();
}

function step(d) {
  const i = ctx.ids.indexOf(ctx.id);
  const j = i + d;
  if (i < 0 || j < 0 || j >= ctx.ids.length) return;
  load(ctx.ids[j]);
}

/** Open the panel for vehicle id; ids = the list it was opened from (for ← →). */
export function openVehicle(id, ids = []) {
  ensure();
  ctx = { ids: ids.map(Number), id: Number(id) };
  if (!dlg.open) dlg.showModal();
  load(Number(id));
}

async function load(id) {
  ctx.id = id;
  const body = dlg.querySelector("#vh-body");
  const i = ctx.ids.indexOf(id);
  dlg.querySelector("#vh-prev").disabled = i <= 0;
  dlg.querySelector("#vh-next").disabled = i < 0 || i >= ctx.ids.length - 1;
  dlg.querySelector("#vh-title").innerHTML = `<div class="skel" style="width:180px;height:30px"></div>`;
  body.innerHTML = `${skeletonBlock(260)}<div class="skel line" style="width:70%"></div><div class="skel line" style="width:50%"></div>${skeletonBlock(120)}`;
  let data;
  try {
    data = await api(`/api/event/${id}`);
  } catch (e) {
    if (ctx.id !== id) return;
    body.innerHTML = `<div class="empty-state error-state"><div class="ill">${icon("alert")}</div><b>Could not load this vehicle</b><p>${esc(e.message)}</p></div>`;
    dlg.querySelector("#vh-title").textContent = "";
    return;
  }
  if (ctx.id !== id) return;
  render(data);
}

function render({ event: ev, history }) {
  const body = dlg.querySelector("#vh-body");
  dlg.querySelector("#vh-title").innerHTML = plateHtml(ev, "lg");
  const status = ev.corrected_by ? `Corrected by hand (camera: ${ev.status === "unread" ? "not read" : ev.status})`
    : ({ final: "Final", provisional: "Still being read", unread: "Plate not read" }[ev.status] || ev.status);
  const readings = ev.reads ? `${ev.support ?? 0} of ${ev.reads} readings agreed` : "—";
  const canAck = ev.watch_category === "alert" && !ev.acked_by;
  body.innerHTML = `
    ${canAck ? `<div class="form-error" style="align-items:center">${icon("alert")}<div style="flex:1"><b>Watchlist alert</b> — ${esc(ev.watch_label || "this plate is on the alert list")}</div>
      <button class="btn btn-sm btn-danger" id="vh-ack">${icon("check", "sm")}Acknowledge</button></div>` : ""}
    <div class="stack">
      ${ev.snapshot_path ? `<img class="photo snap loaded-fade" id="vh-snap" src="${media(ev.snapshot_path)}" alt="Vehicle photo">`
                         : `<div class="photo-empty">${icon("image")} No vehicle photo</div>`}
      ${ev.crop_path ? `<img class="photo crop loaded-fade" id="vh-crop" src="${media(ev.crop_path)}" alt="Plate photo">` : ""}
      <span class="faint small">Click a photo to enlarge it.</span>
    </div>
    <div>
      <div class="section-title">Details</div>
      <dl class="facts">
        <dt>Seen</dt><dd>${esc(ev.time_local)}${ev.last_seen && ev.first_seen ? ` <span class="faint">· ${Math.max(1, Math.round(ev.last_seen - ev.first_seen))} s in view</span>` : ""}</dd>
        <dt>Direction</dt><dd>${dirHtml(ev.direction)}</dd>
        <dt>Vehicle</dt><dd>${esc(cap(ev.vehicle_type)) || "—"}</dd>
        <dt>Plate type</dt><dd>${esc(cap(ev.plate_type)) || "—"}</dd>
        <dt>Camera</dt><dd>${esc(ev.cameras || ev.camera)}</dd>
        <dt>Confidence</dt><dd>${confHtml(ev)} <span class="faint small">${esc(readings)}</span></dd>
        <dt>Status</dt><dd>${esc(status)}</dd>
        ${ev.speed_kmh != null ? `<dt>Speed</dt><dd>${Math.round(ev.speed_kmh)} km/h</dd>` : ""}
        ${ev.video_time ? `<dt>Video time</dt><dd>${esc(ev.video_time)}</dd>` : ""}
        <dt>Record</dt><dd class="faint">#${ev.id}${ev.merged ? ` · seen ${ev.merged + 1}×` : ""}</dd>
      </dl>
    </div>
    <div class="panel" id="vh-correct"></div>
    <div id="vh-watch"></div>
    <div>
      <div class="section-title">${icon("clock", "sm")}Other sightings${history.length ? ` <span class="badge">${history.length}${history.length === 50 ? "+" : ""}</span>` : ""}</div>
      ${history.length ? `<div class="history-list">${history.map((h) => `
        <button data-open="${h.id}"><span>${esc(h.time_local)}</span>${dirHtml(h.direction)}<span class="faint">${esc(h.cameras || h.camera)}</span></button>`).join("")}</div>`
        : `<p class="faint small">${ev.is_read ? "First time this plate was seen." : "Shown once the plate is read or corrected."}</p>`}
    </div>`;
  wireImages(body);
  body.querySelectorAll("#vh-snap, #vh-crop").forEach((img) => { img.onclick = () => lightbox(img.src, img.alt); });
  body.querySelectorAll(".history-list [data-open]").forEach((b) => {
    b.onclick = () => { ctx.ids = []; load(Number(b.dataset.open)); };
  });
  const ack = body.querySelector("#vh-ack");
  if (ack) ack.onclick = () => busy(ack, async () => {
    try { await api(`/api/alerts/${ev.id}/ack`, { method: "POST" }); toast("Alert acknowledged."); emit("alerts-changed"); load(ev.id); }
    catch (e) { toastError(e); }
  });
  renderCorrection(ev);
  renderWatch(ev);
}

function renderCorrection(ev) {
  const box = dlg.querySelector("#vh-correct");
  const corrected = !!ev.corrected_by;
  box.innerHTML = `
    <div class="section-title" style="margin-bottom:6px">${icon("edit", "sm")}${corrected ? "Corrected plate" : ev.is_read ? "Wrong plate?" : "Read it yourself?"}</div>
    ${corrected ? `<p class="small muted" style="margin-bottom:10px">Changed by <b>${esc(ev.corrected_by)}</b> ${esc(agoEpoch(ev.corrected_at))}.
       The camera read <b class="tabular">${esc(ev.plate || "nothing")}</b>.${ev.correction_note ? ` Note: “${esc(ev.correction_note)}”` : ""}</p>`
     : `<p class="small muted" style="margin-bottom:10px">Type the plate as it appears in the photo. The original camera reading is kept and the change is logged.</p>`}
    <form class="form-grid" id="vh-form" autocomplete="off">
      <div class="row" style="flex-wrap:nowrap">
        <input class="input plate-input" name="plate" placeholder="e.g. TN48BK2113" maxlength="14" value="${esc(ev.is_read ? ev.eplate : ev.plate || "")}" aria-label="Plate number" required>
        <button class="btn btn-primary" type="submit">${icon("check", "sm")}Save</button>
      </div>
      <input class="input" name="note" placeholder="Note (optional), e.g. read from the vehicle photo" maxlength="200" value="">
      ${corrected ? `<button type="button" class="btn btn-ghost btn-sm" id="vh-undo" style="justify-self:start">${icon("undo", "sm")}Undo correction</button>` : ""}
    </form>`;
  const form = box.querySelector("#vh-form");
  form.onsubmit = (e) => {
    e.preventDefault();
    const plate = normPlate(form.plate.value);
    if (plate.length < 4) { form.plate.classList.add("invalid"); form.plate.focus(); return; }
    form.plate.classList.remove("invalid");
    busy(form.querySelector("[type=submit]"), async () => {
      try {
        const data = await api(`/api/event/${ev.id}/correct`, { method: "POST", body: { plate, note: form.note.value } });
        toast(`Plate saved as ${plate}.`);
        emit("vehicle-changed", ev.id);
        render(data);
      } catch (err) { toastError(err); }
    });
  };
  const undo = box.querySelector("#vh-undo");
  if (undo) undo.onclick = () => busy(undo, async () => {
    try {
      const data = await api(`/api/event/${ev.id}/correct`, { method: "DELETE" });
      toast("Correction removed - back to the camera reading.", "info");
      emit("vehicle-changed", ev.id);
      render(data);
    } catch (err) { toastError(err); }
  });
}

function renderWatch(ev) {
  const box = dlg.querySelector("#vh-watch");
  if (!ev.is_read) { box.innerHTML = ""; return; }
  if (ev.watch_category) {
    box.innerHTML = `<div class="section-title">${icon("shield", "sm")}Watchlist</div>
      <div class="row">${catBadge(ev.watch_category, ev.watch_label)}<span>${esc(ev.watch_label || "")}</span>
      ${isAdmin() ? `<a class="btn btn-sm btn-ghost" href="#/watchlist?q=${encodeURIComponent(ev.eplate)}" style="margin-left:auto">Manage</a>` : ""}</div>
      ${ev.acked_by ? `<p class="small faint" style="margin-top:6px">Alert acknowledged by ${esc(ev.acked_by)} ${esc(agoEpoch(ev.acked_at))}.</p>` : ""}`;
    box.querySelector("a")?.addEventListener("click", close);
    return;
  }
  if (!isAdmin()) { box.innerHTML = ""; return; }
  box.innerHTML = `<div class="section-title">${icon("shield", "sm")}Watchlist</div>
    <div class="row"><span class="muted small">Not on the watchlist.</span>
    <button class="btn btn-sm" id="vh-addwatch" style="margin-left:auto">${icon("plus", "sm")}Add ${esc(ev.eplate)}</button></div>`;
  box.querySelector("#vh-addwatch").onclick = async () => {
    const saved = await openWatchForm({ plate: ev.eplate });
    if (saved) load(ev.id);
  };
}
