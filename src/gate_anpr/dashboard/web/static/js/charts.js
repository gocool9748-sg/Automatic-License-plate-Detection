// Charts as inline SVG / HTML. Colours come from CSS tokens (series-1/2, seq-*).
// Every mark has a hover tooltip; legends are drawn by the caller.

import { esc, fmt } from "./core.js";
import { hideTip, showTip } from "./ui.js";

function niceMax(v) {
  if (v <= 4) return 4;
  const p = Math.pow(10, Math.floor(Math.log10(v)));
  for (const m of [1, 2, 2.5, 5, 10]) if (m * p >= v) return m * p;
  return 10 * p;
}
function topRounded(x, y, w, h, r) {
  r = Math.max(0, Math.min(r, h, w / 2));
  return `M${x},${y + h}V${y + r}Q${x},${y} ${x + r},${y}H${x + w - r}Q${x + w},${y} ${x + w},${y + r}V${y + h}Z`;
}

/**
 * Stacked bars (two series, bottom = s1). data: [[a, b], ...]
 * opts: labels(i) -> x label or "" ; tip(i) -> tooltip html ; height
 */
const resizer = new ResizeObserver((entries) => {
  for (const e of entries) {
    const el = e.target;
    if (el._chart && Math.abs(el.clientWidth - el._chart.w) > 8) stackedBars(el, ...el._chart.args);
  }
});

export function stackedBars(el, data, opts = {}) {
  const { labels, tip, names = ["Plate read", "Unread"] } = opts;
  const W = Math.max(280, el.clientWidth || 800);
  const H = opts.height || (W < 500 ? 190 : 230), L = 40, R = 8, T = 12, B = 26;
  if (!el._chart) resizer.observe(el);
  el._chart = { w: W, args: [data, opts] };
  const pw = W - L - R, ph = H - T - B;
  const totals = data.map(([a, b]) => a + b);
  const max = niceMax(Math.max(1, ...totals));
  const y = (v) => T + ph - (v / max) * ph;
  const n = data.length;
  const slot = pw / n;
  const bw = Math.max(3, Math.min(42, slot * 0.64));
  let grid = "", bars = "", hits = "", xl = "";
  for (let i = 0; i <= 4; i++) {
    const v = (max / 4) * i, yy = y(v);
    grid += `<line x1="${L}" x2="${W - R}" y1="${yy}" y2="${yy}"/>`;
    xl += `<text x="${L - 8}" y="${yy + 4}" text-anchor="end">${fmt(Number.isInteger(v) ? v : +v.toFixed(1))}</text>`;
  }
  data.forEach(([a, b], i) => {
    const x = L + i * slot + (slot - bw) / 2;
    const base = T + ph;
    if (a) {
      const top = y(a), h = base - top;
      bars += b ? `<rect class="s1" x="${x}" y="${top}" width="${bw}" height="${h}"/>`
                : `<path class="s1" d="${topRounded(x, top, bw, h, 4)}"/>`;
    }
    if (b) {
      const top = y(a + b), h = y(a) - top - (a ? 2 : 0);
      if (h > 0.5) bars += `<path class="s2" d="${topRounded(x, top, bw, h, 4)}"/>`;
    }
    hits += `<rect class="hit" data-i="${i}" x="${L + i * slot}" y="${T}" width="${slot}" height="${ph}"/>`;
    const lab = labels ? labels(i, n * 46 > pw) : "";
    if (lab) xl += `<text x="${x + bw / 2}" y="${H - 7}" text-anchor="middle">${esc(lab)}</text>`;
  });
  el.innerHTML = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Bar chart">
    <g class="grid">${grid}</g><g class="axis">${xl}</g>
    <line class="baseline" x1="${L}" x2="${W - R}" y1="${T + ph}" y2="${T + ph}"/>
    ${bars}${hits}</svg>`;
  el.querySelectorAll(".hit").forEach((h) => {
    const i = +h.dataset.i;
    const [a, b] = data[i];
    const html = tip ? tip(i) : `<b>${i}</b>`;
    h.addEventListener("mousemove", (e) => showTip(e, `${html}
      <div class="r"><span><i class="sw s1"></i>${names[0]}</span><b style="margin:0">${fmt(a)}</b></div>
      <div class="r"><span><i class="sw s2"></i>${names[1]}</span><b style="margin:0">${fmt(b)}</b></div>
      <div class="r" style="margin-top:5px;padding-top:5px;border-top:1px solid var(--border)"><span>Total</span><b style="margin:0">${fmt(a + b)}</b></div>`));
    h.addEventListener("mouseleave", hideTip);
  });
}

/** Horizontal bars, one series. rows: [[label, value], ...] */
export function hbars(el, rows, { total, label = (s) => s, onClick } = {}) {
  const max = Math.max(1, ...rows.map(([, v]) => v));
  const sum = total || rows.reduce((s, [, v]) => s + v, 0);
  el.innerHTML = `<div class="hbars">${rows.map(([k, v], i) => `
    <div class="hbar" data-i="${i}" ${onClick ? 'style="cursor:pointer"' : ""}>
      <span class="nowrap" style="overflow:hidden;text-overflow:ellipsis">${esc(label(k))}</span>
      <div class="track"><div class="fill" style="width:${((100 * v) / max).toFixed(1)}%"></div></div>
      <span class="v">${fmt(v)}<small>${sum ? Math.round((100 * v) / sum) : 0}%</small></span>
    </div>`).join("")}</div>`;
  el.querySelectorAll(".hbar").forEach((r) => {
    const [k, v] = rows[+r.dataset.i];
    r.addEventListener("mousemove", (e) => showTip(e, `<b>${esc(label(k))}</b><div class="r"><span>Vehicles</span><b style="margin:0">${fmt(v)}</b></div>`));
    r.addEventListener("mouseleave", hideTip);
    if (onClick) r.addEventListener("click", () => onClick(k));
  });
}

/** Weekday x hour heatmap (sequential blue). heat[7][24], Monday first. */
export function heatmap(el, heat) {
  const days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const max = Math.max(1, ...heat.flat());
  const step = (v) => (v === 0 ? 0 : Math.min(6, 1 + Math.floor((v / max) * 5.999)));
  let html = `<div class="heat"><span></span>`;
  for (let h = 0; h < 24; h++) html += `<span class="h">${h % 3 === 0 ? String(h).padStart(2, "0") : ""}</span>`;
  heat.forEach((row, d) => {
    html += `<span class="d">${days[d]}</span>`;
    row.forEach((v, h) => { html += `<span class="c" data-d="${d}" data-h="${h}" style="background:var(--seq-${step(v)})"></span>`; });
  });
  html += `</div><div class="heat-scale" style="margin-top:10px">Fewer ${[0, 1, 2, 3, 4, 5, 6].map((s) => `<i style="background:var(--seq-${s})"></i>`).join("")} More</div>`;
  el.innerHTML = html;
  el.querySelectorAll(".c").forEach((c) => {
    const d = +c.dataset.d, h = +c.dataset.h, v = heat[d][h];
    c.addEventListener("mousemove", (e) => showTip(e,
      `<b>${days[d]} ${String(h).padStart(2, "0")}:00–${String((h + 1) % 24).padStart(2, "0")}:00</b><div class="r"><span>Vehicles</span><b style="margin:0">${fmt(v)}</b></div>`));
    c.addEventListener("mouseleave", hideTip);
  });
}
