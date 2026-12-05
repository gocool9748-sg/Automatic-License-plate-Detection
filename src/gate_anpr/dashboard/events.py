"""Queries over the camera event log.

On the gate PC: anpr.db opened read-only, with the dashboard's own database
ATTACHed read-only as `app`, so every query sees the operator corrections (the
plate shown is the corrected one) and the watchlist category of each plate.

The online dashboard (admin_site/) reuses these queries on Postgres: it
subclasses EventData with another db() and APP = "" (all tables in one
database). Keep the SQL portable: '?' placeholders, quoted "user" / "at".
"""

import csv
import io
import json
import os
import pathlib
import re
import sqlite3
import time

from .appdb import norm_plate

DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
STALE_SECONDS = 10.0        # no heartbeat for this long = camera process not running
MAX_REPORT_DAYS = 366

BASE_FIELDS = ("id", "event_key", "camera", "cameras", "status", "plate", "provisional_plate",
               "confidence", "support", "reads", "vehicle_type", "plate_type", "direction",
               "speed_kmh", "first_seen", "last_seen", "time_local", "crop_path", "snapshot_path",
               "video_time", "merged")
EXTRA_FIELDS = ("eplate", "is_read", "corrected_by", "corrected_at", "correction_note",
                "watch_category", "watch_label", "acked_by", "acked_at")
FIELDS = BASE_FIELDS + EXTRA_FIELDS


def day_start(day):
    t = time.strptime(day, "%Y-%m-%d")
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


def next_day(day):
    t = time.strptime(day, "%Y-%m-%d")
    return time.strftime("%Y-%m-%d", time.localtime(
        time.mktime((t.tm_year, t.tm_mon, t.tm_mday + 1, 12, 0, 0, 0, 0, -1))))


def today():
    return time.strftime("%Y-%m-%d")


def _ev_sql(time_where="1=1", app="app."):
    """The events + corrections + watchlist view, restricted by time_where on e.
    app = prefix of the dashboard's own tables ("app." when ATTACHed)."""
    return f"""
    WITH ev AS (
        SELECT {', '.join('e.' + f for f in BASE_FIELDS)},
               COALESCE(c.plate, e.plate, '') AS eplate,
               CASE WHEN c.plate IS NOT NULL THEN 1
                    WHEN e.status != 'unread' AND COALESCE(e.plate, '') != '' THEN 1
                    ELSE 0 END AS is_read,
               c."user" AS corrected_by, c."at" AS corrected_at, c.note AS correction_note
        FROM events e LEFT JOIN {app}corrections c ON c.event_key = e.event_key
        WHERE {time_where}
    ), evw AS (
        SELECT ev.*, w.category AS watch_category, w.label AS watch_label,
               a."user" AS acked_by, a."at" AS acked_at
        FROM ev
        LEFT JOIN {app}watchlist w ON w.plate = ev.eplate AND w.active = 1 AND ev.is_read = 1
        LEFT JOIN {app}alert_acks a ON a.event_key = ev.event_key
    )"""


class EventData:
    APP = "app."        # where corrections / watchlist / alert_acks live

    def _ev(self, time_where="1=1"):
        return _ev_sql(time_where, self.APP)

    def __init__(self, cfg, out_dir, app_db_path):
        self.cfg = cfg
        self.out_dir = os.path.abspath(out_dir)
        self.db_path = os.path.join(self.out_dir, cfg["output"]["db"])
        self.app_db_path = os.path.abspath(app_db_path)

    def db(self):
        """Read-only connection with the app database attached, or None while
        anpr.db does not exist yet (no camera has run)."""
        if not os.path.isfile(self.db_path):
            return None
        con = sqlite3.connect(pathlib.Path(self.db_path).as_uri() + "?mode=ro", uri=True, timeout=5.0)
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("ATTACH DATABASE ? AS app", (pathlib.Path(self.app_db_path).as_uri() + "?mode=ro",))
        return con

    @staticmethod
    def _rows(cur):
        return [dict(zip(FIELDS, r)) for r in cur.fetchall()]

    # ------------------------------------------------------------------ filters

    def _range(self, q):
        """(start, end) epoch seconds from day= or from=/to= (inclusive days)."""
        day = q.get("day", "")
        start_day = q.get("from", "") or day
        end_day = q.get("to", "") or day or start_day
        start = day_start(start_day) if DAY_RE.match(start_day) else None
        end = day_start(next_day(end_day)) if DAY_RE.match(end_day) else None
        return start, end

    def _filters(self, q):
        """(time WHERE on e, outer WHERE on evw, args for both)."""
        start, end = self._range(q)
        tw, targs = ["1=1"], []
        if start is not None:
            tw.append("e.first_seen >= ?")
            targs.append(start)
        if end is not None:
            tw.append("e.first_seen < ?")
            targs.append(end)
        w, args = ["1=1"], []
        plate = norm_plate(q.get("plate", ""))
        if plate:
            w.append("(eplate LIKE ? OR plate LIKE ? OR provisional_plate LIKE ?)")
            args += [f"%{plate}%"] * 3
        if q.get("camera"):
            w.append("(camera = ? OR ',' || cameras || ',' LIKE ?)")
            args += [q["camera"], f"%,{q['camera']},%"]
        direction = q.get("direction", "")
        if direction in ("entry", "exit"):
            w.append("direction = ?")
            args.append(direction)
        elif direction == "unknown":
            w.append("COALESCE(direction, '') = ''")
        status = q.get("status", "")
        if status == "read":
            w.append("is_read = 1")
        elif status == "unread":
            w.append("is_read = 0")
        elif status == "corrected":
            w.append("corrected_by IS NOT NULL")
        watch = q.get("watch", "")
        if watch == "any":
            w.append("watch_category IS NOT NULL")
        elif watch:
            w.append("watch_category = ?")
            args.append(watch)
        if q.get("type"):
            w.append("vehicle_type = ?")
            args.append(q["type"].upper())
        if q.get("min_conf"):
            w.append("is_read = 1 AND (corrected_by IS NOT NULL OR confidence >= ?)")
            args.append(float(q["min_conf"]))
        return " AND ".join(tw), targs, " AND ".join(w), args

    ORDER = {"new": "first_seen DESC, id DESC", "old": "first_seen ASC, id ASC",
             "conf": "confidence DESC NULLS LAST, first_seen DESC",
             "lowconf": "is_read DESC, confidence ASC NULLS LAST, first_seen DESC"}

    # ------------------------------------------------------------------ queries

    def events(self, q):
        limit = max(1, min(int(q.get("limit") or 50), 500))
        offset = max(0, int(q.get("offset") or 0))
        order = self.ORDER.get(q.get("sort", "new"), self.ORDER["new"])
        con = self.db()
        if con is None:
            return {"total": 0, "rows": [], "latest_id": 0}
        try:
            tw, targs, w, args = self._filters(q)
            base = self._ev(tw)
            total = con.execute(f"{base} SELECT COUNT(*) FROM evw WHERE {w}", targs + args).fetchone()[0]
            rows = self._rows(con.execute(
                f"{base} SELECT {', '.join(FIELDS)} FROM evw WHERE {w} ORDER BY {order} LIMIT ? OFFSET ?",
                targs + args + [limit, offset]))
            latest = con.execute("SELECT MAX(id) FROM events").fetchone()[0] or 0
        finally:
            con.close()
        return {"total": total, "rows": rows, "latest_id": latest}

    def event(self, row_id):
        con = self.db()
        if con is None:
            return None
        try:
            base = self._ev("1=1")
            rows = self._rows(con.execute(f"{base} SELECT {', '.join(FIELDS)} FROM evw WHERE id = ?", (row_id,)))
            if not rows:
                return None
            ev = rows[0]
            history = []
            if ev["is_read"] and ev["eplate"]:
                history = self._rows(con.execute(
                    f"{base} SELECT {', '.join(FIELDS)} FROM evw WHERE eplate = ? AND id != ? "
                    "ORDER BY first_seen DESC LIMIT 50", (ev["eplate"], row_id)))
        finally:
            con.close()
        return {"event": ev, "history": history}

    def raw_event(self, row_id):
        """event_key and the camera's own plate, for corrections."""
        con = self.db()
        if con is None:
            return None
        try:
            row = con.execute("SELECT event_key, plate, provisional_plate FROM events WHERE id = ?",
                              (row_id,)).fetchone()
        finally:
            con.close()
        return dict(zip(("event_key", "plate", "provisional_plate"), row)) if row else None

    def event_key_exists(self, key):
        con = self.db()
        if con is None:
            return False
        try:
            return con.execute("SELECT 1 FROM events WHERE event_key = ?", (key,)).fetchone() is not None
        finally:
            con.close()

    def _count_window(self, con, start, end):
        base = self._ev("e.first_seen >= ? AND e.first_seen < ?")
        return con.execute(f"{base} SELECT COUNT(*), COALESCE(SUM(is_read), 0) FROM evw",
                           (start, end)).fetchone()

    def summary(self, q):
        day = q.get("day", "")
        if not DAY_RE.match(day):
            day = today()
        start, end = day_start(day), day_start(next_day(day))
        out = {"day": day, "total": 0, "read": 0, "unread": 0, "entry": 0, "exit": 0,
               "unique_plates": 0, "corrected": 0, "watch": {}, "alerts": 0,
               "hours": [[0, 0] for _ in range(24)], "types": [], "cameras": {},
               "last_day": None, "prev": None}
        con = self.db()
        if con is None:
            return out
        try:
            base = self._ev("e.first_seen >= ? AND e.first_seen < ?")
            rows = con.execute(
                f"{base} SELECT first_seen, is_read, eplate, direction, vehicle_type, watch_category, "
                "corrected_by, camera FROM evw", (start, end)).fetchall()
            last = con.execute("SELECT MAX(first_seen) FROM events").fetchone()[0]
            # "vs yesterday": the same part of the previous day (all of it for past days)
            prev_start = day_start(time.strftime("%Y-%m-%d", time.localtime(start - 43200)))
            now = time.time()
            prev_end = prev_start + (now - start) if start <= now < end else start
            prev_total, prev_read = self._count_window(con, prev_start, prev_end)
        finally:
            con.close()
        plates = set()
        types = {}
        for first_seen, is_read, plate, direction, vtype, watch, corrected, camera in rows:
            hour = time.localtime(first_seen).tm_hour
            out["total"] += 1
            out["read" if is_read else "unread"] += 1
            out["hours"][hour][0 if is_read else 1] += 1
            if direction in ("entry", "exit"):
                out[direction] += 1
            if is_read:
                plates.add(plate)
            if corrected:
                out["corrected"] += 1
            if watch:
                out["watch"][watch] = out["watch"].get(watch, 0) + 1
            t = vtype or "UNKNOWN"
            types[t] = types.get(t, 0) + 1
            out["cameras"][camera] = out["cameras"].get(camera, 0) + 1
        out["alerts"] = out["watch"].get("alert", 0)
        out["unique_plates"] = len(plates)
        out["types"] = sorted(types.items(), key=lambda kv: -kv[1])
        out["prev"] = {"total": prev_total, "read": prev_read, "partial": prev_end != start}
        if last:
            out["last_day"] = time.strftime("%Y-%m-%d", time.localtime(last))
        return out

    def report(self, q):
        frm, to = q.get("from", ""), q.get("to", "")
        if not (DAY_RE.match(frm) and DAY_RE.match(to)):
            raise ValueError("from and to must be YYYY-MM-DD")
        if frm > to:
            frm, to = to, frm
        start, end = day_start(frm), day_start(next_day(to))
        days = []
        d = frm
        while d <= to and len(days) <= MAX_REPORT_DAYS:
            days.append(d)
            d = next_day(d)
        if len(days) > MAX_REPORT_DAYS:
            raise ValueError(f"at most {MAX_REPORT_DAYS} days")
        per_day = {d: {"day": d, "total": 0, "read": 0, "unread": 0, "entry": 0, "exit": 0}
                   for d in days}
        heat = [[0] * 24 for _ in range(7)]       # Monday..Sunday x hour
        types, plates = {}, {}
        totals = {"total": 0, "read": 0, "unread": 0, "entry": 0, "exit": 0, "corrected": 0}
        con = self.db()
        if con is not None:
            try:
                base = self._ev("e.first_seen >= ? AND e.first_seen < ?")
                rows = con.execute(
                    f"{base} SELECT first_seen, is_read, eplate, direction, vehicle_type, watch_category, "
                    "watch_label, corrected_by FROM evw", (start, end)).fetchall()
            finally:
                con.close()
            for first_seen, is_read, plate, direction, vtype, watch, label, corrected in rows:
                lt = time.localtime(first_seen)
                day = time.strftime("%Y-%m-%d", lt)
                pd = per_day.get(day)
                if pd is None:
                    continue
                key = "read" if is_read else "unread"
                for bucket in (pd, totals):
                    bucket["total"] += 1
                    bucket[key] += 1
                    if direction in ("entry", "exit"):
                        bucket[direction] += 1
                if corrected:
                    totals["corrected"] += 1
                heat[lt.tm_wday][lt.tm_hour] += 1
                t = vtype or "UNKNOWN"
                types[t] = types.get(t, 0) + 1
                if is_read and plate:
                    p = plates.setdefault(plate, {"plate": plate, "visits": 0, "first": first_seen,
                                                  "last": first_seen, "category": watch, "label": label,
                                                  "type": vtype})
                    p["visits"] += 1
                    p["first"] = min(p["first"], first_seen)
                    p["last"] = max(p["last"], first_seen)
        hours = [sum(heat[w][h] for w in range(7)) for h in range(24)]
        busiest = max(range(24), key=lambda h: hours[h]) if totals["total"] else None
        top = sorted(plates.values(), key=lambda p: (-p["visits"], -p["last"]))[:25]
        return {"from": frm, "to": to, "days": list(per_day.values()), "totals": totals,
                "heat": heat, "hours": hours, "busiest_hour": busiest,
                "types": sorted(types.items(), key=lambda kv: -kv[1]),
                "top_plates": top, "unique_plates": len(plates),
                "avg_per_day": round(totals["total"] / max(1, len(days)), 1)}

    def alerts(self, q):
        """Watchlist 'alert' sightings: the unacknowledged ones of the last day
        (for the banner) and the recent ones (acknowledged or not)."""
        con = self.db()
        if con is None:
            return {"open": [], "recent": []}
        since = time.time() - float(q.get("hours") or 24) * 3600
        try:
            base = self._ev("e.first_seen >= ?")
            rows = self._rows(con.execute(
                f"{base} SELECT {', '.join(FIELDS)} FROM evw WHERE watch_category = 'alert' "
                "ORDER BY first_seen DESC LIMIT 100", (since,)))
        finally:
            con.close()
        return {"open": [r for r in rows if not r["acked_by"]], "recent": rows[:20]}

    def export_csv(self, q):
        cols = ("id", "time_local", "camera", "cameras", "eplate", "plate", "status", "is_read",
                "confidence", "direction", "vehicle_type", "plate_type", "watch_category",
                "watch_label", "corrected_by", "speed_kmh", "support", "reads", "crop_path",
                "snapshot_path")
        header = ("id", "time", "camera", "cameras", "plate", "camera_read", "status", "read",
                  "confidence", "direction", "vehicle_type", "plate_type", "watchlist", "watch_label",
                  "corrected_by", "speed_kmh", "support", "readings", "plate_photo", "vehicle_photo")
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(header)
        n = 0
        con = self.db()
        if con is not None:
            try:
                tw, targs, where, args = self._filters(q)
                for row in con.execute(f"{self._ev(tw)} SELECT {', '.join(cols)} FROM evw WHERE {where} "
                                       "ORDER BY first_seen", targs + args):
                    row = list(row)
                    if not row[7]:          # unread: no plate in the plate column
                        row[4] = ""
                    row[7] = "yes" if row[7] else "no"
                    w.writerow(row)
                    n += 1
            finally:
                con.close()
        return buf.getvalue(), n

    def plate_stats(self, plates):
        """{plate: (visits, last seen)} over the whole log (corrections included)."""
        plates = [p for p in plates if p]
        con = self.db() if plates else None
        if con is None:
            return {}
        try:
            out = {}
            for i in range(0, len(plates), 500):
                chunk = plates[i:i + 500]
                for plate, n, last in con.execute(
                        f"{self._ev()} SELECT eplate, COUNT(*), MAX(first_seen) FROM evw WHERE is_read = 1 "
                        f"AND eplate IN ({', '.join('?' * len(chunk))}) GROUP BY eplate", chunk):
                    out[plate] = (n, last)
        finally:
            con.close()
        return out

    def options(self):
        """Values for the filter drop-downs."""
        con = self.db()
        if con is None:
            return {"cameras": [], "types": []}
        try:
            cams = set()
            for (c,) in con.execute("SELECT DISTINCT cameras FROM events"):
                cams.update(filter(None, (c or "").split(",")))
            types = [t for (t,) in con.execute(
                "SELECT DISTINCT vehicle_type FROM events WHERE COALESCE(vehicle_type, '') != '' "
                "ORDER BY vehicle_type")]
        finally:
            con.close()
        return {"cameras": sorted(cams), "types": types}

    # ------------------------------------------------------------------ cameras

    def cameras(self):
        now = time.time()
        status_dir = os.path.join(self.out_dir, "status")
        names = [c["name"] for c in self.cfg.get("cameras", []) if c.get("enabled", True)]
        if os.path.isdir(status_dir):
            names += sorted(f[:-5] for f in os.listdir(status_dir) if f.endswith(".json"))
        seen, out = set(), []
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            data = {"camera": name, "state": "not running"}
            try:
                with open(os.path.join(status_dir, f"{name}.json"), encoding="utf-8") as f:
                    data.update(json.load(f))
            except (OSError, ValueError):
                pass
            data["age"] = now - data["updated"] if "updated" in data else None
            if data["state"] == "running" and data["age"] is not None and data["age"] > STALE_SECONDS:
                data["state"] = "not running"     # the process died without saying so
            if data["state"] == "running":
                data["health"] = "online" if data.get("connected") else "no video"
            else:
                data["health"] = "stopped" if data["state"] == "stopped" else "offline"
            preview = os.path.join(status_dir, f"{name}.jpg")
            try:
                data["preview_age"] = now - os.path.getmtime(preview)
                data["preview"] = f"status/{name}.jpg"
            except OSError:
                data["preview"] = None
            out.append(data)
        return {"cameras": out, "now": now}
