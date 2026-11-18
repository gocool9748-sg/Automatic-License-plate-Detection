"""Vehicle event log: SQLite (one row per vehicle visit) + proof images.

The pipeline never waits for the disk: it queues operations and a writer
thread applies them in order (insert provisional -> update -> finalise).
Every event has a key chosen by the pipeline, so later updates find their
row even before the insert has been written.

Duplicates: when a provisional event arrives, the writer looks for a row
with the SAME plate from this camera within events.dedupe_seconds (or from
another camera within cross_camera_dedupe_seconds). If there is one, the new
event is merged into it (that row is updated, no new row). The database is
shared by the camera processes (WAL mode), so this also works across
cameras.

Columns (table events):
    id, event_key, camera, cameras, track_id, status (provisional / final / unread),
    plate, provisional_plate, confidence, support, reads, vehicle_type, plate_type,
    direction, speed_px_s, speed_kmh, first_seen, last_seen (epoch s),
    time_local (YYYY-mm-dd HH:MM:SS of first_seen), created_at, updated_at,
    finalized_at, first_read_at, confident_read_at, crop_path, snapshot_path,
    video_time, merged (how many later sightings were merged into this row)
"""

import csv
import logging
import os
import queue
import sqlite3
import threading
import time

import cv2

log = logging.getLogger("anpr.store")

COLUMNS = (
    "id", "event_key", "camera", "cameras", "track_id", "status", "plate",
    "provisional_plate", "confidence", "support", "reads", "vehicle_type",
    "plate_type", "direction", "speed_px_s", "speed_kmh", "first_seen", "last_seen",
    "time_local", "created_at", "updated_at", "finalized_at", "first_read_at",
    "confident_read_at", "crop_path", "snapshot_path", "video_time", "merged",
)

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_key TEXT UNIQUE,
    camera TEXT, cameras TEXT, track_id INTEGER,
    status TEXT, plate TEXT, provisional_plate TEXT,
    confidence REAL, support INTEGER, reads INTEGER,
    vehicle_type TEXT, plate_type TEXT, direction TEXT,
    speed_px_s REAL, speed_kmh REAL,
    first_seen REAL, last_seen REAL, time_local TEXT,
    created_at REAL, updated_at REAL, finalized_at REAL,
    first_read_at REAL, confident_read_at REAL,
    crop_path TEXT, snapshot_path TEXT, video_time TEXT,
    merged INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS events_plate_time ON events (plate, last_seen);
CREATE INDEX IF NOT EXISTS events_time ON events (first_seen);
"""

CSV_COLUMNS = (
    "id", "time_local", "camera", "plate", "status", "confidence", "direction",
    "vehicle_type", "plate_type", "speed_kmh", "support", "reads", "crop_path",
    "snapshot_path", "video_time",
)


def connect(path, attempts=40):
    """Open the shared event database. Several camera processes start at the
    same moment; switching to WAL mode can fail at once with "database is
    locked" while another process creates the file (found running two
    cameras), so setup is retried for a few seconds."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    for attempt in range(attempts):
        con = None
        try:
            con = sqlite3.connect(path, timeout=10.0, check_same_thread=False)
            con.execute("PRAGMA busy_timeout=10000")
            con.execute("PRAGMA journal_mode=WAL")
            con.execute("PRAGMA synchronous=NORMAL")
            con.executescript(SCHEMA)
            con.commit()
            return con
        except sqlite3.OperationalError as e:
            if con is not None:
                con.close()
            if "locked" not in str(e) and "busy" not in str(e) or attempt == attempts - 1:
                raise
            time.sleep(0.05 + 0.05 * attempt)


def local_time(t):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t))


class EventStore:
    def __init__(self, db_path, *, output_dir, events_cfg, camera, evidence=True,
                 csv_mirror=True, stats=None, on_logged=None):
        self.db_path = db_path
        self.output_dir = output_dir
        self.cfg = events_cfg
        self.camera = camera
        self.evidence = evidence
        self.csv_mirror = csv_mirror
        self.stats = stats
        self.on_logged = on_logged      # callback(event dict) after a row is written
        self.q = queue.Queue()
        self.alias = {}                 # event_key -> row id
        self._reported = set()          # event keys already written once
        self._saved_quality = {}        # row id -> quality of its saved proof crop
        self.errors = 0
        self.con = connect(db_path)
        self.thread = threading.Thread(target=self._run, name="event-writer", daemon=True)
        self.thread.start()

    # -- API used by the pipeline (never blocks on the disk) --------------

    def provisional(self, key, record, images=None):
        self.q.put(("provisional", key, record, images, time.perf_counter()))

    def update(self, key, record, images=None):
        self.q.put(("update", key, record, images, time.perf_counter()))

    def final(self, key, record, images=None):
        self.q.put(("final", key, record, images, time.perf_counter()))

    def unread(self, key, record, images=None):
        self.q.put(("unread", key, record, images, time.perf_counter()))

    def flush(self, timeout=30.0):
        done = threading.Event()
        self.q.put(("flush", None, None, None, done))
        done.wait(timeout)

    def close(self):
        self.flush()
        self.q.put(None)
        self.thread.join(timeout=10)
        try:
            self.con.close()
        except Exception:
            pass

    # -- writer thread ------------------------------------------------------

    def _run(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            op, key, record, images, t_queued = item
            if op == "flush":
                t_queued.set()
                continue
            try:
                self._apply(op, key, dict(record), images, t_queued)
            except Exception as e:
                self.errors += 1
                log.exception("event %s %s failed: %s", op, key, e)

    def _apply(self, op, key, rec, images, t_queued):
        now = time.time()
        row_id = self.alias.get(key)
        new_row = False

        if row_id is None and op in ("provisional", "final"):
            row_id = self._find_duplicate(rec)
            if row_id is not None:
                self.alias[key] = row_id
                self._merge(row_id, rec, op, now)
                self._save_images(row_id, rec, images, update_only_if_better=True)
                self._commit_and_report(op, key, row_id, rec, t_queued, merged=True)
                return

        if row_id is None:
            if op == "update":
                return   # its provisional row was merged away / never written
            status = {"provisional": "provisional", "final": "final", "unread": "unread"}[op]
            rec.update(status=status, event_key=key, camera=self.camera,
                       cameras=self.camera, created_at=now, updated_at=now,
                       time_local=local_time(rec.get("first_seen") or now))
            if op in ("final", "unread"):
                rec["finalized_at"] = now
            if op == "provisional":
                rec["provisional_plate"] = rec.get("plate")
            cols = [c for c in COLUMNS if c in rec and c != "id"]
            cur = self.con.execute(
                f"INSERT INTO events ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                [rec[c] for c in cols])
            row_id = cur.lastrowid
            self.alias[key] = row_id
            new_row = True
        else:
            fields = dict(rec)
            fields["updated_at"] = now
            if op == "final":
                fields["status"] = "final"
                fields["finalized_at"] = now
            self._update(row_id, fields)

        self._save_images(row_id, rec, images, update_only_if_better=not new_row)
        self._commit_and_report(op, key, row_id, rec, t_queued, merged=False)

    def _commit_and_report(self, op, key, row_id, rec, t_queued, merged):
        self.con.commit()
        t_done = time.perf_counter()
        first_write = key not in self._reported
        self._reported.add(key)
        if self.stats is not None and first_write:
            # "log" latency = the vehicle's FIRST write (queued -> on disk).
            self.stats.add("log", t_done - t_queued)
        if op == "final" and self.csv_mirror:
            self._mirror_csv(row_id)
        if self.on_logged is not None:
            try:
                self.on_logged(op, row_id, rec, t_done, merged, first_write)
            except Exception:
                log.exception("on_logged callback failed")

    def _find_duplicate(self, rec):
        plate = rec.get("plate")
        if not plate:
            return None
        t = rec.get("first_seen") or time.time()
        same = float(self.cfg.get("dedupe_seconds", 60.0))
        cross = float(self.cfg.get("cross_camera_dedupe_seconds", 30.0))
        rows = self.con.execute(
            "SELECT id, camera, last_seen FROM events WHERE plate = ? AND status != 'unread' "
            "AND last_seen >= ? ORDER BY last_seen DESC",
            (plate, t - max(same, cross))).fetchall()
        for row_id, camera, last_seen in rows:
            gap = t - (last_seen or 0)
            if camera == self.camera and gap <= same:
                return row_id
            if camera != self.camera and cross > 0 and gap <= cross:
                return row_id
        return None

    def _merge(self, row_id, rec, op, now):
        row = self.con.execute(
            "SELECT cameras, support, reads, confidence, first_seen, last_seen, status FROM events "
            "WHERE id = ?", (row_id,)).fetchone()
        cameras, support, reads, conf, first_seen, last_seen, status = row
        cams = set(filter(None, (cameras or "").split(",")))
        cams.add(self.camera)
        fields = {
            "cameras": ",".join(sorted(cams)),
            "last_seen": max(last_seen or 0, rec.get("last_seen") or 0),
            "first_seen": min(first_seen or now, rec.get("first_seen") or now),
            "updated_at": now,
        }
        # Keep the better-supported reading of the plate's statistics.
        if (rec.get("support") or 0) > (support or 0):
            for k in ("support", "reads", "confidence", "vehicle_type", "direction",
                      "speed_px_s", "speed_kmh"):
                if k in rec:
                    fields[k] = rec[k]
        if op == "final" and status != "final":
            fields["status"] = "final"
            fields["finalized_at"] = now
        self._update(row_id, fields)
        self.con.execute("UPDATE events SET merged = COALESCE(merged, 0) + 1 WHERE id = ?", (row_id,))

    def _update(self, row_id, fields):
        cols = [c for c in fields if c in COLUMNS and c not in ("id", "event_key")]
        if not cols:
            return
        self.con.execute(
            f"UPDATE events SET {', '.join(c + ' = ?' for c in cols)} WHERE id = ?",
            [fields[c] for c in cols] + [row_id])

    # -- proof images -----------------------------------------------------

    def _save_images(self, row_id, rec, images, update_only_if_better):
        if not self.evidence or not images:
            return
        crop, snapshot, quality = images.get("crop"), images.get("snapshot"), images.get("quality", 0.0)
        if update_only_if_better:
            row = self.con.execute("SELECT crop_path FROM events WHERE id = ?", (row_id,)).fetchone()
            best = self._saved_quality.get(row_id, -1.0)
            if row and row[0] and quality <= best:
                return
        self._saved_quality[row_id] = quality

        t = rec.get("first_seen") or time.time()
        day = time.strftime("%Y-%m-%d", time.localtime(t))
        stem = f"{time.strftime('%H%M%S', time.localtime(t))}_{self.camera}_{row_id}_{rec.get('plate') or 'UNREAD'}"
        folder = os.path.join(self.output_dir, "evidence", day)
        paths = {}
        for name, image in (("crop_path", crop), ("snapshot_path", snapshot)):
            if image is None or getattr(image, "size", 0) == 0:
                continue
            path = os.path.join(folder, f"{stem}_{'plate' if name == 'crop_path' else 'vehicle'}.jpg")
            try:
                os.makedirs(folder, exist_ok=True)
                if cv2.imwrite(path, image, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                    paths[name] = os.path.relpath(path, self.output_dir).replace(os.sep, "/")
            except (OSError, cv2.error) as e:
                log.warning("could not save %s: %s", path, e)
        if paths:
            self._update(row_id, paths)

    def _mirror_csv(self, row_id):
        try:
            row = self.con.execute(f"SELECT {', '.join(CSV_COLUMNS)} FROM events WHERE id = ?",
                                   (row_id,)).fetchone()
            if not row:
                return
            data = dict(zip(CSV_COLUMNS, row))
            day = (data["time_local"] or local_time(time.time()))[:10]
            folder = os.path.join(self.output_dir, "register")
            os.makedirs(folder, exist_ok=True)
            path = os.path.join(folder, f"{day}_anpr.csv")
            new = not os.path.isfile(path)
            with open(path, "a", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
                if new:
                    w.writeheader()
                w.writerow(data)
        except OSError as e:
            log.warning("CSV mirror failed: %s", e)


def export_csv(db_path, out_path, since=None, until=None, statuses=("final", "provisional", "unread")):
    """Write events (optionally a time range, epoch seconds) to a CSV file."""
    con = connect(db_path)
    q = f"SELECT {', '.join(COLUMNS)} FROM events WHERE status IN ({', '.join('?' * len(statuses))})"
    args = list(statuses)
    if since is not None:
        q += " AND first_seen >= ?"
        args.append(since)
    if until is not None:
        q += " AND first_seen < ?"
        args.append(until)
    q += " ORDER BY first_seen"
    rows = con.execute(q, args).fetchall()
    con.close()
    with open(out_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(COLUMNS)
        w.writerows(rows)
    return len(rows)


def load_events(db_path):
    con = connect(db_path)
    rows = con.execute(f"SELECT {', '.join(COLUMNS)} FROM events ORDER BY first_seen").fetchall()
    con.close()
    return [dict(zip(COLUMNS, r)) for r in rows]
