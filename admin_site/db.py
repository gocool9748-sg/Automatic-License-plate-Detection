"""Database of the online site: Postgres on Render (DATABASE_URL), SQLite locally/tests.

Tables:
    users        the accounts (admin / operator) - the master copy the gate syncs
    sessions     sign-ins (stored by token hash)
    audit        who changed what
    gates        gate computers that synced / uploaded, and when
    meta         instance_id (new random id per fresh database - the gate uses
                 it to notice a reset), revision (bumped on every account change)
    events       vehicles uploaded by the gate (same columns as anpr.db)
    images       their plate / vehicle photos (deleted after IMAGE_DAYS)
    cameras      last status + picture of each gate camera
    watchlist, corrections, alert_acks   as in the gate dashboard

The method names match src/gate_anpr/dashboard/appdb.py, so the gate
dashboard's routes run on top of this class unchanged.
"""

import contextlib
import json
import re
import time
import uuid

from gate_anpr.dashboard.appdb import AppError, norm_plate  # noqa: F401  (one AppError for both)

from . import security

ROLES = ("admin", "operator")
CATEGORIES = ("alert", "staff", "bus", "vip")
SESSION_SECONDS = 12 * 3600
USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,32}$")
KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
EVENT_COLS = ("event_key", "camera", "cameras", "status", "plate", "provisional_plate", "confidence",
              "support", "reads", "vehicle_type", "plate_type", "direction", "speed_kmh", "first_seen",
              "last_seen", "time_local", "video_time", "merged")
NUMERIC = {"confidence", "speed_kmh", "first_seen", "last_seen"}
INTEGER = {"support", "reads", "merged"}


def _schema(pg):
    ident = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
    blob = "BYTEA" if pg else "BLOB"
    return [
        f"""CREATE TABLE IF NOT EXISTS users (
            id {ident},
            username TEXT NOT NULL,
            username_key TEXT NOT NULL UNIQUE,
            display_name TEXT NOT NULL DEFAULT '',
            role TEXT NOT NULL,
            pw_hash TEXT NOT NULL,
            active INTEGER NOT NULL DEFAULT 1,
            created_at DOUBLE PRECISION NOT NULL,
            created_by TEXT NOT NULL DEFAULT '',
            last_login DOUBLE PRECISION,
            pw_changed_at DOUBLE PRECISION)""",
        """CREATE TABLE IF NOT EXISTS sessions (
            token_hash TEXT PRIMARY KEY,
            user_id INTEGER NOT NULL,
            created_at DOUBLE PRECISION NOT NULL,
            expires_at DOUBLE PRECISION NOT NULL,
            last_seen DOUBLE PRECISION NOT NULL,
            ip TEXT NOT NULL DEFAULT '',
            user_agent TEXT NOT NULL DEFAULT '')""",
        f"""CREATE TABLE IF NOT EXISTS audit (
            id {ident},
            at DOUBLE PRECISION NOT NULL,
            user_name TEXT NOT NULL DEFAULT '',
            action TEXT NOT NULL,
            detail TEXT NOT NULL DEFAULT '',
            ip TEXT NOT NULL DEFAULT '')""",
        "CREATE INDEX IF NOT EXISTS audit_at ON audit (at)",
        """CREATE TABLE IF NOT EXISTS gates (
            name TEXT PRIMARY KEY,
            last_seen DOUBLE PRECISION NOT NULL,
            ip TEXT NOT NULL DEFAULT '',
            users INTEGER NOT NULL DEFAULT 0,
            revision INTEGER NOT NULL DEFAULT 0,
            version TEXT NOT NULL DEFAULT '')""",
        "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
        f"""CREATE TABLE IF NOT EXISTS events (
            id {ident},
            event_key TEXT NOT NULL UNIQUE,
            gate TEXT NOT NULL DEFAULT '',
            camera TEXT, cameras TEXT, status TEXT, plate TEXT, provisional_plate TEXT,
            confidence DOUBLE PRECISION, support INTEGER, reads INTEGER,
            vehicle_type TEXT, plate_type TEXT, direction TEXT, speed_kmh DOUBLE PRECISION,
            first_seen DOUBLE PRECISION, last_seen DOUBLE PRECISION, time_local TEXT,
            crop_path TEXT, snapshot_path TEXT, video_time TEXT, merged INTEGER DEFAULT 0,
            received_at DOUBLE PRECISION)""",
        "CREATE INDEX IF NOT EXISTS events_first_seen ON events (first_seen)",
        "CREATE INDEX IF NOT EXISTS events_plate ON events (plate)",
        f"""CREATE TABLE IF NOT EXISTS images (
            event_key TEXT NOT NULL, kind TEXT NOT NULL, data {blob} NOT NULL,
            created_at DOUBLE PRECISION NOT NULL, PRIMARY KEY (event_key, kind))""",
        f"""CREATE TABLE IF NOT EXISTS cameras (
            name TEXT PRIMARY KEY, gate TEXT NOT NULL DEFAULT '', data TEXT NOT NULL DEFAULT '{{}}',
            received_at DOUBLE PRECISION NOT NULL, preview {blob}, preview_at DOUBLE PRECISION)""",
        f"""CREATE TABLE IF NOT EXISTS watchlist (
            id {ident}, plate TEXT NOT NULL UNIQUE, category TEXT NOT NULL,
            label TEXT NOT NULL DEFAULT '', note TEXT NOT NULL DEFAULT '', active INTEGER NOT NULL DEFAULT 1,
            added_by TEXT NOT NULL DEFAULT '', added_at DOUBLE PRECISION NOT NULL, updated_at DOUBLE PRECISION NOT NULL)""",
        """CREATE TABLE IF NOT EXISTS corrections (
            event_key TEXT PRIMARY KEY, event_id INTEGER, plate TEXT NOT NULL,
            original_plate TEXT NOT NULL DEFAULT '', "user" TEXT NOT NULL, "at" DOUBLE PRECISION NOT NULL,
            note TEXT NOT NULL DEFAULT '')""",
        """CREATE TABLE IF NOT EXISTS alert_acks (
            event_key TEXT PRIMARY KEY, "user" TEXT NOT NULL, "at" DOUBLE PRECISION NOT NULL)""",
    ]


USER_COLS = ("id", "username", "display_name", "role", "active", "created_at", "created_by",
             "last_login", "pw_changed_at")


class Conn:
    """A connection whose SQL always uses '?' placeholders."""

    def __init__(self, raw, pg):
        self.raw, self.pg = raw, pg

    def execute(self, sql, args=()):
        if self.pg:
            sql = sql.replace("?", "%s")
        cur = self.raw.cursor()
        cur.execute(sql, tuple(args))
        return cur

    def close(self):
        """For code that opens a connection and closes it itself (the event queries)."""
        try:
            self.raw.commit()
        finally:
            self.raw.close()

    def one(self, sql, args=()):
        return self.execute(sql, args).fetchone()

    def all(self, sql, args=()):
        return self.execute(sql, args).fetchall()

    def scalar(self, sql, args=()):
        row = self.one(sql, args)
        return row[0] if row else None


class AccountDB:
    def __init__(self, url):
        self.url = url
        self.pg = url.startswith(("postgres://", "postgresql://"))
        if not self.pg:
            self.path = url[len("sqlite:///"):] if url.startswith("sqlite:///") else url
        with self.conn() as c:
            for stmt in _schema(self.pg):
                c.execute(stmt)
            if c.scalar("SELECT value FROM meta WHERE key = 'instance_id'") is None:
                c.execute("INSERT INTO meta (key, value) VALUES ('instance_id', ?)", (uuid.uuid4().hex,))
                c.execute("INSERT INTO meta (key, value) VALUES ('revision', '0')")

    def open(self):
        """A connection the caller closes (Conn.close)."""
        if self.pg:
            import psycopg
            raw = psycopg.connect(self.url, connect_timeout=10)
        else:
            import sqlite3
            raw = sqlite3.connect(self.path, timeout=10)
            raw.execute("PRAGMA busy_timeout=10000")
        return Conn(raw, self.pg)

    @contextlib.contextmanager
    def conn(self):
        c = self.open()
        raw = c.raw
        try:
            yield c
            raw.commit()
        except Exception:
            raw.rollback()
            raise
        finally:
            raw.close()

    def ping(self):
        with self.conn() as c:
            return c.scalar("SELECT 1") == 1

    # ------------------------------------------------------------------ meta

    def meta(self):
        with self.conn() as c:
            return dict(c.all("SELECT key, value FROM meta"))

    @staticmethod
    def _bump(c):
        c.execute("UPDATE meta SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT) WHERE key = 'revision'")

    # ------------------------------------------------------------------ users

    def users(self):
        with self.conn() as c:
            rows = c.all(f"SELECT {', '.join(USER_COLS)} FROM users ORDER BY username_key")
        return [dict(zip(USER_COLS, r)) for r in rows]

    def user(self, user_id):
        with self.conn() as c:
            row = c.one(f"SELECT {', '.join(USER_COLS)} FROM users WHERE id = ?", (user_id,))
        return dict(zip(USER_COLS, row)) if row else None

    def has_users(self):
        with self.conn() as c:
            return (c.scalar("SELECT COUNT(*) FROM users") or 0) > 0

    def create_user(self, username, password, role="operator", display_name="", created_by=""):
        username = (username or "").strip()
        if not USERNAME_RE.match(username):
            raise AppError("User name: 2-32 letters, digits, dot, dash or underscore.")
        if role not in ROLES:
            raise AppError("Role must be admin or operator.")
        problem = security.password_problem(password or "")
        if problem:
            raise AppError(problem)
        now = time.time()
        with self.conn() as c:
            if c.scalar("SELECT id FROM users WHERE username_key = ?", (username.lower(),)) is not None:
                raise AppError(f"A user named {username} already exists.")
            uid = c.scalar(
                "INSERT INTO users (username, username_key, display_name, role, pw_hash, active, created_at, "
                "created_by, pw_changed_at) VALUES (?, ?, ?, ?, ?, 1, ?, ?, ?) RETURNING id",
                (username, username.lower(), (display_name or "").strip()[:64] or username, role,
                 security.hash_password(password), now, created_by, now))
            self._bump(c)
            return uid

    def _other_admins(self, c, user_id):
        return c.scalar("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1 AND id != ?", (user_id,)) or 0

    def update_user(self, user_id, *, display_name=None, role=None, active=None):
        with self.conn() as c:
            row = c.one("SELECT role, active FROM users WHERE id = ?", (user_id,))
            if not row:
                raise AppError("No such user.")
            new_role = role if role is not None else row[0]
            new_active = int(bool(active)) if active is not None else row[1]
            if new_role not in ROLES:
                raise AppError("Role must be admin or operator.")
            if row[0] == "admin" and row[1] and (new_role != "admin" or not new_active) \
                    and not self._other_admins(c, user_id):
                raise AppError("This is the last active admin - make someone else admin first.")
            c.execute("UPDATE users SET role = ?, active = ? WHERE id = ?", (new_role, new_active, user_id))
            if display_name is not None:
                c.execute("UPDATE users SET display_name = ? WHERE id = ?", (display_name.strip()[:64], user_id))
            if not new_active:
                c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            self._bump(c)

    def delete_user(self, user_id):
        with self.conn() as c:
            row = c.one("SELECT role, active FROM users WHERE id = ?", (user_id,))
            if not row:
                raise AppError("No such user.")
            if row[0] == "admin" and row[1] and not self._other_admins(c, user_id):
                raise AppError("This is the last active admin - it cannot be deleted.")
            c.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            c.execute("DELETE FROM users WHERE id = ?", (user_id,))
            self._bump(c)

    def set_password(self, user_id, password, keep_token_hash=None):
        problem = security.password_problem(password or "")
        if problem:
            raise AppError(problem)
        with self.conn() as c:
            c.execute("UPDATE users SET pw_hash = ?, pw_changed_at = ? WHERE id = ?",
                      (security.hash_password(password), time.time(), user_id))
            c.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, keep_token_hash or ""))
            self._bump(c)

    def check_login(self, username, password):
        with self.conn() as c:
            row = c.one(f"SELECT {', '.join(USER_COLS)}, pw_hash FROM users WHERE username_key = ?",
                        ((username or "").strip().lower(),))
        ok = security.check_password(password or "", row[-1] if row else security.DUMMY_HASH)
        if not row or not ok or not row[4]:
            return None
        return dict(zip(USER_COLS, row[:-1]))

    def check_password(self, user_id, password):
        with self.conn() as c:
            stored = c.scalar("SELECT pw_hash FROM users WHERE id = ?", (user_id,))
        return bool(stored) and security.check_password(password or "", stored)

    def export_users(self):
        """Everything a gate needs to check sign-ins (hashes, never passwords)."""
        with self.conn() as c:
            rows = c.all("SELECT username, display_name, role, active, pw_hash, created_at, pw_changed_at "
                         "FROM users ORDER BY username_key")
        keys = ("username", "display_name", "role", "active", "pw_hash", "created_at", "pw_changed_at")
        return [dict(zip(keys, r)) for r in rows]

    # ------------------------------------------------------------------ sessions

    def create_session(self, user_id, ip="", user_agent="", seconds=SESSION_SECONDS):
        token = security.new_token()
        now = time.time()
        with self.conn() as c:
            c.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            c.execute("INSERT INTO sessions (token_hash, user_id, created_at, expires_at, last_seen, ip, user_agent) "
                      "VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (security.token_hash(token), user_id, now, now + seconds, now, ip, (user_agent or "")[:200]))
            c.execute("UPDATE users SET last_login = ? WHERE id = ?", (now, user_id))
        return token

    def session_user(self, token):
        if not token:
            return None, None
        th = security.token_hash(token)
        now = time.time()
        with self.conn() as c:
            row = c.one(f"SELECT {', '.join('u.' + k for k in USER_COLS)}, s.last_seen FROM sessions s "
                        "JOIN users u ON u.id = s.user_id WHERE s.token_hash = ? AND s.expires_at > ? AND u.active = 1",
                        (th, now))
            if not row:
                return None, None
            if now - row[-1] > 60:
                c.execute("UPDATE sessions SET last_seen = ? WHERE token_hash = ?", (now, th))
        return dict(zip(USER_COLS, row[:-1])), th

    def end_session(self, token):
        if token:
            with self.conn() as c:
                c.execute("DELETE FROM sessions WHERE token_hash = ?", (security.token_hash(token),))

    def end_other_sessions(self, user_id, keep):
        with self.conn() as c:
            return c.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?", (user_id, keep or "")).rowcount

    def sessions(self, user_id):
        with self.conn() as c:
            rows = c.all("SELECT token_hash, created_at, last_seen, ip, user_agent FROM sessions "
                         "WHERE user_id = ? AND expires_at > ? ORDER BY last_seen DESC", (user_id, time.time()))
        return [dict(zip(("token_hash", "created_at", "last_seen", "ip", "user_agent"), r)) for r in rows]

    def session_counts(self):
        with self.conn() as c:
            return dict(c.all("SELECT user_id, COUNT(*) FROM sessions WHERE expires_at > ? GROUP BY user_id",
                              (time.time(),)))

    # ------------------------------------------------------------------ gates / audit

    def gate_seen(self, name, ip, users, revision, version):
        now = time.time()
        with self.conn() as c:
            if c.scalar("SELECT name FROM gates WHERE name = ?", (name,)) is None:
                c.execute("INSERT INTO gates (name, last_seen, ip, users, revision, version) VALUES (?, ?, ?, ?, ?, ?)",
                          (name, now, ip, users, revision, version))
                return True
            c.execute("UPDATE gates SET last_seen = ?, ip = ?, users = ?, revision = ?, version = ? WHERE name = ?",
                      (now, ip, users, revision, version, name))
            return False

    def gates(self):
        with self.conn() as c:
            rows = c.all("SELECT name, last_seen, ip, users, revision, version FROM gates ORDER BY last_seen DESC")
        return [dict(zip(("name", "last_seen", "ip", "users", "revision", "version"), r)) for r in rows]

    def forget_gate(self, name):
        with self.conn() as c:
            c.execute("DELETE FROM gates WHERE name = ?", (name,))

    site_label = ""     # set by the server: "accounts site" / "monitoring site"

    def audit(self, user, action, detail="", ip=""):
        if not detail and action in ("login", "logout"):
            detail = self.site_label
        with self.conn() as c:
            c.execute("INSERT INTO audit (at, user_name, action, detail, ip) VALUES (?, ?, ?, ?, ?)",
                      (time.time(), user or "", action, str(detail)[:500], ip or ""))

    def audit_log(self, *, user="", action="", limit=50, offset=0):
        where, args = "1=1", []
        if user:
            where += " AND user_name = ?"
            args.append(user)
        if action:
            where += " AND action LIKE ?"
            args.append(action + "%")
        with self.conn() as c:
            total = c.scalar(f"SELECT COUNT(*) FROM audit WHERE {where}", args)
            rows = c.all(f"SELECT id, at, user_name, action, detail, ip FROM audit WHERE {where} "
                         "ORDER BY at DESC, id DESC LIMIT ? OFFSET ?", args + [limit, offset])
            actions = [r[0] for r in c.all("SELECT DISTINCT action FROM audit ORDER BY action")]
        return {"total": total, "actions": actions,
                "rows": [dict(zip(("id", "at", "user", "action", "detail", "ip"), r)) for r in rows]}

    # ------------------------------------------------------------------ watchlist / corrections / alerts
    # (same names and arguments as gate_anpr.dashboard.appdb.AppDB)

    WATCH_COLS = ("id", "plate", "category", "label", "note", "active", "added_by", "added_at", "updated_at")

    def watchlist(self):
        with self.conn() as c:
            rows = c.all(f"SELECT {', '.join(self.WATCH_COLS)} FROM watchlist "
                         "ORDER BY CASE WHEN category = 'alert' THEN 0 ELSE 1 END, plate")
        return [dict(zip(self.WATCH_COLS, r)) for r in rows]

    def watch_entry(self, entry_id):
        with self.conn() as c:
            row = c.one(f"SELECT {', '.join(self.WATCH_COLS)} FROM watchlist WHERE id = ?", (entry_id,))
        return dict(zip(self.WATCH_COLS, row)) if row else None

    def save_watch(self, *, plate, category, label="", note="", active=True, user="", entry_id=None):
        plate = norm_plate(plate)
        if not 4 <= len(plate) <= 12:
            raise AppError("Enter a plate number (4-12 letters and digits).")
        if category not in CATEGORIES:
            raise AppError("Pick a category.")
        now = time.time()
        args = (plate, category, (label or "").strip()[:80], (note or "").strip()[:500], int(bool(active)))
        with self.conn() as c:
            other = c.scalar("SELECT id FROM watchlist WHERE plate = ?", (plate,))
            if other is not None and other != entry_id:
                raise AppError(f"{plate} is already on the watchlist.")
            if entry_id is None:
                return c.scalar("INSERT INTO watchlist (plate, category, label, note, active, added_by, added_at, "
                                "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?) RETURNING id", args + (user, now, now))
            if not c.execute("UPDATE watchlist SET plate = ?, category = ?, label = ?, note = ?, active = ?, "
                             "updated_at = ? WHERE id = ?", args + (now, entry_id)).rowcount:
                raise AppError("That watchlist entry no longer exists.")
            return entry_id

    def delete_watch(self, entry_id):
        with self.conn() as c:
            c.execute("DELETE FROM watchlist WHERE id = ?", (entry_id,))

    def set_correction(self, event_key, event_id, plate, original, user, note=""):
        plate = norm_plate(plate)
        if not 4 <= len(plate) <= 12:
            raise AppError("Enter the plate as letters and digits (4-12).")
        with self.conn() as c:
            c.execute("DELETE FROM corrections WHERE event_key = ?", (event_key,))
            c.execute('INSERT INTO corrections (event_key, event_id, plate, original_plate, "user", "at", note) '
                      "VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (event_key, event_id, plate, original or "", user, time.time(), (note or "").strip()[:200]))
        return plate

    def remove_correction(self, event_key):
        with self.conn() as c:
            return c.execute("DELETE FROM corrections WHERE event_key = ?", (event_key,)).rowcount

    def ack_alert(self, event_key, user):
        with self.conn() as c:
            c.execute('INSERT INTO alert_acks (event_key, "user", "at") VALUES (?, ?, ?) '
                      "ON CONFLICT (event_key) DO NOTHING", (event_key, user, time.time()))

    # ------------------------------------------------------------------ uploads from the gate

    def ingest_events(self, gate, events):
        """Insert / update vehicles by event_key. events: dicts with the
        EVENT_COLS and optionally images {"crop": bytes, "snapshot": bytes}."""
        now = time.time()
        stored = 0
        with self.conn() as c:
            for ev in events:
                key = str(ev.get("event_key", ""))
                if not KEY_RE.match(key):
                    continue
                vals = {}
                for col in EVENT_COLS:
                    v = ev.get(col)
                    if v is not None and col in NUMERIC:
                        v = float(v)
                    elif v is not None and col in INTEGER:
                        v = int(v)
                    elif v is not None:
                        v = str(v)[:200]
                    vals[col] = v
                images = ev.get("images") or {}
                for kind in ("crop", "snapshot"):
                    data = images.get(kind)
                    if data:
                        c.execute("DELETE FROM images WHERE event_key = ? AND kind = ?", (key, kind))
                        c.execute("INSERT INTO images (event_key, kind, data, created_at) VALUES (?, ?, ?, ?)",
                                  (key, kind, data, now))
                        vals[f"{kind}_path" if kind == "crop" else "snapshot_path"] = f"img/{key}/{kind}"
                cols = list(vals) + ["gate", "received_at"]
                args = list(vals.values()) + [gate, now]
                updates = ", ".join(
                    f"{col} = COALESCE(excluded.{col}, events.{col})" if col.endswith("_path") else f"{col} = excluded.{col}"
                    for col in cols if col != "event_key")
                c.execute(f"INSERT INTO events ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
                          f"ON CONFLICT (event_key) DO UPDATE SET {updates}", args)
                stored += 1
        return stored

    def ingest_cameras(self, gate, cameras):
        now = time.time()
        with self.conn() as c:
            for cam in cameras:
                name = str(cam.get("camera", ""))
                if not re.match(r"^[\w. -]{1,64}$", name):
                    continue
                data = json.dumps(cam.get("status") or {})[:4000]
                if c.scalar("SELECT name FROM cameras WHERE name = ?", (name,)) is None:
                    c.execute("INSERT INTO cameras (name, gate, data, received_at) VALUES (?, ?, ?, ?)",
                              (name, gate, data, now))
                else:
                    c.execute("UPDATE cameras SET gate = ?, data = ?, received_at = ? WHERE name = ?",
                              (gate, data, now, name))
                if cam.get("preview"):
                    c.execute("UPDATE cameras SET preview = ?, preview_at = ? WHERE name = ?",
                              (cam["preview"], now, name))

    def camera_rows(self):
        with self.conn() as c:
            rows = c.all("SELECT name, gate, data, received_at, preview_at FROM cameras ORDER BY name")
        return [dict(zip(("name", "gate", "data", "received_at", "preview_at"), r)) for r in rows]

    def image(self, event_key, kind):
        with self.conn() as c:
            data = c.scalar("SELECT data FROM images WHERE event_key = ? AND kind = ?", (event_key, kind))
        return bytes(data) if data is not None else None

    def preview(self, name):
        with self.conn() as c:
            data = c.scalar("SELECT preview FROM cameras WHERE name = ?", (name,))
        return bytes(data) if data is not None else None

    def forget_camera(self, name):
        with self.conn() as c:
            c.execute("DELETE FROM cameras WHERE name = ?", (name,))

    def prune(self, image_days, event_days):
        """Free the (1 GB, free plan) database: photos after image_days,
        vehicles after event_days."""
        now = time.time()
        with self.conn() as c:
            img_cut = now - image_days * 86400
            n_img = c.execute("DELETE FROM images WHERE created_at < ?", (img_cut,)).rowcount
            c.execute("UPDATE events SET crop_path = NULL, snapshot_path = NULL WHERE first_seen < ? "
                      "AND (crop_path IS NOT NULL OR snapshot_path IS NOT NULL)", (img_cut,))
            ev_cut = now - event_days * 86400
            for t in ("corrections", "alert_acks"):
                c.execute(f"DELETE FROM {t} WHERE event_key IN (SELECT event_key FROM events WHERE first_seen < ?)", (ev_cut,))
            n_ev = c.execute("DELETE FROM events WHERE first_seen < ?", (ev_cut,)).rowcount
        return n_img, n_ev

    def size_bytes(self):
        with self.conn() as c:
            if self.pg:
                return c.scalar("SELECT pg_database_size(current_database())")
            return (c.scalar("PRAGMA page_count") or 0) * (c.scalar("PRAGMA page_size") or 0)

    def counts(self):
        with self.conn() as c:
            return {"events": c.scalar("SELECT COUNT(*) FROM events") or 0,
                    "images": c.scalar("SELECT COUNT(*) FROM images") or 0}
