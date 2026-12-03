"""The dashboard's own database (outputs/dashboard.db by default).

Everything the dashboard writes lives here, never in anpr.db (which stays the
camera processes' file, opened read-only by the dashboard):

    users        accounts (role admin / operator), PBKDF2 password hashes
    sessions     logins, stored by token hash, survive a dashboard restart
    watchlist    plates to alert on / staff / buses / VIPs
    corrections  plate fixes typed by an operator (keyed by the event_key)
    alert_acks   which watchlist alerts have been acknowledged, and by whom
    audit        who did what, when, from where
    meta         account-sync status (when linked to the account site)
"""

import contextlib
import os
import re
import sqlite3
import time

from . import security

ROLES = ("admin", "operator")
CATEGORIES = ("alert", "staff", "bus", "vip")
SESSION_SECONDS = 12 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    display_name TEXT NOT NULL DEFAULT '',
    role TEXT NOT NULL CHECK (role IN ('admin', 'operator')),
    pw_hash TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1,
    created_at REAL NOT NULL,
    created_by TEXT NOT NULL DEFAULT '',
    last_login REAL,
    pw_changed_at REAL
);
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    last_seen REAL NOT NULL,
    ip TEXT NOT NULL DEFAULT '',
    user_agent TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS watchlist (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    plate TEXT NOT NULL UNIQUE,
    category TEXT NOT NULL CHECK (category IN ('alert', 'staff', 'bus', 'vip')),
    label TEXT NOT NULL DEFAULT '',
    note TEXT NOT NULL DEFAULT '',
    active INTEGER NOT NULL DEFAULT 1,
    added_by TEXT NOT NULL DEFAULT '',
    added_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS corrections (
    event_key TEXT PRIMARY KEY,
    event_id INTEGER,
    plate TEXT NOT NULL,
    original_plate TEXT NOT NULL DEFAULT '',
    user TEXT NOT NULL,
    at REAL NOT NULL,
    note TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS corrections_plate ON corrections (plate);
CREATE TABLE IF NOT EXISTS alert_acks (
    event_key TEXT PRIMARY KEY,
    user TEXT NOT NULL,
    at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    at REAL NOT NULL,
    user TEXT NOT NULL DEFAULT '',
    action TEXT NOT NULL,
    detail TEXT NOT NULL DEFAULT '',
    ip TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS audit_at ON audit (at);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
"""

USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,32}$")


class AppError(ValueError):
    """A request the user can fix (shown to them as is)."""


def norm_plate(text):
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def _user_dict(row):
    if row is None:
        return None
    keys = ("id", "username", "display_name", "role", "active", "created_at", "created_by",
            "last_login", "pw_changed_at")
    return dict(zip(keys, row))


USER_COLS = "id, username, display_name, role, active, created_at, created_by, last_login, pw_changed_at"


class AppDB:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with self.conn() as con:
            con.execute("PRAGMA journal_mode=WAL")
            con.executescript(SCHEMA)

    @contextlib.contextmanager
    def conn(self):
        con = sqlite3.connect(self.path, timeout=10.0)
        con.execute("PRAGMA busy_timeout=10000")
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        finally:
            con.close()

    # ------------------------------------------------------------------ users

    def users(self):
        with self.conn() as con:
            rows = con.execute(f"SELECT {USER_COLS} FROM users ORDER BY username COLLATE NOCASE").fetchall()
        return [_user_dict(r) for r in rows]

    def user(self, user_id):
        with self.conn() as con:
            return _user_dict(con.execute(f"SELECT {USER_COLS} FROM users WHERE id = ?",
                                          (user_id,)).fetchone())

    def user_by_name(self, username):
        with self.conn() as con:
            return _user_dict(con.execute(f"SELECT {USER_COLS} FROM users WHERE username = ?",
                                          (username,)).fetchone())

    def has_users(self):
        with self.conn() as con:
            return con.execute("SELECT COUNT(*) FROM users").fetchone()[0] > 0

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
        try:
            with self.conn() as con:
                cur = con.execute(
                    "INSERT INTO users (username, display_name, role, pw_hash, active, created_at, "
                    "created_by, pw_changed_at) VALUES (?, ?, ?, ?, 1, ?, ?, ?)",
                    (username, (display_name or "").strip()[:64] or username, role,
                     security.hash_password(password), now, created_by, now))
                return cur.lastrowid
        except sqlite3.IntegrityError:
            raise AppError(f"A user named {username} already exists.") from None

    def _other_active_admins(self, con, user_id):
        return con.execute("SELECT COUNT(*) FROM users WHERE role = 'admin' AND active = 1 AND id != ?",
                           (user_id,)).fetchone()[0]

    def update_user(self, user_id, *, display_name=None, role=None, active=None):
        with self.conn() as con:
            row = con.execute("SELECT role, active FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row:
                raise AppError("No such user.")
            new_role = role if role is not None else row[0]
            new_active = int(active) if active is not None else row[1]
            if new_role not in ROLES:
                raise AppError("Role must be admin or operator.")
            if (row[0] == "admin" and row[1]) and (new_role != "admin" or not new_active) \
                    and not self._other_active_admins(con, user_id):
                raise AppError("This is the last active admin - make someone else admin first.")
            fields = {"role": new_role, "active": new_active}
            if display_name is not None:
                fields["display_name"] = display_name.strip()[:64]
            con.execute(f"UPDATE users SET {', '.join(k + ' = ?' for k in fields)} WHERE id = ?",
                        list(fields.values()) + [user_id])
            if not new_active:
                con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))

    def delete_user(self, user_id):
        with self.conn() as con:
            row = con.execute("SELECT role, active FROM users WHERE id = ?", (user_id,)).fetchone()
            if not row:
                raise AppError("No such user.")
            if row[0] == "admin" and row[1] and not self._other_active_admins(con, user_id):
                raise AppError("This is the last active admin - it cannot be deleted.")
            con.execute("DELETE FROM sessions WHERE user_id = ?", (user_id,))
            con.execute("DELETE FROM users WHERE id = ?", (user_id,))

    def set_password(self, user_id, password, *, end_sessions=True, keep_token_hash=None):
        problem = security.password_problem(password or "")
        if problem:
            raise AppError(problem)
        with self.conn() as con:
            con.execute("UPDATE users SET pw_hash = ?, pw_changed_at = ? WHERE id = ?",
                        (security.hash_password(password), time.time(), user_id))
            if end_sessions:
                con.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                            (user_id, keep_token_hash or ""))

    def check_login(self, username, password):
        """The user dict for a right name + password of an active account, else None."""
        with self.conn() as con:
            row = con.execute(f"SELECT {USER_COLS}, pw_hash FROM users WHERE username = ?",
                              ((username or "").strip(),)).fetchone()
        ok = security.check_password(password or "", row[-1] if row else security.DUMMY_HASH)
        if not row or not ok or not row[4]:
            return None
        return _user_dict(row[:-1])

    def check_password(self, user_id, password):
        with self.conn() as con:
            row = con.execute("SELECT pw_hash FROM users WHERE id = ?", (user_id,)).fetchone()
        return bool(row) and security.check_password(password or "", row[0])

    def replace_users(self, users, source="account site"):
        """Make the local accounts exactly the account site's list (by user
        name). Anyone whose password, role or active flag changed - or who is
        no longer on the list - is signed out. Returns what changed."""
        for u in users:
            if not USERNAME_RE.match(str(u.get("username", ""))) or u.get("role") not in ROLES                     or not str(u.get("pw_hash", "")).startswith("pbkdf2_sha256$"):
                raise AppError(f"invalid account in the list: {u.get('username')!r}")
        if not any(u["role"] == "admin" and u.get("active") for u in users):
            raise AppError("the list has no active admin")
        out = {"added": 0, "updated": 0, "removed": 0, "signed_out": 0}
        now = time.time()
        with self.conn() as con:
            local = {r[1].lower(): r for r in con.execute(
                "SELECT id, username, display_name, role, pw_hash, active FROM users")}
            seen = set()
            for u in users:
                key = u["username"].lower()
                seen.add(key)
                display = str(u.get("display_name") or u["username"])[:64]
                active = 1 if u.get("active") else 0
                row = local.get(key)
                if row is None:
                    con.execute(
                        "INSERT INTO users (username, display_name, role, pw_hash, active, created_at, created_by, "
                        "pw_changed_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                        (u["username"], display, u["role"], u["pw_hash"], active,
                         u.get("created_at") or now, source, u.get("pw_changed_at") or now))
                    out["added"] += 1
                    continue
                uid, _, old_display, old_role, old_hash, old_active = row
                auth_changed = (old_hash, old_role, old_active) != (u["pw_hash"], u["role"], active)
                if auth_changed or old_display != display or row[1] != u["username"]:
                    con.execute("UPDATE users SET username = ?, display_name = ?, role = ?, pw_hash = ?, active = ?, "
                                "pw_changed_at = COALESCE(?, pw_changed_at) WHERE id = ?",
                                (u["username"], display, u["role"], u["pw_hash"], active, u.get("pw_changed_at"), uid))
                    out["updated"] += 1
                if auth_changed:
                    out["signed_out"] += con.execute("DELETE FROM sessions WHERE user_id = ?", (uid,)).rowcount
            for key, row in local.items():
                if key not in seen:
                    out["signed_out"] += con.execute("DELETE FROM sessions WHERE user_id = ?", (row[0],)).rowcount
                    con.execute("DELETE FROM users WHERE id = ?", (row[0],))
                    out["removed"] += 1
        return out

    # ------------------------------------------------------------------ meta (account sync status)

    def get_meta(self):
        with self.conn() as con:
            return dict(con.execute("SELECT key, value FROM meta").fetchall())

    def set_meta(self, **values):
        with self.conn() as con:
            for k, v in values.items():
                con.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (k, "" if v is None else str(v)))

    # ------------------------------------------------------------------ sessions

    def create_session(self, user_id, ip="", user_agent="", seconds=SESSION_SECONDS):
        token = security.new_token()
        now = time.time()
        with self.conn() as con:
            con.execute("DELETE FROM sessions WHERE expires_at < ?", (now,))
            con.execute("INSERT INTO sessions VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (security.token_hash(token), user_id, now, now + seconds, now, ip,
                         (user_agent or "")[:200]))
            con.execute("UPDATE users SET last_login = ? WHERE id = ?", (now, user_id))
        return token

    def session_user(self, token):
        """(user dict, token hash) for a valid session of an active user, else (None, None)."""
        if not token:
            return None, None
        th = security.token_hash(token)
        now = time.time()
        with self.conn() as con:
            row = con.execute(
                f"SELECT {', '.join('u.' + c.strip() for c in USER_COLS.split(','))}, s.last_seen "
                "FROM sessions s JOIN users u ON u.id = s.user_id "
                "WHERE s.token_hash = ? AND s.expires_at > ? AND u.active = 1", (th, now)).fetchone()
            if not row:
                return None, None
            if now - row[-1] > 60:
                con.execute("UPDATE sessions SET last_seen = ? WHERE token_hash = ?", (now, th))
        return _user_dict(row[:-1]), th

    def end_session(self, token):
        if token:
            with self.conn() as con:
                con.execute("DELETE FROM sessions WHERE token_hash = ?", (security.token_hash(token),))

    def end_other_sessions(self, user_id, keep_token_hash):
        with self.conn() as con:
            cur = con.execute("DELETE FROM sessions WHERE user_id = ? AND token_hash != ?",
                              (user_id, keep_token_hash or ""))
            return cur.rowcount

    def sessions(self, user_id):
        with self.conn() as con:
            rows = con.execute(
                "SELECT token_hash, created_at, last_seen, ip, user_agent FROM sessions "
                "WHERE user_id = ? AND expires_at > ? ORDER BY last_seen DESC",
                (user_id, time.time())).fetchall()
        return [dict(zip(("token_hash", "created_at", "last_seen", "ip", "user_agent"), r)) for r in rows]

    # ------------------------------------------------------------------ watchlist

    WATCH_COLS = ("id", "plate", "category", "label", "note", "active", "added_by", "added_at", "updated_at")

    def watchlist(self):
        with self.conn() as con:
            rows = con.execute(f"SELECT {', '.join(self.WATCH_COLS)} FROM watchlist "
                               "ORDER BY category = 'alert' DESC, plate").fetchall()
        return [dict(zip(self.WATCH_COLS, r)) for r in rows]

    def watch_entry(self, entry_id):
        with self.conn() as con:
            row = con.execute(f"SELECT {', '.join(self.WATCH_COLS)} FROM watchlist WHERE id = ?",
                              (entry_id,)).fetchone()
        return dict(zip(self.WATCH_COLS, row)) if row else None

    def save_watch(self, *, plate, category, label="", note="", active=True, user="", entry_id=None):
        plate = norm_plate(plate)
        if not 4 <= len(plate) <= 12:
            raise AppError("Enter a plate number (4-12 letters and digits).")
        if category not in CATEGORIES:
            raise AppError("Pick a category.")
        now = time.time()
        args = (plate, category, (label or "").strip()[:80], (note or "").strip()[:500], int(bool(active)))
        try:
            with self.conn() as con:
                if entry_id is None:
                    cur = con.execute(
                        "INSERT INTO watchlist (plate, category, label, note, active, added_by, added_at, "
                        "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)", args + (user, now, now))
                    return cur.lastrowid
                cur = con.execute("UPDATE watchlist SET plate = ?, category = ?, label = ?, note = ?, "
                                  "active = ?, updated_at = ? WHERE id = ?", args + (now, entry_id))
                if not cur.rowcount:
                    raise AppError("That watchlist entry no longer exists.")
                return entry_id
        except sqlite3.IntegrityError:
            raise AppError(f"{plate} is already on the watchlist.") from None

    def delete_watch(self, entry_id):
        with self.conn() as con:
            con.execute("DELETE FROM watchlist WHERE id = ?", (entry_id,))

    # ------------------------------------------------------------------ corrections / alerts

    def set_correction(self, event_key, event_id, plate, original, user, note=""):
        plate = norm_plate(plate)
        if not 4 <= len(plate) <= 12:
            raise AppError("Enter the plate as letters and digits (4-12).")
        with self.conn() as con:
            con.execute("INSERT OR REPLACE INTO corrections VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (event_key, event_id, plate, original or "", user, time.time(),
                         (note or "").strip()[:200]))
        return plate

    def remove_correction(self, event_key):
        with self.conn() as con:
            return con.execute("DELETE FROM corrections WHERE event_key = ?", (event_key,)).rowcount

    def ack_alert(self, event_key, user):
        with self.conn() as con:
            con.execute("INSERT OR IGNORE INTO alert_acks VALUES (?, ?, ?)", (event_key, user, time.time()))

    # ------------------------------------------------------------------ audit

    def audit(self, user, action, detail="", ip=""):
        with self.conn() as con:
            con.execute("INSERT INTO audit (at, user, action, detail, ip) VALUES (?, ?, ?, ?, ?)",
                        (time.time(), user or "", action, str(detail)[:500], ip or ""))

    def audit_log(self, *, user="", action="", limit=50, offset=0):
        sql, args = "1=1", []
        if user:
            sql += " AND user = ?"
            args.append(user)
        if action:
            sql += " AND action LIKE ?"
            args.append(action + "%")
        with self.conn() as con:
            total = con.execute(f"SELECT COUNT(*) FROM audit WHERE {sql}", args).fetchone()[0]
            rows = con.execute(f"SELECT id, at, user, action, detail, ip FROM audit WHERE {sql} "
                               "ORDER BY at DESC, id DESC LIMIT ? OFFSET ?",
                               args + [limit, offset]).fetchall()
            actions = [r[0] for r in con.execute("SELECT DISTINCT action FROM audit ORDER BY action")]
        return {"total": total, "actions": actions,
                "rows": [dict(zip(("id", "at", "user", "action", "detail", "ip"), r)) for r in rows]}
