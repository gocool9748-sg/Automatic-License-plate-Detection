"""Account database: Postgres on Render (DATABASE_URL), SQLite for local runs/tests.

Tables:
    users     the accounts (admin / operator) - the master copy the gate syncs
    sessions  sign-ins to this site (stored by token hash)
    audit     who changed what
    gates     gate dashboards that synced, and when
    meta      instance_id (new random id per fresh database - the gate uses it
              to notice that the database was reset), revision (bumped on
              every account change)
"""

import contextlib
import re
import time
import uuid

from . import security

ROLES = ("admin", "operator")
SESSION_SECONDS = 12 * 3600
USERNAME_RE = re.compile(r"^[A-Za-z0-9._-]{2,32}$")


class AppError(ValueError):
    """A problem the user can fix; the message is shown as is."""


def _schema(pg):
    ident = "SERIAL PRIMARY KEY" if pg else "INTEGER PRIMARY KEY AUTOINCREMENT"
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

    @contextlib.contextmanager
    def conn(self):
        if self.pg:
            import psycopg
            raw = psycopg.connect(self.url, connect_timeout=10)
        else:
            import sqlite3
            raw = sqlite3.connect(self.path, timeout=10)
            raw.execute("PRAGMA busy_timeout=10000")
        try:
            yield Conn(raw, self.pg)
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

    def audit(self, user, action, detail="", ip=""):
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
