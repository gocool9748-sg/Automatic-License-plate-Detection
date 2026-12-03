"""Web dashboard for the gate ANPR log (python dashboard.py).

Read-only: it opens outputs/anpr.db in read-only mode and never writes to it,
so it can run next to the camera processes (or be stopped / restarted) without
touching them. Uses only the Python standard library and serves a page with no
external files, so it works on a PC without internet.

    GET /                      the dashboard page
    GET /api/summary?day=      counts for one day (totals, per hour, per type)
    GET /api/events?...        vehicle log (filters, paging)
    GET /api/event/<id>        one vehicle + earlier visits of the same plate
    GET /api/cameras           camera health (outputs/status/<camera>.json)
    GET /api/export.csv?...    the filtered log as CSV
    GET /media/evidence/...    proof images
    GET /login, POST /login, POST /logout, GET /api/me

Every page, API call and image needs a login (src/gate_anpr/auth.py); create
the first account with: python dashboard.py --add-user NAME
"""

import argparse
import csv
import getpass
import html
import io
import json
import logging
import mimetypes
import os
import pathlib
import re
import sqlite3
import sys
import time
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import config as cfgmod
from .auth import COOKIE, MIN_PASSWORD, Auth, UserStore

log = logging.getLogger("anpr.dashboard")

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
USERS_FILE = os.path.join(cfgmod.ROOT_DIR, "config", "dashboard_users.json")
STALE_SECONDS = 10.0        # no heartbeat for this long = camera process not running

FIELDS = (
    "id", "camera", "cameras", "status", "plate", "confidence", "support", "reads",
    "vehicle_type", "plate_type", "direction", "speed_kmh", "first_seen", "last_seen",
    "time_local", "crop_path", "snapshot_path", "video_time", "merged",
)
EXPORT_FIELDS = (
    "id", "time_local", "camera", "cameras", "plate", "status", "confidence", "direction",
    "vehicle_type", "plate_type", "speed_kmh", "support", "reads", "crop_path",
    "snapshot_path",
)
DAY_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def day_range(day):
    """Local midnight .. next midnight (epoch seconds) for YYYY-MM-DD."""
    t = time.strptime(day, "%Y-%m-%d")
    start = time.mktime(t)
    end = time.mktime((t.tm_year, t.tm_mon, t.tm_mday + 1, 0, 0, 0, 0, 0, -1))
    return start, end


def load_known_plates(path):
    plates = set()
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.split("#", 1)[0].strip().upper().replace(" ", "")
                if p:
                    plates.add(p)
    return plates


class Dashboard:
    def __init__(self, cfg, out_dir):
        self.cfg = cfg
        self.out_dir = os.path.abspath(out_dir)
        self.db_path = os.path.join(self.out_dir, cfg["output"]["db"])
        kp = cfg.get("known_plates")
        self.known_path = cfgmod.resolve_path(kp) if kp else ""
        self._known = (None, set())   # (mtime, plates)

    # -- data ------------------------------------------------------------

    def known_plates(self):
        try:
            mtime = os.path.getmtime(self.known_path) if self.known_path else None
        except OSError:
            mtime = None
        if mtime != self._known[0]:
            self._known = (mtime, load_known_plates(self.known_path))
        return self._known[1]

    def db(self):
        """Read-only connection, or None while the database does not exist yet."""
        if not os.path.isfile(self.db_path):
            return None
        uri = pathlib.Path(self.db_path).as_uri() + "?mode=ro"
        con = sqlite3.connect(uri, uri=True, timeout=5.0)
        con.execute("PRAGMA busy_timeout=5000")
        return con

    def _where(self, q):
        """SQL WHERE clause from the query-string filters."""
        sql, args = ["1=1"], []
        day = q.get("day", "")
        if DAY_RE.match(day):
            start, end = day_range(day)
            sql.append("first_seen >= ? AND first_seen < ?")
            args += [start, end]
        plate = re.sub(r"[^A-Z0-9]", "", q.get("plate", "").upper())
        if plate:
            sql.append("(plate LIKE ? OR provisional_plate LIKE ?)")
            args += [f"%{plate}%"] * 2
        if q.get("camera"):
            sql.append("(camera = ? OR ',' || cameras || ',' LIKE ?)")
            args += [q["camera"], f"%,{q['camera']},%"]
        direction = q.get("direction", "")
        if direction in ("entry", "exit"):
            sql.append("direction = ?")
            args.append(direction)
        elif direction == "unknown":
            sql.append("COALESCE(direction, '') = ''")
        status = q.get("status", "")
        if status == "read":
            sql.append("status != 'unread' AND COALESCE(plate, '') != ''")
        elif status == "unread":
            sql.append("(status = 'unread' OR COALESCE(plate, '') = '')")
        elif status == "known":
            known = sorted(self.known_plates())
            if known:
                sql.append(f"plate IN ({', '.join('?' * len(known))})")
                args += known
            else:
                sql.append("0")
        if q.get("type"):
            sql.append("vehicle_type = ?")
            args.append(q["type"].upper())
        return " AND ".join(sql), args

    def _row(self, row):
        r = dict(zip(FIELDS, row))
        r["known"] = bool(r["plate"]) and r["plate"] in self.known_plates()
        return r

    def events(self, q):
        limit = max(1, min(int(q.get("limit", 50) or 50), 500))
        offset = max(0, int(q.get("offset", 0) or 0))
        con = self.db()
        if con is None:
            return {"total": 0, "rows": [], "latest_id": 0}
        try:
            where, args = self._where(q)
            total = con.execute(f"SELECT COUNT(*) FROM events WHERE {where}", args).fetchone()[0]
            rows = con.execute(
                f"SELECT {', '.join(FIELDS)} FROM events WHERE {where} "
                "ORDER BY first_seen DESC, id DESC LIMIT ? OFFSET ?",
                args + [limit, offset]).fetchall()
            latest = con.execute("SELECT MAX(id) FROM events").fetchone()[0] or 0
        finally:
            con.close()
        return {"total": total, "rows": [self._row(r) for r in rows], "latest_id": latest}

    def event(self, row_id):
        con = self.db()
        if con is None:
            return None
        try:
            row = con.execute(f"SELECT {', '.join(FIELDS)} FROM events WHERE id = ?",
                              (row_id,)).fetchone()
            if not row:
                return None
            ev = self._row(row)
            history = []
            if ev["plate"]:
                history = [self._row(r) for r in con.execute(
                    f"SELECT {', '.join(FIELDS)} FROM events WHERE plate = ? AND id != ? "
                    "ORDER BY first_seen DESC LIMIT 50", (ev["plate"], row_id)).fetchall()]
        finally:
            con.close()
        return {"event": ev, "history": history}

    def summary(self, q):
        day = q.get("day", "")
        if not DAY_RE.match(day):
            day = time.strftime("%Y-%m-%d")
        start, end = day_range(day)
        out = {"day": day, "total": 0, "read": 0, "unread": 0, "entry": 0, "exit": 0,
               "known": 0, "unique_plates": 0, "hours": [[0, 0] for _ in range(24)],
               "types": [], "last_day": None}
        con = self.db()
        if con is None:
            return out
        try:
            rows = con.execute(
                "SELECT first_seen, status, plate, direction, vehicle_type FROM events "
                "WHERE first_seen >= ? AND first_seen < ?", (start, end)).fetchall()
            last = con.execute("SELECT MAX(first_seen) FROM events").fetchone()[0]
        finally:
            con.close()
        known = self.known_plates()
        types, plates = {}, set()
        for first_seen, status, plate, direction, vtype in rows:
            hour = time.localtime(first_seen).tm_hour
            read = status != "unread" and bool(plate)
            out["total"] += 1
            out["read" if read else "unread"] += 1
            out["hours"][hour][0 if read else 1] += 1
            if direction in ("entry", "exit"):
                out[direction] += 1
            if read:
                plates.add(plate)
                if plate in known:
                    out["known"] += 1
            t = vtype or "UNKNOWN"
            types[t] = types.get(t, 0) + 1
        out["unique_plates"] = len(plates)
        out["types"] = sorted(types.items(), key=lambda kv: -kv[1])
        if last:
            out["last_day"] = time.strftime("%Y-%m-%d", time.localtime(last))
        return out

    def cameras(self):
        now = time.time()
        status_dir = os.path.join(self.out_dir, "status")
        seen, out = set(), []
        names = [c["name"] for c in self.cfg.get("cameras", []) if c.get("enabled", True)]
        if os.path.isdir(status_dir):
            names += sorted(f[:-5] for f in os.listdir(status_dir) if f.endswith(".json"))
        for name in names:
            if name in seen:
                continue
            seen.add(name)
            data = {"camera": name, "state": "not running"}
            path = os.path.join(status_dir, f"{name}.json")
            try:
                with open(path, encoding="utf-8") as f:
                    data.update(json.load(f))
            except (OSError, ValueError):
                pass
            age = now - data["updated"] if "updated" in data else None
            data["age"] = age
            if data["state"] == "running" and age is not None and age > STALE_SECONDS:
                data["state"] = "not running"    # the process died without saying so
            if data["state"] == "running":
                data["health"] = "online" if data.get("connected") else "no video"
            else:
                data["health"] = "stopped" if data["state"] == "stopped" else "offline"
            out.append(data)
        return {"cameras": out, "now": now}

    def export_csv(self, q):
        con = self.db()
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(EXPORT_FIELDS + ("known",))
        if con is not None:
            try:
                where, args = self._where(q)
                known = self.known_plates()
                for row in con.execute(
                        f"SELECT {', '.join(EXPORT_FIELDS)} FROM events WHERE {where} "
                        "ORDER BY first_seen", args):
                    w.writerow(row + ("yes" if row[4] and row[4] in known else "",))
            finally:
                con.close()
        return buf.getvalue()


# ------------------------------------------------------------------ HTTP

def make_handler(dash, auth=None):
    """auth=None turns the login off (only allowed on 127.0.0.1, see main)."""
    evidence_root = os.path.join(dash.out_dir, "evidence")

    class Handler(BaseHTTPRequestHandler):
        server_version = "GateANPR"
        sys_version = ""

        def log_message(self, fmt, *args):
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _send(self, body, ctype, status=HTTPStatus.OK, headers=None):
            if isinstance(body, str):
                body = body.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            for k, v in (headers or {}).items():
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _redirect(self, location, cookie=None):
            self.send_response(HTTPStatus.SEE_OTHER)
            self.send_header("Location", location)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            if cookie is not None:
                self.send_header("Set-Cookie", cookie)
            self.end_headers()

        # -- login ---------------------------------------------------------

        def _token(self):
            try:
                c = SimpleCookie(self.headers.get("Cookie", ""))
            except CookieError:
                return None
            return c[COOKIE].value if COOKIE in c else None

        def _user(self):
            return "local" if auth is None else auth.user_for(self._token())

        def _login_page(self, message="", status=HTTPStatus.OK):
            with open(os.path.join(WEB_DIR, "login.html"), encoding="utf-8") as f:
                page = f.read()
            msg = f'<p class="login-error" role="alert">{html.escape(message)}</p>' if message else ""
            self._send(page.replace("<!--MESSAGE-->", msg), "text/html; charset=utf-8", status,
                       {"Cache-Control": "no-store"})

        def do_POST(self):
            path = urlparse(self.path).path
            if path == "/logout":
                if auth is not None:
                    auth.logout(self._token())
                return self._redirect("/login", f"{COOKIE}=; Path=/; Max-Age=0; HttpOnly; SameSite=Strict")
            if path != "/login" or auth is None:
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            address = self.client_address[0]
            wait = auth.blocked_for(address)
            if wait:
                return self._login_page(f"Too many wrong passwords. Try again in {wait // 60 + 1} min.",
                                        HTTPStatus.TOO_MANY_REQUESTS)
            length = int(self.headers.get("Content-Length") or 0)
            if length > 4096:
                return self._login_page("Request too large.", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            form = {k: v[-1] for k, v in parse_qs(self.rfile.read(length).decode("utf-8", "replace")).items()}
            token = auth.login(form.get("username", "").strip(), form.get("password", ""), address)
            if not token:
                log.warning("failed login for %r from %s", form.get("username", ""), address)
                return self._login_page("Wrong user name or password.", HTTPStatus.UNAUTHORIZED)
            log.info("login: %s from %s", form.get("username", "").strip(), address)
            return self._redirect("/", f"{COOKIE}={token}; Path=/; Max-Age={auth.session_seconds}; "
                                       "HttpOnly; SameSite=Strict")

        def _json(self, data, status=HTTPStatus.OK):
            self._send(json.dumps(data), "application/json; charset=utf-8", status,
                       {"Cache-Control": "no-store"})

        def _file(self, path, cache="no-cache"):
            try:
                with open(path, "rb") as f:
                    body = f.read()
            except OSError:
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype.endswith("javascript"):
                ctype += "; charset=utf-8"
            self._send(body, ctype, headers={"Cache-Control": cache})

        def do_GET(self):
            url = urlparse(self.path)
            q = {k: v[-1] for k, v in parse_qs(url.query).items()}
            path = url.path
            try:
                if path == "/style.css":            # the login page needs it too
                    return self._file(os.path.join(WEB_DIR, "style.css"))
                if path == "/login":
                    if auth is None or self._user():
                        return self._redirect("/")
                    return self._login_page()
                user = self._user()
                if not user:
                    if path.startswith(("/api/", "/media/")):
                        return self._json({"error": "login required"}, HTTPStatus.UNAUTHORIZED)
                    return self._redirect("/login")
                if path == "/api/me":
                    return self._json({"user": user, "login": auth is not None})
                if path in ("/", "/index.html"):
                    return self._file(os.path.join(WEB_DIR, "index.html"))
                if path == "/app.js":
                    return self._file(os.path.join(WEB_DIR, "app.js"))
                if path == "/api/summary":
                    return self._json(dash.summary(q))
                if path == "/api/events":
                    return self._json(dash.events(q))
                if path.startswith("/api/event/"):
                    ev = dash.event(int(path.rsplit("/", 1)[1]))
                    return self._json(ev) if ev else self._json(
                        {"error": "not found"}, HTTPStatus.NOT_FOUND)
                if path == "/api/cameras":
                    return self._json(dash.cameras())
                if path == "/api/export.csv":
                    name = f"anpr_{q.get('day') or 'all'}.csv"
                    return self._send(dash.export_csv(q), "text/csv; charset=utf-8", headers={
                        "Content-Disposition": f'attachment; filename="{name}"'})
                if path.startswith("/media/evidence/"):
                    rel = unquote(path[len("/media/evidence/"):])
                    full = os.path.realpath(os.path.join(evidence_root, rel))
                    if not full.startswith(os.path.realpath(evidence_root) + os.sep):
                        return self._json({"error": "forbidden"}, HTTPStatus.FORBIDDEN)
                    return self._file(full, cache="max-age=86400")
                return self._json({"error": "not found"}, HTTPStatus.NOT_FOUND)
            except (ValueError, sqlite3.Error) as e:
                log.warning("request %s failed: %s", self.path, e)
                return self._json({"error": str(e)}, HTTPStatus.BAD_REQUEST)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def main(argv=None):
    p = argparse.ArgumentParser(description="Web dashboard for the gate ANPR log.")
    p.add_argument("--config", default=None, help="settings file (default config/anpr.yaml)")
    p.add_argument("--out", help="output folder holding anpr.db (default: output.dir "
                                 "from the config), e.g. outputs/test_runs/gtm_anpr_final")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = this PC only (default); 0.0.0.0 = other PCs on the network too")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--users", default=USERS_FILE, help="accounts file (default config/dashboard_users.json)")
    acct = p.add_mutually_exclusive_group()
    acct.add_argument("--add-user", metavar="NAME", help="create an account (or change its password) and exit")
    acct.add_argument("--remove-user", metavar="NAME", help="delete an account and exit")
    acct.add_argument("--list-users", action="store_true", help="list the accounts and exit")
    p.add_argument("--no-login", action="store_true",
                   help="turn the login off (only allowed with --host 127.0.0.1)")
    args = p.parse_args(argv)

    users = UserStore(args.users)
    if args.add_user:
        existed = args.add_user in users.load()
        pw = getpass.getpass(f"Password for {args.add_user} (at least {MIN_PASSWORD} characters): ")
        if pw != getpass.getpass("Same password again: "):
            print("The two passwords are different - nothing changed.")
            return 1
        try:
            users.set_password(args.add_user, pw)
        except ValueError as e:
            print(f"Not saved: {e}")
            return 1
        print(f"{'Password changed for' if existed else 'Account created:'} {args.add_user} ({args.users})")
        return 0
    if args.remove_user:
        ok = users.remove(args.remove_user)
        print(f"Removed {args.remove_user}." if ok else f"No account named {args.remove_user}.")
        return 0 if ok else 1
    if args.list_users:
        accounts = users.load()
        for name, u in sorted(accounts.items()):
            print(f"{name:<24} created {u.get('created', '?')}")
        if not accounts:
            print("No accounts yet.")
        return 0

    auth = None
    if args.no_login:
        if args.host not in ("127.0.0.1", "localhost"):
            print("--no-login is only allowed with --host 127.0.0.1 (this PC only).")
            return 2
    else:
        if not users.load():
            print("No dashboard accounts yet. Create one first:\n"
                  "    python dashboard.py --add-user admin")
            return 2
        auth = Auth(users)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = cfgmod.load_config(args.config)
    out = args.out or cfgmod.resolve_path(cfg["output"]["dir"])
    dash = Dashboard(cfg, out)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(dash, auth))
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Gate ANPR dashboard: http://{shown}:{args.port}/   (database: {dash.db_path})")
    if args.host == "0.0.0.0":
        print(f"Reachable from other PCs on the network at http://<this PC's IP>:{args.port}/")
    print("Login: " + ("OFF (--no-login)" if auth is None else
                       f"{len(users.load())} account(s) in {args.users}"))
    print("Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
