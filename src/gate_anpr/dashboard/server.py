"""HTTP server + command line of the dashboard (python dashboard.py).

Standard library only, no files from the internet: the page keeps working
when the college internet is down.

Security:
  * every page, API call and photo needs a login (except /login and /static);
  * sessions: random token in an HttpOnly, SameSite=Strict cookie, stored
    in dashboard.db by hash;
  * requests that change something must be JSON and carry X-Requested-With
    (a cross-site form cannot do either) - plus an Origin check;
  * roles: operator (view, search, export, correct plates, acknowledge
    alerts) and admin (also users, watchlist, audit log);
  * 5 wrong passwords from one address -> blocked for 5 minutes;
  * Content-Security-Policy: scripts only from this server.
"""

import argparse
import getpass
import json
import logging
import mimetypes
import os
import re
import sys
import time
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from .. import config as cfgmod
from . import security
from .appdb import CATEGORIES, ROLES, SESSION_SECONDS, AppDB, AppError, norm_plate
from .events import EventData

log = logging.getLogger("anpr.dashboard")

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
STATIC_DIR = os.path.join(WEB_DIR, "static")
COOKIE = "anpr_session"
OLD_USERS_FILE = os.path.join(cfgmod.ROOT_DIR, "config", "dashboard_users.json")
MAX_BODY = 64 * 1024

CSP = ("default-src 'self'; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; "
       "script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
       "form-action 'self'; object-src 'none'")

LOCAL_USER = {"id": 0, "username": "local", "display_name": "Local (no login)", "role": "admin"}


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status
        self.message = message


class Request:
    def __init__(self, handler, method, trust_proxy=False):
        self.h = handler
        self.method = method
        url = urlparse(handler.path)
        self.path = url.path
        self.query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        # Behind a hosting proxy (Render): the client address and https come from its headers.
        fwd = handler.headers.get("X-Forwarded-For", "") if trust_proxy else ""
        self.ip = fwd.split(",")[0].strip() or handler.client_address[0]
        self.https = bool(trust_proxy) and handler.headers.get("X-Forwarded-Proto", "") == "https"
        self.port = handler.server.server_address[1]
        self.user = None
        self.token = None
        self.token_hash = None
        self._body = None

    def json(self, max_body=MAX_BODY):
        if self._body is None:
            length = int(self.h.headers.get("Content-Length") or 0)
            if length > max_body:
                raise HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Request too large.")
            raw = self.h.rfile.read(length) if length else b"{}"
            try:
                self._body = json.loads(raw.decode("utf-8") or "{}")
            except (ValueError, UnicodeDecodeError):
                raise HttpError(HTTPStatus.BAD_REQUEST, "Invalid JSON.") from None
            if not isinstance(self._body, dict):
                raise HttpError(HTTPStatus.BAD_REQUEST, "Invalid JSON.")
        return self._body

    @property
    def who(self):
        return self.user["username"] if self.user else ""


class Response:
    def __init__(self, body=b"", ctype="application/json; charset=utf-8", status=HTTPStatus.OK,
                 headers=None):
        self.body = body
        self.ctype = ctype
        self.status = status
        self.headers = headers or {}


def jresp(data, status=HTTPStatus.OK, headers=None):
    return Response(json.dumps(data).encode("utf-8"), status=status,
                    headers=dict({"Cache-Control": "no-store"}, **(headers or {})))


def redirect(location, headers=None):
    return Response(b"", "text/plain", HTTPStatus.SEE_OTHER,
                    dict({"Location": location, "Cache-Control": "no-store"}, **(headers or {})))


def cookie_name(port):
    return f"{COOKIE}_{port}"


def cookie(value, max_age, port, secure=False):
    return (f"{cookie_name(port)}={value}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Strict"
            + ("; Secure" if secure else ""))


def int_arg(value, name="id"):
    try:
        return int(value)
    except (TypeError, ValueError):
        raise HttpError(HTTPStatus.BAD_REQUEST, f"Invalid {name}.") from None


def public_user(u):
    return {k: u.get(k) for k in ("id", "username", "display_name", "role", "active", "created_at",
                                  "created_by", "last_login", "pw_changed_at")}


# ------------------------------------------------------------------ the application

class App:
    def __init__(self, cfg, out_dir, app_db_path, login=True, managed_by=None, *,
                 appdb=None, data=None, mode="local", trust_proxy=False):
        """mode "local" = on the gate PC; "cloud" = the online dashboard
        (admin_site/), which passes its own appdb / data (Postgres)."""
        self.cfg = cfg
        self.login_required = login
        self.managed_by = managed_by     # account site URL when the accounts are synced from it
        self.mode = mode
        self.trust_proxy = trust_proxy
        self.appdb = appdb or AppDB(app_db_path)
        self.data = data or EventData(cfg, out_dir, app_db_path)
        self.limiter = security.FailureLimiter()
        self.routes = []
        self._register()

    # -- routing --------------------------------------------------------

    def route(self, method, pattern, role="operator", public=False):
        def deco(fn):
            self.routes.append((method, re.compile(f"^{pattern}$"), role, public, fn))
            return fn
        return deco

    def handle(self, req):
        allowed = False
        for method, rx, role, public, fn in self.routes:
            m = rx.match(req.path)
            if not m:
                continue
            allowed = True
            if method != req.method:
                continue
            if not public:
                if not req.user:
                    if req.path.startswith(("/api/", "/media/")):
                        raise HttpError(HTTPStatus.UNAUTHORIZED, "Please sign in again.")
                    return redirect("/login")
                if role == "admin" and req.user["role"] != "admin":
                    raise HttpError(HTTPStatus.FORBIDDEN, "Only an admin can do this.")
            return fn(req, *m.groups())
        if allowed:
            raise HttpError(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")
        raise HttpError(HTTPStatus.NOT_FOUND, "Not found.")

    def authenticate(self, req, token):
        if not self.login_required:
            req.user = LOCAL_USER
            return
        user, th = self.appdb.session_user(token)
        if user:
            req.user, req.token, req.token_hash = user, token, th

    def audit(self, req, action, detail=""):
        self.appdb.audit(req.who, action, detail, req.ip)

    def local_accounts_only(self):
        """Account changes are made on the account site while this dashboard is linked."""
        if self.managed_by:
            raise AppError(f"Accounts are managed on the account site ({self.managed_by}). Make the change "
                           "there - it reaches this dashboard within a minute.")

    def accounts_info(self):
        if not self.managed_by:
            return None
        m = self.appdb.get_meta()
        num = lambda k: float(m[k]) if m.get(k) else None
        return {"managed_by": self.managed_by, "last_ok": num("sync_last_ok"),
                "last_attempt": num("sync_last_attempt"), "error": m.get("sync_error") or ""}

    # -- static files ---------------------------------------------------

    @staticmethod
    def file(path, root, cache="no-cache"):
        full = os.path.realpath(path)
        if not full.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(full):
            raise HttpError(HTTPStatus.NOT_FOUND, "Not found.")
        with open(full, "rb") as f:
            body = f.read()
        ctype = mimetypes.guess_type(full)[0] or "application/octet-stream"
        if full.endswith(".js"):
            ctype = "text/javascript"
        if ctype.startswith("text/") or ctype.endswith(("javascript", "json", "svg+xml")):
            ctype += "; charset=utf-8"
        return Response(body, ctype, headers={"Cache-Control": cache})

    # -- routes ---------------------------------------------------------

    def _register(self):
        r = self.route
        data, appdb = self.data, self.appdb

        @r("GET", "/", public=True)
        def index(req):
            if not req.user:
                return redirect("/login")
            return self.file(os.path.join(WEB_DIR, "index.html"), WEB_DIR)

        @r("GET", "/login", public=True)
        def login_page(req):
            if req.user:
                return redirect("/")
            return self.file(os.path.join(WEB_DIR, "login.html"), WEB_DIR)

        @r("GET", "/static/(.+)", public=True)
        def static(req, rel):
            return self.file(os.path.join(STATIC_DIR, unquote(rel)), STATIC_DIR)

        @r("GET", "/favicon.ico", public=True)
        def favicon(req):
            return self.file(os.path.join(STATIC_DIR, "favicon.svg"), STATIC_DIR, "max-age=86400")

        @r("GET", "/media/(evidence|status)/(.+)")
        def media(req, kind, rel):
            root = os.path.join(data.out_dir, kind)
            return self.file(os.path.join(root, unquote(rel)), root,
                             "no-store" if kind == "status" else "private, max-age=86400")

        # -- session --
        @r("POST", "/api/login", public=True)
        def login(req):
            if not self.login_required:
                return jresp({"user": public_user(LOCAL_USER)})
            wait = self.limiter.blocked_for(req.ip)
            if wait:
                raise HttpError(HTTPStatus.TOO_MANY_REQUESTS,
                                f"Too many wrong passwords. Try again in {(wait + 59) // 60} min.")
            body = req.json()
            name = str(body.get("username", "")).strip()[:64]
            user = appdb.check_login(name, str(body.get("password", ""))[:256])
            if not user:
                self.limiter.failed(req.ip)
                appdb.audit(name, "login.failed", "wrong user name or password", req.ip)
                left = security.MAX_FAILURES - len(self.limiter.failures.get(req.ip, []))
                msg = "Wrong user name or password."
                if 0 < left <= 2:
                    msg += f" {left} attempt{'s' if left > 1 else ''} left before a 5 minute block."
                raise HttpError(HTTPStatus.UNAUTHORIZED, msg)
            self.limiter.reset(req.ip)
            token = appdb.create_session(user["id"], req.ip, req.h.headers.get("User-Agent", ""))
            appdb.audit(user["username"], "login", "", req.ip)
            return jresp({"user": public_user(user)},
                         headers={"Set-Cookie": cookie(token, SESSION_SECONDS, req.port, req.https)})

        @r("POST", "/api/logout", public=True)
        def logout(req):
            if req.user and req.token:
                appdb.end_session(req.token)
                self.audit(req, "logout")
            return jresp({"ok": True}, headers={"Set-Cookie": cookie("", 0, req.port, req.https)})

        @r("GET", "/api/me")
        def me(req):
            return jresp({"user": public_user(req.user), "login": self.login_required,
                          "categories": CATEGORIES, "roles": ROLES, "accounts": self.accounts_info(),
                          "mode": self.mode, "site": getattr(self, "site", "all"),
                          "links": getattr(self, "links", {})})

        # -- data --
        @r("GET", "/api/summary")
        def summary(req):
            return jresp(data.summary(req.query))

        @r("GET", "/api/events")
        def events(req):
            return jresp(data.events(req.query))

        @r("GET", r"/api/event/(\d+)")
        def event(req, eid):
            ev = data.event(int(eid))
            if not ev:
                raise HttpError(HTTPStatus.NOT_FOUND, "That vehicle is not in the log.")
            return jresp(ev)

        @r("GET", "/api/cameras")
        def cameras(req):
            return jresp(data.cameras())

        @r("GET", "/api/alerts")
        def alerts(req):
            return jresp(data.alerts(req.query))

        @r("GET", "/api/options")
        def options(req):
            return jresp(data.options())

        @r("GET", "/api/report")
        def report(req):
            try:
                return jresp(data.report(req.query))
            except ValueError as e:
                raise HttpError(HTTPStatus.BAD_REQUEST, str(e)) from None

        @r("GET", "/api/export.csv")
        def export(req):
            text, n = data.export_csv(req.query)
            span = req.query.get("day") or "_".join(filter(None, (req.query.get("from"), req.query.get("to")))) or "all"
            self.audit(req, "export", f"{n} vehicles ({span})")
            return Response(text.encode("utf-8-sig"), "text/csv; charset=utf-8", headers={
                "Content-Disposition": f'attachment; filename="gate_vehicles_{span}.csv"',
                "Cache-Control": "no-store"})

        @r("GET", "/api/report.csv")
        def report_csv(req):
            rep = data.report(req.query)
            lines = ["day,vehicles,plates_read,unread,entries,exits"]
            lines += [f"{d['day']},{d['total']},{d['read']},{d['unread']},{d['entry']},{d['exit']}"
                      for d in rep["days"]]
            self.audit(req, "export", f"daily report {rep['from']} to {rep['to']}")
            return Response(("\n".join(lines) + "\n").encode("utf-8-sig"), "text/csv; charset=utf-8",
                            headers={"Content-Disposition":
                                     f'attachment; filename="gate_report_{rep["from"]}_{rep["to"]}.csv"',
                                     "Cache-Control": "no-store"})

        # -- corrections / alerts --
        @r("POST", r"/api/event/(\d+)/correct")
        def correct(req, eid):
            raw = data.raw_event(int(eid))
            if not raw:
                raise HttpError(HTTPStatus.NOT_FOUND, "That vehicle is not in the log.")
            body = req.json()
            original = raw["plate"] or ""
            plate = appdb.set_correction(raw["event_key"], int(eid), body.get("plate", ""), original,
                                         req.who, body.get("note", ""))
            self.audit(req, "plate.correct", f"#{eid}: {original or 'unread'} -> {plate}")
            return jresp(data.event(int(eid)))

        @r("DELETE", r"/api/event/(\d+)/correct")
        def uncorrect(req, eid):
            raw = data.raw_event(int(eid))
            if not raw:
                raise HttpError(HTTPStatus.NOT_FOUND, "That vehicle is not in the log.")
            if appdb.remove_correction(raw["event_key"]):
                self.audit(req, "plate.uncorrect", f"#{eid}: back to {raw['plate'] or 'unread'}")
            return jresp(data.event(int(eid)))

        @r("POST", r"/api/alerts/(\d+)/ack")
        def ack(req, eid):
            raw = data.raw_event(int(eid))
            if not raw:
                raise HttpError(HTTPStatus.NOT_FOUND, "That vehicle is not in the log.")
            appdb.ack_alert(raw["event_key"], req.who)
            self.audit(req, "alert.ack", f"#{eid} {raw['plate']}")
            return jresp({"ok": True})

        # -- watchlist --
        @r("GET", "/api/watchlist")
        def watchlist(req):
            rows = appdb.watchlist()
            stats = data.plate_stats([r["plate"] for r in rows])
            for r in rows:
                r["visits"], r["last_seen"] = stats.get(r["plate"], (0, None))
            return jresp({"rows": rows, "categories": CATEGORIES})

        def watch_body(req):
            b = req.json()
            return dict(plate=b.get("plate", ""), category=b.get("category", ""), label=b.get("label", ""),
                        note=b.get("note", ""), active=b.get("active", True))

        @r("POST", "/api/watchlist", role="admin")
        def watch_add(req):
            fields = watch_body(req)
            eid = appdb.save_watch(user=req.who, **fields)
            entry = appdb.watch_entry(eid)
            self.audit(req, "watchlist.add", f"{entry['plate']} ({entry['category']}) {entry['label']}")
            return jresp(entry, HTTPStatus.CREATED)

        @r("PUT", r"/api/watchlist/(\d+)", role="admin")
        def watch_edit(req, wid):
            fields = watch_body(req)
            appdb.save_watch(user=req.who, entry_id=int(wid), **fields)
            entry = appdb.watch_entry(int(wid))
            self.audit(req, "watchlist.edit", f"{entry['plate']} ({entry['category']}"
                                              f"{'' if entry['active'] else ', paused'}) {entry['label']}")
            return jresp(entry)

        @r("DELETE", r"/api/watchlist/(\d+)", role="admin")
        def watch_delete(req, wid):
            entry = appdb.watch_entry(int(wid))
            if entry:
                appdb.delete_watch(int(wid))
                self.audit(req, "watchlist.remove", f"{entry['plate']} ({entry['category']})")
            return jresp({"ok": True})

        # -- users --
        @r("GET", "/api/users", role="admin")
        def users(req):
            out = []
            for u in appdb.users():
                u = public_user(u)
                u["sessions"] = len(appdb.sessions(u["id"]))
                out.append(u)
            return jresp({"rows": out})

        @r("POST", "/api/users", role="admin")
        def user_add(req):
            self.local_accounts_only()
            b = req.json()
            uid = appdb.create_user(b.get("username", ""), b.get("password", ""), b.get("role", "operator"),
                                    b.get("display_name", ""), created_by=req.who)
            u = appdb.user(uid)
            self.audit(req, "user.add", f"{u['username']} ({u['role']})")
            return jresp(public_user(u), HTTPStatus.CREATED)

        @r("PUT", r"/api/users/(\d+)", role="admin")
        def user_edit(req, uid):
            self.local_accounts_only()
            uid = int(uid)
            b = req.json()
            before = appdb.user(uid)
            if not before:
                raise HttpError(HTTPStatus.NOT_FOUND, "No such user.")
            if uid == req.user["id"] and (b.get("role", before["role"]) != before["role"]
                                          or bool(b.get("active", before["active"])) != bool(before["active"])):
                raise AppError("You cannot change your own role or disable yourself.")
            appdb.update_user(uid, display_name=b.get("display_name"), role=b.get("role"),
                              active=b.get("active"))
            after = appdb.user(uid)
            changes = [f"{k}: {before[k]} -> {after[k]}" for k in ("display_name", "role", "active")
                       if before[k] != after[k]]
            self.audit(req, "user.edit", f"{after['username']}: {', '.join(changes) or 'no change'}")
            return jresp(public_user(after))

        @r("POST", r"/api/users/(\d+)/password", role="admin")
        def user_password(req, uid):
            self.local_accounts_only()
            uid = int(uid)
            u = appdb.user(uid)
            if not u:
                raise HttpError(HTTPStatus.NOT_FOUND, "No such user.")
            appdb.set_password(uid, req.json().get("password", ""),
                               keep_token_hash=req.token_hash if uid == req.user["id"] else None)
            self.audit(req, "user.password_reset", u["username"])
            return jresp({"ok": True})

        @r("DELETE", r"/api/users/(\d+)", role="admin")
        def user_delete(req, uid):
            self.local_accounts_only()
            uid = int(uid)
            if uid == req.user["id"]:
                raise AppError("You cannot delete your own account.")
            u = appdb.user(uid)
            if u:
                appdb.delete_user(uid)
                self.audit(req, "user.delete", u["username"])
            return jresp({"ok": True})

        # -- own account --
        @r("POST", "/api/account/password")
        def own_password(req):
            if not req.user["id"]:
                raise AppError("Login is turned off (--no-login).")
            self.local_accounts_only()
            b = req.json()
            if not appdb.check_password(req.user["id"], b.get("current", "")):
                raise AppError("Your current password is not right.")
            if b.get("new", "") == b.get("current", ""):
                raise AppError("The new password must be different.")
            appdb.set_password(req.user["id"], b.get("new", ""), keep_token_hash=req.token_hash)
            self.audit(req, "account.password")
            return jresp({"ok": True})

        @r("GET", "/api/account/sessions")
        def own_sessions(req):
            rows = appdb.sessions(req.user["id"]) if req.user["id"] else []
            for s in rows:
                s["current"] = s.pop("token_hash") == req.token_hash
            return jresp({"rows": rows})

        @r("POST", "/api/account/logout-others")
        def logout_others(req):
            n = appdb.end_other_sessions(req.user["id"], req.token_hash) if req.user["id"] else 0
            self.audit(req, "account.logout_others", f"{n} session(s)")
            return jresp({"ended": n})

        # -- audit --
        @r("GET", "/api/audit", role="admin")
        def audit_log(req):
            q = req.query
            return jresp(appdb.audit_log(user=q.get("user", ""), action=q.get("action", ""),
                                         limit=max(1, min(int_arg(q.get("limit") or 50, "limit"), 500)),
                                         offset=max(0, int_arg(q.get("offset") or 0, "offset"))))


# ------------------------------------------------------------------ HTTP layer

def make_handler(app):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GateANPR"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = 15        # a client that stops sending mid-request cannot hold a thread

        def log_message(self, fmt, *args):
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _token(self):
            try:
                c = SimpleCookie(self.headers.get("Cookie", ""))
            except CookieError:
                return None
            name = cookie_name(self.server.server_address[1])
            return c[name].value if name in c else None

        def _write(self, resp, req=None):
            body = resp.body if isinstance(resp.body, bytes) else str(resp.body).encode("utf-8")
            self.send_response(resp.status)
            self.send_header("Content-Type", resp.ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", CSP)
            if req is not None and req.https:
                self.send_header("Strict-Transport-Security", "max-age=31536000")
            for k, v in resp.headers.items():
                self.send_header(k, v)
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _check_unsafe(self):
            """State-changing requests: JSON + custom header + same origin."""
            if self.headers.get("X-Requested-With") != "anpr":
                raise HttpError(HTTPStatus.FORBIDDEN, "Missing request header.")
            length = int(self.headers.get("Content-Length") or 0)
            if length and not (self.headers.get("Content-Type") or "").startswith("application/json"):
                raise HttpError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise HttpError(HTTPStatus.FORBIDDEN, "Cross-site request refused.")

        def _dispatch(self, method):
            req = Request(self, method, app.trust_proxy)
            try:
                if method in ("POST", "PUT", "DELETE"):
                    self._check_unsafe()
                app.authenticate(req, self._token())
                resp = app.handle(req)
            except HttpError as e:
                resp = jresp({"error": e.message}, e.status)
            except AppError as e:
                resp = jresp({"error": str(e)}, HTTPStatus.UNPROCESSABLE_ENTITY)
            except (ValueError, KeyError) as e:
                log.warning("%s %s: %s", method, self.path, e)
                resp = jresp({"error": "Bad request."}, HTTPStatus.BAD_REQUEST)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                log.exception("%s %s failed", method, self.path)
                resp = jresp({"error": "Server error - see the dashboard log."},
                             HTTPStatus.INTERNAL_SERVER_ERROR)
            # Drain an unread body so keep-alive connections stay in sync.
            if method in ("POST", "PUT", "DELETE") and req._body is None:
                length = int(self.headers.get("Content-Length") or 0)
                if 0 < length <= MAX_BODY:
                    self.rfile.read(length)
                elif length:
                    self.close_connection = True
            try:
                self._write(resp, req)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):
            self._dispatch("GET")

        def do_HEAD(self):
            self._dispatch("GET")

        def do_POST(self):
            self._dispatch("POST")

        def do_PUT(self):
            self._dispatch("PUT")

        def do_DELETE(self):
            self._dispatch("DELETE")

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True


# ------------------------------------------------------------------ first-run imports

def import_old_users(appdb, path=OLD_USERS_FILE):
    """Accounts made with the first dashboard version (config/dashboard_users.json)
    become admins, keeping their passwords."""
    if appdb.has_users() or not os.path.isfile(path):
        return 0
    try:
        with open(path, encoding="utf-8") as f:
            users = (json.load(f) or {}).get("users") or {}
    except (OSError, ValueError):
        return 0
    n = 0
    with appdb.conn() as con:
        for name, u in users.items():
            if isinstance(u, dict) and u.get("hash"):
                con.execute("INSERT OR IGNORE INTO users (username, display_name, role, pw_hash, active, "
                            "created_at, created_by, pw_changed_at) VALUES (?, ?, 'admin', ?, 1, ?, "
                            "'import', ?)", (name, name, u["hash"], time.time(), time.time()))
                n += 1
    if n:
        appdb.audit("", "user.import", f"{n} account(s) from {os.path.basename(path)}")
    return n


def import_known_plates(appdb, cfg):
    """config/known_plates.txt (college buses) -> watchlist 'bus', once."""
    if appdb.audit_log(action="watchlist.import", limit=1)["total"]:
        return 0
    kp = cfg.get("known_plates")
    path = cfgmod.resolve_path(kp) if kp else ""
    n = 0
    if path and os.path.isfile(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                plate, _, comment = line.partition("#")
                plate = norm_plate(plate)
                if 4 <= len(plate) <= 12:
                    try:
                        appdb.save_watch(plate=plate, category="bus", label=comment.strip().title(),
                                         note="from known_plates.txt", user="import")
                        n += 1
                    except AppError:
                        pass
    appdb.audit("", "watchlist.import", f"{n} plate(s) from known_plates.txt")
    return n


# ------------------------------------------------------------------ command line

def build_parser():
    p = argparse.ArgumentParser(
        description="Web dashboard for the gate ANPR log.",
        epilog="First time: python dashboard.py --add-user admin   then: python dashboard.py")
    p.add_argument("--config", default=None, help="settings file (default config/anpr.yaml)")
    p.add_argument("--out", help="folder holding anpr.db (default: output.dir from the config), "
                                 "e.g. outputs/test_runs/gtm_anpr_final")
    p.add_argument("--app-db", help="the dashboard's own database (users, watchlist, ...; "
                                    "default <output.dir>/dashboard.db)")
    p.add_argument("--host", default="127.0.0.1",
                   help="127.0.0.1 = this PC only (default); 0.0.0.0 = other PCs on the network too")
    p.add_argument("--port", type=int, default=8080)
    acct = p.add_mutually_exclusive_group()
    acct.add_argument("--add-user", metavar="NAME", help="create an account and exit")
    acct.add_argument("--reset-password", metavar="NAME", help="set a new password and exit")
    acct.add_argument("--remove-user", metavar="NAME", help="delete an account and exit")
    acct.add_argument("--list-users", action="store_true", help="list the accounts and exit")
    acct.add_argument("--link-account-server", metavar="URL",
                      help="take the accounts from the account site (admin_site/ on Render) and exit")
    acct.add_argument("--unlink-account-server", action="store_true",
                      help="stop syncing; the current accounts stay and can be edited here again")
    p.add_argument("--role", choices=ROLES, default="admin", help="with --add-user (default admin)")
    p.add_argument("--gate-name", help="with --link-account-server: name shown on the account site "
                                       "(default: this computer's name)")
    p.add_argument("--yes", action="store_true", help="with --link-account-server: do not ask before "
                                                      "replacing the accounts")
    p.add_argument("--no-login", action="store_true",
                   help="turn the login off (only allowed with --host 127.0.0.1)")
    return p


def ask_password(name):
    pw = getpass.getpass(f"Password for {name} (at least {security.MIN_PASSWORD} characters): ")
    if pw != getpass.getpass("Same password again: "):
        print("The two passwords are different - nothing changed.")
        return None
    return pw


def link_account_server(appdb, url, gate_name=None, yes=False, key=None):
    """--link-account-server: fetch the list once, show it, replace the local accounts, save the link."""
    from . import sync
    url = url.rstrip("/")
    if not url.startswith("https://") and not url.startswith(("http://127.0.0.1", "http://localhost")):
        print("Use the https:// address of the account site (e.g. https://gate-anpr-accounts.onrender.com).")
        return 2
    key = key or os.environ.get("ANPR_SYNC_KEY") or getpass.getpass(
        "Sync key (Render -> the account site -> Environment -> SYNC_KEY): ").strip()
    gate_name = gate_name or sync.default_gate_name()
    print(f"Contacting {url} (can take up to a minute if it is asleep)...")
    try:
        payload = sync.fetch_accounts(url, key, gate_name)
    except sync.SyncError as e:
        print(f"Not linked: {e}")
        return 1
    admins, operators, disabled = sync.summarize(payload["users"])
    print(f"The account site has {len(payload['users'])} account(s):")
    print(f"  admins:    {', '.join(admins) or '-'}")
    print(f"  operators: {', '.join(operators) or '-'}")
    if disabled:
        print(f"  disabled:  {', '.join(disabled)}")
    if not admins:
        print("Not linked: the list has no active admin.")
        return 1
    local = [u["username"] for u in appdb.users()]
    gone = sorted(set(n.lower() for n in local) - set(u["username"].lower() for u in payload["users"]))
    print(f"This replaces the {len(local)} account(s) on this computer"
          + (f"; these lose access: {', '.join(gone)}" if gone else "") + ".")
    if not yes and input("Link and replace the accounts? [y/N] ").strip().lower() not in ("y", "yes"):
        print("Nothing changed.")
        return 1
    try:
        changes = appdb.replace_users(payload["users"])
    except AppError as e:
        print(f"Not linked: {e}")
        return 1
    sync.save_link({"url": url, "key": key, "instance_id": payload["instance_id"], "gate_name": gate_name,
                    "linked_at": time.strftime("%Y-%m-%d %H:%M:%S")})
    appdb.set_meta(sync_last_ok=time.time(), sync_last_attempt=time.time(), sync_error="",
                   sync_revision=payload.get("revision", ""), sync_instance=payload["instance_id"],
                   sync_users=len(payload["users"]))
    appdb.audit("", "accounts.link", f"{url} as {gate_name}: " + ", ".join(f"{k} {v}" for k, v in changes.items() if v))
    print(f"Linked as '{gate_name}'. Accounts now come from {url} (checked every minute).")
    print(f"Restart the dashboard if it is running. The sync key is saved in {sync.link_file()} - keep it private.")
    return 0


def main(argv=None):
    from . import sync
    args = build_parser().parse_args(argv)
    cfg = cfgmod.load_config(args.config)
    base_out = cfgmod.resolve_path(cfg["output"]["dir"])
    out = args.out or base_out
    appdb = AppDB(args.app_db or os.path.join(base_out, "dashboard.db"))
    import_old_users(appdb)
    link = sync.load_link()

    if args.link_account_server:
        return link_account_server(appdb, args.link_account_server, args.gate_name, args.yes)
    if args.unlink_account_server:
        if sync.remove_link():
            appdb.audit("", "accounts.unlink", "accounts are local again")
            print("Unlinked. The current accounts stay on this computer and can be edited here again.")
            return 0
        print("This dashboard is not linked to an account site.")
        return 1
    if link and (args.add_user or args.reset_password or args.remove_user):
        print(f"Accounts are managed on the account site: {link['url']}\n"
              "Make the change there, or run --unlink-account-server first.")
        return 1

    try:
        if args.add_user:
            pw = ask_password(args.add_user)
            if pw is None:
                return 1
            appdb.create_user(args.add_user, pw, args.role, created_by="command line")
            appdb.audit("", "user.add", f"{args.add_user} ({args.role}) from the command line")
            print(f"Account created: {args.add_user} ({args.role})")
            return 0
        if args.reset_password:
            u = appdb.user_by_name(args.reset_password)
            if not u:
                print(f"No account named {args.reset_password}.")
                return 1
            pw = ask_password(u["username"])
            if pw is None:
                return 1
            appdb.set_password(u["id"], pw)
            appdb.audit("", "user.password_reset", f"{u['username']} from the command line")
            print(f"Password changed for {u['username']} (their open sessions were ended).")
            return 0
        if args.remove_user:
            u = appdb.user_by_name(args.remove_user)
            if not u:
                print(f"No account named {args.remove_user}.")
                return 1
            appdb.delete_user(u["id"])
            appdb.audit("", "user.delete", f"{u['username']} from the command line")
            print(f"Removed {u['username']}.")
            return 0
    except AppError as e:
        print(f"Not done: {e}")
        return 1
    if args.list_users:
        rows = appdb.users()
        for u in rows:
            last = time.strftime("%Y-%m-%d %H:%M", time.localtime(u["last_login"])) if u["last_login"] else "never"
            print(f"{u['username']:<20} {u['role']:<9} {'active' if u['active'] else 'DISABLED':<9} "
                  f"last login {last}")
        if not rows:
            print("No accounts yet.")
        return 0

    if args.no_login and args.host not in ("127.0.0.1", "localhost"):
        print("--no-login is only allowed with --host 127.0.0.1 (this PC only).")
        return 2
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    syncer = None
    if link and not args.no_login:
        syncer = sync.AccountSync(appdb, link)
        try:
            syncer.sync_once()           # first pull before serving (the gate keeps its copy if this fails)
        except sync.SyncError as e:
            print(f"Account sync: {e} - using the accounts already on this computer.")
    if not args.no_login and not appdb.has_users():
        print("No dashboard accounts yet. Create the first (admin) account:\n"
              "    python dashboard.py --add-user admin\n"
              "or take them from the account site:  python dashboard.py --link-account-server https://...")
        return 2
    import_known_plates(appdb, cfg)
    app = App(cfg, out, appdb.path, login=not args.no_login, managed_by=link["url"] if syncer else None)
    if syncer:
        syncer.start()
    server = Server((args.host, args.port), make_handler(app))
    shown = "localhost" if args.host in ("127.0.0.1", "0.0.0.0") else args.host
    print(f"Gate ANPR dashboard: http://{shown}:{args.port}/")
    if args.host == "0.0.0.0":
        print(f"  other PCs:  http://<this PC's IP>:{args.port}/")
    print(f"  vehicle log: {app.data.db_path}")
    print(f"  accounts:    {appdb.path}" + ("   (login OFF)" if args.no_login else "")
          + (f"   synced from {link['url']}" if syncer else ""))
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
