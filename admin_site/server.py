"""Gate ANPR account site - manage the dashboard user accounts from anywhere.

Runs on Render (see render.yaml) or locally:  python -m admin_site

Environment:
    DATABASE_URL   postgres://... on Render (default: sqlite:///accounts.db here)
    SYNC_KEY       shared secret the gate dashboard sends to fetch the accounts
    SETUP_TOKEN    needed once, to create the first admin on an empty database
    TRUST_PROXY    1 behind Render's proxy (client address + https from its headers)
    PORT / HOST    where to listen (Render sets PORT)

The gate dashboard (lab PC) pulls GET /api/sync/accounts every minute with
the SYNC_KEY and keeps its own copy, so sign-in at the gate keeps working when
this site or the internet is down. This site never connects to the lab PC.
"""

import json
import logging
import mimetypes
import os
import re
import sys
from http import HTTPStatus
from http.cookies import CookieError, SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

from . import security
from .db import ROLES, SESSION_SECONDS, AccountDB, AppError

log = logging.getLogger("accounts")

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.join(HERE, "web")
SHARED_STATIC = os.path.join(os.path.dirname(HERE), "src", "gate_anpr", "dashboard", "web", "static")
COOKIE = "gate_accounts"
MAX_BODY = 64 * 1024
CSP = ("default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; "
       "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'")


class HttpError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status, self.message = status, message


class Response:
    def __init__(self, body=b"", ctype="application/json; charset=utf-8", status=HTTPStatus.OK, headers=None):
        self.body, self.ctype, self.status, self.headers = body, ctype, status, headers or {}


def jresp(data, status=HTTPStatus.OK, headers=None):
    return Response(json.dumps(data).encode(), status=status, headers=dict({"Cache-Control": "no-store"}, **(headers or {})))


def redirect(location):
    return Response(b"", "text/plain", HTTPStatus.SEE_OTHER, {"Location": location, "Cache-Control": "no-store"})


def public_user(u):
    return {k: u.get(k) for k in ("id", "username", "display_name", "role", "active", "created_at",
                                  "created_by", "last_login", "pw_changed_at")}


class Request:
    def __init__(self, handler, method, trust_proxy):
        self.h, self.method = handler, method
        url = urlparse(handler.path)
        self.path = url.path
        self.query = {k: v[-1] for k, v in parse_qs(url.query).items()}
        fwd = handler.headers.get("X-Forwarded-For", "") if trust_proxy else ""
        self.ip = fwd.split(",")[0].strip() or handler.client_address[0]
        self.https = trust_proxy and handler.headers.get("X-Forwarded-Proto", "") == "https"
        self.user = self.token = self.token_hash = None
        self._body = None

    def json(self):
        if self._body is None:
            length = int(self.h.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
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

    def cookie(self, value, max_age):
        return (f"{COOKIE}={value}; Path=/; Max-Age={max_age}; HttpOnly; SameSite=Strict"
                + ("; Secure" if self.https else ""))


class AccountSite:
    def __init__(self, db, *, sync_key="", setup_token="", trust_proxy=False):
        self.db = db
        self.sync_key = sync_key
        self.setup_token = setup_token
        self.trust_proxy = trust_proxy
        self.limiter = security.FailureLimiter()
        self.sync_limiter = security.FailureLimiter(max_failures=20, window=600)
        self.routes = []
        self._register()

    def route(self, method, pattern, role="any", public=False):
        def deco(fn):
            self.routes.append((method, re.compile(f"^{pattern}$"), role, public, fn))
            return fn
        return deco

    def handle(self, req):
        matched = False
        for method, rx, role, public, fn in self.routes:
            m = rx.match(req.path)
            if not m:
                continue
            matched = True
            if method != req.method:
                continue
            if not public:
                if not req.user:
                    if req.path.startswith("/api/"):
                        raise HttpError(HTTPStatus.UNAUTHORIZED, "Please sign in again.")
                    return redirect("/login")
                if role == "admin" and req.user["role"] != "admin":
                    raise HttpError(HTTPStatus.FORBIDDEN, "Only an admin can do this.")
            return fn(req, *m.groups())
        if matched:
            raise HttpError(HTTPStatus.METHOD_NOT_ALLOWED, "Method not allowed.")
        raise HttpError(HTTPStatus.NOT_FOUND, "Not found.")

    def audit(self, req, action, detail=""):
        self.db.audit(req.who, action, detail, req.ip)

    @staticmethod
    def file(path, root, cache="no-cache"):
        full = os.path.realpath(path)
        if not full.startswith(os.path.realpath(root) + os.sep) or not os.path.isfile(full):
            raise HttpError(HTTPStatus.NOT_FOUND, "Not found.")
        with open(full, "rb") as f:
            body = f.read()
        ctype = "text/javascript" if full.endswith(".js") else (mimetypes.guess_type(full)[0] or "application/octet-stream")
        if ctype.startswith("text/") or ctype.endswith(("javascript", "svg+xml")):
            ctype += "; charset=utf-8"
        return Response(body, ctype, headers={"Cache-Control": cache})

    def _register(self):
        r, db = self.route, self.db

        # -- pages --
        @r("GET", "/", public=True)
        def index(req):
            if not db.has_users():
                return redirect("/setup")
            if not req.user:
                return redirect("/login")
            return self.file(os.path.join(SITE_DIR, "index.html"), SITE_DIR)

        @r("GET", "/login", public=True)
        def login_page(req):
            if not db.has_users():
                return redirect("/setup")
            return redirect("/") if req.user else self.file(os.path.join(SITE_DIR, "login.html"), SITE_DIR)

        @r("GET", "/setup", public=True)
        def setup_page(req):
            if db.has_users():
                return redirect("/login")
            return self.file(os.path.join(SITE_DIR, "setup.html"), SITE_DIR)

        @r("GET", "/static/(.+)", public=True)
        def shared_static(req, rel):
            return self.file(os.path.join(SHARED_STATIC, unquote(rel)), SHARED_STATIC)

        @r("GET", "/site/(.+)", public=True)
        def site_static(req, rel):
            return self.file(os.path.join(SITE_DIR, unquote(rel)), SITE_DIR)

        @r("GET", "/favicon.ico", public=True)
        def favicon(req):
            return self.file(os.path.join(SHARED_STATIC, "favicon.svg"), SHARED_STATIC, "max-age=86400")

        @r("GET", "/healthz", public=True)
        def healthz(req):
            db.ping()
            return Response(b"ok", "text/plain", headers={"Cache-Control": "no-store"})

        # -- first admin --
        @r("POST", "/api/setup", public=True)
        def setup(req):
            if db.has_users():
                raise HttpError(HTTPStatus.CONFLICT, "Setup is already done - sign in instead.")
            if len(self.setup_token) < 16:
                raise AppError("SETUP_TOKEN is not set on the server (Render: Environment tab).")
            wait = self.limiter.blocked_for("setup:" + req.ip)
            if wait:
                raise HttpError(HTTPStatus.TOO_MANY_REQUESTS, f"Too many wrong setup tokens. Try again in {(wait + 59) // 60} min.")
            b = req.json()
            if not security.same_secret(str(b.get("token", "")).strip(), self.setup_token):
                self.limiter.failed("setup:" + req.ip)
                raise AppError("The setup token is not right. Copy SETUP_TOKEN from Render → your service → Environment.")
            uid = db.create_user(b.get("username", ""), b.get("password", ""), "admin", b.get("display_name", ""),
                                 created_by="setup")
            user = db.user(uid)
            db.audit(user["username"], "user.add", f"{user['username']} (admin) - first admin, setup page", req.ip)
            token = db.create_session(uid, req.ip, req.h.headers.get("User-Agent", ""))
            return jresp({"user": public_user(user)}, HTTPStatus.CREATED,
                         {"Set-Cookie": req.cookie(token, SESSION_SECONDS)})

        # -- session --
        @r("POST", "/api/login", public=True)
        def login(req):
            wait = self.limiter.blocked_for(req.ip)
            if wait:
                raise HttpError(HTTPStatus.TOO_MANY_REQUESTS, f"Too many wrong passwords. Try again in {(wait + 59) // 60} min.")
            b = req.json()
            name = str(b.get("username", "")).strip()[:64]
            user = db.check_login(name, str(b.get("password", ""))[:256])
            if not user:
                self.limiter.failed(req.ip)
                db.audit(name, "login.failed", "wrong user name or password", req.ip)
                left = self.limiter.left(req.ip)
                msg = "Wrong user name or password."
                if 0 < left <= 2:
                    msg += f" {left} attempt{'s' if left > 1 else ''} left before a 5 minute block."
                raise HttpError(HTTPStatus.UNAUTHORIZED, msg)
            self.limiter.reset(req.ip)
            token = db.create_session(user["id"], req.ip, req.h.headers.get("User-Agent", ""))
            db.audit(user["username"], "login", "account site", req.ip)
            return jresp({"user": public_user(user)}, headers={"Set-Cookie": req.cookie(token, SESSION_SECONDS)})

        @r("POST", "/api/logout", public=True)
        def logout(req):
            if req.user and req.token:
                db.end_session(req.token)
                self.audit(req, "logout")
            return jresp({"ok": True}, headers={"Set-Cookie": req.cookie("", 0)})

        @r("GET", "/api/me")
        def me(req):
            return jresp({"user": public_user(req.user), "login": True, "roles": ROLES, "categories": []})

        # -- users (admin) --
        @r("GET", "/api/users", role="admin")
        def users(req):
            counts = db.session_counts()
            rows = [dict(public_user(u), sessions=counts.get(u["id"], 0)) for u in db.users()]
            return jresp({"rows": rows})

        @r("POST", "/api/users", role="admin")
        def user_add(req):
            b = req.json()
            uid = db.create_user(b.get("username", ""), b.get("password", ""), b.get("role", "operator"),
                                 b.get("display_name", ""), created_by=req.who)
            u = db.user(uid)
            self.audit(req, "user.add", f"{u['username']} ({u['role']})")
            return jresp(public_user(u), HTTPStatus.CREATED)

        @r("PUT", r"/api/users/(\d+)", role="admin")
        def user_edit(req, uid):
            uid = int(uid)
            b = req.json()
            before = db.user(uid)
            if not before:
                raise HttpError(HTTPStatus.NOT_FOUND, "No such user.")
            if uid == req.user["id"] and (b.get("role", before["role"]) != before["role"]
                                          or bool(b.get("active", before["active"])) != bool(before["active"])):
                raise AppError("You cannot change your own role or disable yourself.")
            db.update_user(uid, display_name=b.get("display_name"), role=b.get("role"), active=b.get("active"))
            after = db.user(uid)
            changes = [f"{k}: {before[k]} -> {after[k]}" for k in ("display_name", "role", "active") if before[k] != after[k]]
            self.audit(req, "user.edit", f"{after['username']}: {', '.join(changes) or 'no change'}")
            return jresp(public_user(after))

        @r("POST", r"/api/users/(\d+)/password", role="admin")
        def user_password(req, uid):
            uid = int(uid)
            u = db.user(uid)
            if not u:
                raise HttpError(HTTPStatus.NOT_FOUND, "No such user.")
            db.set_password(uid, req.json().get("password", ""), keep_token_hash=req.token_hash if uid == req.user["id"] else None)
            self.audit(req, "user.password_reset", u["username"])
            return jresp({"ok": True})

        @r("DELETE", r"/api/users/(\d+)", role="admin")
        def user_delete(req, uid):
            uid = int(uid)
            if uid == req.user["id"]:
                raise AppError("You cannot delete your own account.")
            u = db.user(uid)
            if u:
                db.delete_user(uid)
                self.audit(req, "user.delete", u["username"])
            return jresp({"ok": True})

        # -- own account --
        @r("POST", "/api/account/password")
        def own_password(req):
            b = req.json()
            if not db.check_password(req.user["id"], b.get("current", "")):
                raise AppError("Your current password is not right.")
            if b.get("new", "") == b.get("current", ""):
                raise AppError("The new password must be different.")
            db.set_password(req.user["id"], b.get("new", ""), keep_token_hash=req.token_hash)
            self.audit(req, "account.password")
            return jresp({"ok": True})

        @r("GET", "/api/account/sessions")
        def own_sessions(req):
            rows = db.sessions(req.user["id"])
            for s in rows:
                s["current"] = s.pop("token_hash") == req.token_hash
            return jresp({"rows": rows})

        @r("POST", "/api/account/logout-others")
        def logout_others(req):
            n = db.end_other_sessions(req.user["id"], req.token_hash)
            self.audit(req, "account.logout_others", f"{n} session(s)")
            return jresp({"ended": n})

        # -- gates + audit (admin) --
        @r("GET", "/api/gates", role="admin")
        def gates(req):
            meta = db.meta()
            return jresp({"gates": db.gates(), "sync_key_set": len(self.sync_key) >= 16,
                          "instance_id": meta.get("instance_id"), "revision": int(meta.get("revision", 0)),
                          "users": len(db.users())})

        @r("DELETE", "/api/gates/(.+)", role="admin")
        def gate_forget(req, name):
            name = unquote(name)
            db.forget_gate(name)
            self.audit(req, "gate.forget", name)
            return jresp({"ok": True})

        @r("GET", "/api/audit", role="admin")
        def audit_log(req):
            q = req.query
            try:
                limit = max(1, min(int(q.get("limit") or 50), 500))
                offset = max(0, int(q.get("offset") or 0))
            except ValueError:
                raise HttpError(HTTPStatus.BAD_REQUEST, "Bad paging.") from None
            return jresp(db.audit_log(user=q.get("user", ""), action=q.get("action", ""), limit=limit, offset=offset))

        # -- the gate dashboard's pull --
        @r("GET", "/api/sync/accounts", public=True)
        def sync_accounts(req):
            if len(self.sync_key) < 16:
                raise HttpError(HTTPStatus.SERVICE_UNAVAILABLE, "SYNC_KEY is not set on the account site.")
            key = "sync:" + req.ip
            if self.sync_limiter.blocked_for(key):
                raise HttpError(HTTPStatus.TOO_MANY_REQUESTS, "Too many wrong sync keys.")
            auth = req.h.headers.get("Authorization", "")
            token = auth[7:].strip() if auth.startswith("Bearer ") else ""
            if not security.same_secret(token, self.sync_key):
                self.sync_limiter.failed(key)
                db.audit("", "sync.refused", "wrong sync key", req.ip)
                raise HttpError(HTTPStatus.UNAUTHORIZED, "Wrong sync key.")
            meta = db.meta()
            users = db.export_users()
            gate = re.sub(r"[^\w.\- ]", "", req.h.headers.get("X-Gate-Name", "gate"))[:64] or "gate"
            if db.gate_seen(gate, req.ip, len(users), int(meta.get("revision", 0)), req.h.headers.get("X-Gate-Version", "")[:32]):
                db.audit("", "gate.linked", f"{gate} synced for the first time", req.ip)
            return jresp({"instance_id": meta["instance_id"], "revision": int(meta.get("revision", 0)), "users": users})


def make_handler(site):
    class Handler(BaseHTTPRequestHandler):
        server_version = "GateAccounts"
        sys_version = ""
        protocol_version = "HTTP/1.1"
        timeout = 15

        def log_message(self, fmt, *args):
            log.debug("%s - %s", self.address_string(), fmt % args)

        def _token(self):
            try:
                c = SimpleCookie(self.headers.get("Cookie", ""))
            except CookieError:
                return None
            return c[COOKIE].value if COOKIE in c else None

        def _write(self, resp, req):
            body = resp.body if isinstance(resp.body, bytes) else str(resp.body).encode()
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

        def _check_unsafe(self, req):
            if self.headers.get("X-Requested-With") != "anpr":
                raise HttpError(HTTPStatus.FORBIDDEN, "Missing request header.")
            length = int(self.headers.get("Content-Length") or 0)
            if length and not (self.headers.get("Content-Type") or "").startswith("application/json"):
                raise HttpError(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, "Send JSON.")
            origin = self.headers.get("Origin")
            if origin and urlparse(origin).netloc != self.headers.get("Host"):
                raise HttpError(HTTPStatus.FORBIDDEN, "Cross-site request refused.")

        def _dispatch(self, method):
            req = None
            try:
                req = Request(self, method, site.trust_proxy)
                if method in ("POST", "PUT", "DELETE"):
                    self._check_unsafe(req)
                user, th = site.db.session_user(self._token())
                if user:
                    req.user, req.token, req.token_hash = user, self._token(), th
                resp = site.handle(req)
            except HttpError as e:
                resp = jresp({"error": e.message}, e.status)
            except AppError as e:
                resp = jresp({"error": str(e)}, HTTPStatus.UNPROCESSABLE_ENTITY)
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception:
                log.exception("%s %s failed", method, self.path)
                resp = jresp({"error": "Server error - try again in a moment."}, HTTPStatus.INTERNAL_SERVER_ERROR)
            if method in ("POST", "PUT", "DELETE") and (req is None or req._body is None):
                length = int(self.headers.get("Content-Length") or 0)
                if 0 < length <= MAX_BODY:
                    try:
                        self.rfile.read(length)
                    except OSError:
                        self.close_connection = True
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


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    url = os.environ.get("DATABASE_URL") or "sqlite:///accounts.db"
    db = AccountDB(url)
    site = AccountSite(db, sync_key=os.environ.get("SYNC_KEY", ""), setup_token=os.environ.get("SETUP_TOKEN", ""),
                       trust_proxy=os.environ.get("TRUST_PROXY") == "1")
    port = int(os.environ.get("PORT", "8090"))
    host = os.environ.get("HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    server = Server((host, port), make_handler(site))
    log.info("account site on http://%s:%d  (database: %s)", host, port, "postgres" if db.pg else url)
    if len(site.sync_key) < 16:
        log.warning("SYNC_KEY is not set (or shorter than 16 characters): gates cannot sync.")
    if not db.has_users():
        log.warning("No accounts yet: open /setup and use SETUP_TOKEN to create the first admin.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
