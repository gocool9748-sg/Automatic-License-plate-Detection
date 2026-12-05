"""Gate ANPR online site: the gate dashboard on the internet + the user accounts.

Runs on Render (render.yaml) or locally:  python -m admin_site

The pages, routes and queries are the gate dashboard's own
(src/gate_anpr/dashboard): CloudSite is the dashboard App running on Postgres
(admin_site/db.py) instead of anpr.db + dashboard.db, plus:

  * /setup                    first admin (needs SETUP_TOKEN, only while empty)
  * GET  /api/sync/accounts   the gate PC pulls the accounts (Bearer SYNC_KEY)
  * POST /api/ingest/events   the gate PC pushes vehicles + photos (Bearer SYNC_KEY)
  * POST /api/ingest/cameras  ... and camera status + a still every 10 s
  * /api/gates                which gate PCs are connected (admin)

The gate PC only ever connects out to this site; nothing here connects to it.

Environment:
    DATABASE_URL   postgres://... on Render (default: sqlite:///accounts.db here)
    SYNC_KEY       shared secret of the gate PC (account sync + uploads)
    SETUP_TOKEN    needed once, to create the first admin
    TRUST_PROXY    1 behind Render's proxy (client address + https from its headers)
    IMAGE_DAYS     keep photos this many days (default 5 - the free database is 1 GB)
    EVENT_DAYS     keep vehicles this many days (default 30)
    TZ             time zone for "today" / hours (Render: Asia/Kolkata)
    PORT / HOST    where to listen (Render sets PORT)
"""

import base64
import binascii
import json
import logging
import os
import re
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from urllib.parse import unquote

from gate_anpr.dashboard.events import EventData
from gate_anpr.dashboard.server import (App, HttpError, Response, Server, cookie, jresp, make_handler,
                                        public_user, redirect)

from . import security
from .db import SESSION_SECONDS, AccountDB, AppError

log = logging.getLogger("online")

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_DIR = os.path.join(HERE, "web")
CLOUD_STALE = 35.0                  # cameras report every 10 s; silent longer = offline
INGEST_MAX_BODY = 12 * 1024 * 1024
MAX_IMAGE = 600 * 1024
KEY_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class CloudEventData(EventData):
    """The dashboard's queries, on the online database (all tables in one place)."""

    APP = ""

    def __init__(self, db):
        self.store = db
        self.cfg = {"cameras": []}
        self.out_dir = os.path.join(tempfile.gettempdir(), "gate-online-no-files")   # never exists
        self.db_path = "online database"
        self.app_db_path = ""

    def db(self):
        return self.store.open()

    def cameras(self):
        now = time.time()
        out = []
        for row in self.store.camera_rows():
            try:
                data = json.loads(row["data"] or "{}")
            except ValueError:
                data = {}
            data.update(camera=row["name"], gate=row["gate"])
            data["age"] = now - row["received_at"]
            state = data.get("state", "running")
            if state == "running" and data["age"] > CLOUD_STALE:
                state = "not running"           # the gate stopped uploading (PC off / no internet)
            data["state"] = state
            if state == "running":
                data["health"] = "online" if data.get("connected") else "no video"
            else:
                data["health"] = "stopped" if state == "stopped" else "offline"
            if row["preview_at"]:
                data["preview"] = f"cam/{row['name']}"
                data["preview_age"] = now - row["preview_at"]
            else:
                data["preview"] = None
            out.append(data)
        return {"cameras": out, "now": now}


def _b64(value):
    if not value:
        return None
    try:
        data = base64.b64decode(value, validate=True)
    except (binascii.Error, ValueError):
        raise HttpError(HTTPStatus.BAD_REQUEST, "Invalid image data.") from None
    if len(data) > MAX_IMAGE:
        raise HttpError(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, "Image too large.")
    if not data.startswith(b"\xff\xd8"):
        raise HttpError(HTTPStatus.BAD_REQUEST, "Images must be JPEG.")
    return data


SITES = ("all", "accounts", "monitor")

# What each kind of site does NOT serve (path prefixes). Both share one database,
# so a user added on the accounts site signs in on the monitoring site at once.
BLOCKED = {
    "accounts": ("/api/summary", "/api/events", "/api/event/", "/api/cameras", "/api/alerts", "/api/options",
                 "/api/report", "/api/export.csv", "/api/watchlist", "/api/ingest/", "/api/sync/", "/api/gates",
                 "/media/"),
    "monitor": ("/api/users", "/api/audit", "/setup", "/api/setup", "/site/"),
    "all": (),
}


class CloudSite(App):
    def __init__(self, db, *, sync_key="", setup_token="", trust_proxy=False, image_days=5, event_days=30,
                 site="all", accounts_url="", monitor_url=""):
        """site: "accounts" (users, sign-in history), "monitor" (cameras, vehicles;
        the gate PC talks to this one) or "all" (both on one site)."""
        if site not in SITES:
            raise ValueError(f"SITE must be one of {SITES}")
        self.db = db
        self.site = site
        self.links = {"accounts": accounts_url.rstrip("/"), "monitor": monitor_url.rstrip("/")}
        db.site_label = {"accounts": "accounts site", "monitor": "monitoring site"}.get(site, "")
        self.sync_key = sync_key
        self.setup_token = setup_token
        self.image_days = image_days
        self.event_days = event_days
        self.sync_limiter = security.FailureLimiter(max_failures=20, window=600)
        self._last_prune = 0.0
        self._prune_lock = threading.Lock()
        super().__init__({}, "", "", appdb=db, data=CloudEventData(db), mode="cloud", trust_proxy=trust_proxy)
        self._register_cloud()

    def handle(self, req):
        if req.path.startswith(BLOCKED[self.site]):
            other = self.links["monitor" if self.site == "accounts" else "accounts"]
            what = "the monitoring site" if self.site == "accounts" else "the accounts site"
            raise HttpError(HTTPStatus.NOT_FOUND, f"Not on this site - that is on {what}" + (f": {other}" if other else "."))
        # A fresh database has no accounts yet: the first admin is made on the accounts site.
        if req.method == "GET" and req.path in ("/", "/login") and not self.db.has_users():
            if self.site == "monitor":
                return redirect(self.links["accounts"] + "/setup" if self.links["accounts"] else "/login")
            return redirect("/setup")
        return super().handle(req)

    # -- the gate PC's key -------------------------------------------------

    def check_gate_key(self, req):
        if len(self.sync_key) < 16:
            raise HttpError(HTTPStatus.SERVICE_UNAVAILABLE, "SYNC_KEY is not set on the online site.")
        key = "sync:" + req.ip
        if self.sync_limiter.blocked_for(key):
            raise HttpError(HTTPStatus.TOO_MANY_REQUESTS, "Too many wrong sync keys.")
        auth = req.h.headers.get("Authorization", "")
        token = auth[7:].strip() if auth.startswith("Bearer ") else ""
        if not security.same_secret(token, self.sync_key):
            self.sync_limiter.failed(key)
            self.db.audit("", "sync.refused", "wrong sync key", req.ip)
            raise HttpError(HTTPStatus.UNAUTHORIZED, "Wrong sync key.")
        gate = re.sub(r"[^\w.\- ]", "", req.h.headers.get("X-Gate-Name", "gate"))[:64] or "gate"
        meta = self.db.meta()
        if self.db.gate_seen(gate, req.ip, len(self.db.users()), int(meta.get("revision", 0)),
                             req.h.headers.get("X-Gate-Version", "")[:32]):
            self.db.audit("", "gate.linked", f"{gate} connected for the first time", req.ip)
        return gate, meta

    def maybe_prune(self):
        if time.time() - self._last_prune < 600 or not self._prune_lock.acquire(blocking=False):
            return
        try:
            self._last_prune = time.time()
            n_img, n_ev = self.db.prune(self.image_days, self.event_days)
            if n_img or n_ev:
                log.info("pruned %d photo(s) and %d vehicle(s)", n_img, n_ev)
        except Exception:
            log.exception("pruning failed")
        finally:
            self._prune_lock.release()

    # -- extra routes ------------------------------------------------------

    def _register_cloud(self):
        r, db = self.route, self.db

        @r("GET", "/setup", public=True)
        def setup_page(req):
            if db.has_users():
                return redirect("/login")
            return self.file(os.path.join(SITE_DIR, "setup.html"), SITE_DIR)

        @r("GET", "/site/(.+)", public=True)
        def site_static(req, rel):
            return self.file(os.path.join(SITE_DIR, unquote(rel)), SITE_DIR)

        @r("GET", "/api/site", public=True)
        def site_info(req):
            return jresp({"site": self.site, "links": self.links})

        @r("GET", "/healthz", public=True)
        def healthz(req):
            db.ping()
            return Response(b"ok", "text/plain", headers={"Cache-Control": "no-store"})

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
                         {"Set-Cookie": cookie(token, SESSION_SECONDS, req.port, req.https)})

        # -- the gate PC --
        @r("GET", "/api/sync/accounts", public=True)
        def sync_accounts(req):
            _, meta = self.check_gate_key(req)
            return jresp({"instance_id": meta["instance_id"], "revision": int(meta.get("revision", 0)),
                          "users": db.export_users()})

        @r("POST", "/api/ingest/events", public=True)
        def ingest_events(req):
            gate, meta = self.check_gate_key(req)
            b = req.json(max_body=INGEST_MAX_BODY)
            events = b.get("events")
            if not isinstance(events, list) or len(events) > 200:
                raise HttpError(HTTPStatus.BAD_REQUEST, "events must be a list (at most 200).")
            for ev in events:
                if not isinstance(ev, dict):
                    raise HttpError(HTTPStatus.BAD_REQUEST, "Each event must be an object.")
                imgs = ev.get("images") or {}
                ev["images"] = {k: _b64(imgs.get(k)) for k in ("crop", "snapshot") if imgs.get(k)}
            stored = db.ingest_events(gate, events)
            self.maybe_prune()
            return jresp({"instance_id": meta["instance_id"], "stored": stored})

        @r("POST", "/api/ingest/cameras", public=True)
        def ingest_cameras(req):
            gate, meta = self.check_gate_key(req)
            b = req.json(max_body=INGEST_MAX_BODY)
            cams = b.get("cameras")
            if not isinstance(cams, list) or len(cams) > 32:
                raise HttpError(HTTPStatus.BAD_REQUEST, "cameras must be a list (at most 32).")
            for cam in cams:
                if not isinstance(cam, dict) or not isinstance(cam.get("status", {}), dict):
                    raise HttpError(HTTPStatus.BAD_REQUEST, "Each camera must be an object.")
                cam["preview"] = _b64(cam.get("preview"))
            db.ingest_cameras(gate, cams)
            return jresp({"instance_id": meta["instance_id"], "ok": True})

        # -- photos and camera stills from the database --
        @r("GET", r"/media/img/([A-Za-z0-9_-]{1,64})/(crop|snapshot)")
        def media_image(req, key, kind):
            data = db.image(key, kind)
            if data is None:
                raise HttpError(HTTPStatus.NOT_FOUND, "Photo no longer kept.")
            return Response(data, "image/jpeg", headers={"Cache-Control": "private, max-age=86400"})

        @r("GET", r"/media/cam/([\w. -]{1,64})")
        def media_cam(req, name):
            data = db.preview(unquote(name))
            if data is None:
                raise HttpError(HTTPStatus.NOT_FOUND, "No picture yet.")
            return Response(data, "image/jpeg", headers={"Cache-Control": "no-store"})

        # -- gate computers (admin) --
        @r("GET", "/api/gates", role="admin")
        def gates(req):
            meta = db.meta()
            return jresp({"gates": db.gates(), "sync_key_set": len(self.sync_key) >= 16,
                          "instance_id": meta.get("instance_id"), "revision": int(meta.get("revision", 0)),
                          "users": len(db.users()), "db_bytes": db.size_bytes(), "db_limit": 1024 ** 3,
                          "image_days": self.image_days, "event_days": self.event_days, **db.counts()})

        @r("DELETE", "/api/gates/(.+)", role="admin")
        def gate_forget(req, name):
            name = unquote(name)
            db.forget_gate(name)
            self.audit(req, "gate.forget", name)
            return jresp({"ok": True})

        @r("DELETE", r"/api/cameras/([\w. -]{1,64})", role="admin")
        def camera_forget(req, name):
            name = unquote(name)
            db.forget_camera(name)
            self.audit(req, "camera.forget", name)
            return jresp({"ok": True})


# Older name, kept for anything that imported it.
AccountSite = CloudSite


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    os.environ.setdefault("TZ", "Asia/Kolkata")     # the college's time (Render runs in UTC otherwise)
    if hasattr(time, "tzset"):
        time.tzset()
    url = os.environ.get("DATABASE_URL") or "sqlite:///accounts.db"
    db = AccountDB(url)
    site = CloudSite(db, sync_key=os.environ.get("SYNC_KEY", ""), setup_token=os.environ.get("SETUP_TOKEN", ""),
                     trust_proxy=os.environ.get("TRUST_PROXY") == "1",
                     image_days=float(os.environ.get("IMAGE_DAYS", "5")),
                     event_days=float(os.environ.get("EVENT_DAYS", "30")),
                     site=os.environ.get("SITE", "all"),
                     accounts_url=os.environ.get("ACCOUNTS_URL", ""), monitor_url=os.environ.get("MONITOR_URL", ""))
    port = int(os.environ.get("PORT", "8090"))
    host = os.environ.get("HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    server = Server((host, port), make_handler(site))
    log.info("online %s site on http://%s:%d  (database: %s, time zone %s)", site.site, host, port,
             "postgres" if db.pg else url, time.strftime("%Z"))
    if len(site.sync_key) < 16 and site.site != "accounts":
        log.warning("SYNC_KEY is not set (or shorter than 16 characters): gates cannot connect.")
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
