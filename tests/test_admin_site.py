"""Account site (admin_site/) and the gate dashboard's account sync
(src/gate_anpr/dashboard/sync.py): setup, sign-in, roles, the sync API, and
the safeguards that keep the gate's accounts when the site's database is reset.

Postgres: set ANPR_TEST_PG_URL=postgresql://... to also run the database
tests against Postgres (as on Render); otherwise SQLite is used."""

import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from admin_site import security as site_security
from admin_site.db import AccountDB, AppError as SiteError
from admin_site.server import AccountSite, Server, make_handler
from gate_anpr.config import DEFAULTS
from gate_anpr.dashboard import security as gate_security
from gate_anpr.dashboard import sync
from gate_anpr.dashboard.appdb import AppDB
from gate_anpr.dashboard.server import App, link_account_server
from gate_anpr.dashboard.server import Server as GateServer
from gate_anpr.dashboard.server import make_handler as gate_handler

SYNC_KEY = "k" * 32
SETUP_TOKEN = "s" * 24


def db_urls(tmp_path):
    urls = [f"sqlite:///{tmp_path / 'accounts.db'}"]
    if os.environ.get("ANPR_TEST_PG_URL"):
        urls.append(os.environ["ANPR_TEST_PG_URL"])
    return urls


@pytest.fixture(params=["sqlite"] + (["postgres"] if os.environ.get("ANPR_TEST_PG_URL") else []))
def site_db(request, tmp_path):
    if request.param == "sqlite":
        return AccountDB(f"sqlite:///{tmp_path / 'accounts.db'}")
    url = os.environ["ANPR_TEST_PG_URL"]
    import psycopg
    with psycopg.connect(url) as con:                    # fresh tables for every test
        for t in ("users", "sessions", "audit", "gates", "meta"):
            con.execute(f"DROP TABLE IF EXISTS {t}")
    return AccountDB(url)


# ------------------------------------------------------------------ hashing + database

def test_both_sides_use_the_same_password_hashes():
    assert gate_security.check_password("pass-word-1", site_security.hash_password("pass-word-1"))
    assert site_security.check_password("pass-word-1", gate_security.hash_password("pass-word-1"))
    assert not site_security.check_password("other", gate_security.hash_password("pass-word-1"))


def test_account_db(site_db):
    meta = site_db.meta()
    assert len(meta["instance_id"]) == 32 and meta["revision"] == "0"
    boss = site_db.create_user("Boss", "boss-pass-1", "admin")
    guard = site_db.create_user("guard", "guard-pass-1")
    assert site_db.meta()["revision"] == "2"
    with pytest.raises(SiteError, match="exists"):
        site_db.create_user("BOSS", "boss-pass-1")            # names ignore case
    assert site_db.check_login("boss", "boss-pass-1")["username"] == "Boss"
    assert site_db.check_login("boss", "nope") is None
    with pytest.raises(SiteError, match="last active admin"):
        site_db.update_user(boss, role="operator")
    with pytest.raises(SiteError, match="last active admin"):
        site_db.delete_user(boss)
    t = site_db.create_session(guard)
    assert site_db.session_user(t)[0]["username"] == "guard"
    site_db.update_user(guard, active=False)
    assert site_db.session_user(t)[0] is None and site_db.check_login("guard", "guard-pass-1") is None
    exported = {u["username"]: u for u in site_db.export_users()}
    assert exported["guard"]["active"] == 0 and exported["Boss"]["pw_hash"].startswith("pbkdf2_sha256$")
    assert "password" not in json.dumps(exported).replace("pw_", "")
    site_db.gate_seen("lab-pc", "1.2.3.4", 2, 3, "v")
    site_db.gate_seen("lab-pc", "1.2.3.5", 2, 4, "v")
    assert [(g["name"], g["ip"], g["revision"]) for g in site_db.gates()] == [("lab-pc", "1.2.3.5", 4)]
    site_db.audit("Boss", "user.add", "x", "1.2.3.4")
    assert site_db.audit_log(user="Boss")["rows"][0]["user"] == "Boss"


# ------------------------------------------------------------------ HTTP

@pytest.fixture
def site(site_db):
    s = AccountSite(site_db, sync_key=SYNC_KEY, setup_token=SETUP_TOKEN, trust_proxy=True)
    srv = Server(("127.0.0.1", 0), make_handler(s))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)

    def call(method, path, body=None, cookie=None, headers=None, csrf=True):
        data = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(base + path, data=data, method=method)
        if data is not None:
            r.add_header("Content-Type", "application/json")
        if csrf:
            r.add_header("X-Requested-With", "anpr")
        if cookie:
            r.add_header("Cookie", cookie)
        for k, v in (headers or {}).items():
            r.add_header(k, v)
        try:
            with opener.open(r) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    call.base, call.db, call.site = base, site_db, s
    yield call
    srv.shutdown()
    srv.server_close()


def cookie_of(headers):
    return headers["Set-Cookie"].split(";", 1)[0]


def test_setup_then_sign_in(site):
    status, headers, _ = site("GET", "/")
    assert status == 303 and headers["Location"] == "/setup"
    assert site("GET", "/setup")[0] == 200
    bad = {"token": "wrong", "username": "admin", "password": "admin-pass-1"}
    assert site("POST", "/api/setup", bad)[0] == 422
    status, headers, _ = site("POST", "/api/setup", dict(bad, token=SETUP_TOKEN))
    assert status == 201
    admin = cookie_of(headers)
    assert site("GET", "/", cookie=admin)[0] == 200
    assert site("POST", "/api/setup", dict(bad, token=SETUP_TOKEN, username="second"))[0] == 409
    assert site("GET", "/setup")[1]["Location"] == "/login"
    # sign in again; behind the https proxy the cookie is Secure and HSTS is sent
    status, headers, _ = site("POST", "/api/login", {"username": "admin", "password": "admin-pass-1"},
                              headers={"X-Forwarded-Proto": "https", "X-Forwarded-For": "9.9.9.9"})
    assert status == 200 and "Secure" in headers["Set-Cookie"] and "HttpOnly" in headers["Set-Cookie"]
    assert headers["Strict-Transport-Security"]
    assert any(r["ip"] == "9.9.9.9" and r["action"] == "login" for r in site.db.audit_log()["rows"])


def test_roles_and_users_api(site):
    site.db.create_user("admin", "admin-pass-1", "admin")
    admin = cookie_of(site("POST", "/api/login", {"username": "admin", "password": "admin-pass-1"})[1])
    status, _, body = site("POST", "/api/users", {"username": "guard", "password": "guard-pass-1", "role": "operator"}, admin)
    assert status == 201
    gid = json.loads(body)["id"]
    guard = cookie_of(site("POST", "/api/login", {"username": "guard", "password": "guard-pass-1"})[1])
    for path in ("/api/users", "/api/gates", "/api/audit"):
        assert site("GET", path, cookie=guard)[0] == 403, path
    assert json.loads(site("GET", "/api/me", cookie=guard)[2])["user"]["role"] == "operator"
    assert site("POST", "/api/account/password", {"current": "guard-pass-1", "new": "guard-pass-2"}, guard)[0] == 200
    assert site("POST", f"/api/users/{gid}/password", {"password": "guard-pass-3"}, admin)[0] == 200
    assert site("GET", "/api/me", cookie=guard)[0] == 401             # reset by admin signs them out
    assert site("POST", "/api/users", {"username": "x2"}, admin, csrf=False)[0] == 403
    assert site("POST", "/api/users", {"username": "x2"}, admin, headers={"Origin": "https://evil.example"})[0] == 403
    assert site("GET", "/static/..%2F..%2Fserver.py")[0] == 404
    assert site("GET", "/healthz")[2] == b"ok"


def test_sync_endpoint(site):
    site.db.create_user("admin", "admin-pass-1", "admin")
    assert site("GET", "/api/sync/accounts")[0] == 401
    assert site("GET", "/api/sync/accounts", headers={"Authorization": "Bearer wrong"})[0] == 401
    status, _, body = site("GET", "/api/sync/accounts", headers={"Authorization": f"Bearer {SYNC_KEY}", "X-Gate-Name": "lab-pc"})
    data = json.loads(body)
    assert status == 200 and [u["username"] for u in data["users"]] == ["admin"]
    assert data["instance_id"] == site.db.meta()["instance_id"]
    assert [g["name"] for g in site.db.gates()] == ["lab-pc"]
    actions = [r["action"] for r in site.db.audit_log()["rows"]]
    assert "gate.linked" in actions and "sync.refused" in actions


# ------------------------------------------------------------------ the gate side

@pytest.fixture
def gate(tmp_path, monkeypatch):
    monkeypatch.setattr(sync, "LINK_FILE", str(tmp_path / "account_sync.json"))
    db = AppDB(str(tmp_path / "dashboard.db"))
    db.create_user("oldadmin", "old-pass-123", "admin")
    return db


def test_link_and_sync_end_to_end(site, gate, capsys):
    site.db.create_user("admin", "admin-pass-1", "admin")
    gid = site.db.create_user("guard", "guard-pass-1", "operator")
    assert link_account_server(gate, site.base, "lab-pc", yes=True, key="wrong" * 4) == 1
    assert gate.user_by_name("oldadmin")                                # nothing changed
    assert link_account_server(gate, site.base, "lab-pc", yes=True, key=SYNC_KEY) == 0
    assert "oldadmin" in capsys.readouterr().out                       # told who loses access
    assert {u["username"] for u in gate.users()} == {"admin", "guard"}
    assert gate.check_login("guard", "guard-pass-1")
    link = sync.load_link()
    assert link["instance_id"] == site.db.meta()["instance_id"] and link["key"] == SYNC_KEY

    s = sync.AccountSync(gate, link)
    assert s.sync_once() is None                                       # same revision: nothing to do
    token = gate.create_session(gate.user_by_name("guard")["id"])
    site.db.set_password(gid, "guard-pass-2")
    assert s.sync_once()["signed_out"] == 1
    assert gate.check_login("guard", "guard-pass-2") and not gate.check_login("guard", "guard-pass-1")
    assert gate.session_user(token)[0] is None
    site.db.update_user(gid, active=False)
    s.sync_once()
    assert gate.check_login("guard", "guard-pass-2") is None
    site.db.delete_user(gid)
    assert s.sync_once()["removed"] == 1
    assert gate.get_meta()["sync_error"] == ""


def test_sync_keeps_accounts_when_the_site_is_reset_or_unreachable(site, gate, tmp_path):
    site.db.create_user("admin", "admin-pass-1", "admin")
    assert link_account_server(gate, site.base, "lab-pc", yes=True, key=SYNC_KEY) == 0
    link = sync.load_link()
    # a new database on the site (Render's free Postgres expired): refused, accounts kept
    with site.db.conn() as c:
        c.execute("UPDATE meta SET value = 'a-new-database' WHERE key = 'instance_id'")
    site.db.create_user("stranger", "stranger-pass-1", "admin")
    with pytest.raises(sync.SyncError, match="NEW database"):
        sync.AccountSync(gate, link).sync_once()
    assert [u["username"] for u in gate.users()] == ["admin"]
    assert "NEW database" in gate.get_meta()["sync_error"]
    # site down: refused, accounts kept
    down = dict(link, url="http://127.0.0.1:9")
    with pytest.raises(sync.SyncError, match="cannot reach"):
        sync.AccountSync(gate, down).sync_once()
    assert gate.check_login("admin", "admin-pass-1")


def test_gate_refuses_a_list_without_admin(gate):
    with pytest.raises(Exception, match="no active admin"):
        gate.replace_users([{"username": "gg", "role": "operator", "active": 1, "pw_hash": gate_security.hash_password("x" * 9)}])
    with pytest.raises(Exception, match="invalid account"):
        gate.replace_users([{"username": "a", "role": "admin", "active": 1, "pw_hash": "plain"}])
    assert [u["username"] for u in gate.users()] == ["oldadmin"]


def test_linked_dashboard_is_read_only_for_accounts(tmp_path, gate):
    app = App(dict(DEFAULTS, cameras=[]), str(tmp_path), gate.path, managed_by="https://accounts.example")
    srv = GateServer(("127.0.0.1", 0), gate_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        def call(method, path, body=None, cookie=None):
            r = urllib.request.Request(base + path, data=json.dumps(body).encode() if body is not None else None, method=method,
                                       headers={"X-Requested-With": "anpr", "Content-Type": "application/json", **({"Cookie": cookie} if cookie else {})})
            try:
                with urllib.request.urlopen(r) as resp:
                    return resp.status, resp.headers, resp.read()
            except urllib.error.HTTPError as e:
                return e.code, e.headers, e.read()
        status, headers, _ = call("POST", "/api/login", {"username": "oldadmin", "password": "old-pass-123"})
        c = headers["Set-Cookie"].split(";", 1)[0]
        me = json.loads(call("GET", "/api/me", cookie=c)[2])
        assert me["accounts"]["managed_by"] == "https://accounts.example"
        status, _, body = call("POST", "/api/users", {"username": "x2", "password": "x2-pass-123"}, c)
        assert status == 422 and b"account site" in body
        assert call("POST", "/api/account/password", {"current": "old-pass-123", "new": "new-pass-123"}, c)[0] == 422
        assert call("GET", "/api/users", cookie=c)[0] == 200              # still visible, read-only
    finally:
        srv.shutdown()
        srv.server_close()
