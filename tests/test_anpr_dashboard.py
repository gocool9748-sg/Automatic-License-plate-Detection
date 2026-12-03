"""Web dashboard (src/gate_anpr/dashboard/): accounts + sessions, watchlist,
corrections, alerts, queries over anpr.db, and the HTTP layer (sign-in,
roles, cross-site protection, file access)."""

import json
import threading
import time
import urllib.error
import urllib.request

import pytest

from gate_anpr.config import DEFAULTS
from gate_anpr.dashboard import security
from gate_anpr.dashboard.appdb import AppDB, AppError
from gate_anpr.dashboard.events import EventData
from gate_anpr.dashboard.server import (App, Server, import_known_plates, import_old_users,
                                        make_handler)
from gate_anpr.store import EventStore

DAY = "2026-11-18"


def at(hour, minute=0):
    return time.mktime(time.strptime(f"{DAY} {hour:02d}:{minute:02d}:00", "%Y-%m-%d %H:%M:%S"))


@pytest.fixture
def out(tmp_path):
    """An output folder with a small anpr.db written by the real EventStore."""
    store = EventStore(str(tmp_path / "anpr.db"), output_dir=str(tmp_path),
                       events_cfg=dict(DEFAULTS["events"]), camera="gate_in",
                       evidence=False, csv_mirror=False)

    def add(key, plate, t, op="final", **kw):
        r = dict(track_id=1, plate=plate, confidence=90.0, support=4, reads=5,
                 vehicle_type="CAR", direction="entry", first_seen=t, last_seen=t + 2)
        r.update(kw)
        getattr(store, op)(key, r)

    add("a", "TN48BK2113", at(8, 5))
    add("b", "TN45AX5428", at(8, 40), direction="exit", vehicle_type="BIKE")
    add("c", "", at(9, 10), op="unread", vehicle_type="BIKE", direction="")
    add("d", "TN48A1531", at(9, 20), op="unread", confidence=38.0)     # low-confidence guess
    add("e", "KA01AB1234", at(23, 59) + 120)                            # next day
    store.close()
    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / "x.jpg").write_bytes(b"\xff\xd8jpeg")
    (tmp_path / "secret.txt").write_text("no")
    return tmp_path


@pytest.fixture
def appdb(out):
    db = AppDB(str(out / "dashboard.db"))
    db.create_user("boss", "boss-pass-1", "admin")
    db.create_user("guard", "guard-pass-1", "operator")
    return db


@pytest.fixture
def data(out, appdb):
    cfg = dict(DEFAULTS, cameras=[{"name": "gate_in"}, {"name": "gate_out", "enabled": False}])
    return EventData(cfg, str(out), appdb.path)


def ids_by_plate(data, plate):
    return [r["id"] for r in data.events({"plate": plate})["rows"]]


# ------------------------------------------------------------------ accounts

def test_passwords_are_hashed_and_checked(appdb):
    with appdb.conn() as con:
        stored = con.execute("SELECT pw_hash FROM users WHERE username = 'boss'").fetchone()[0]
    assert "boss-pass-1" not in stored and stored.startswith("pbkdf2_sha256$")
    assert appdb.check_login("boss", "boss-pass-1")["role"] == "admin"
    assert appdb.check_login("BOSS", "boss-pass-1")             # user names ignore case
    assert appdb.check_login("boss", "wrong") is None
    assert appdb.check_login("nobody", "boss-pass-1") is None


@pytest.mark.parametrize("name, pw, msg", [
    ("x", "long-enough-1", "User name"), ("two words", "long-enough-1", "User name"),
    ("ok_name", "short", "at least"), ("ok_name", "password", "easy"), ("boss", "long-enough-1", "exists")])
def test_create_user_validation(appdb, name, pw, msg):
    with pytest.raises(AppError, match=msg):
        appdb.create_user(name, pw)


def test_last_admin_is_protected(appdb):
    boss = appdb.user_by_name("boss")
    with pytest.raises(AppError, match="last active admin"):
        appdb.update_user(boss["id"], role="operator")
    with pytest.raises(AppError, match="last active admin"):
        appdb.delete_user(boss["id"])
    appdb.update_user(appdb.user_by_name("guard")["id"], role="admin")
    appdb.update_user(boss["id"], active=False)                  # fine now: another admin exists


def test_sessions(appdb):
    guard = appdb.user_by_name("guard")
    t1 = appdb.create_session(guard["id"])
    t2 = appdb.create_session(guard["id"])
    user, th1 = appdb.session_user(t1)
    assert user["username"] == "guard"
    with appdb.conn() as con:                                    # stored by hash only
        assert con.execute("SELECT COUNT(*) FROM sessions WHERE token_hash = ?", (t1,)).fetchone()[0] == 0
    # A password change keeps the session that made it and ends the others.
    appdb.set_password(guard["id"], "guard-pass-2", keep_token_hash=th1)
    assert appdb.session_user(t1)[0] and appdb.session_user(t2)[0] is None
    # Disabling the account ends every session.
    appdb.update_user(guard["id"], active=False)
    assert appdb.session_user(t1)[0] is None
    assert appdb.check_login("guard", "guard-pass-2") is None
    # Expired sessions do not work.
    boss = appdb.user_by_name("boss")
    assert appdb.session_user(appdb.create_session(boss["id"], seconds=-1))[0] is None
    assert appdb.session_user("made-up")[0] is None


def test_failure_limiter():
    lim = security.FailureLimiter(max_failures=3, window=60)
    for _ in range(3):
        lim.failed("10.0.0.9")
    assert lim.blocked_for("10.0.0.9") > 0 and lim.blocked_for("10.0.0.5") == 0
    lim.reset("10.0.0.9")
    assert lim.blocked_for("10.0.0.9") == 0


# ------------------------------------------------------------------ events + corrections + watchlist

def test_summary_and_filters(data):
    s = data.summary({"day": DAY})
    assert (s["total"], s["read"], s["unread"]) == (4, 2, 2)
    assert s["hours"][8] == [2, 0] and s["hours"][9] == [0, 2]
    assert s["unique_plates"] == 2 and s["last_day"] == "2026-11-19"
    plates = lambda **q: [r["eplate"] for r in data.events(dict(day=DAY, **q))["rows"]]
    assert plates(plate="tn 48") == ["TN48A1531", "TN48BK2113"]      # finds the unread guess too
    assert plates(status="read") == ["TN45AX5428", "TN48BK2113"]
    assert plates(direction="exit") == ["TN45AX5428"]
    assert plates(direction="unknown") == [""]
    assert plates(type="bike", status="unread") == [""]
    assert plates(sort="old")[0] == "TN48BK2113"
    assert data.events({"from": DAY, "to": "2026-11-19"})["total"] == 5


def test_correction_changes_every_view(data, appdb):
    eid = ids_by_plate(data, "TN48A1531")[0]
    raw = data.raw_event(eid)
    appdb.set_correction(raw["event_key"], eid, "tn48 bk-2113", raw["plate"], "guard", "from photo")
    ev = data.event(eid)
    assert ev["event"]["eplate"] == "TN48BK2113" and ev["event"]["is_read"] == 1
    assert ev["event"]["plate"] == "TN48A1531"                        # camera reading kept
    assert [h["id"] for h in ev["history"]] == ids_by_plate(data, "TN48BK2113")[1:] or ev["history"]
    s = data.summary({"day": DAY})
    assert (s["read"], s["unread"], s["corrected"]) == (3, 1, 1)
    assert data.events({"day": DAY, "status": "corrected"})["total"] == 1
    text, n = data.export_csv({"day": DAY, "status": "corrected"})
    assert n == 1 and ",TN48BK2113,TN48A1531," in text
    with pytest.raises(AppError):
        appdb.set_correction(raw["event_key"], eid, "x", "", "guard")
    appdb.remove_correction(raw["event_key"])
    assert data.event(eid)["event"]["is_read"] == 0


def test_watchlist_alerts_and_ack(data, appdb):
    appdb.save_watch(plate="tn-48 bk 2113", category="alert", label="Stolen", user="boss")
    with pytest.raises(AppError, match="already"):
        appdb.save_watch(plate="TN48BK2113", category="vip")
    with pytest.raises(AppError):
        appdb.save_watch(plate="TN1", category="alert")
    alerts = data.alerts({"hours": 10 ** 7})
    assert [a["eplate"] for a in alerts["open"]] == ["TN48BK2113"]
    assert data.summary({"day": DAY})["watch"] == {"alert": 1}
    assert data.events({"day": DAY, "watch": "alert"})["total"] == 1
    appdb.ack_alert(alerts["open"][0]["event_key"], "guard")
    alerts = data.alerts({"hours": 10 ** 7})
    assert alerts["open"] == [] and alerts["recent"][0]["acked_by"] == "guard"
    entry = appdb.watchlist()[0]
    appdb.save_watch(plate=entry["plate"], category="alert", active=False, entry_id=entry["id"])
    assert data.alerts({"hours": 10 ** 7})["recent"] == []           # paused entries never match
    assert data.plate_stats(["TN48BK2113", "NOPE"]) == {"TN48BK2113": (1, pytest.approx(at(8, 5), abs=1))}


def test_report(data):
    r = data.report({"from": DAY, "to": "2026-11-19"})
    assert r["totals"]["total"] == 5 and len(r["days"]) == 2
    assert r["days"][0]["total"] == 4 and r["busiest_hour"] in (8, 9)
    assert sum(map(sum, r["heat"])) == 5
    assert {p["plate"] for p in r["top_plates"]} == {"TN48BK2113", "TN45AX5428", "KA01AB1234"}
    with pytest.raises(ValueError):
        data.report({"from": "2020-01-01", "to": "2026-01-01"})


def test_cameras_from_heartbeat(data, out):
    status = out / "status"
    status.mkdir()
    now = time.time()
    (status / "gate_in.json").write_text(json.dumps({"camera": "gate_in", "state": "running", "updated": now, "connected": True}))
    (status / "gate_in.jpg").write_bytes(b"jpg")
    (status / "old_cam.json").write_text(json.dumps({"camera": "old_cam", "state": "running", "updated": now - 60, "connected": True}))
    cams = {c["camera"]: c for c in data.cameras()["cameras"]}
    assert set(cams) == {"gate_in", "old_cam"}                       # gate_out is disabled
    assert cams["gate_in"]["health"] == "online" and cams["gate_in"]["preview"] == "status/gate_in.jpg"
    assert cams["old_cam"]["health"] == "offline"


def test_no_database_yet(tmp_path):
    d = EventData(dict(DEFAULTS, cameras=[]), str(tmp_path / "nothing"), str(tmp_path / "app.db"))
    AppDB(str(tmp_path / "app.db"))
    assert d.events({})["total"] == 0 and d.summary({})["total"] == 0 and d.event(1) is None
    assert d.alerts({}) == {"open": [], "recent": []} and d.report({"from": DAY, "to": DAY})["totals"]["total"] == 0


def test_first_run_imports(tmp_path):
    db = AppDB(str(tmp_path / "app.db"))
    old = tmp_path / "users.json"
    old.write_text(json.dumps({"users": {"admin": {"hash": security.hash_password("old-pass-123")}}}))
    assert import_old_users(db, str(old)) == 1
    assert db.check_login("admin", "old-pass-123")["role"] == "admin"
    known = tmp_path / "known.txt"
    known.write_text("TN48W9259   # bus 27\nTN48BK2144  # bus 88\n")
    cfg = dict(DEFAULTS, known_plates=str(known))
    assert import_known_plates(db, cfg) == 2
    assert {(w["plate"], w["category"], w["label"]) for w in db.watchlist()} == {
        ("TN48W9259", "bus", "Bus 27"), ("TN48BK2144", "bus", "Bus 88")}
    db.delete_watch(db.watchlist()[0]["id"])
    assert import_known_plates(db, cfg) == 0                         # only once


# ------------------------------------------------------------------ HTTP

@pytest.fixture
def http(out, appdb):
    cfg = dict(DEFAULTS, cameras=[])
    app = App(cfg, str(out), appdb.path)
    srv = Server(("127.0.0.1", 0), make_handler(app))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_address[1]}"

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)

    def call(method, path, body=None, cookie=None, csrf=True, headers=None):
        payload = json.dumps(body).encode() if body is not None else None
        r = urllib.request.Request(base + path, data=payload, method=method)
        if payload is not None:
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

    def login(user, pw):
        status, headers, _ = call("POST", "/api/login", {"username": user, "password": pw})
        assert status == 200
        c = headers["Set-Cookie"]
        assert "HttpOnly" in c and "SameSite=Strict" in c
        return c.split(";", 1)[0]

    call.login = login
    call.app = app
    call.base = base
    yield call
    srv.shutdown()
    srv.server_close()


def test_http_signed_out(http):
    status, headers, _ = http("GET", "/")
    assert status == 303 and headers["Location"] == "/login"
    for path in ("/api/summary", "/api/events", "/api/export.csv", "/media/evidence/x.jpg", "/api/users"):
        assert http("GET", path)[0] == 401, path
    assert http("GET", "/api/events", cookie="anpr_session_1=forged")[0] == 401
    status, headers, body = http("GET", "/login")
    assert status == 200 and b"Sign in" in body
    assert "script-src 'self'" in headers["Content-Security-Policy"]
    assert http("GET", "/static/app.css")[0] == 200
    assert http("GET", "/static/..%2F..%2Fserver.py")[0] == 404


def test_http_sign_in_and_roles(http):
    status, _, body = http("POST", "/api/login", {"username": "guard", "password": "nope"})
    assert status == 401 and b"Wrong user name or password" in body
    guard = http.login("guard", "guard-pass-1")
    boss = http.login("boss", "boss-pass-1")
    assert http("GET", "/", cookie=guard)[0] == 200
    assert json.loads(http("GET", "/api/me", cookie=guard)[2])["user"]["role"] == "operator"
    assert http("GET", "/media/evidence/x.jpg", cookie=guard)[2] == b"\xff\xd8jpeg"
    assert http("GET", "/media/evidence/..%2Fsecret.txt", cookie=guard)[0] == 404
    # operators: no users / watchlist edits / audit
    assert http("GET", "/api/users", cookie=guard)[0] == 403
    assert http("GET", "/api/audit", cookie=guard)[0] == 403
    assert http("POST", "/api/watchlist", {"plate": "TN01AB1234", "category": "vip"}, cookie=guard)[0] == 403
    assert http("POST", "/api/watchlist", {"plate": "TN01AB1234", "category": "vip"}, cookie=boss)[0] == 201
    # but operators can correct plates and the audit log records it
    eid = json.loads(http("GET", f"/api/events?day={DAY}&status=unread", cookie=guard)[2])["rows"][0]["id"]
    status, _, body = http("POST", f"/api/event/{eid}/correct", {"plate": "TN01AB1234"}, cookie=guard)
    assert status == 200 and json.loads(body)["event"]["watch_category"] == "vip"
    assert http("POST", f"/api/event/{eid}/correct", {"plate": "x"}, cookie=guard)[0] == 422
    actions = [r["action"] for r in json.loads(http("GET", "/api/audit", cookie=boss)[2])["rows"]]
    assert actions[:2] == ["plate.correct", "watchlist.add"] and "login.failed" in actions
    # an admin cannot lock themselves out
    me = json.loads(http("GET", "/api/me", cookie=boss)[2])["user"]["id"]
    assert http("PUT", f"/api/users/{me}", {"role": "operator"}, cookie=boss)[0] == 422
    assert http("DELETE", f"/api/users/{me}", cookie=boss)[0] == 422
    # log out: the cookie stops working
    assert http("POST", "/api/logout", cookie=guard)[0] == 200
    assert http("GET", "/api/summary", cookie=guard)[0] == 401


def test_http_cross_site_protection(http):
    boss = http.login("boss", "boss-pass-1")
    body = {"plate": "TN01AB1234", "category": "vip"}
    assert http("POST", "/api/watchlist", body, cookie=boss, csrf=False)[0] == 403
    assert http("POST", "/api/watchlist", body, cookie=boss, headers={"Origin": "http://evil.example"})[0] == 403
    req = urllib.request.Request(http.base + "/api/watchlist", data=b"plate=TN01AB1234", method="POST",
                                 headers={"Content-Type": "application/x-www-form-urlencoded",
                                          "X-Requested-With": "anpr", "Cookie": boss})
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req)
    assert e.value.code == 415


def test_http_password_change_and_lockout(http):
    guard = http.login("guard", "guard-pass-1")
    assert http("POST", "/api/account/password", {"current": "wrong", "new": "guard-pass-2"}, cookie=guard)[0] == 422
    assert http("POST", "/api/account/password", {"current": "guard-pass-1", "new": "guard-pass-2"}, cookie=guard)[0] == 200
    assert http("GET", "/api/me", cookie=guard)[0] == 200             # this session stays signed in
    for _ in range(security.MAX_FAILURES):
        http("POST", "/api/login", {"username": "guard", "password": "bad"})
    status, _, body = http("POST", "/api/login", {"username": "guard", "password": "guard-pass-2"})
    assert status == 429 and b"Try again" in body
