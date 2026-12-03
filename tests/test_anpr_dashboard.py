"""Web dashboard (src/gate_anpr/dashboard.py): read-only queries, filters, day
summary, camera health from heartbeat files, CSV export, and the HTTP layer
(including that proof images cannot be used to read other files)."""

import json
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from gate_anpr.config import DEFAULTS
from gate_anpr.dashboard import Dashboard, make_handler
from gate_anpr.store import EventStore

DAY = "2026-11-18"


def at(hour, minute=0):
    return time.mktime(time.strptime(f"{DAY} {hour:02d}:{minute:02d}:00", "%Y-%m-%d %H:%M:%S"))


@pytest.fixture
def dash(tmp_path):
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
    add("d", "TN48A1531", at(9, 20), op="unread", confidence=38.0)   # low-confidence guess
    add("e", "KA01AB1234", at(23, 59) + 120)                          # next day
    store.close()

    (tmp_path / "evidence").mkdir()
    (tmp_path / "evidence" / "x.jpg").write_bytes(b"\xff\xd8jpeg")
    (tmp_path / "secret.txt").write_text("no")
    known = tmp_path / "known.txt"
    known.write_text("TN48BK2113  # bus 91\n")

    cfg = dict(DEFAULTS, cameras=[{"name": "gate_in"}, {"name": "gate_out", "enabled": False}],
               known_plates=str(known))
    return Dashboard(cfg, str(tmp_path))


def test_summary_counts_one_day(dash):
    s = dash.summary({"day": DAY})
    assert (s["total"], s["read"], s["unread"]) == (4, 2, 2)
    assert (s["entry"], s["exit"]) == (2, 1)    # the unread guess keeps its default direction
    assert s["known"] == 1 and s["unique_plates"] == 2
    assert s["hours"][8] == [2, 0] and s["hours"][9] == [0, 2]
    assert dict(s["types"]) == {"CAR": 2, "BIKE": 2}
    assert s["last_day"] == "2026-11-19"


def test_event_filters(dash):
    plates = lambda q: [r["plate"] for r in dash.events(dict(day=DAY, **q))["rows"]]
    assert dash.events({"day": DAY})["total"] == 4
    assert plates({"plate": "tn 48"}) == ["TN48A1531", "TN48BK2113"]   # newest first
    assert plates({"status": "read"}) == ["TN45AX5428", "TN48BK2113"]
    assert plates({"status": "known"}) == ["TN48BK2113"]
    assert plates({"direction": "exit"}) == ["TN45AX5428"]
    assert plates({"direction": "unknown"}) == [""]
    assert plates({"type": "bike", "status": "unread"}) == [""]
    assert plates({"camera": "gate_out"}) == []
    rows = dash.events({"day": DAY, "limit": 1, "offset": 1})
    assert rows["total"] == 4 and len(rows["rows"]) == 1


def test_event_detail_and_history(dash):
    first = dash.events({"plate": "TN48BK2113"})["rows"][0]
    ev = dash.event(first["id"])
    assert ev["event"]["known"] is True and ev["history"] == []
    assert dash.event(9999) is None


def test_cameras_from_heartbeat_files(dash, tmp_path):
    status = tmp_path / "status"
    status.mkdir()
    now = time.time()
    (status / "gate_in.json").write_text(json.dumps(
        {"camera": "gate_in", "state": "running", "updated": now, "connected": True}))
    (status / "test_cam.json").write_text(json.dumps(
        {"camera": "test_cam", "state": "running", "updated": now - 60, "connected": True}))
    cams = {c["camera"]: c["health"] for c in dash.cameras()["cameras"]}
    # gate_out is disabled in the config and has no heartbeat -> not listed
    assert cams == {"gate_in": "online", "test_cam": "offline"}


def test_export_csv_marks_known_plates(dash):
    lines = dash.export_csv({"day": DAY, "status": "read"}).strip().splitlines()
    assert len(lines) == 3 and lines[0].endswith(",known")
    assert lines[1].startswith("1,") and lines[1].endswith(",yes")


def test_missing_database_is_empty(tmp_path):
    d = Dashboard(dict(DEFAULTS, cameras=[]), str(tmp_path / "nothing_yet"))
    assert d.events({})["total"] == 0 and d.summary({})["total"] == 0 and d.event(1) is None


def test_http_server(dash):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(dash))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    def get(path):
        try:
            with urllib.request.urlopen(base + path) as r:
                return r.status, r.read()
        except urllib.error.HTTPError as e:
            return e.code, b""

    try:
        assert get("/")[0] == 200 and b"Main Gate ANPR" in get("/")[1]
        assert json.loads(get(f"/api/summary?day={DAY}")[1])["total"] == 4
        assert get("/media/evidence/x.jpg") == (200, b"\xff\xd8jpeg")
        assert get("/media/evidence/..%2Fsecret.txt")[0] == 403
        assert get("/api/event/abc")[0] == 400
        assert get("/nope")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


# ------------------------------------------------------------------ login

from gate_anpr import auth as authmod  # noqa: E402
from gate_anpr.auth import Auth, UserStore  # noqa: E402


@pytest.fixture
def users(tmp_path):
    u = UserStore(str(tmp_path / "users.json"))
    u.set_password("guard", "gate-pass-1")
    return u


def test_passwords_are_hashed_not_stored(users, tmp_path):
    text = (tmp_path / "users.json").read_text()
    assert "gate-pass-1" not in text and "pbkdf2_sha256$" in text
    assert users.verify("guard", "gate-pass-1")
    assert not users.verify("guard", "wrong-pass")
    assert not users.verify("nobody", "gate-pass-1")
    with pytest.raises(ValueError):
        users.set_password("x", "short")
    with pytest.raises(ValueError):
        users.set_password("two words", "long-enough")


def test_sessions_lockout_and_removed_accounts(users, monkeypatch):
    a = Auth(users)
    assert a.login("guard", "nope", "10.0.0.5") is None
    token = a.login("guard", "gate-pass-1", "10.0.0.5")
    assert a.user_for(token) == "guard" and a.user_for("made-up") is None
    a.logout(token)
    assert a.user_for(token) is None

    for _ in range(authmod.MAX_FAILURES):
        a.login("guard", "nope", "10.0.0.9")
    assert a.blocked_for("10.0.0.9") > 0          # this PC is blocked ...
    assert a.blocked_for("10.0.0.5") == 0         # ... others are not

    token = a.login("guard", "gate-pass-1", "10.0.0.5")
    users.remove("guard")
    assert a.user_for(token) is None              # deleting an account ends its sessions

    users.set_password("guard", "gate-pass-1")
    short = Auth(users, session_seconds=-1)       # already expired
    assert short.user_for(short.login("guard", "gate-pass-1", "x")) is None


def test_http_login_flow(dash, users):
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(dash, Auth(users)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)

    def req(path, data=None, cookie=None):
        r = urllib.request.Request(base + path, data=data)
        if cookie:
            r.add_header("Cookie", cookie)
        try:
            with opener.open(r) as resp:
                return resp.status, resp.headers, resp.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    try:
        # Logged out: page -> login, data and photos refused.
        status, headers, _ = req("/")
        assert status == 303 and headers["Location"] == "/login"
        assert req("/api/summary")[0] == 401
        assert req("/api/export.csv")[0] == 401
        assert req("/media/evidence/x.jpg")[0] == 401
        assert req("/api/events", cookie="anpr_session=forged")[0] == 401
        assert req("/login")[0] == 200 and req("/style.css")[0] == 200

        # Wrong password: stays on the login page with a message, no cookie.
        status, headers, body = req("/login", b"username=guard&password=wrong")
        assert status == 401 and b"Wrong user name or password" in body
        assert headers["Set-Cookie"] is None

        # Right password: session cookie, everything opens.
        status, headers, _ = req("/login", b"username=guard&password=gate-pass-1")
        assert status == 303 and headers["Location"] == "/"
        cookie = headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie
        cookie = cookie.split(";", 1)[0]
        assert req("/", cookie=cookie)[0] == 200
        assert json.loads(req("/api/me", cookie=cookie)[2]) == {"user": "guard", "login": True}
        assert req("/media/evidence/x.jpg", cookie=cookie)[2] == b"\xff\xd8jpeg"

        # Log out: the old cookie stops working.
        assert req("/logout", b"", cookie=cookie)[0] == 303
        assert req("/api/summary", cookie=cookie)[0] == 401
    finally:
        server.shutdown()
        server.server_close()
