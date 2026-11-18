"""SQLite event log (src/gate_anpr/store.py): provisional -> final, duplicate
merging (same camera / other camera), unread vehicles, proof images, CSV."""

import csv
import time

import numpy as np
import pytest

from gate_anpr.config import DEFAULTS
from gate_anpr.store import EventStore, export_csv, load_events
from gate_anpr.timing import LatencyStats


@pytest.fixture
def make_store(tmp_path):
    stores = []

    def make(camera="gate_in", **events):
        cfg = dict(DEFAULTS["events"], **events)
        s = EventStore(str(tmp_path / "anpr.db"), output_dir=str(tmp_path), events_cfg=cfg,
                       camera=camera, evidence=True, csv_mirror=True, stats=LatencyStats())
        stores.append(s)
        return s

    yield make
    for s in stores:
        try:
            s.close()
        except Exception:
            pass


def rec(plate, t, **kw):
    r = dict(track_id=1, plate=plate, confidence=90.0, support=4, reads=5, vehicle_type="CAR",
             direction="entry", first_seen=t, last_seen=t + 2)
    r.update(kw)
    return r


def images():
    return dict(crop=np.full((40, 160, 3), 200, np.uint8),
                snapshot=np.full((200, 300, 3), 100, np.uint8), quality=0.8)


def test_provisional_then_final_is_one_row(make_store, tmp_path):
    s = make_store()
    t = time.time()
    s.provisional("k1", rec("TN48BK2144", t), images())
    s.final("k1", rec("TN48BK2144", t, support=9, reads=12))
    s.flush()
    rows = load_events(str(tmp_path / "anpr.db"))
    assert len(rows) == 1
    r = rows[0]
    assert r["status"] == "final" and r["support"] == 9
    assert r["provisional_plate"] == "TN48BK2144"
    assert r["crop_path"].endswith("_plate.jpg") and (tmp_path / r["crop_path"]).is_file()
    assert (tmp_path / r["snapshot_path"]).is_file()
    assert s.stats.summary()["stages"]["log"]["n"] == 1   # first write only


def test_vote_change_updates_the_plate(make_store, tmp_path):
    s = make_store()
    t = time.time()
    s.provisional("k1", rec("TN48BK2114", t))
    s.final("k1", rec("TN48BK2144", t))
    s.flush()
    (r,) = load_events(str(tmp_path / "anpr.db"))
    assert r["plate"] == "TN48BK2144" and r["provisional_plate"] == "TN48BK2114"


def test_same_plate_soon_after_is_merged(make_store, tmp_path):
    s = make_store(dedupe_seconds=60)
    t = time.time()
    s.provisional("a", rec("TN48BK2144", t))
    s.provisional("b", rec("TN48BK2144", t + 10, support=8))
    s.final("b", rec("TN48BK2144", t + 10, support=8))
    s.flush()
    (r,) = load_events(str(tmp_path / "anpr.db"))
    assert r["merged"] >= 1 and r["support"] == 8


def test_same_plate_much_later_is_a_new_visit(make_store, tmp_path):
    s = make_store(dedupe_seconds=60)
    t = time.time()
    s.provisional("a", rec("TN48BK2144", t))
    s.provisional("b", rec("TN48BK2144", t + 600))
    s.flush()
    assert len(load_events(str(tmp_path / "anpr.db"))) == 2


def test_different_plates_are_not_merged(make_store, tmp_path):
    s = make_store()
    t = time.time()
    s.provisional("a", rec("TN48BK2144", t))
    s.provisional("b", rec("TN48BK2113", t + 1))   # fleet bus 2 characters apart
    s.flush()
    assert len(load_events(str(tmp_path / "anpr.db"))) == 2


def test_other_camera_merges_within_its_window(make_store, tmp_path):
    a = make_store("gate_in", cross_camera_dedupe_seconds=30)
    t = time.time()
    a.provisional("a", rec("TN48BK2144", t))
    a.flush()
    b = make_store("gate_out", cross_camera_dedupe_seconds=30)
    b.provisional("b", rec("TN48BK2144", t + 5))
    b.provisional("c", rec("TN48BK2144", t + 300))
    b.flush()
    rows = load_events(str(tmp_path / "anpr.db"))
    assert len(rows) == 2
    assert rows[0]["cameras"] == "gate_in,gate_out"


def test_unread_vehicle_is_logged_and_never_merged(make_store, tmp_path):
    s = make_store()
    t = time.time()
    s.unread("u1", rec("", t, confidence=0.0, support=0), images())
    s.unread("u2", rec("", t + 1, confidence=0.0, support=0))
    s.flush()
    rows = load_events(str(tmp_path / "anpr.db"))
    assert [r["status"] for r in rows] == ["unread", "unread"]


def test_update_for_unknown_key_is_ignored(make_store, tmp_path):
    s = make_store()
    s.update("nope", rec("TN48BK2144", time.time()))
    s.flush()
    assert load_events(str(tmp_path / "anpr.db")) == []


def test_csv_mirror_and_export(make_store, tmp_path):
    s = make_store()
    t = time.time()
    s.final("k", rec("TN48BK2144", t), images())
    s.flush()
    mirrored = list((tmp_path / "register").glob("*_anpr.csv"))
    assert len(mirrored) == 1
    with open(mirrored[0], encoding="utf-8") as f:
        assert [r["plate"] for r in csv.DictReader(f)] == ["TN48BK2144"]
    out = tmp_path / "x.csv"
    assert export_csv(str(tmp_path / "anpr.db"), str(out)) == 1


def test_many_processes_can_create_the_database_at_once(tmp_path):
    # Camera processes start together and all open / create anpr.db. Once,
    # in the two-camera test, one died at start-up with "database is locked";
    # connect() now sets the busy timeout first and retries. (That failure
    # could not be reproduced on demand - this checks concurrent creation.)
    import subprocess
    import sys
    from pathlib import Path

    src = str(Path(__file__).resolve().parent.parent / "src")
    db = str(tmp_path / "shared.db")
    code = ("import sys; sys.path.insert(0, %r); from gate_anpr.store import connect; "
            "c = connect(%r); c.execute(\"INSERT INTO events (plate) VALUES ('X')\"); "
            "c.commit()") % (src, db)
    procs = [subprocess.Popen([sys.executable, "-c", code], stderr=subprocess.PIPE)
             for _ in range(6)]
    errors = [p.communicate(timeout=60)[1].decode() for p in procs]
    assert all(p.returncode == 0 for p in procs), errors
    assert len(load_events(db)) == 6
