"""The per-camera pipeline (src/gate_anpr/pipeline.py) with fake models: event
timing (provisional as soon as the vote is confident, final when the vehicle
is gone), OCR stopping, parked vehicles, ID switches, zone, plate ownership,
and the two-row OCR variants (models.py)."""

import numpy as np
import pytest

import lpr
from gate_anpr import config as C
from gate_anpr.models import PlateOCR
from gate_anpr.pipeline import GatePipeline
from gate_anpr.stream import Frame
from gate_anpr.timing import LatencyStats

W, H = 1920, 1080
FPS = 25.0


class FakeVehicles:
    def __init__(self, script):
        self.script = script            # frame index -> [(tid, box, type, conf)]

    def track(self, frame):
        return self.script(self._index)


class FakePlates:
    """A 160x40 plate at the bottom-centre of every vehicle crop."""

    def __init__(self):
        self.calls = 0

    def detect(self, crops):
        self.calls += 1
        out = []
        for c in crops:
            h, w = c.shape[:2]
            out.append([(w / 2 - 80, h * 0.85 - 20, w / 2 + 80, h * 0.85 + 20, 0.9)])
        return out


class FakeOCR:
    def __init__(self, text="TN48BK2144", conf=95.0):
        self.text, self.conf = text, conf
        self.crops = 0

    def read(self, crops):
        self.crops += len(crops)
        t = self.text(self.crops) if callable(self.text) else self.text
        return [dict(text=t, conf=self.conf, raw=t, kind="enhanced", junk=False) for _ in crops]


class FakeStore:
    def __init__(self):
        self.calls = []

    def _add(self, op, key, rec, images):
        self.calls.append((op, key, dict(rec)))

    def provisional(self, key, rec, images=None):
        self._add("provisional", key, rec, images)

    def update(self, key, rec, images=None):
        self._add("update", key, rec, images)

    def final(self, key, rec, images=None):
        self._add("final", key, rec, images)

    def unread(self, key, rec, images=None):
        self._add("unread", key, rec, images)

    def ops(self, op):
        return [c for c in self.calls if c[0] == op]


@pytest.fixture(autouse=True)
def home(monkeypatch):
    monkeypatch.setattr(lpr, "HOME_STATE", "TN")


def make_pipeline(script, ocr=None, camera=None, **sections):
    base = C._merge(C.DEFAULTS, {
        "quality": {"min_sharpness": 0.0, "max_angle": 90.0},
        "plate": {"reject_dark_banners": False},
    })
    for k, v in sections.items():
        base = C._merge(base, {k: v})
    cam = C.make_camera("test", "x.mp4", **(camera or {}))
    cfg = C.camera_config(base, cam)
    vehicles = FakeVehicles(script)
    store = FakeStore()
    p = GatePipeline(cfg, vehicles=vehicles, plates=FakePlates(), ocr=ocr or FakeOCR(),
                     store=store, stats=LatencyStats(), video=True)
    return p, vehicles, store


def run(p, vehicles, frames):
    img = np.full((H, W, 3), 120, np.uint8)
    img[::7] = 40     # some texture
    for i in frames:
        vehicles._index = i
        f = Frame(index=i, image=img, t_arrival=0.0, wall_time=1000.0, decode_s=0.01,
                  pos_s=i / FPS)
        p.process(f)


def car(x=800, y=500, h=400, w=500, tid=1, vtype="CAR"):
    return (tid, (x, y - h, x + w, y), vtype, 0.9)


def test_moving_vehicle_gives_one_provisional_then_one_final():
    script = lambda i: [car(y=400 + 20 * i)] if i < 20 else []
    p, v, store = make_pipeline(script)
    run(p, v, range(20))
    prov = store.ops("provisional")
    assert len(prov) == 1
    assert prov[0][2]["plate"] == "TN48BK2144"
    assert prov[0][2]["support"] >= 3
    assert not store.ops("final")              # still in view
    run(p, v, range(20, 20 + int(1.2 * FPS)))  # gone for > lost_seconds
    finals = store.ops("final")
    assert len(finals) == 1 and finals[0][1] == prov[0][1]
    assert finals[0][2]["direction"] == "entry"  # moving down the picture


def test_ocr_stops_once_the_vote_is_settled():
    script = lambda i: [car(y=400 + 10 * i)]
    ocr = FakeOCR()
    p, v, store = make_pipeline(script, ocr=ocr)
    run(p, v, range(40))
    assert ocr.crops == p.cfg["vote"]["stop_after_support"]


def test_parked_vehicle_is_never_logged_and_stops_being_read():
    script = lambda i: [car(y=600)]
    ocr = FakeOCR()
    p, v, store = make_pipeline(script, ocr=ocr, vote={"stop_after_support": 1000})
    run(p, v, range(int(8 * FPS)))
    assert not store.calls
    reads_at_8s = ocr.crops
    run(p, v, range(int(8 * FPS), int(10 * FPS)))
    assert ocr.crops == reads_at_8s            # stationary: no more OCR
    assert reads_at_8s <= int(5.5 * FPS)


def test_id_switch_is_joined_to_the_same_vehicle():
    def script(i):
        tid = 1 if i < 6 else 2
        return [car(y=400 + 20 * i, tid=tid)] if i < 20 else []
    p, v, store = make_pipeline(script)
    run(p, v, range(20 + int(1.5 * FPS)))
    keys = {c[1] for c in store.calls}
    assert len(keys) == 1
    assert len(store.ops("provisional")) == 1
    assert p.stats.summary()["counters"]["id_switches_joined"] == 1


def test_two_vehicles_side_by_side_are_two_events():
    # Seen in the same frames = two vehicles, never joined (the store's
    # same-plate merge is tested separately).
    def script(i):
        return [car(x=100, y=400 + 20 * i, tid=1), car(x=1200, y=400 + 20 * i, tid=2)] \
            if i < 20 else []
    p, v, store = make_pipeline(script)
    run(p, v, range(20 + int(1.5 * FPS)))
    assert len({c[1] for c in store.ops("provisional")}) == 2


def test_outside_the_zone_is_not_read():
    script = lambda i: [car(x=100, y=400 + 20 * i)]
    ocr = FakeOCR()
    zone = [[0.5, 0.0], [1.0, 0.0], [1.0, 1.0], [0.5, 1.0]]   # right half only
    p, v, store = make_pipeline(script, ocr=ocr, camera={"zone": zone})
    run(p, v, range(15))
    assert ocr.crops == 0 and not store.calls


def test_unreadable_vehicle_is_logged_as_unread():
    script = lambda i: [car(y=400 + 20 * i)] if i < 30 else []
    p, v, store = make_pipeline(script, ocr=FakeOCR(text=""))
    run(p, v, range(30 + int(1.5 * FPS)))
    assert [c[0] for c in store.calls] == ["unread"]


def test_bicycles_are_not_read():
    script = lambda i: [car(y=400 + 20 * i, vtype="BICYCLE")]
    ocr = FakeOCR()
    p, v, store = make_pipeline(script, ocr=ocr)
    run(p, v, range(10))
    assert ocr.crops == 0


def test_plate_goes_to_the_smallest_vehicle_around_it():
    # A bike (small box) inside a bus box: the plate found in the bus crop
    # at the bike's position belongs to the bike.
    def script(i):
        return [(1, (300, 100, 1500, 1000), "BUS", 0.9),
                (2, (650, 500, 1150, 1000), "BIKE", 0.9)]
    p, v, store = make_pipeline(script)
    run(p, v, range(1))
    bike = p.tracks[2]
    assert bike.plate_seen >= 1


def test_vote_corrects_a_noisy_ocr():
    seq = ["TN48BK2144", "TN48BK2194", "TN43BK2144", "TN48BK2144", "TN48BK2144",
           "TN48BK7144", "TN48BK2144"]
    ocr = FakeOCR(text=lambda n: seq[(n - 1) % len(seq)])
    script = lambda i: [car(y=400 + 20 * i)] if i < 20 else []
    p, v, store = make_pipeline(script, ocr=ocr)
    run(p, v, range(20 + int(1.5 * FPS)))
    assert store.ops("final")[-1][2]["plate"] == "TN48BK2144"


# ---------------------------------------------------------------- two-row OCR

def two_row_plate():
    img = np.full((100, 180, 3), 235, np.uint8)
    import cv2
    cv2.putText(img, "TN48", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    cv2.putText(img, "AJ2072", (5, 88), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (20, 20, 20), 3)
    return img


def bare_reader():
    r = PlateOCR.__new__(PlateOCR)
    r.two_row_max_aspect = 2.4
    r.two_row_min_height = 24
    return r


def test_two_row_plate_gets_row_variants():
    kinds = [k for k, _ims in bare_reader().variants(two_row_plate())]
    assert kinds == ["enhanced", "raw", "rows", "joined"]
    rows = dict(bare_reader().variants(two_row_plate()))["rows"]
    assert len(rows) == 2                    # top, then bottom


def test_single_row_plate_is_not_split():
    img = np.full((50, 240, 3), 235, np.uint8)
    kinds = [k for k, _ims in bare_reader().variants(img)]
    assert kinds == ["enhanced", "raw"]


def test_rows_are_read_top_then_bottom_and_joined():
    r = bare_reader()

    def fake_rows(images):
        # 2 whole-plate variants, then top row, bottom row, then joined line
        return [("", 0.0), ("", 0.0), ("TN48", 90.0), ("AJ2072", 92.0), ("TN4AJ2072", 60.0)]

    r._read_rows = fake_rows
    (res,) = r.read([two_row_plate()])
    assert res["text"] == "TN48AJ2072" and res["kind"] == "rows"


# ---------------------------------------------------------------- plate colour

def test_teal_ev_plate_is_ev_not_diplomatic():
    import cv2
    hsv = np.zeros((60, 240, 3), np.uint8)
    hsv[:] = (91, 190, 210)                     # teal background as on gtm.mp4
    hsv[20:40, 30:210] = (91, 20, 250)          # light text
    crop = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    scene = np.full((100, 100, 3), (40, 90, 160), np.uint8)
    assert lpr.plate_type("TN57CF4439", crop, scene) == "EV"


def test_unpad_removes_the_car_body_around_the_plate():
    from gate_anpr.pipeline import GatePipeline, _unpad
    img = np.zeros((400, 600, 3), np.uint8)
    img[:] = (0, 0, 200)                         # red car body
    img[180:220, 200:400] = 235                  # white plate
    crop = GatePipeline._plate_crop(img, (200, 180, 400, 220))
    inner = _unpad(crop)
    assert inner.mean(axis=(0, 1))[2] > 200 and inner.min() >= 200
    assert lpr.plate_type("TN45CD6238", inner, img) == "PRIVATE"


def test_unread_vehicle_without_a_plate_still_gets_a_photo():
    class NoPlates(FakePlates):
        def detect(self, crops):
            return [[] for _ in crops]

    script = lambda i: [car(y=400 + 20 * i)] if i < 30 else []
    p, v, store = make_pipeline(script)
    images = []
    store.unread = lambda key, rec, imgs=None: images.append(imgs)
    p.plates = NoPlates()
    run(p, v, range(30 + int(1.5 * FPS)))
    assert len(images) == 1
    assert images[0]["crop"] is None and images[0]["snapshot"] is not None
