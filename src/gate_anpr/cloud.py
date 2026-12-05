"""Upload the gate's vehicles and camera pictures to the online dashboard.

Runs inside anpr.py (a background thread) when this PC is linked to the
online site (config/account_sync.json, made by
`python dashboard.py --link-account-server URL`). It only reads what the
cameras already write - outputs/anpr.db (read-only), the proof photos and
outputs/status/<camera>.json + .jpg - and sends it out over HTTPS with the
sync key. Nothing connects in to this PC.

* vehicles: every new or changed row of anpr.db (by updated_at), in batches,
  with the plate crop and a smaller vehicle photo (480 px) when those files
  changed;
* cameras: status + the 640 px still, every 10 s;
* if the site or the internet is down it retries every 30 s and then catches
  up from where it stopped (progress is kept in outputs/cloud_upload.json);
* a fresh online database (its instance id changed) gets the last day again.

Test runs (--video / --webcam / --source) only upload with --upload.
"""

import base64
import glob
import json
import logging
import os
import pathlib
import sqlite3
import threading
import time
import urllib.error
import urllib.request

log = logging.getLogger("anpr.cloud")

FIELDS = ("event_key", "camera", "cameras", "status", "plate", "provisional_plate", "confidence", "support",
          "reads", "vehicle_type", "plate_type", "direction", "speed_kmh", "first_seen", "last_seen",
          "time_local", "video_time", "merged", "updated_at", "crop_path", "snapshot_path")
BATCH = 20
CAMERA_SECONDS = 10.0
RETRY_SECONDS = 30.0
BACKFILL_SECONDS = 24 * 3600
SNAPSHOT_WIDTH = 480
USER_AGENT = "gate-anpr-uploader/1"


class UploadError(Exception):
    pass


def shrink_jpeg(data, width=SNAPSHOT_WIDTH, quality=75):
    """Smaller vehicle photo for the free online database (keeps it if cv2 can't)."""
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None or img.shape[1] <= width:
            return data
        h = int(img.shape[0] * width / img.shape[1])
        ok, buf = cv2.imencode(".jpg", cv2.resize(img, (width, h), interpolation=cv2.INTER_AREA),
                               [cv2.IMWRITE_JPEG_QUALITY, quality])
        return buf.tobytes() if ok else data
    except Exception:
        return data


class CloudUploader(threading.Thread):
    def __init__(self, out_dir, link, db_name="anpr.db", stop=None, state_path=None):
        super().__init__(name="cloud-upload", daemon=True)
        self.out_dir = os.path.abspath(out_dir)
        self.db_path = os.path.join(self.out_dir, db_name)
        self.url = link["url"].rstrip("/")
        self.key = link["key"]
        self.gate = link.get("gate_name") or "gate"
        self.stop_event = stop or threading.Event()
        self.state_path = state_path or os.path.join(self.out_dir, "cloud_upload.json")
        self.state = self._load_state()
        self.sent_previews = {}         # camera -> mtime of the still last sent
        self.last_error = ""
        self.uploaded = 0

    # -- progress ----------------------------------------------------------

    def _load_state(self):
        try:
            with open(self.state_path, encoding="utf-8") as f:
                st = json.load(f)
        except (OSError, ValueError):
            st = {}
        st.setdefault("instance", "")
        st.setdefault("watermark", time.time() - BACKFILL_SECONDS)
        st.setdefault("images", {})     # event_key -> [crop mtime, snapshot mtime] already sent
        return st

    def _save_state(self):
        cutoff = time.time() - 3 * 86400
        self.state["images"] = {k: v for k, v in self.state["images"].items() if v[2] > cutoff}
        tmp = self.state_path + ".tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.state, f)
            os.replace(tmp, self.state_path)
        except OSError as e:
            log.warning("could not save upload progress: %s", e)

    # -- HTTP --------------------------------------------------------------

    def _post(self, path, payload, timeout=75.0):
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(self.url + path, data=body, method="POST", headers={
            "Authorization": f"Bearer {self.key}", "Content-Type": "application/json",
            "X-Requested-With": "anpr", "X-Gate-Name": self.gate, "X-Gate-Version": USER_AGENT,
            "User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                data = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                msg = json.loads(e.read().decode("utf-8")).get("error", "")
            except (ValueError, OSError):
                msg = ""
            raise UploadError(f"online site answered {e.code} {msg}".strip()) from None
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise UploadError(f"cannot reach the online site ({getattr(e, 'reason', e)})") from None
        inst = data.get("instance_id", "")
        if inst and inst != self.state["instance"]:
            reset = bool(self.state["instance"])
            self.state["instance"] = inst
            if reset:
                log.warning("the online site has a new database - uploading the last day again")
                self.state["watermark"] = time.time() - BACKFILL_SECONDS
                self.state["images"] = {}
            self._save_state()
            if reset:
                raise UploadError("resending to the new online database")
        return data

    # -- cameras -----------------------------------------------------------

    def push_cameras(self):
        cams = []
        for path in sorted(glob.glob(os.path.join(self.out_dir, "status", "*.json"))):
            name = os.path.basename(path)[:-5]
            try:
                with open(path, encoding="utf-8") as f:
                    status = json.load(f)
            except (OSError, ValueError):
                continue
            if time.time() - float(status.get("updated", 0)) > 120 and status.get("state") == "running":
                status["state"] = "not running"           # that camera process died
            cam = {"camera": name, "status": status}
            jpg = path[:-5] + ".jpg"
            try:
                mtime = os.path.getmtime(jpg)
                if self.sent_previews.get(name) != mtime:
                    with open(jpg, "rb") as f:
                        cam["preview"] = base64.b64encode(f.read()).decode("ascii")
                    cam["_mtime"] = mtime
            except OSError:
                pass
            cams.append(cam)
        if not cams:
            return
        self._post("/api/ingest/cameras", {"cameras": [{k: v for k, v in c.items() if k != "_mtime"} for c in cams]})
        for c in cams:
            if "_mtime" in c:
                self.sent_previews[c["camera"]] = c["_mtime"]

    # -- vehicles ----------------------------------------------------------

    def _read_rows(self):
        if not os.path.isfile(self.db_path):
            return []
        con = sqlite3.connect(pathlib.Path(self.db_path).as_uri() + "?mode=ro", uri=True, timeout=5.0)
        try:
            con.execute("PRAGMA busy_timeout=5000")
            rows = con.execute(f"SELECT {', '.join(FIELDS)} FROM events WHERE updated_at > ? "
                               "ORDER BY updated_at LIMIT ?", (self.state["watermark"], BATCH)).fetchall()
        finally:
            con.close()
        return [dict(zip(FIELDS, r)) for r in rows]

    def _mtime(self, rel):
        try:
            return os.path.getmtime(os.path.join(self.out_dir, rel)) if rel else 0.0
        except OSError:
            return 0.0

    def _image(self, rel, shrink):
        try:
            with open(os.path.join(self.out_dir, rel), "rb") as f:
                data = f.read()
        except OSError:
            return None
        return shrink_jpeg(data) if shrink else data

    def push_events(self):
        """Send one batch. Returns how many vehicles were sent."""
        rows = self._read_rows()
        if not rows:
            return 0
        out, marks = [], {}
        for r in rows:
            ev = {k: r[k] for k in FIELDS if k not in ("updated_at", "crop_path", "snapshot_path")}
            sent = self.state["images"].get(r["event_key"], [0.0, 0.0, 0.0])
            images = {}
            # Photos are sent once, and again only when the camera saved a better one.
            crop_m, snap_m = self._mtime(r["crop_path"]), self._mtime(r["snapshot_path"])
            if crop_m and crop_m != sent[0]:
                crop = self._image(r["crop_path"], False)
                if crop:
                    images["crop"] = base64.b64encode(crop).decode("ascii")
            if snap_m and snap_m != sent[1]:
                snap = self._image(r["snapshot_path"], True)
                if snap:
                    images["snapshot"] = base64.b64encode(snap).decode("ascii")
            if images:
                ev["images"] = images
            out.append(ev)
            marks[r["event_key"]] = [crop_m or sent[0], snap_m or sent[1], r["first_seen"] or time.time()]
        self._post("/api/ingest/events", {"events": out})
        self.state["images"].update(marks)
        self.state["watermark"] = max(r["updated_at"] or 0 for r in rows)
        self._save_state()
        self.uploaded += len(rows)
        return len(rows)

    # -- loop --------------------------------------------------------------

    def run(self):
        log.info("uploading to the online dashboard %s as '%s'", self.url, self.gate)
        last_cams = 0.0
        while not self.stop_event.is_set():
            try:
                if time.monotonic() - last_cams >= CAMERA_SECONDS:
                    last_cams = time.monotonic()
                    self.push_cameras()
                while self.push_events() == BATCH and not self.stop_event.is_set():
                    pass                                    # catching up
                if self.last_error:
                    log.info("online dashboard reachable again")
                    self.last_error = ""
                self.stop_event.wait(2.0)
            except UploadError as e:
                if str(e) != self.last_error:
                    log.warning("upload to the online dashboard: %s (retrying every %ds)", e, RETRY_SECONDS)
                    self.last_error = str(e)
                self.stop_event.wait(RETRY_SECONDS if "resending" not in str(e) else 0.5)
            except Exception:
                log.exception("upload to the online dashboard failed")
                self.stop_event.wait(RETRY_SECONDS)

    def final_push(self, timeout=20.0):
        """On shutdown: send what is left and mark the cameras stopped (best effort)."""
        end = time.monotonic() + timeout
        try:
            while time.monotonic() < end and self.push_events() == BATCH:
                pass
            self.push_cameras()
        except Exception as e:
            log.info("last upload skipped: %s", e)


def start_uploader(out_dir, cfg, stop=None, required=False):
    """Start uploading if this PC is linked to the online site. required=True
    (--upload) reports when it is not linked."""
    from .dashboard.sync import load_link
    link = load_link()
    if not link:
        if required:
            log.warning("--upload: this PC is not linked to the online site - run "
                        "`python dashboard.py --link-account-server https://...` first")
        return None
    up = CloudUploader(out_dir, link, db_name=cfg["output"]["db"], stop=stop)
    up.start()
    return up
