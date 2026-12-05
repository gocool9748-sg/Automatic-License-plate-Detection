# ANPR service for the main gate (`anpr.py`)

Real-time plate recognition for the two gate cameras, running on the lab
computer (NVIDIA GPU). Cameras stream RTSP over the fibre link; everything
is processed in the lab. This document covers how it works, how to run and
install it, what was measured, and what is still open.

`src/lpr.py` (the earlier pipeline, launched by `webcam.py`, `videotest.py`,
`gate.py`) still works and is the "before" in the
comparison below.

## 1. How it works

```
camera (RTSP) ──► stream thread: decode, keep ONLY the newest frame
                     │  (old frames are dropped, never queued)
                     ▼
              vehicle detector + ByteTrack (uvh26_vehicle.pt)
                     │  every vehicle gets a stable id
                     ▼
              plate detector on the vehicles that still need a plate
              (best.pt, one batch of vehicle crops per frame)
                     │
                     ▼
              crop quality gate (width, sharpness, tilt) ──► OCR only on good crops
              (plate_ocr.onnx, one batch per frame; two-row plates: whole plate,
               rows top→bottom, rows side by side)
                     │
                     ▼
              per-vehicle character voting ──► provisional event as soon as
                     │                         the vote is confident
                     ▼
              vehicle gone for 1 s / left the zone ──► final event
                     │
                     ▼
              SQLite (outputs/anpr.db) + proof images + daily CSV
```

Code: `src/gate_anpr/` (one module per box above, see its `__init__.py`).

| Stage | What it does | Settings |
|---|---|---|
| Stream (`stream.py`) | One thread per camera. FFmpeg low-delay options (`nobuffer`, `low_delay`, 0.5 s max demux delay), TCP or UDP. Decoder: NVDEC via an ffmpeg subprocess when ffmpeg with CUDA is installed; otherwise OpenCV with hardware decoding (D3D11 on Windows, VAAPI on Linux), falling back to software. A dropped stream is reopened with exponential backoff (1 s → 30 s), forever. Files can play at real speed (frames dropped like a live camera) or frame by frame. | `stream.*`, `cameras[].transport`, `cameras[].decoder` |
| Vehicles (`models.py`) | YOLO11s UVH-26 vehicle model + Ultralytics ByteTrack (`config/bytetrack_vehicle.yaml`), class-agnostic NMS. When ByteTrack hands a vehicle a new id at the spot where an old id vanished < 1.5 s ago, the two are joined (one vehicle, one event). | `vehicle.*`, `track.stitch_*` |
| Plates | The plate model runs on the boxes of vehicles that still need a plate (in the zone, not parked, plate not settled), up to 6 per frame, in one batch; grayscale input (finds yellow-on-yellow bus plates). A plate belongs to the smallest vehicle around it (a bike in front of a bus). Detections high on a large vehicle (banners) and light-on-dark banners are dropped. | `plate.*` |
| Quality gate (`quality.py`) | Width (single-row ≥ 100 px, two-row ≥ 60 px), sharpness (Laplacian variance of the crop scaled to 48 px height and unit contrast; default floor 0.03, set per camera with `tools/calibrate_quality.py`), tilt (≤ 20°). Only crops passing all three are read, and once a vehicle has a valid reading only crops at least 80 % as good as the best one so far. | `quality.*` |
| OCR (`models.py`) | Awiros PP-OCRv5 recogniser (ONNX Runtime, CUDA). Variants per crop in ONE batched call: enhanced + raw; for a two-row-shaped crop also the two rows read top then bottom and joined, and the rows side by side. Each text is normalised to an Indian plate (look-alikes `0/O 1/I 5/S 8/B 2/Z 4/A …` fixed only where the position must be a letter or a digit; BH series supported). | `ocr.*` |
| Voting (`voting.py`) | Per vehicle: layout with the most weight, then each character position voted, every reading weighted by (confidence/100)² × (0.25 + crop score). The state code is voted as one unit among real state codes, with a mild home-state prior. Confident = at least 2 readings within one character, every position ≥ 60 % of the weight, supporting readings ≥ 90 % mean confidence. OCR on the vehicle stops once 6 readings support the result. | `vote.*` |
| Parked vehicles (`geometry.py`) | A vehicle that has not moved 8 % of its height in 5 s gets no OCR; a vehicle that never moved 0.3 × its height is never logged. | `track.stationary_*`, `track.min_travel` |
| Zone / line / direction | Optional reading-zone polygon and virtual line (0-1 coordinates). Direction from the line crossing (`entry_side`), else from the motion (`motion_entry: down/up/left/right`), or fixed per camera (`direction: entry/exit`). Rough speed in px/s, and km/h when `meters_per_pixel` is set. | `cameras[]` |
| Events (`store.py`) | One row per vehicle visit: provisional as soon as the vote is confident, updated to final when the vehicle is gone (1 s) or leaves the zone. The same plate again within 5 min (same camera) or 30 s (other camera) is merged into the existing row, never a new one. Vehicles that came close but whose plate could not be read are logged as `unread` (with photos). Disk writes happen in a writer thread; the frame loop never waits for the disk. | `events.*`, `output.*` |

### Why these choices

* **Vehicles are tracked, not plates.** Vehicle boxes are big and move
  little between frames, so ids are far more stable than plate ids (the old
  pipeline needed a "loose" tracker, id guards and plate clusters to repair
  plate-id switches). The vote then naturally covers every reading of one
  vehicle.
* **One process per camera.** The supervisor (`python anpr.py`) starts
  `anpr.py --camera <name>` for every enabled camera and restarts one that
  exits. A hung stream or a crash on one camera can't stop the other, and the
  two cameras don't share Python's GIL. They share the GPU and the SQLite
  database (WAL mode).
* **Synchronous, batched inference.** Detection, plate search and OCR run in
  the frame loop, each as one batched GPU call. The old pipeline's background
  OCR thread made results lag behind the video by an unknown amount; now the
  latency of every stage is measured directly.

### Two problems found while measuring (fixed)

1. **ONNX Runtime stalls ~0.4 s whenever the OCR batch size changes.** Its
   CUDA provider re-plans every convolution when the input shape differs
   from the previous call of that session, even for a batch size it has seen
   before (measured on the RTX 4050: batch 2 → 8 → 2 costs 410 ms each
   switch, with EXHAUSTIVE and HEURISTIC algorithm search alike). The OCR
   now keeps one session per batch size (1, 4, 8) and pads batches up:
   OCR p95 went from 856 ms to 31 ms.
2. **`torch.backends.cudnn.benchmark = True` stalls the pipeline.** Plate
   crops change shape every frame and benchmark mode re-tunes for each new
   shape (tens of seconds each on this machine). It is left off.

## 2. Running it

```
python anpr.py                          # service mode: every enabled camera in config/anpr.yaml
python anpr.py --camera gate_in         # one camera, with the on-screen view
python anpr.py --video videos/gtm.mp4   # test on a recording, played like a live camera
python anpr.py --video videos/gtm.mp4 --every-frame --headless   # every frame, no window
python anpr.py --webcam 0
python anpr.py --export-csv today.csv --day 2026-11-17
python anpr.py --set quality.min_width=90 --set stream.transport=udp ...
```

Settings: `config/anpr.yaml` (only what differs from the defaults); every
setting with its default and an explanation is in
`src/gate_anpr/config.py`. A camera entry can override any section for that
camera only (`overrides:`). Device: `device: auto` uses the first CUDA GPU
and falls back to the CPU with a warning (the CPU is far too slow for live
use; OCR alone takes ~1 s per crop there).

Video test runs write to `outputs/test_runs/<video>_<time>_anpr/` (their own
database, proof images, `latency_<camera>.json`, `summary.json`), never to
the real gate log. `--debug` also writes every OCR reading (`reads.jsonl`),
every vehicle track (`tracks.jsonl`) and each track's best crop
(`debug_tracks/`) - that is what the evaluation uses.

Window keys: `q` / `Esc` quit. The view shows the newest camera frame with
the newest results: blue vehicle boxes with type and id (grey = parked),
green plate box + plate once the vote is confident, yellow `Reading: …`
while it is still being read, status bar with display fps, detection fps
and end-to-end latency, and the last logged vehicle with its direction.

### Output

* `outputs/anpr.db` - table `events`: time, camera(s), track id, status
  (`provisional` / `final` / `unread`), plate (+ the provisional plate if
  the final vote changed it), confidence, support, readings, vehicle type,
  plate type (colour), direction, speed, proof image paths.
* `outputs/evidence/<date>/` - best plate crop + vehicle snapshot per event.
* `outputs/register/<date>_anpr.csv` - final events, appended as they happen.
* `outputs/logs/anpr_<camera>.log` - rotating log with a p50/p95 latency
  table every 30 s.
* `outputs/status/<camera>.json` + `<camera>.jpg` - heartbeat every 2 s
  (connected, fps, dropped frames, reconnects, latency) and a 640 px still
  of the camera view, for the dashboard.

### Dashboard

```
python dashboard.py --add-user admin   # once: first admin account (asks for the password)
python dashboard.py                    # http://localhost:8080 on the lab PC
python dashboard.py --host 0.0.0.0     # also http://<lab PC IP>:8080 from other PCs
python dashboard.py --out outputs/test_runs/gtm_anpr_final   # look at a test run
```

Code: `src/gate_anpr/dashboard/` (server, queries, accounts) and
`src/gate_anpr/dashboard/web/` (page, no outside libraries or CDNs, so it
keeps working without internet). Python standard library only.

Pages:

* **Live** - camera cards with a still of each view (refreshed every 2 s)
  and status (live / no video / offline / stopped, fps, delay, dropped
  frames); today's totals with "vs yesterday"; the latest vehicle with its
  photos; the newest vehicles as they arrive; vehicles per hour and per type.
* **Vehicle log** - search by any part of a plate; filter by date range
  (today / yesterday / 7 / 30 days / custom), camera, direction, read /
  unread / corrected, watchlist category and vehicle type; sort; page;
  export to CSV. Clicking a vehicle opens a side panel: zoomable photos,
  details, the plate's other sightings, ← / → to step through the list.
* **Plate correction** - in the side panel anyone signed in can type the
  right plate (e.g. read from the photo). The camera's reading is kept,
  the change is shown as "Corrected" and logged in the audit log, and
  search, totals, reports and CSV use the corrected plate. anpr.db is never
  changed (corrections live in the dashboard's own database).
* **Reports** - any period: vehicles per day (read / unread), read rate,
  unique plates, entries / exits, busiest hour, a weekday x hour heat map,
  vehicle types and the most frequent plates; daily totals as CSV.
* **Watchlist** - plates as *Alert*, *Staff*, *Bus* or *VIP*, with a name
  and a note, how often and when each was last seen. When an **Alert**
  plate is read, every open dashboard shows a red banner with the photo
  and beeps (can be turned off per browser) until someone presses
  *Acknowledge*. On the first start, `config/known_plates.txt` is imported
  as *Bus* entries.
* **Users** (admin) - add users, change role / name, disable, reset
  passwords, delete. The last active admin cannot be removed or demoted,
  and nobody can change their own role.
* **Audit log** (admin) - sign-ins, failed sign-ins, corrections, alert
  acknowledgements, exports, watchlist and user changes, with the address.
* **My account** - change password, theme (system / light / dark), alert
  sound, the devices you are signed in on, "sign out other devices".

Roles: **operator** (gate guards: everything above except Users, Audit log
and changing the watchlist) and **admin**.

**Accounts and security.** Everything the dashboard writes goes into its
own database, `outputs/dashboard.db` (users, sessions, watchlist,
corrections, alert acknowledgements, audit log); `anpr.db` is opened
read-only. Passwords are stored as salted PBKDF2-SHA256 hashes and sessions
by the hash of their token, in an HttpOnly, SameSite=Strict cookie. A
sign-in lasts 12 hours and survives a dashboard restart. Requests that
change something must be JSON with an `X-Requested-With` header from the
same origin (blocks cross-site requests); scripts may only come from the
dashboard itself (Content-Security-Policy). After 5 wrong passwords that
address is blocked for 5 minutes.

```
python dashboard.py --add-user NAME [--role operator]   # default role: admin
python dashboard.py --reset-password NAME               # also signs them out everywhere
python dashboard.py --remove-user NAME
python dashboard.py --list-users
```

Accounts created with the first dashboard version
(`config/dashboard_users.json`) are imported as admins on the first start.
The dashboard will not start without an account; `--no-login` turns
sign-in off and only works with `--host 127.0.0.1`. The page is plain HTTP,
so passwords cross the network unencrypted - fine on the college LAN, but
don't expose port 8080 to the internet.

**Online dashboard (optional).** The same dashboard can also run on the
internet (`admin_site/`, hosted on Render with `render.yaml`), as two sites
that share one database: an **accounts** site (admins manage users and see
every sign-in) and a **monitoring** site (cameras, vehicles, reports). Link
the gate PC to the monitoring site once:

```
python dashboard.py --link-account-server https://gate-anpr-monitor.onrender.com   # asks for SYNC_KEY
python dashboard.py --unlink-account-server
```

After that, `python anpr.py` also uploads every vehicle (with its photos) and
a camera picture every 10 s to the online dashboard (`src/gate_anpr/cloud.py`).
The PC only connects out. Upload progress is kept in
`outputs/cloud_upload.json`, so after an outage it catches up. Test runs
upload only with `--upload`, and `--no-upload` turns uploading off. The
accounts come from the online site every minute, with a local copy kept, so
sign-in still works offline. While linked, the gate dashboard's Users page is
read-only. A list with no admin, or from a different (reset) database, is
refused and the last copy is kept. Setup and the free-plan limits are in
[admin_site/README.md](../admin_site/README.md).

### TensorRT

`python tools/export_tensorrt.py --benchmark` builds FP16 engines next to the
`.pt` files (vehicle model batch 1, plate model dynamic batch 1-8) on the
machine it runs on; `anpr.py` uses them automatically
(`models.prefer_tensorrt`) and falls back to the `.pt` files when they are
missing. Build them on the lab computer itself (an engine only runs on the
GPU and TensorRT version it was built with). Needs
`pip install --extra-index-url https://pypi.nvidia.com tensorrt-cu12`.

## 3. Installing as a service

**Linux (systemd):**

```
sudo deploy/install_linux.sh /path/to/venv/bin/python
journalctl -u anpr -f
```

The unit (`deploy/anpr.service.template`) starts at boot, restarts 5 s after
any exit, and stops with SIGTERM (open vehicles are finalised first).

**Windows (scheduled task, starts at boot without a login):**

```
powershell -ExecutionPolicy Bypass -File deploy\install_windows.ps1
```

The task runs `deploy\run_forever.ps1`, which restarts `anpr.py` whenever it
exits (backoff up to 2 min) and logs to `outputs\logs\service.log`.

In both cases the supervisor inside restarts a single camera process that
exits, and each camera reconnects its stream by itself.

## 4. Evaluation on the gate recording (`videos/gtm.mp4`)

### Ground truth

`gtm.mp4` is 30 minutes of the main-gate camera (2688×1520, 25 fps, vehicles
seen mostly from behind; most traffic is motorbikes with two-row plates).
Every vehicle track's best plate crop was inspected by eye
(`anpr.py --debug` writes them to `debug_tracks/`) and the plate written down
**only when it could be read with confidence**. Then every record of either
pipeline that matched no truth entry was looked at, and the clearly legible
ones were added (15, from both pipelines), so the list does not favour
either. Result: 246 vehicles in `tests/data/gtm_truth.txt` (plate + video
time). Many bikes are left out because their plate is too small or blurred
for a person to read; those can't be scored either way. Caveats:

* a vehicle whose plate neither pipeline ever detected can't be in the list;
* reading two-row bike plates of 60-100 px by eye is itself error-prone; a
  handful of truth entries may be wrong by one character.

### Setting the thresholds (first half only)

A calibration run (`--every-frame --debug --set quality.calibrate=true`)
read EVERY plate crop, including those the gate would reject, and logged its
width, sharpness, tilt and OCR confidence. Against the truth (two-row plates,
the bulk of the traffic):

| | readings exactly right | readings wrong but valid-looking |
|---|---|---|
| width < 60 px | 0 % | 54 % (40-60 px) |
| width 60-100 px | 6-17 % | 64-75 % |
| width ≥ 150 px | 61-80 % | 13-34 % |
| raw sharpness (Laplacian variance) < 2000 | ≤ 1 % | 13-37 % |
| tilt > 20° | 0-8 % | 49-62 % |
| OCR confidence < 90 % | ≤ 9 % | 54-100 % |
| OCR confidence ≥ 95 % | 78 % | 22 % |

OCR confidence is by far the best signal, so the vote demands a mean
confidence of 90 for its supporting readings. Replaying the logged readings
through the voting code with different settings (tuned on 0-15 min, checked
on 15-30 min, which was not used for tuning):

| settings | half | vehicles exactly right | wrong plates logged | logged, no truth match |
|---|---|---|---|---|
| first guess (mean conf 75, support 3) | 0-15 min (103) | 65 | 21 | 15 |
| **chosen** (mean conf 90, support 2) | 0-15 min (103) | 63 | 8 | 8 |
| first guess | **15-30 min (143), held out** | 76 | 31 | 17 |
| **chosen** | **15-30 min (143), held out** | 74 | 13 | 6 |

The chosen settings give up 2 correct reads per half to cut wrong plates by
more than half; a vehicle whose plate is not trusted is still logged as
`unread` with its photos, which is better for the gate than a wrong plate.

Two things the replay ruled out: weighting the vote more strongly by crop
quality (±1 vehicle, noise), and keeping the provisional plate when the
final vote disagrees (the final vote fixed more plates than it broke over
27 such cases).

**Sharpness is camera-specific.** The first sharpness measure (raw
Laplacian variance) rejected faint yellow-on-yellow bus plates on `cb7.mp4`
as "blurred" - 286 exactly-right readings - and on `gtm.mp4` it did not
improve the voted result at all. It now measures blur at unit contrast, but
even then the values of right readings differ by camera (~0.06-0.1 on
`cb7.mp4`, ~1-2 on `gtm.mp4`). The default floor (0.03) only drops nearly
featureless crops; `tools/calibrate_quality.py` prints the tables above for a
real gate camera from a short calibration recording and suggests floors.

### Results: before / after tracking and voting

All four systems on the same video and truth. A-C come from ONE run of
`anpr.py` played at real speed (`--debug` logs every OCR reading, so A and B
are computed from the same detections and readings); D is the earlier
`lpr.py` pipeline run the same way (`tools/run_legacy.py`). Scoring:
`python tools/evaluate.py --truth tests/data/gtm_truth.txt --anpr <run> --legacy <run>`.

| system | records | records right | vehicles exactly right | CER | CER (found) | missed | extra records / vehicle | wrong | false |
|---|---|---|---|---|---|---|---|---|---|
| A per-frame OCR, no tracking / voting | 1201 | 13 % | 65 % | 0.093 | 0.042 | 13 | 1.98 | 535 | 507 |
| B tracking, best single reading | 394 | 42 % | 56 % | 0.127 | 0.058 | 18 | 0.17 | 103 | 127 |
| **C tracking + voting (`anpr.py`)** | 165 | **76 %** | 51 % | 0.402 | **0.019** | 96 | **0.01** | 27 | 13 |
| D earlier pipeline (`lpr.py`) | 58 | 52 % | 12 % | 0.824 | 0.040 | 201 | 0.07 | 18 | 10 |

Held-out half only (15-30 min, 143 vehicles): C 74 % of records right, 44 %
of vehicles exactly right, CER (found) 0.021, 0.03 extra records per
vehicle; D 46 %, 9 %, 0.053, 0.00.

How to read it:

* *records right* = share of the plate records in the log that are exactly
  right; *vehicles exactly right* = share of truth vehicles with at least
  one exactly right record; *CER* counts a missed vehicle as 1.0, *CER
  (found)* only covers vehicles that got a record; *wrong* = records of a
  truth vehicle with a wrong plate; *false* = records near no truth
  vehicle (some are correct reads of plates too unclear to put in the
  truth list, so *records right* is a lower bound).
* **Per-frame OCR (A)** finds most vehicles somewhere in its log, but 87 %
  of what it logs is wrong or a duplicate: 2 extra records per vehicle.
  "Vehicles exactly right" flatters it - a vehicle counts as right when one
  of its ~3 records is right.
* **Tracking (B)** removes most duplicates; one record per vehicle track.
* **Voting (C)** makes the log trustworthy: 76 % of plate records exactly
  right (vs 42 % / 13 %), wrong characters in found plates drop from 5.8 %
  to 1.9 %, duplicates almost vanish (2 extra records for 165 plates), and
  every logged plate is in the log once. The price is recall on unreadable
  bike plates: 96 truth vehicles got no confirmed plate (they are in the
  log as `unread` rows with photos). 73 of those 96 never produced a single
  exactly-right OCR reading in any frame, so no vote can recover them;
  accepting the `unread` guesses as plates would add 16 right plates but
  71 wrong and 107 unmatched records.
* **Against the earlier pipeline (D)** on this camera: 4× more vehicles read
  exactly (51 % vs 12 %), more of the log right (76 % vs 52 %). The earlier
  pipeline searches plates in the whole 2688-px frame at 1280 px, where the
  bike plates become too small.
* Of the 165 logged plates, 8 changed between the provisional record and the
  final one (the final vote had more readings); 17 rows absorbed a second
  sighting of the same plate (merged duplicates); 340 vehicles were logged
  as `unread`, every one with a photo.

**Second video, `cb7.mp4`** (college-bus camera, front views of yellow buses,
5 vehicles): `anpr.py` logs one record per vehicle, 4/5 exactly right and the
fifth one character off (`TN48BK2164` for `TN48BK2144`, a fleet look-alike -
a `config/known_plates.txt` fleet list snaps such reads to the fleet plate);
the earlier pipeline 4/5 right and one missed. Per-frame OCR on the same run
logs 45 records for the 5 buses.

## 5. Latency (measured, RTX 4050 laptop)

Whole of `gtm.mp4` (30 min, 2688×1520 @ 25 fps) played at real speed like a
live camera (`anpr.py --video videos/gtm.mp4 --debug`), PyTorch FP16
detectors + ONNX Runtime CUDA OCR, OpenCV decoding with D3D11 hardware
acceleration, final settings. 45 116 frames arrived, 953 (2.1 %) were
dropped because the pipeline was busy with the previous frame, 44 163 were
processed. (`outputs/test_runs/<run>/latency_<camera>.json`; the service
prints the same table every 30 s.)

| stage | n | p50 ms | p95 ms | max ms |
|---|---|---|---|---|
| decode (read + decode one frame) | 44 163 | 9.5 | 13.8 | 82 |
| capture (decoded frame waiting for the pipeline) | 44 163 | 0.1 | 14.9 | 54 |
| vehicle detection + ByteTrack | 44 163 | 13.5 | 19.7 | 45 |
| plate detection (batched vehicle crops) + crop scoring | 44 163 | 11.5 | 20.9 | 96 |
| OCR (frames that had crops to read) | 2 755 | 23.0 | 40.9 | 118 |
| voting + tracking bookkeeping | 44 163 | 0.0 | 0.2 | 72 |
| **pipeline per frame** | 44 163 | 25.4 | 49.6 | 155 |
| **end to end** (decode + wait + pipeline) | 44 163 | **35.3** | **72.3** | 172 |
| log (event queued → in SQLite + images saved) | 522 | 3.8 | 13.0 | 16 |
| first plate reading → provisional log | 182 | 175 | 465 | 1964 |
| first confident reading (≥ 90 %) → provisional log | 182 | **136** | **315** | **548** |

* **Capture-to-result**: 35 ms typical, 72 ms p95 on this machine, well
  inside the 0.2-0.4 s target. Not included (not measurable from a file):
  the camera's own encoding, the network (a few ms on the fibre) and the
  RTSP receive buffer (kept small with `nobuffer` / `low_delay`). Check them
  on site by pointing a camera at a running stopwatch next to the screen.
* **Logged within 1 s of a confident reading**: all 182 logged vehicles
  (max 548 ms). Counted from the first reading of any confidence, one
  vehicle took 2 s (its first readings were weak).
* What limits this laptop is the CPU side of the GPU calls, not GPU compute:
  a GPU kernel launch costs ~40 µs here (Windows WDDM driver; 5-10 µs is
  usual), and a PyTorch YOLO pass is hundreds of launches. TensorRT runs a
  model as a single engine call and should cut the vehicle and plate stages
  substantially; a Linux lab PC is also faster here. TensorRT could not be
  measured on this PC (the 2.2 GB download from pypi.nvidia.com timed out
  twice); build and measure it on the lab computer with
  `python tools/export_tensorrt.py --benchmark`.
* If the lab machine drops many frames with two cameras, the first knobs are
  TensorRT and `plate.max_vehicles_per_frame`.

## 6. Two cameras, restarts

Two "cameras" (two short recordings, as file sources in one config) were run
through the supervisor for 70 s: each ran in its own process, sharing the
GPU and `anpr.db`; a camera process that ended was restarted after 2 s, 4 s,
8 s (backoff); stopping the supervisor sent each camera Ctrl+Break, which
finalised its open vehicles and exited cleanly. On the first start one
camera process died with `sqlite3.OperationalError: database is locked`
while both created the database at the same moment (the supervisor
restarted it 2 s later, as designed). `connect()` now sets SQLite's busy
timeout before switching to WAL mode and retries; two further two-camera
runs and a 6-process test had no failure, but the original failure could
not be reproduced on demand, so the cause is inferred.

The stream reader's reconnect (backoff 1 s → 30 s, forever) is covered by a
unit test with a fake stream that drops and comes back.

## 7. Not verified / open

* **Real cameras and RTSP** were not available: the stream reader was
  tested on files, with a fake stream that drops and comes back (unit
  test), and on the low-delay option strings. Check on site: reconnect
  after unplugging a camera, `transport: udp` vs `tcp`, and glass-to-result
  latency with a stopwatch in view.
* **NVDEC via ffmpeg** is implemented but untested: this PC has no ffmpeg
  binary. Without it, `decoder: auto` uses OpenCV's hardware decoding
  (D3D11 on Windows - that path was used for every measurement here; VAAPI
  on Linux, which does not use NVIDIA cards, so install ffmpeg with CUDA on
  a Linux lab PC).
* **TensorRT** engines were not built or measured here (download failed);
  `tools/export_tensorrt.py` is ready for the lab computer.
* **The lab GPU** ("9050") is unconfirmed; all numbers are from the RTX 4050
  laptop. Two cameras were run together only as two short file "cameras"
  through the supervisor (see §6), not as two live 1080p streams.
* **Motorbike plates are the limit.** Of the 96 truth vehicles the voting
  pipeline did not confirm, 73 never got a single exactly-right OCR reading
  (two-row plates of 40-100 px, motion blur). Voting can't fix that; a
  camera with a narrower view / higher shutter speed on the lane, or
  retraining the OCR on gate crops (outputs/dataset, docs/RETRAINING.md),
  can.
* **Vehicle detector false positives**: a pedestrian carrying a box was
  logged once as an `unread` BIKE in the 3 minutes checked by eye. A zone
  that excludes the footpath helps.
* **`unread` rows were not scored against a vehicle-level ground truth**
  (only plates were labelled). In the 3 minutes checked by eye (03:00-06:00:
  23 unread rows) they were real, distinct vehicles apart from the
  pedestrian above.
* **Plate type from colours** (`lpr.plate_type`) labelled the gate camera's
  teal EV plates DIPLOMATIC and white plates on red cars TEMPORARY. Both
  were fixed (green/blue hue boundary; colour measured without the crop
  margin); in the final run the 165 plates came out PRIVATE 142,
  COMMERCIAL 15, EV 7 and one TEMPORARY. Not checked against a labelled
  plate-type list.
* **Direction** depends on the camera set-up: on `gtm.mp4` every vehicle
  drives away from the camera and is logged as `exit` with the default
  `motion_entry: down`. Set `line` / `entry_side` or `direction` per camera
  on site.
