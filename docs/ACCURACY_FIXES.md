# LPR accuracy fixes (Nov 2026)

## Main-gate upgrade (12 Nov 2026)

These changes prepare the pipeline for the main gate: every vehicle type,
every plate type, and the Jetson Orin Nano. All results below are offline
runs of the real pipeline (`ACCURACY_MODE`, ONNX OCR on the PC GPU).

| Change | Why |
|---|---|
| OCR on ONNX Runtime (`models/plate_ocr.onnx`, `src/ocr_engine.py`) | Paddle can't be used on the Jetson, and needed a separate process. Readings are identical (51/51 crops, same confidence). |
| Batched OCR keeps the old variant choice (enhanced crop first, raw crop if below 70 %) | Picking the more confident of the two changed which readings were voted on. |
| Vehicle types: SUV, VAN, LCV, MINIBUS, BICYCLE kept apart | The register said CAR for SUVs and vans, and TRUCK for a Tata Ace. |
| Bikes and autos get the plate search inside the vehicle; bicycles don't | Bikes were skipped entirely. |
| Plate type from colours; green / red / black-with-yellow plates are not "banners" | `REJECT_DARK_BACKGROUND_PLATES` threw away EV and rental plates. Dark-navy banners with white text are still rejected. |
| Two-row plates: rows side by side, only when the whole plate gives no valid read | Reading every low-confidence plate as two rows added wrong votes on `cb7.mp4` (lost bus 91, added a false `TN43B9259`). |
| Plate-search IDs are not reused by a box twice the size | `gate_sample.mp4`: a car drove into the spot of a far-away 26 px plate, inherited its ID and was logged twice (`TN61L8687` + `TN01L8687`). |
| Weak vehicles (< 10 supporting reads) wait, and give way to a strong look-alike up to 2 characters away | `cb3.mp4`: 8 far reads `TN43BK2199` were logged and the real `TN48BK2199` (42 reads) was dropped as their duplicate. `cb7.mp4`: far reads `TN43B9259` logged as an extra vehicle. |
| A plate is logged again after `REPEAT_LOG_AFTER` (5 min) | A vehicle was logged only once per program run: a 24/7 gate would miss every exit and return. |
| Test runs on videos write to `outputs/test_runs/` | Repeated test runs filled the real register with duplicate rows. |

Rejected: treating a 1-character look-alike as the same vehicle if it was
"seen just before". On `cb3.mp4` that merged real fleet buses passing
seconds apart (`TN48BK2198` / `TN48BK2199`, `TN48BJ2437` / `TN48BJ2467`).

**Results**

| Video | Vehicles | Result |
|---|---|---|
| `cb7.mp4` | 4 buses + 1 car | all 5 correct, including bus 68's half-second rear plate `TN48BJ1175` (missed before); no extra entries |
| `cb3.mp4` | college buses | all buses logged; 1 extra entry (`TN08BK2129`, far reads seen in the same frames as the real `TN48BK2129`) |
| `gate_sample.mp4` (main gate CCTV) | 5 cars + bikes, an auto | 5 cars logged once each; the two-row plate `TN 48 / AJ 2072` is read as `TN48A1072` (plate only 63 px wide); bikes and the auto not logged (see below) |

Why bikes and the auto were not logged on `gate_sample.mp4`: bikes are
~41 px wide in that wide view (median of 222 sampled frames), and no bike
plate was detected in any of them. The auto's plate was found twice, 48 px
wide, and was unreadable. That is a camera-view problem: the plates are a
few pixels tall. Whether the plate detector handles bike plates well can
only be judged on footage where bikes are big enough, i.e. from the real
gate camera.

The remaining errors are resolution problems, which the camera placement in
[JETSON.md](JETSON.md) §4 and retraining ([RETRAINING.md](RETRAINING.md))
address.

## Earlier fixes

These changes are in `src/lpr.py` (the pipeline engine used by both `webcam.py` and
`videotest.py`). Search it for `ACCURACY FIXES` to find the new settings.

## What was wrong (found by testing on `cb7.mp4`)

1. **The plate detector didn't see the bus plates.** The college buses have
   yellow plates painted on a yellow body, with no border. `best.pt` was
   trained on normal bordered plates, so in colour it almost never detected
   them. It kept detecting the **"COLLEGE BUS" banner** on the windshield instead.
   The OCR then read the banner as things like `DL1EGE809` or `DL2CE8805`, and
   some of those reached the results log.
2. **Plate-format correction broke correct reads.** In `videotest.py`, a 9-character
   reading tried the 1-digit RTO layout first, so a correct `TN48W9259` became
   `TN4BW9259`. That's where `TN4BW9259`, `TN4BW4530`, `TN4BW4504` and `TN4BF2177`
   in your log came from.
3. **The next bus could disappear.** Plates up to 2 characters apart, seen
   within 30 seconds, were merged into one vehicle. Your fleet is mostly
   `TN48BK21xx`, so `TN48BK2113` (bus 91) was swallowed by `TN48BK2144` (bus 88)
   and never logged.
4. **Junk reads could be voted into a fake plate.** Character voting over
   several bad reads could build a plate nobody read, e.g. `MH01A1101`.
5. **Buses were logged as TRUCK.** Up close, the vehicle model often calls a
   bus "Truck".

## What changed

| Setting / function | What it does |
|---|---|
| `PLATE_DETECT_GRAYSCALE = True` | The plate detector gets a grayscale copy of the frame; OCR still gets the colour crop. On `cb7.mp4` the yellow plates are now detected from far away. Example: frame 720 had no box in colour and gets 0.78 confidence in grayscale. |
| `normalize_plate` / `fix_position_characters` | Tries every Indian layout (`AA 00 A-AAA 0000` and BH series `00 BH 0000 AA`) and keeps the one that needs the fewest character corrections. Also drops stray characters (`TN48BJ117J5` → `TN48BJ1175`, `INDTN48BK2113` → `TN48BK2113`). |
| `ONE_DIGIT_RTO_STATES = {"DL"}` | Only Delhi has 1-digit RTO codes, so `TN4BW9259` can never be logged. |
| `HOME_STATE = "TN"` | A state code one character off (`TM48…`, `1N48…`, `IN48…`) is corrected to `TN`. |
| Extra look-alike fixes | `4↔A`, `7→T`, `U→0`, `J→1` added. |
| `JUNK_OCR_WORDS` | OCR text like `COLLEGE` or `UNREADABLE` is rejected, and that box isn't read again, so the banner can't become a plate. |
| `CLUSTER_MAX_DIFF = 1`, `CLUSTER_MATCH_WINDOW = 8.0`, `CLUSTER_LOGGED_REJOIN = 2.0` | Only 1-character look-alikes within a few seconds are treated as the same vehicle, so consecutive fleet buses stay separate. |
| `MIN_LOG_CONFIDENCE = 70` + support check | A vehicle is logged only when its final plate has at least `FINAL_MIN_SUPPORT` reads within 1 character of it, at 70%+ average OCR confidence. |
| `BUS_MIN_SHARE = 0.30` | A vehicle with at least 30% of its class votes for BUS is logged as BUS. |
| `YELLOW_BODY_IS_BUS = True` | A "TRUCK" box that is mostly yellow paint counts as a BUS. Set it to False if yellow trucks also use this gate. |

## Result on `cb7.mp4` (offline run of the real pipeline)

| Vehicle | Before | After |
|---|---|---|
| Bus 27 | read once, logged as `TN4BW9259` | `TN48W9259 BUS`, 99% |
| Bus 88 | mostly the "COLLEGE BUS" banner was read | `TN48BK2144 BUS`, 99% |
| Bus 91 | logged as TRUCK, or not at all | `TN48BK2113 BUS`, 99% |
| Car | correct | `TN45AX5428 CAR`, 99% |

Bus 68's rear plate (`TN48BJ1175`) is visible for only about half a second and was
not logged in the offline test (run at 12.5 analysed frames per second).

## For even better accuracy

* **Known fleet list:** copy `config/known_plates.example.txt` to
  `config/known_plates.txt` and add every bus plate. A reading that's 1–2 characters
  off is then corrected to the right bus.
* **Retrain the plate detector** on frames from your own gate videos (yellow
  bus plates), so it doesn't need the grayscale workaround.
