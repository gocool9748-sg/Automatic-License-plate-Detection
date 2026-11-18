"""Real-time ANPR for the college main gate (lab GPU computer, RTSP cameras).

Vehicle-centric pipeline: every vehicle is tracked (ByteTrack), its plate is
searched inside the vehicle box, OCR runs only on good crops, and the
readings of one vehicle are combined by character-level voting.

    config.py    settings (config/anpr.yaml) + defaults
    stream.py    low-latency frame source (RTSP / file / webcam), newest frame only
    models.py    vehicle tracker, plate detector, plate OCR (two-row aware)
    quality.py   plate-crop quality score and the OCR gate
    voting.py    character-level voting per vehicle
    geometry.py  zone, virtual line, direction, stationary, speed
    pipeline.py  one camera: frames in, vehicle events out
    store.py     SQLite event log (+ CSV), proof images
    timing.py    per-stage latency (p50 / p95)
    display.py   on-screen view
    runner.py    worker / supervisor / command line (anpr.py)

src/lpr.py (the earlier plate-tracking pipeline) is unchanged; its plate
format rules, OCR pre-processing and drawing helpers are reused here.
"""
