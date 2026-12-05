"""Worker (one camera), supervisor (all cameras) and the command line.

Each camera runs in its OWN process (python anpr.py --camera NAME): a crash
or a hung stream on one camera never stops the other, and the two cameras
don't compete for Python's GIL. The supervisor (python anpr.py with no
camera) starts one worker per enabled camera and restarts a worker that
exits, with backoff. The service manager (systemd / Windows Task Scheduler,
see deploy/) restarts the supervisor itself after a crash or power cut.
"""

import argparse
import json
import logging
import logging.handlers
import os
import signal
import subprocess
import sys
import threading
import time

from . import config as cfgmod
from .timing import LatencyStats

log = logging.getLogger("anpr")


# ------------------------------------------------------------------ logging

def setup_logging(log_dir, name, level=logging.INFO):
    root = logging.getLogger()
    if getattr(root, "_anpr_configured", False):
        return
    root.setLevel(level)
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S")
    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(fmt)
    root.addHandler(console)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(
            os.path.join(log_dir, f"anpr_{name}.log"), maxBytes=10_000_000, backupCount=5,
            encoding="utf-8")
        fh.setFormatter(fmt)
        root.addHandler(fh)
    for noisy in ("ultralytics",):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    root._anpr_configured = True


def install_stop_handlers(stop):
    def handler(signum, _frame):
        if not stop.is_set():
            log.info("signal %s - stopping (open vehicles are finalised first)", signum)
        stop.set()

    for name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, name, None)
        if sig is not None:
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def screen_available():
    if sys.platform.startswith("linux"):
        return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    return True


# ------------------------------------------------------------------ worker

def run_camera(cfg, camera, *, video=False, realtime=True, speed=1.0, start_s=0.0,
               duration_s=0.0, display=None, output_dir=None, stop=None):
    """Run one camera until the stream ends (files) or stop is set. Returns
    a summary dict."""
    import lpr

    from .display import Window, draw_result, draw_status
    from .models import PlateDetector, PlateOCR, VehicleTracker
    from .pipeline import GatePipeline
    from .store import EventStore
    from .stream import FrameSource

    ccfg = cfgmod.camera_config(cfg, camera)
    name = camera["name"]
    stop = stop or threading.Event()
    out_dir = output_dir or cfgmod.resolve_path(ccfg["output"]["dir"])
    os.makedirs(out_dir, exist_ok=True)

    # Plate-format rules + known plates live in lpr.py.
    lpr.HOME_STATE = ccfg["home_state"] or ""
    lpr.KNOWN_PLATES_FILE = cfgmod.resolve_path(ccfg["known_plates"]) if ccfg["known_plates"] else ""
    lpr.load_known_plates()

    device, kind = cfgmod.resolve_device(ccfg["device"])
    log.info("[%s] device %s%s", name, device, " (FP16)" if ccfg["half"] and kind == "cuda" else "")
    # NOTE: never set torch.backends.cudnn.benchmark here. Plate crops change
    # shape every frame, and benchmark mode re-tunes for every new shape
    # (measured: tens of seconds per shape - the pipeline stalls).

    stats = LatencyStats(window=ccfg["latency"]["window"])
    vehicles = VehicleTracker(ccfg, device, kind)
    plates = PlateDetector(ccfg, device, kind)
    ocr = PlateOCR(ccfg)
    vehicles.warmup()
    plates.warmup()
    ocr.warmup()

    def on_logged(op, row_id, rec, t_done, merged, first_write):
        if first_write and op in ("provisional", "final"):
            if rec.get("_t_first_read"):
                stats.add("read_to_log", t_done - rec["_t_first_read"])
            if rec.get("_t_confident_read"):
                stats.add("confident_to_log", t_done - rec["_t_confident_read"])

    store = EventStore(
        os.path.join(out_dir, ccfg["output"]["db"]), output_dir=out_dir,
        events_cfg=ccfg["events"], camera=name, evidence=ccfg["output"]["evidence"],
        csv_mirror=ccfg["output"]["csv_mirror"], stats=stats, on_logged=on_logged)

    pipeline = GatePipeline(ccfg, vehicles=vehicles, plates=plates, ocr=ocr, store=store,
                            stats=stats, known_plates=set(lpr.known_plates),
                            output_dir=out_dir, video=video)

    source = FrameSource(camera["source"], stream_cfg=ccfg["stream"],
                         transport=camera.get("transport"), decoder=camera.get("decoder"),
                         realtime=realtime, speed=speed, start_s=start_s,
                         duration_s=duration_s, name=name)
    source.start()

    if display is None:
        display = ccfg["display"]["enabled"]
        display = screen_available() if display == "auto" else bool(display)

    shared = {"result": None, "det_fps": 0.0}
    lock = threading.Lock()
    status_path = os.path.join(out_dir, "status", f"{name}.json")
    preview_path = os.path.join(out_dir, "status", f"{name}.jpg")
    started = time.time()

    def write_preview(image):
        """Small still of the camera view for the dashboard's camera card."""
        import cv2
        h, w = image.shape[:2]
        scale = min(1.0, 640.0 / max(1, w))
        small = cv2.resize(image, (int(w * scale), int(h * scale)),
                           interpolation=cv2.INTER_AREA) if scale < 1.0 else image
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if ok:
            tmp = preview_path + ".tmp"
            with open(tmp, "wb") as f:
                f.write(buf.tobytes())
            os.replace(tmp, preview_path)

    def write_status(state="running", image=None):
        """Heartbeat for the dashboard (dashboard.py): outputs/status/<camera>.json
        (+ <camera>.jpg, a 640 px still of the latest frame)."""
        try:
            st = source.stats()
            stages = stats.summary(recent=True)["stages"]
            with lock:
                det_fps = shared["det_fps"]
            data = dict(camera=name, state=state, updated=time.time(), started=started,
                        connected=bool(st["connected"]), decoder=st["backend"],
                        frames_received=st["received"], frames_dropped=st["dropped"],
                        reconnects=st["reconnects"], fps=round(det_fps, 1),
                        vehicles_logged=pipeline.events_logged,
                        e2e_p50_ms=round(stages["e2e"]["p50"], 1) if "e2e" in stages else None,
                        log_p50_ms=round(stages["log"]["p50"], 1) if "log" in stages else None,
                        store_errors=store.errors)
            os.makedirs(os.path.dirname(status_path), exist_ok=True)
            if image is not None:
                write_preview(image)
            tmp = status_path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(tmp, status_path)
        except Exception as e:  # the dashboard is optional - never stop the camera
            log.debug("[%s] status file not written: %s", name, e)

    def loop():
        last_report = time.perf_counter()
        last_status = 0.0
        last_t = None
        last_err = ""
        last_image = None
        while not stop.is_set():
            if time.perf_counter() - last_status >= 2.0:
                last_status = time.perf_counter()
                write_status(image=last_image)
                last_image = None       # only re-encode when a new frame came in
            frame = source.read(timeout=0.5)
            if frame is None:
                if source.finished:
                    break
                if source.live:
                    pipeline.tick()
                continue
            last_image = frame.image
            try:
                result = pipeline.process(frame)
            except Exception as e:  # never die on one bad frame
                stats.count("frame_errors")
                msg = repr(e)
                if msg != last_err:
                    log.exception("[%s] frame %s failed", name, frame.index)
                    last_err = msg
                continue
            now = time.perf_counter()
            with lock:
                shared["result"] = result
                if last_t is not None and now > last_t:
                    shared["det_fps"] = 0.9 * shared["det_fps"] + 0.1 / (now - last_t)
            last_t = now
            if now - last_report >= ccfg["latency"]["report_seconds"]:
                last_report = now
                st = source.stats()
                log.info("[%s]\n%s", name, stats.table(
                    recent=True, title=f"latency (last {ccfg['latency']['window']} samples) - "
                    f"{st['received']} frames received, {st['dropped']} dropped, "
                    f"{pipeline.events_logged} vehicles logged"))
        stop.set()

    t_run = time.perf_counter()
    try:
        if display:
            worker = threading.Thread(target=loop, name=f"pipeline-{name}", daemon=True)
            worker.start()
            win = Window(f"ANPR - {name}", ccfg["display"]["max_size"])
            show_debug = ccfg["display"]["show_debug"]
            while not stop.is_set():
                frame = source.peek()
                if frame is None:
                    time.sleep(0.01)
                    continue
                with lock:
                    result = shared["result"]
                    det_fps = shared["det_fps"]
                img = frame.image.copy()
                draw_result(img, result, show_debug)
                img = win.fit(img)
                e2e = stats.summary(recent=True)["stages"].get("e2e") or {"p50": 0.0}
                draw_status(img, name, win.fps, det_fps, e2e["p50"], pipeline.last_event)
                key = win.show(img)
                if key in (ord("q"), 27):
                    stop.set()
                time.sleep(0.005)
            worker.join(timeout=30)
            win.close()
        else:
            loop()
    finally:
        stop.set()
        try:
            pipeline.close()
        except Exception:
            log.exception("[%s] closing the pipeline failed", name)
        source.stop()
        store.close()
        write_status("stopped")

    elapsed = time.perf_counter() - t_run
    st = source.stats()
    summary = dict(camera=name, source=str(camera["source"]), seconds=round(elapsed, 1),
                   frames_received=st["received"], frames_dropped=st["dropped"],
                   frames_processed=pipeline.frames, reconnects=st["reconnects"],
                   decoder=st["backend"], vehicles_logged=pipeline.events_logged,
                   store_errors=store.errors, device=str(device), ocr_provider=ocr.provider,
                   vehicle_model=vehicles.path, plate_model=plates.path)
    log.info("[%s] finished: %s", name, json.dumps(summary))
    log.info("[%s]\n%s", name, stats.table(title="latency, whole run"))
    stats.save_json(os.path.join(out_dir, f"latency_{name}.json"), extra={"summary": summary})
    return summary


# ------------------------------------------------------------------ supervisor

def supervise(cfg, config_path, overrides, stop=None):
    """Run every enabled camera in its own process; restart crashed ones."""
    stop = stop or threading.Event()
    cams = [c for c in cfg["cameras"] if c.get("enabled", True)]
    if not cams:
        log.error("no enabled cameras in %s", config_path or "the config")
        return 2
    scfg = cfg["supervisor"]
    script = os.path.join(cfgmod.ROOT_DIR, "anpr.py")
    win = sys.platform.startswith("win")
    procs = {}

    def start(cam):
        # --no-upload: the supervisor runs the one uploader for all cameras.
        cmd = [sys.executable, script, "--camera", cam["name"], "--no-upload"]
        if config_path:
            cmd += ["--config", config_path]
        for o in overrides:
            cmd += ["--set", o]
        kw = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if win else {}
        p = subprocess.Popen(cmd, cwd=cfgmod.ROOT_DIR, **kw)
        log.info("started camera %s (pid %s)", cam["name"], p.pid)
        return p

    state = {c["name"]: dict(cam=c, proc=None, started=0.0, backoff=scfg["restart_min_s"],
                             next_start=0.0) for c in cams}
    try:
        while not stop.is_set():
            now = time.monotonic()
            for s in state.values():
                p = s["proc"]
                if p is not None and p.poll() is not None:
                    up = now - s["started"]
                    if up > 60:
                        s["backoff"] = scfg["restart_min_s"]
                    log.warning("camera %s exited with code %s after %.0f s - restart in %.0f s",
                                s["cam"]["name"], p.returncode, up, s["backoff"])
                    s["next_start"] = now + s["backoff"]
                    s["backoff"] = min(s["backoff"] * 2, scfg["restart_max_s"])
                    s["proc"] = None
                if s["proc"] is None and now >= s["next_start"]:
                    s["proc"] = start(s["cam"])
                    s["started"] = now
                    procs[s["cam"]["name"]] = s["proc"]
            stop.wait(1.0)
    finally:
        log.info("stopping cameras ...")
        for s in state.values():
            p = s["proc"]
            if p is None or p.poll() is not None:
                continue
            try:
                p.send_signal(signal.CTRL_BREAK_EVENT if win else signal.SIGTERM)
            except Exception:
                p.terminate()
        deadline = time.monotonic() + 30
        for s in state.values():
            p = s["proc"]
            if p is None:
                continue
            try:
                p.wait(timeout=max(0.1, deadline - time.monotonic()))
            except subprocess.TimeoutExpired:
                p.kill()
    return 0


# ------------------------------------------------------------------ command line

def build_parser():
    p = argparse.ArgumentParser(
        prog="anpr.py",
        description="Real-time ANPR for the main gate. Without arguments: every enabled "
                    "camera in the config, each in its own process (service mode).")
    p.add_argument("--config", default=None, help="settings file (default config/anpr.yaml)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a setting, e.g. --set quality.min_width=90 (repeatable)")
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", help="run only this camera from the config, in this process")
    src.add_argument("--video", help="test on a video file (results go to outputs/test_runs/)")
    src.add_argument("--webcam", type=int, help="test with a webcam (0 = first)")
    src.add_argument("--source", help="test with any stream address (rtsp://...)")
    p.add_argument("--every-frame", action="store_true",
                   help="video: process every frame (default: play at real speed and drop "
                        "frames the pipeline can't keep up with, like a live camera)")
    p.add_argument("--speed", type=float, default=1.0, help="video playback speed (real-time mode)")
    p.add_argument("--start", type=float, default=0.0, help="video: start at this second")
    p.add_argument("--duration", type=float, default=0.0, help="video: stop after this many seconds")
    p.add_argument("--out", help="output folder (default: from the config / test_runs)")
    p.add_argument("--headless", action="store_true", help="no window")
    p.add_argument("--display", action="store_true", help="force a window")
    p.add_argument("--upload", action="store_true",
                   help="test runs (--video / --webcam / --source): also send the results to the online "
                        "dashboard (camera runs always do once this PC is linked)")
    p.add_argument("--no-upload", action="store_true", help="do not send anything to the online dashboard")
    p.add_argument("--debug", action="store_true",
                   help="also write reads.jsonl / tracks.jsonl / debug_tracks/ (evaluation)")
    p.add_argument("--export-csv", metavar="FILE", help="export the event log to CSV and exit")
    p.add_argument("--day", help="with --export-csv: only this day (YYYY-MM-DD)")
    return p


def start_upload(out, cfg, args, test_run):
    """Send the results to the online dashboard: camera runs whenever this PC is
    linked to it, test runs only with --upload."""
    if args.no_upload or (test_run and not args.upload):
        return None
    from .cloud import start_uploader
    return start_uploader(out, cfg, required=args.upload)


def finish_upload(up):
    if up is None:
        return
    up.stop_event.set()
    up.join(timeout=10)
    if not up.is_alive():
        up.final_push()          # what is left + "stopped" camera status


def main(argv=None):
    args = build_parser().parse_args(argv)
    overrides = list(args.set)
    if args.debug:
        overrides += ["output.debug_reads=true", "output.debug_tracks=true"]
    cfg = cfgmod.load_config(args.config, overrides)
    config_path = cfg["_path"]

    if args.export_csv:
        from .store import export_csv
        db = os.path.join(cfgmod.resolve_path(cfg["output"]["dir"]), cfg["output"]["db"])
        since = until = None
        if args.day:
            since = time.mktime(time.strptime(args.day, "%Y-%m-%d"))
            until = since + 86400
        n = export_csv(db, args.export_csv, since, until)
        print(f"{n} events -> {args.export_csv}")
        return 0

    display = True if args.display else (False if args.headless else None)
    stop = threading.Event()

    if args.video or args.webcam is not None or args.source:
        if args.video:
            stem = os.path.splitext(os.path.basename(args.video))[0]
            out = args.out or os.path.join(cfgmod.ROOT_DIR, "outputs", "test_runs",
                                           f"{stem}_{time.strftime('%Y%m%d-%H%M%S')}_anpr")
            base = next((c for c in cfg["cameras"] if c.get("enabled", True)), None)
            extra = {k: base[k] for k in ("zone", "line", "entry_side", "direction",
                                          "motion_entry", "meters_per_pixel", "overrides")} \
                if base and os.path.basename(str(base["source"])) == os.path.basename(args.video) else {}
            camera = cfgmod.make_camera(stem, os.path.abspath(args.video), **extra)
        else:
            out = args.out
            source = args.webcam if args.webcam is not None else args.source
            camera = cfgmod.make_camera("webcam" if args.webcam is not None else "stream", source)
        out = out or cfgmod.resolve_path(cfg["output"]["dir"])
        setup_logging(os.path.join(out, "logs"), camera["name"])
        install_stop_handlers(stop)
        log.info("config: %s", config_path or "(defaults)")
        up = start_upload(out, cfg, args, test_run=True)
        try:
            summary = run_camera(cfg, camera, video=bool(args.video), realtime=not args.every_frame,
                                 speed=args.speed, start_s=args.start, duration_s=args.duration,
                                 display=display, output_dir=out, stop=stop)
        finally:
            finish_upload(up)
        if args.video:
            with open(os.path.join(out, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(summary, f, indent=2)
            print(f"\nResults: {out}")
        return 0

    out = args.out or cfgmod.resolve_path(cfg["output"]["dir"])
    cams = [c for c in cfg["cameras"] if c.get("enabled", True)]
    if args.camera:
        cams = [c for c in cfg["cameras"] if c["name"] == args.camera]
        if not cams:
            print(f"No camera named {args.camera!r} in {config_path or 'the config'}")
            return 2
    if not cams:
        print(f"No enabled cameras in {config_path or 'the config'} - add them under 'cameras:'.")
        return 2

    if len(cams) == 1:
        setup_logging(os.path.join(out, "logs"), cams[0]["name"])
        install_stop_handlers(stop)
        log.info("config: %s", config_path or "(defaults)")
        up = start_upload(out, cfg, args, test_run=False)
        try:
            run_camera(cfg, cams[0], display=display, output_dir=out, stop=stop)
        finally:
            finish_upload(up)
        return 0

    setup_logging(os.path.join(out, "logs"), "supervisor")
    install_stop_handlers(stop)
    up = start_upload(out, cfg, args, test_run=False)
    try:
        return supervise(cfg, config_path, overrides, stop)
    finally:
        finish_upload(up)
