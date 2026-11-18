"""Low-latency frame source: RTSP camera, video file or webcam.

One background thread per source decodes frames and keeps ONLY the newest
one. The pipeline takes the newest frame when it is ready for the next;
frames it could not keep up with are dropped (counted), never queued, so
results never fall behind the real scene.

Decoders ("decoder" setting):
    nvdec  ffmpeg subprocess with NVIDIA hardware decoding (-hwaccel cuda).
           Needs an ffmpeg binary built with CUDA/NVDEC (the Ubuntu package
           and the usual Windows builds are).
    hw     OpenCV's FFmpeg backend with hardware acceleration (D3D11 on
           Windows - which uses the NVIDIA decoder chip -, VAAPI on Linux).
    cpu    OpenCV's FFmpeg backend, software decoding.
    auto   nvdec if ffmpeg with CUDA is found and the GPU is NVIDIA, else hw
           (which falls back to software by itself).
A decoder that fails to open falls back to the next one.

RTSP is opened with FFmpeg's low-delay options (nobuffer, low_delay, small
max_delay) and the configured transport (tcp / udp). A dropped stream is
reopened with exponential backoff (reconnect_min_s .. reconnect_max_s),
forever. Video files can be played at their real speed (realtime=True,
simulates a camera: frames are dropped when the pipeline is slower) or
frame by frame (realtime=False, every frame is processed).
"""

import logging
import os
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("anpr.stream")

_ENV_LOCK = threading.Lock()


@dataclass
class Frame:
    index: int            # frame number from the source (files: position in the video)
    image: np.ndarray
    t_arrival: float      # time.perf_counter() when the decoded frame was ready
    wall_time: float      # time.time() at arrival
    decode_s: float       # time spent reading + decoding it
    pos_s: float = -1.0   # position in a video file, seconds (-1 for live sources)


def is_live_url(source):
    return isinstance(source, str) and source.lower().startswith(
        ("rtsp://", "rtsps://", "rtmp://", "http://", "https://", "udp://", "srt://")
    )


def parse_source(source):
    """'0' / 0 -> webcam index 0; anything else unchanged."""
    if isinstance(source, int):
        return source
    s = str(source).strip()
    return int(s) if s.isdigit() else s


def ffmpeg_capture_options(transport="tcp", read_timeout_s=5.0):
    """OPENCV_FFMPEG_CAPTURE_OPTIONS for a low-delay network stream."""
    opts = [
        f"rtsp_transport;{transport}",
        "fflags;nobuffer",
        "flags;low_delay",
        "max_delay;500000",                 # at most 0.5 s demuxer delay
        "reorder_queue_size;0",
        f"timeout;{int(read_timeout_s * 1e6)}",
    ]
    if transport == "udp":
        opts.append("buffer_size;4194304")  # avoid UDP packet loss on 1080p I-frames
    return "|".join(opts)


def find_ffmpeg(path=""):
    if path and os.path.isfile(path):
        return path
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg  # optional
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return ""


def ffmpeg_has_cuda(ffmpeg):
    if not ffmpeg:
        return False
    try:
        out = subprocess.run([ffmpeg, "-hide_banner", "-hwaccels"], capture_output=True,
                             text=True, timeout=10).stdout
        return "cuda" in out.split()
    except Exception:
        return False


class OpenCVCapture:
    """OpenCV VideoCapture (FFmpeg backend for files / streams, DirectShow or
    V4L2 for webcams)."""

    def __init__(self, source, *, hw=False, transport="tcp", open_timeout_s=10.0,
                 read_timeout_s=5.0, webcam=None):
        self.source = source
        self.hw_requested = hw
        self.hw_active = False
        webcam = webcam or {}

        if isinstance(source, int):
            backend = cv2.CAP_DSHOW if sys.platform.startswith("win") else cv2.CAP_ANY
            cap = cv2.VideoCapture(source, backend)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            if webcam.get("width"):
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, webcam["width"])
            if webcam.get("height"):
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, webcam["height"])
            if webcam.get("fps"):
                cap.set(cv2.CAP_PROP_FPS, webcam["fps"])
        else:
            params = [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, int(open_timeout_s * 1000),
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, int(read_timeout_s * 1000),
            ]
            if hw:
                params += [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
            # The FFmpeg options are read from the environment when the
            # stream is opened (process-wide, hence the lock).
            with _ENV_LOCK:
                old = os.environ.get("OPENCV_FFMPEG_CAPTURE_OPTIONS")
                if is_live_url(source):
                    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = ffmpeg_capture_options(
                        transport, read_timeout_s)
                try:
                    cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
                finally:
                    if is_live_url(source):
                        if old is None:
                            os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
                        else:
                            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = old
            if hw and cap.isOpened():
                try:
                    self.hw_active = int(cap.get(cv2.CAP_PROP_HW_ACCELERATION)) not in (
                        0, int(cv2.VIDEO_ACCELERATION_NONE))
                except Exception:
                    self.hw_active = False
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass
        self.cap = cap

    @property
    def name(self):
        if isinstance(self.source, int):
            return "webcam"
        return "opencv-hw" if self.hw_active else "opencv-cpu"

    def isOpened(self):
        return self.cap.isOpened()

    def read(self):
        return self.cap.read()

    def grab(self):
        return self.cap.grab()

    def fps(self):
        return float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)

    def frame_count(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    def seek_seconds(self, seconds):
        self.cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)

    def size(self):
        return int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass


class FFmpegNvdecCapture:
    """ffmpeg subprocess: NVDEC decoding, raw BGR frames over a pipe."""

    def __init__(self, source, *, ffmpeg, width, height, transport="tcp", read_timeout_s=5.0,
                 realtime_file=False):
        self.width, self.height = int(width), int(height)
        self.frame_bytes = self.width * self.height * 3
        cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin"]
        if is_live_url(source):
            cmd += ["-rtsp_transport", transport, "-fflags", "nobuffer", "-flags", "low_delay",
                    "-max_delay", "500000", "-timeout", str(int(read_timeout_s * 1e6))]
        elif realtime_file:
            cmd += ["-re"]
        cmd += ["-hwaccel", "cuda", "-i", str(source), "-an", "-sn",
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
        flags = subprocess.CREATE_NO_WINDOW if sys.platform.startswith("win") else 0
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                     bufsize=self.frame_bytes, creationflags=flags)
        self.name = "ffmpeg-nvdec"

    def isOpened(self):
        return self.proc.poll() is None

    def read(self):
        buf = self.proc.stdout.read(self.frame_bytes)
        if not buf or len(buf) < self.frame_bytes:
            return False, None
        return True, np.frombuffer(buf, np.uint8).reshape(self.height, self.width, 3).copy()

    def fps(self):
        return 0.0

    def frame_count(self):
        return 0

    def release(self):
        try:
            self.proc.kill()
            self.proc.wait(timeout=3)
        except Exception:
            pass


class FrameSource:
    """Newest-frame reader. read(timeout) -> Frame or None; .eof once a file
    has ended (live sources never end, they reconnect)."""

    def __init__(self, source, *, stream_cfg=None, transport=None, decoder=None,
                 realtime=True, speed=1.0, start_s=0.0, duration_s=0.0, name="cam"):
        cfg = dict(stream_cfg or {})
        self.source = parse_source(source)
        self.name = name
        self.live = isinstance(self.source, int) or is_live_url(self.source)
        self.transport = (transport or cfg.get("transport") or "tcp").lower()
        self.decoder = (decoder or cfg.get("decoder") or "auto").lower()
        self.cfg = cfg
        self.realtime = bool(realtime) or self.live
        self.speed = float(speed or 1.0)
        self.start_s = float(start_s or 0.0)
        self.duration_s = float(duration_s or 0.0)

        self.cond = threading.Condition()
        self.latest = None
        self.seq = 0               # frames published
        self.taken_seq = 0         # last frame handed to the pipeline
        self.dropped = 0
        self.received = 0
        self.reconnects = 0
        self.eof = False
        self.connected = False
        self.backend = ""
        self.fps = 0.0
        self.total_frames = 0
        self._stop = threading.Event()
        self._cap = None
        self._open_lock = threading.Lock()
        if not self.live:
            if not os.path.isfile(str(self.source)):
                raise FileNotFoundError(f"Video file not found: {self.source}")
        self.thread = threading.Thread(target=self._run, name=f"stream-{name}", daemon=True)

    # -- opening ---------------------------------------------------------

    def _decoder_chain(self):
        if isinstance(self.source, int):
            return ["webcam"]
        d = self.decoder
        if d == "auto":
            ff = find_ffmpeg(self.cfg.get("ffmpeg_path", ""))
            chain = ["nvdec"] if (self.live and ff and ffmpeg_has_cuda(ff) and _has_nvidia()) else []
            return chain + ["hw", "cpu"]
        if d == "nvdec":
            return ["nvdec", "hw", "cpu"]
        if d == "hw":
            return ["hw", "cpu"]
        return ["cpu"]

    def _open(self):
        for kind in self._decoder_chain():
            try:
                cap = self._open_kind(kind)
            except Exception as e:
                log.warning("[%s] %s decoder failed: %s", self.name, kind, e)
                continue
            if cap is not None and cap.isOpened():
                return cap
            if cap is not None:
                cap.release()
        return None

    def _open_kind(self, kind):
        to = float(self.cfg.get("open_timeout_s", 10.0))
        rto = float(self.cfg.get("read_timeout_s", 5.0))
        if kind == "webcam":
            return OpenCVCapture(self.source, webcam=dict(
                width=self.cfg.get("webcam_width"), height=self.cfg.get("webcam_height"),
                fps=self.cfg.get("webcam_fps")))
        if kind == "nvdec":
            ff = find_ffmpeg(self.cfg.get("ffmpeg_path", ""))
            if not ff:
                raise RuntimeError("no ffmpeg binary found")
            probe = OpenCVCapture(self.source, transport=self.transport,
                                  open_timeout_s=to, read_timeout_s=rto)
            if not probe.isOpened():
                probe.release()
                return None
            w, h = probe.size()
            fps = probe.fps()
            probe.release()
            cap = FFmpegNvdecCapture(self.source, ffmpeg=ff, width=w, height=h,
                                     transport=self.transport, read_timeout_s=rto)
            cap.fps = lambda: fps
            return cap
        cap = OpenCVCapture(self.source, hw=(kind == "hw"), transport=self.transport,
                            open_timeout_s=to, read_timeout_s=rto)
        if cap.isOpened() and not self.live and self.start_s > 0:
            cap.seek_seconds(self.start_s)
        return cap

    # -- thread ----------------------------------------------------------

    def start(self):
        """Open the source (first attempt in the caller's thread, so a bad
        file fails at once) and start the reader thread."""
        cap = self._open()
        if cap is None and not self.live:
            raise RuntimeError(f"Could not open {self.source}")
        if cap is not None:
            self._set_cap(cap)
        self.thread.start()
        return self

    def _set_cap(self, cap):
        self._cap = cap
        self.connected = True
        self.backend = cap.name
        fps = cap.fps()
        self.fps = fps if fps and fps > 0 else (self.fps or 25.0)
        self.total_frames = cap.frame_count()
        log.info("[%s] opened %s with %s decoder (%.1f fps)", self.name,
                 _redact(self.source), self.backend, self.fps)

    def _run(self):
        backoff = float(self.cfg.get("reconnect_min_s", 1.0))
        backoff_max = float(self.cfg.get("reconnect_max_s", 30.0))
        index = int(round(self.start_s * (self.fps or 25.0))) if not self.live else 0
        t_play0 = time.perf_counter()
        first_index = index

        while not self._stop.is_set():
            if self._cap is None:
                if self.live:
                    log.warning("[%s] reconnecting in %.0f s ...", self.name, backoff)
                    if self._stop.wait(backoff):
                        break
                    backoff = min(backoff * 2.0, backoff_max)
                cap = self._open()
                if cap is None:
                    if not self.live:
                        self._finish()
                        break
                    continue
                self._set_cap(cap)
                self.reconnects += 1

            t0 = time.perf_counter()
            try:
                ok, image = self._cap.read()
            except Exception as e:
                log.warning("[%s] read error: %s", self.name, e)
                ok, image = False, None
            t1 = time.perf_counter()

            if not ok or image is None:
                if not self.live:
                    self._finish()
                    break
                log.warning("[%s] stream lost", self.name)
                self.connected = False
                self._cap.release()
                self._cap = None
                continue

            backoff = float(self.cfg.get("reconnect_min_s", 1.0))
            self.received += 1
            pos_s = -1.0
            if not self.live:
                pos_s = index / (self.fps or 25.0)
                if self.duration_s and pos_s >= self.start_s + self.duration_s:
                    self._finish()
                    break

            frame = Frame(index=index, image=image, t_arrival=t1, wall_time=time.time(),
                          decode_s=t1 - t0, pos_s=pos_s)
            index += 1

            with self.cond:
                if not self.realtime:
                    # Frame by frame: wait until the pipeline took the last one.
                    self.cond.wait_for(lambda: self.taken_seq == self.seq or self._stop.is_set())
                elif self.seq != self.taken_seq and self.latest is not None:
                    self.dropped += 1
                self.latest = frame
                self.seq += 1
                self.cond.notify_all()

            if self.realtime and not self.live:
                # Play the file at its real speed, like a camera would.
                due = t_play0 + (index - first_index) / ((self.fps or 25.0) * self.speed)
                delay = due - time.perf_counter()
                if delay > 0:
                    self._stop.wait(delay)

    def _finish(self):
        with self.cond:
            self.eof = True
            self.cond.notify_all()

    # -- consumer --------------------------------------------------------

    def read(self, timeout=1.0):
        """The newest frame not handed out yet, or None (timeout / end)."""
        with self.cond:
            self.cond.wait_for(lambda: self.seq != self.taken_seq or self.eof or self._stop.is_set(),
                               timeout=timeout)
            if self.seq == self.taken_seq:
                return None
            self.taken_seq = self.seq
            frame = self.latest
            self.cond.notify_all()
            return frame

    def peek(self):
        """The newest frame without taking it (for a smooth display)."""
        with self.cond:
            return self.latest

    @property
    def finished(self):
        with self.cond:
            return self.eof and self.seq == self.taken_seq

    def stop(self):
        self._stop.set()
        with self.cond:
            self.cond.notify_all()
        if self.thread.is_alive():
            self.thread.join(timeout=5)
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    def stats(self):
        return dict(backend=self.backend, received=self.received, dropped=self.dropped,
                    reconnects=self.reconnects, connected=self.connected)


def _has_nvidia():
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


def _redact(source):
    """Hide the password in rtsp://user:pass@host/... for the logs."""
    s = str(source)
    if "@" in s and "://" in s:
        scheme, rest = s.split("://", 1)
        cred, host = rest.split("@", 1)
        user = cred.split(":", 1)[0]
        return f"{scheme}://{user}:***@{host}"
    return s
