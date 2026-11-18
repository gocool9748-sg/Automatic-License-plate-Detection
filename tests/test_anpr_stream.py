"""Frame source (src/gate_anpr/stream.py): newest frame only, every frame on
request, reconnect with backoff, low-delay FFmpeg options."""

import threading
import time

import cv2
import numpy as np
import pytest

from gate_anpr import stream as S


@pytest.fixture
def video(tmp_path):
    path = str(tmp_path / "clip.avi")
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 25.0, (160, 120))
    assert w.isOpened()
    for i in range(40):
        img = np.zeros((120, 160, 3), np.uint8)
        cv2.putText(img, str(i), (10, 80), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 3)
        w.write(img)
    w.release()
    return path


def drain(src, delay=0.0):
    frames = []
    while True:
        f = src.read(timeout=2.0)
        if f is None:
            if src.finished:
                break
            continue
        frames.append(f)
        if delay:
            time.sleep(delay)
    return frames


def test_every_frame_mode_delivers_all_frames_in_order(video):
    src = S.FrameSource(video, realtime=False, stream_cfg={"decoder": "cpu"}).start()
    frames = drain(src, delay=0.005)
    src.stop()
    assert [f.index for f in frames] == list(range(40))
    assert src.dropped == 0
    assert all(f.decode_s >= 0 for f in frames)
    assert frames[10].pos_s == pytest.approx(10 / 25.0)


def test_realtime_mode_drops_frames_for_a_slow_consumer(video):
    src = S.FrameSource(video, realtime=True, speed=4.0, stream_cfg={"decoder": "cpu"}).start()
    frames = drain(src, delay=0.06)       # consumer at ~16 fps, video at 100 fps
    src.stop()
    idx = [f.index for f in frames]
    assert idx == sorted(idx)
    assert len(frames) < 40 and src.dropped > 0
    assert len(frames) + src.dropped == 40


def test_start_and_duration(video):
    src = S.FrameSource(video, realtime=False, start_s=0.4, duration_s=0.4,
                        stream_cfg={"decoder": "cpu"}).start()
    frames = drain(src)
    src.stop()
    assert frames[0].index == 10 and len(frames) == 10


def test_missing_file_fails_at_once(tmp_path):
    with pytest.raises(FileNotFoundError):
        S.FrameSource(str(tmp_path / "nope.mp4"))


class FakeCap:
    def __init__(self, n, name="fake"):
        self.n, self.name, self.i = n, name, 0

    def isOpened(self):
        return True

    def read(self):
        if self.i >= self.n:
            return False, None
        self.i += 1
        time.sleep(0.002)
        return True, np.zeros((4, 4, 3), np.uint8)

    def fps(self):
        return 25.0

    def frame_count(self):
        return 0

    def release(self):
        pass


def test_live_stream_reconnects_with_backoff(monkeypatch):
    opened = []
    plan = [FakeCap(5), None, None, FakeCap(1000)]

    def fake_open(self):
        cap = plan[len(opened)] if len(opened) < len(plan) else FakeCap(1000)
        opened.append(cap)
        return cap

    monkeypatch.setattr(S.FrameSource, "_open", fake_open)
    src = S.FrameSource("rtsp://camera/stream", stream_cfg={
        "reconnect_min_s": 0.01, "reconnect_max_s": 0.05})
    assert src.live
    src.start()
    got = []
    deadline = time.time() + 5
    while time.time() < deadline and len(got) < 20:
        f = src.read(timeout=0.5)
        if f is not None:
            got.append(f)
    src.stop()
    assert len(got) >= 20                   # frames keep coming after the drop
    assert src.reconnects >= 1
    assert len(opened) >= 4                 # two failed attempts in between


def test_low_delay_options():
    tcp = S.ffmpeg_capture_options("tcp", 5.0)
    assert "rtsp_transport;tcp" in tcp and "fflags;nobuffer" in tcp and "flags;low_delay" in tcp
    assert "buffer_size" not in tcp
    assert "rtsp_transport;udp" in S.ffmpeg_capture_options("udp")
    assert "buffer_size" in S.ffmpeg_capture_options("udp")


def test_password_is_hidden_in_logs():
    assert S._redact("rtsp://admin:secret@10.0.0.5:554/s1") == "rtsp://admin:***@10.0.0.5:554/s1"
    assert S.parse_source("0") == 0 and S.parse_source("rtsp://x") == "rtsp://x"
