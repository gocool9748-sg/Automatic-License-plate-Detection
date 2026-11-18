"""On-screen view, same look as the lpr.py display: blue vehicle boxes with
their type, green plate box + plate once the vote is confident, yellow
"Reading: ..." while it is still being read, a status bar and the LAST
logged vehicle. Boxes without any reading are hidden unless show_debug.

The newest camera frame is shown with the newest results drawn on it, so
the video stays smooth even when detection runs slower than the camera.
"""

import cv2

import lpr

BLUE = (255, 140, 0)
GREEN = (0, 255, 0)
YELLOW = (0, 220, 255)
GRAY = (160, 160, 160)


def _label(frame, x, y, text, color, z):
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.62 * z
    th_ = max(2, int(2 * z))
    (tw, th), _ = cv2.getTextSize(text, font, scale, th_)
    top = max(0, y - th - 10)
    cv2.rectangle(frame, (x, top), (x + tw + 8, y), color, -1)
    cv2.putText(frame, text, (x + 4, y - 5), font, scale, (0, 0, 0), th_, cv2.LINE_AA)


def draw_result(frame, result, show_debug=False):
    """Draw a pipeline FrameResult onto frame (in place)."""
    if result is None or frame.shape != result.shape:
        return frame
    z = lpr.text_zoom(frame)
    t = max(2, int(2 * z))

    if result.zone:
        pts = [(int(x), int(y)) for x, y in result.zone]
        for a, b in zip(pts, pts[1:] + pts[:1]):
            cv2.line(frame, a, b, (255, 255, 0), max(1, t // 2), cv2.LINE_AA)
    if len(result.line) == 2:
        (x1, y1), (x2, y2) = result.line
        cv2.line(frame, (int(x1), int(y1)), (int(x2), int(y2)), (255, 0, 255), t, cv2.LINE_AA)

    for box, tid, vtype, conf, plate, state in result.vehicles:
        if not show_debug and conf < lpr.VEHICLE_DRAW_MIN_CONF and not plate:
            continue
        x1, y1, x2, y2 = map(int, box)
        color = GRAY if state == "parked" else BLUE
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, t)
        _label(frame, x1, y1, f"{vtype} #{tid}" + (" parked" if state == "parked" else ""), color, z)

    for box, label, state in result.plates:
        if state == "searching" and not show_debug:
            continue
        x1, y1, x2, y2 = map(int, box)
        color = GREEN if state == "confirmed" else YELLOW
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, t)
        _label(frame, x1, max(y1, 30), label, color, z)
    return frame


def draw_status(frame, camera, fps, det_fps, e2e_ms, last_event):
    cv2.rectangle(frame, (0, 0), (700, 45), (0, 0, 0), -1)
    cv2.putText(frame, f"ANPR {camera} | FPS {fps:.0f} | Detect {det_fps:.1f} | e2e {e2e_ms:.0f} ms",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
    if last_event:
        text = f"LAST: {last_event['vehicle']} | {last_event['plate']}"
        if last_event.get("direction"):
            text += f" | {last_event['direction'].upper()}"
        cv2.rectangle(frame, (0, 50), (520, 90), (0, 0, 0), -1)
        cv2.putText(frame, text, (10, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.62, GREEN, 2, cv2.LINE_AA)
    return frame


class Window:
    def __init__(self, title, max_size="auto"):
        self.title = title
        if max_size == "auto":
            self.limit = lpr.display_size_limit()
        else:
            self.limit = tuple(max_size) if max_size else None
        self.fps = 0.0
        self._last = None

    def show(self, frame):
        import time
        now = time.perf_counter()
        if self._last is not None and now > self._last:
            self.fps = 0.9 * self.fps + 0.1 / (now - self._last)
        self._last = now
        cv2.imshow(self.title, frame)
        return cv2.waitKey(1) & 0xFF

    def fit(self, frame):
        return lpr.fit_for_display(frame, self.limit)

    def close(self):
        try:
            cv2.destroyWindow(self.title)
        except cv2.error:
            pass
