"""Reading zone, virtual line, direction, stationary vehicles, rough speed.

All configured coordinates are fractions of the image (0-1), so the same
settings work for any stream resolution. A vehicle's position is the
bottom-centre of its box (where it touches the road).
"""

import collections
import math


def to_pixels(points, width, height):
    return [(float(x) * width, float(y) * height) for x, y in (points or [])]


def point_in_polygon(pt, poly):
    """Ray casting; poly = [(x, y), ...] in the same units as pt."""
    if not poly or len(poly) < 3:
        return True
    x, y = pt
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            xin = x1 + (y - y1) * (x2 - x1) / (y2 - y1)
            if x < xin:
                inside = not inside
    return inside


def side_of_line(pt, a, b):
    """+1 left of a->b, -1 right, 0 on the line (image coords, y down: 'left'
    is the left-hand side when walking from a to b)."""
    cross = (b[0] - a[0]) * (pt[1] - a[1]) - (b[1] - a[1]) * (pt[0] - a[0])
    # y points down in images, so a positive cross product is on the RIGHT.
    if cross > 0:
        return -1
    if cross < 0:
        return 1
    return 0


def bottom_center(box):
    x1, y1, x2, y2 = box[:4]
    return ((x1 + x2) / 2.0, float(y2))


class TrackMotion:
    """Positions of one vehicle over time."""

    def __init__(self, maxlen=600):
        self.samples = collections.deque(maxlen=maxlen)   # (t, x, y, box_h)
        self.first = None

    def add(self, t, box):
        x, y = bottom_center(box)
        h = max(float(box[3] - box[1]), 1.0)
        s = (t, x, y, h)
        if self.first is None:
            self.first = s
        self.samples.append(s)

    @property
    def last(self):
        return self.samples[-1] if self.samples else None

    def median_height(self):
        hs = sorted(s[3] for s in self.samples)
        return hs[len(hs) // 2] if hs else 1.0

    def travel(self):
        """Largest distance from the first position, in box heights."""
        if not self.samples or self.first is None:
            return 0.0
        _, x0, y0, _ = self.first
        d = max(math.hypot(x - x0, y - y0) for _t, x, y, _h in self.samples)
        return d / self.median_height()

    def is_stationary(self, now, seconds, move_frac):
        """True if the vehicle has been visible for at least `seconds` and
        moved less than move_frac x its height during that time."""
        if not self.samples or now - self.samples[0][0] < seconds:
            return False
        recent = [s for s in self.samples if now - s[0] <= seconds]
        if len(recent) < 2:
            return False
        xs = [s[1] for s in recent]
        ys = [s[2] for s in recent]
        spread = math.hypot(max(xs) - min(xs), max(ys) - min(ys))
        return spread < move_frac * self.median_height()

    def speed_px_s(self, window=1.0):
        """Recent speed of the bottom-centre in pixels per second."""
        if len(self.samples) < 2:
            return 0.0
        t1, x1, y1, _ = self.samples[-1]
        old = self.samples[0]
        for s in self.samples:
            if t1 - s[0] <= window:
                old = s
                break
        dt = t1 - old[0]
        if dt <= 0:
            return 0.0
        return math.hypot(x1 - old[1], y1 - old[2]) / dt

    def displacement(self):
        if not self.samples or self.first is None:
            return 0.0, 0.0
        return self.samples[-1][1] - self.first[1], self.samples[-1][2] - self.first[2]


def direction(motion, camera, width, height):
    """'entry', 'exit' or '' (unknown) for one vehicle."""
    fixed = str(camera.get("direction") or "auto").lower()
    if fixed in ("entry", "exit"):
        return fixed
    if not motion.samples:
        return ""

    line = to_pixels(camera.get("line"), width, height)
    if len(line) == 2:
        a, b = line
        first = side_of_line(motion.first[1:3], a, b)
        last = side_of_line(motion.samples[-1][1:3], a, b)
        if first and last and first != last:
            came_from = "left" if first > 0 else "right"
            return "entry" if came_from == str(camera.get("entry_side", "left")).lower() else "exit"
        return ""   # did not cross the line (yet)

    dx, dy = motion.displacement()
    if math.hypot(dx, dy) < 0.3 * motion.median_height():
        return ""
    entry = str(camera.get("motion_entry") or "down").lower()
    axis_vertical = entry in ("down", "up")
    along = dy if axis_vertical else dx
    across = dx if axis_vertical else dy
    if abs(along) < abs(across) * 0.5:
        return ""
    positive = along > 0          # moving down / right
    entry_positive = entry in ("down", "right")
    return "entry" if positive == entry_positive else "exit"


def speed_kmh(px_per_s, meters_per_pixel):
    if not meters_per_pixel or meters_per_pixel <= 0:
        return None
    return px_per_s * float(meters_per_pixel) * 3.6
