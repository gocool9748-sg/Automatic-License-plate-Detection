"""Character-level voting over the plate readings of ONE vehicle.

Every reading is already a valid Indian plate (normalize_plate in lpr.py has
fixed look-alike characters by position: a letter position never holds a
digit and vice versa). Readings are grouped by layout (LLDDLLDDDD,
LLDDLDDDD, DDLLDDDDLL for BH, ...); the layout with the most weight wins,
then each character position is voted on, every reading weighted by

    weight = (OCR confidence / 100)^2 * (0.25 + crop quality score)

so a sharp, confident reading counts several times more than a blurred,
unsure one, and no single frame decides the plate.

The result is "confident" when enough readings support it (within one
character), every position has a clear winner, and the supporting readings
are confident on average. A slightly weaker vote is accepted when the
vehicle has left (final=True).
"""

from collections import defaultdict
from dataclasses import dataclass, field

import lpr


@dataclass
class Reading:
    text: str
    conf: float
    quality: float
    t: float = 0.0


@dataclass
class VoteResult:
    plate: str = ""
    confidence: float = 0.0      # 0-100: mean conf of supporters x weakest position share
    support: int = 0             # readings within 1 character of the plate
    exact: int = 0               # readings equal to the plate
    agreement: float = 0.0       # weakest position's winning share (0-1)
    mean_conf: float = 0.0
    n: int = 0
    confident: bool = False
    per_position: list = field(default_factory=list)


def layout_of(text):
    return "".join("L" if c.isalpha() else "D" for c in text)


def hamming(a, b):
    if len(a) != len(b):
        return 99
    return sum(x != y for x, y in zip(a, b))


def reading_weight(conf, quality):
    c = min(max(float(conf), 0.0), 100.0) / 100.0
    return c * c * (0.25 + min(max(float(quality), 0.0), 1.0))


class PlateVote:
    def __init__(self, vote_cfg, known_plates=None, max_readings=60):
        self.cfg = vote_cfg
        self.known = known_plates or set()
        self.readings = []
        self.max_readings = max_readings

    def add(self, text, conf, quality, t=0.0):
        if not text:
            return
        self.readings.append(Reading(text, float(conf), float(quality), t))
        if len(self.readings) > self.max_readings:
            # Drop the weakest reading, not the oldest: early far-away reads
            # are usually the weak ones anyway.
            weakest = min(range(len(self.readings)),
                          key=lambda i: reading_weight(self.readings[i].conf, self.readings[i].quality))
            self.readings.pop(weakest)

    def merge(self, other):
        for r in other.readings:
            self.add(r.text, r.conf, r.quality, r.t)

    def __len__(self):
        return len(self.readings)

    def result(self, final=False):
        res = VoteResult(n=len(self.readings))
        if not self.readings:
            return res

        # 1. Layout with the most weight.
        by_layout = defaultdict(list)
        for r in self.readings:
            by_layout[layout_of(r.text)].append(r)
        layout = max(by_layout, key=lambda k: sum(reading_weight(r.conf, r.quality)
                                                   for r in by_layout[k]))
        group = by_layout[layout]

        # 2. Vote every position. The state code (first two letters) is
        # voted as ONE unit among real state codes: per-letter voting can
        # build a code nobody read (TN + MH -> TH). A mild prior for the
        # home state breaks ties caused by a covered / dirty first letter.
        chars, shares = [], []
        start = 0
        if layout.startswith("LL"):
            home = getattr(lpr, "HOME_STATE", "") or ""
            prior = float(self.cfg.get("home_state_weight", 1.0))
            states = defaultdict(float)
            for r in group:
                code = r.text[:2]
                if code in lpr.VALID_STATE_CODES:
                    states[code] += reading_weight(r.conf, r.quality) * (prior if code == home else 1.0)
            if states:
                total = sum(states.values())
                code = max(states, key=states.get)
                chars.extend(code)
                shares.extend([states[code] / total] * 2)
                start = 2
        for pos in range(start, len(layout)):
            votes = defaultdict(float)
            for r in group:
                votes[r.text[pos]] += reading_weight(r.conf, r.quality)
            total = sum(votes.values())
            best = max(votes, key=votes.get)
            chars.append(best)
            shares.append(votes[best] / total if total > 0 else 0.0)
        plate = "".join(chars)

        if not lpr.is_valid_plate(plate):
            # Mixed votes produced an impossible plate (e.g. bad state code):
            # use the strongest real reading instead.
            weights = defaultdict(float)
            for r in group:
                weights[r.text] += reading_weight(r.conf, r.quality)
            plate = max(weights, key=weights.get)
            shares = [sum(reading_weight(r.conf, r.quality) for r in group if r.text[i] == plate[i])
                      / max(sum(reading_weight(r.conf, r.quality) for r in group), 1e-9)
                      for i in range(len(plate))]

        plate = self._snap_known(plate)

        supporters = [r for r in self.readings if hamming(r.text, plate) <= 1]
        res.plate = plate
        res.per_position = shares
        res.agreement = min(shares) if shares else 0.0
        res.support = len(supporters)
        res.exact = sum(1 for r in self.readings if r.text == plate)
        res.mean_conf = (sum(r.conf for r in supporters) / len(supporters)) if supporters else 0.0
        res.confidence = res.mean_conf * res.agreement

        need = self.cfg["final_min_support"] if final else self.cfg["min_support"]
        res.confident = (
            res.exact >= 1
            and res.support >= need
            and res.agreement >= self.cfg["min_agreement"]
            and res.mean_conf >= self.cfg["min_mean_conf"]
        )
        return res

    def _snap_known(self, plate):
        """A plate one or two characters from exactly one known plate (e.g.
        the college fleet in config/known_plates.txt) is snapped to it when
        that known plate explains the readings clearly better."""
        if not self.known or plate in self.known:
            return plate
        scored = []
        for k in self.known:
            if len(k) != len(plate) or hamming(k, plate) > 2:
                continue
            total = wsum = 0.0
            for r in self.readings:
                w = reading_weight(r.conf, r.quality)
                total += w * min(hamming(k, r.text), 4)
                wsum += w
            if wsum > 0:
                scored.append((total / wsum, k))
        if not scored:
            return plate
        scored.sort()
        if scored[0][0] > 1.5 or (len(scored) > 1 and scored[1][0] - scored[0][0] < 0.3):
            return plate
        return scored[0][1]
