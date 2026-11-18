"""One camera: frames in, vehicle events out.

Per processed frame:
  1. vehicle detection + ByteTrack -> every vehicle keeps a stable id
  2. plate detection inside the boxes of the vehicles that still need a
     plate (in the reading zone, not parked, plate not settled yet), all
     crops in one batch
  3. every plate crop is scored (size, sharpness, tilt); only good crops,
     and only ones at least about as good as the best already read on that
     vehicle, go to OCR (one batched call)
  4. readings are voted on per vehicle (voting.py)
  5. as soon as the vote is confident the vehicle is logged (provisional);
     OCR on it stops once the vote is settled; when the vehicle has not
     been seen for track.lost_seconds (or left the zone) the event is
     finalised with the full vote

A tracker id that vanishes and reappears as a new id at the same place
within track.stitch_seconds is joined back to the same vehicle (ID switch),
so one vehicle gives one event.

Times: for live cameras the wall clock; for video files the video position
(so a slow machine replaying a file still sees the true gaps between
vehicles). Latency stages use the real clock.
"""

import json
import logging
import os
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field

import cv2

import lpr

from . import geometry, quality
from .voting import PlateVote, VoteResult, hamming

log = logging.getLogger("anpr.pipeline")


class TrackState:
    def __init__(self, tid, now, box, vote, pos_s):
        self.tid = tid
        self.ids = [tid]
        self.key = uuid.uuid4().hex
        self.first_seen = now
        self.last_seen = now
        self.first_pos = pos_s
        self.last_pos = pos_s
        self.box = box
        self.conf = 0.0
        self.type_votes = defaultdict(float)
        self.motion = geometry.TrackMotion()
        self.vote = vote
        self.result = VoteResult()
        self.max_h = 0.0
        self.in_zone = False
        self.was_in_zone = False
        self.stationary = False
        self.plate_box = None
        self.plate_seen = 0
        self.ocr_calls = 0
        self.best_read_score = 0.0
        self.best_by_text = {}        # plate text -> (score, crop, snapshot)
        self.best_any = None          # (score, crop, snapshot)
        self.best_vehicle = None      # (box area, snapshot) - vehicle at its biggest
        self.latest = ("", 0.0)       # last OCR text (raw if invalid), conf
        self.junk = 0
        self.ocr_done = False
        self.status = ""              # "" / provisional / final / unread (its event row)
        self.logged_plate = ""
        self.finalized = False
        self.exited = False           # left the reading zone: never reopened
        self.plate_at = None          # pipeline time the plate box was last found
        self.t_first_read = None      # perf_counter
        self.t_confident_read = None
        self.first_read_at = None     # pipeline clock
        self.confident_read_at = None
        self.lost_at = None

    @property
    def vehicle_type(self):
        return lpr.decide_vehicle_type(dict(self.type_votes)) if self.type_votes else "UNKNOWN"


@dataclass
class FrameResult:
    index: int
    shape: tuple
    vehicles: list = field(default_factory=list)   # (box, tid, vtype, conf, plate, state)
    plates: list = field(default_factory=list)     # (box, label, state)
    zone: list = field(default_factory=list)
    line: list = field(default_factory=list)
    last_event: dict = None


def _iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def _contains(box, pt):
    return box[0] <= pt[0] <= box[2] and box[1] <= pt[1] <= box[3]


class GatePipeline:
    def __init__(self, cfg, *, vehicles, plates, ocr, store, stats, known_plates=None,
                 output_dir=None, video=False):
        self.cfg = cfg
        self.camera = cfg["camera"]
        self.vehicles = vehicles
        self.plates = plates
        self.ocr = ocr
        self.store = store
        self.stats = stats
        self.known = known_plates or set()
        self.video = video
        self.tracks = {}              # tracker id -> TrackState (active, incl. briefly unseen)
        self.lost = []                # recently finalised TrackStates (for stitching)
        self.ignored = {}             # tracker id -> time: vehicles that left the zone
        self.by_id = {}               # every tracker id -> its vehicle's TrackState
        self._wh = (1, 1)
        self.last_event = None
        self.events_logged = 0
        self.frames = 0
        self._t0_wall = None
        self.output_dir = output_dir or cfg["output"]["dir"]
        self._reads_file = None
        self._tracks_file = None
        if cfg["output"]["debug_reads"]:
            self._reads_file = open(os.path.join(self.output_dir, "reads.jsonl"), "a", encoding="utf-8")
        if cfg["output"]["debug_tracks"]:
            os.makedirs(os.path.join(self.output_dir, "debug_tracks"), exist_ok=True)
            self._tracks_file = open(os.path.join(self.output_dir, "tracks.jsonl"), "a", encoding="utf-8")

    # -- clock --------------------------------------------------------------

    def clock(self, frame):
        if self.video and frame.pos_s >= 0:
            if self._t0_wall is None:
                self._t0_wall = frame.wall_time - frame.pos_s
            return self._t0_wall + frame.pos_s
        return frame.wall_time

    # -- main entry ---------------------------------------------------------

    def process(self, frame):
        t_start = time.perf_counter()
        self.frames += 1
        self.stats.add("decode", frame.decode_s)
        self.stats.add("capture", t_start - frame.t_arrival)
        img = frame.image
        H, W = img.shape[:2]
        self._wh = (W, H)
        now = self.clock(frame)
        cam = self.camera
        zone = geometry.to_pixels(cam["zone"], W, H)

        # 1. vehicles --------------------------------------------------------
        t0 = time.perf_counter()
        dets = self.vehicles.track(img)
        t1 = time.perf_counter()
        self.stats.add("vehicle", t1 - t0)

        vcfg = self.cfg["vehicle"]
        seen = {}
        current = {d[0] for d in dets}
        for tid, box, vtype, conf in dets:
            if box[3] - box[1] < vcfg["min_box_height"]:
                continue
            if tid in self.ignored:
                self.ignored[tid] = now
                continue
            tr = self.tracks.get(tid)
            if tr is None:
                old = self.by_id.get(tid)
                if old is not None and not old.finalized and old.tid not in current:
                    # A tracker id that had been joined to a newer id came
                    # back (and the newer one is gone): same vehicle.
                    self.tracks.pop(old.tid, None)
                    old.tid = tid
                    self.tracks[tid] = tr = old
                else:
                    tr = self._start_track(tid, box, now, frame.pos_s, current)
            tr.last_seen = now
            tr.last_pos = frame.pos_s
            tr.lost_at = None
            tr.box = box
            tr.conf = conf
            tr.type_votes[vtype] += conf
            tr.motion.add(now, box)
            tr.max_h = max(tr.max_h, box[3] - box[1])
            # Photo of the vehicle at its biggest, for events whose plate was
            # never found (unread vehicles still get a picture).
            area = (box[2] - box[0]) * (box[3] - box[1])
            if tr.best_vehicle is None or area > 1.15 * tr.best_vehicle[0]:
                tr.best_vehicle = (area, self._snapshot(img, box, None))
            tr.in_zone = geometry.point_in_polygon(geometry.bottom_center(box), zone)
            tr.was_in_zone = tr.was_in_zone or tr.in_zone
            tcfg = self.cfg["track"]
            tr.stationary = tr.motion.is_stationary(now, tcfg["stationary_seconds"],
                                                    tcfg["stationary_move"])
            seen[tid] = tr

        # Left the reading zone after being in it: the visit is over.
        if zone:
            for tid, tr in list(seen.items()):
                if tr.was_in_zone and not tr.in_zone and not tr.finalized:
                    tr.exited = True
                    self._finalize(tr, now, "left zone")
                    self.ignored[tid] = now
                    del seen[tid]
            self.ignored = {k: t for k, t in self.ignored.items() if now - t < 30.0}

        # 2. plates ----------------------------------------------------------
        jobs = self._find_plates(img, seen, now)
        t2 = time.perf_counter()
        self.stats.add("plate", t2 - t1)

        # 3. OCR ---------------------------------------------------------------
        touched = set()
        if jobs:
            results = self.ocr.read([j[1] for j in jobs])
            t3 = time.perf_counter()
            self.stats.add("ocr", t3 - t2)
            self.stats.count("ocr_crops", len(jobs))
            for (tr, crop, q, pbox, vbox), res in zip(jobs, results):
                self._add_reading(tr, crop, q, pbox, vbox, img, res, now, frame)
                touched.add(tr)
        else:
            t3 = time.perf_counter()

        # 4. vote + events ----------------------------------------------------
        for tr in touched:
            tr.result = tr.vote.result()
            self._maybe_log(tr, now)
        # A settled vote may still be waiting for the vehicle to move
        # (parked check) - re-check every frame, OCR may have stopped.
        for tr in seen.values():
            if tr not in touched and tr.result.confident and not tr.status:
                self._maybe_log(tr, now)
        self._finalize_lost(now)
        t4 = time.perf_counter()
        self.stats.add("vote", t4 - t3)
        self.stats.add("process", t4 - t0)
        self.stats.add("e2e", (t4 - frame.t_arrival) + frame.decode_s)

        return self._frame_result(frame, seen, W, H)

    def tick(self, now=None):
        """Finalise lost tracks while no frames arrive (stream down)."""
        self._finalize_lost(now if now is not None else time.time())

    def close(self):
        """End of stream / shutdown: finalise every open vehicle."""
        now = max([tr.last_seen for tr in self.tracks.values()] + [0.0]) + 1e-3
        for tr in list(self.tracks.values()):
            self._finalize(tr, now, "stream end")
        self.tracks.clear()
        for f in (self._reads_file, self._tracks_file):
            if f:
                f.close()

    # -- tracks -------------------------------------------------------------

    def _start_track(self, tid, box, now, pos_s, current):
        """New tracker id. If a vehicle vanished at this spot moments ago,
        it is the same vehicle under a new id (ByteTrack ID switch).
        current = tracker ids present in this frame (never stitched to)."""
        tcfg = self.cfg["track"]
        area = (box[2] - box[0]) * (box[3] - box[1])
        best = None
        pool = [t for t in self.tracks.values() if t.tid not in current and t.last_seen < now]
        pool += [t for t in self.lost if t.tid not in current and not t.exited]
        for old in pool:
            if now - old.last_seen > tcfg["stitch_seconds"]:
                continue
            oarea = (old.box[2] - old.box[0]) * (old.box[3] - old.box[1])
            if not 0.5 <= area / max(oarea, 1.0) <= 2.0:
                continue
            iou = _iou(box, old.box)
            if iou >= tcfg["stitch_iou"] and (best is None or iou > best[0]):
                best = (iou, old)

        if best is not None:
            tr = best[1]
            if tr in self.lost:
                self.lost.remove(tr)
                tr.finalized = False
            else:
                self.tracks.pop(tr.tid, None)
            log.debug("[%s] id %s continues vehicle %s (IoU %.2f)", self.camera["name"],
                      tid, tr.ids[0], best[0])
            self.stats.count("id_switches_joined")
            tr.tid = tid
            tr.ids.append(tid)
            self.tracks[tid] = tr
            self.by_id[tid] = tr
            return tr

        tr = TrackState(tid, now, box, PlateVote(self.cfg["vote"], self.known), pos_s)
        self.tracks[tid] = tr
        self.by_id[tid] = tr
        return tr

    def _wants_plate(self, tr, now):
        if tr.ocr_done or tr.finalized or tr.stationary or not tr.in_zone:
            return False
        if tr.vehicle_type in self.cfg["vehicle"]["no_plate_types"]:
            return False
        return True

    # -- plates ---------------------------------------------------------------

    def _find_plates(self, img, seen, now):
        pcfg = self.cfg["plate"]
        H, W = img.shape[:2]
        cands = [tr for tr in seen.values() if self._wants_plate(tr, now)]
        # Unsettled vehicles first, then the closest (biggest).
        cands.sort(key=lambda t: (t.result.confident,
                                  -(t.box[2] - t.box[0]) * (t.box[3] - t.box[1])))
        cands = cands[:pcfg["max_vehicles_per_frame"]]
        if not cands:
            return []

        crops, origins = [], []
        for tr in cands:
            x1, y1, x2, y2 = tr.box
            px, py = pcfg["vehicle_pad"] * (x2 - x1), pcfg["vehicle_pad"] * (y2 - y1)
            cx1, cy1 = max(0, int(x1 - px)), max(0, int(y1 - py))
            cx2, cy2 = min(W, int(x2 + px)), min(H, int(y2 + py))
            if cx2 - cx1 < 16 or cy2 - cy1 < 16:
                continue
            crops.append(img[cy1:cy2, cx1:cx2])
            origins.append((tr, cx1, cy1))

        found = []   # (owner, box, conf)
        active = list(seen.values())
        for (tr, ox, oy), dets in zip(origins, self.plates.detect(crops)):
            for x1, y1, x2, y2, conf in dets:
                box = (x1 + ox, y1 + oy, x2 + ox, y2 + oy)
                bw, bh = box[2] - box[0], box[3] - box[1]
                if bh <= 0 or not pcfg["min_aspect"] <= bw / bh <= pcfg["max_aspect"]:
                    continue
                c = ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)
                # The plate belongs to the SMALLEST vehicle around it (a bike
                # in front of a bus is the bike's plate).
                owners = [t for t in active if _contains(t.box, c)]
                owner = min(owners, key=lambda t: (t.box[2] - t.box[0]) * (t.box[3] - t.box[1])) \
                    if owners else tr
                if owner.vehicle_type in pcfg["large_types"]:
                    rel_y = (c[1] - owner.box[1]) / max(owner.box[3] - owner.box[1], 1.0)
                    if rel_y < pcfg["min_rel_y"]:
                        continue
                found.append((owner, box, conf))

        # Same plate found in two overlapping vehicle crops: keep one.
        found.sort(key=lambda f: -f[2])
        kept = []
        for f in found:
            if all(_iou(f[1], k[1]) < 0.5 for k in kept):
                kept.append(f)

        per_owner = defaultdict(list)
        for owner, box, conf in kept:
            if len(per_owner[owner.tid]) < pcfg["max_plates_per_vehicle"]:
                per_owner[owner.tid].append((owner, box, conf))

        qcfg = self.cfg["quality"]
        ocfg = self.cfg["ocr"]
        jobs = []
        for items in per_owner.values():
            for owner, box, conf in items:
                if not self._wants_plate(owner, now):
                    continue
                crop = self._plate_crop(img, box)
                if crop is None:
                    continue
                if pcfg["reject_dark_banners"] and lpr.plate_is_dark_banner(crop):
                    continue
                q = quality.evaluate(quality.measure(crop, conf, ocfg["two_row_max_aspect"]), qcfg)
                owner.plate_box = box
                owner.plate_at = now
                owner.plate_seen += 1
                if owner.best_any is None or q.score > owner.best_any[0]:
                    # (keep a small snapshot, never a reference to the frame)
                    owner.best_any = (q.score, crop, self._snapshot(img, owner.box, box))
                if not q.passes:
                    self.stats.count("crops_rejected")
                    if qcfg["calibrate"]:
                        jobs.append((owner, crop, q, box, owner.box))   # logged, not voted
                    continue
                if owner.ocr_calls >= ocfg["max_reads_per_track"]:
                    continue
                if len(owner.vote) and q.score < qcfg["reread_ratio"] * owner.best_read_score:
                    self.stats.count("crops_not_better")
                    continue
                jobs.append((owner, crop, q, box, owner.box))
        return jobs

    @staticmethod
    def _plate_crop(img, box, pad_x=0.04, pad_y=0.10):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = box
        px, py = pad_x * (x2 - x1), pad_y * (y2 - y1)
        x1, y1 = max(0, int(x1 - px)), max(0, int(y1 - py))
        x2, y2 = min(W, int(round(x2 + px))), min(H, int(round(y2 + py)))
        if x2 - x1 < 8 or y2 - y1 < 6:
            return None
        return img[y1:y2, x1:x2].copy()

    # -- readings / events ---------------------------------------------------------

    def _add_reading(self, tr, crop, q, pbox, vbox, img, res, now, frame):
        ocfg = self.cfg["ocr"]
        text, conf = res["text"], res["conf"]
        valid = bool(text) and conf >= ocfg["min_conf"]
        if self._reads_file:
            self._reads_file.write(json.dumps(dict(
                cam=self.camera["name"], track=tr.ids[0], tid=tr.tid, pos=round(frame.pos_s, 2),
                t=round(now, 3), text=text, raw=res["raw"], conf=round(conf, 1),
                kind=res["kind"], valid=valid, passed=q.passes, reason=q.reason,
                q=round(q.score, 3), w=q.width, h=q.height, sharp=round(q.sharpness, 3),
                sharp_raw=round(q.sharpness_raw, 1),
                angle=round(q.angle, 1), two_row=q.two_row, det=round(q.det_conf, 2))) + "\n")
        if not q.passes:
            return          # calibration read: logged only
        tr.ocr_calls += 1
        if res["junk"]:
            tr.junk += 1
        tr.latest = (text or res["raw"], conf)
        if not valid:
            return
        tr.best_read_score = max(tr.best_read_score, q.score)
        tr.vote.add(text, conf, q.score, now)
        if tr.t_first_read is None:
            tr.t_first_read = time.perf_counter()
            tr.first_read_at = now
        if conf >= ocfg["confident_read_conf"] and tr.t_confident_read is None:
            tr.t_confident_read = time.perf_counter()
            tr.confident_read_at = now
        prev = tr.best_by_text.get(text)
        if prev is None or q.score > prev[0]:
            tr.best_by_text[text] = (q.score, crop, self._snapshot(img, vbox, pbox))
            if len(tr.best_by_text) > 12:
                worst = min(tr.best_by_text, key=lambda k: tr.best_by_text[k][0])
                tr.best_by_text.pop(worst)

    def _snapshot(self, img, vbox, pbox):
        H, W = img.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in vbox]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        snap = img[y1:y2, x1:x2].copy()
        if snap.size == 0:
            return None
        if pbox is not None:
            px1, py1, px2, py2 = [int(v) for v in pbox]
            cv2.rectangle(snap, (px1 - x1, py1 - y1), (px2 - x1, py2 - y1), (0, 255, 0), 3)
        maxw = self.cfg["output"]["snapshot_max_width"]
        if snap.shape[1] > maxw:
            s = maxw / float(snap.shape[1])
            snap = cv2.resize(snap, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        return snap

    def _can_log(self, tr):
        return tr.motion.travel() >= self.cfg["track"]["min_travel"]

    def _maybe_log(self, tr, now):
        res = tr.result
        if not res.confident:
            return
        if res.support >= self.cfg["vote"]["stop_after_support"]:
            tr.ocr_done = True
        if not self._can_log(tr):
            return
        if tr.status in ("", "unread"):
            # (an "unread" row is upgraded: its vehicle came back readable)
            rec, images = self._record(tr, res, now)
            if tr.status == "unread":
                self.store.final(tr.key, rec, images)
            else:
                self.store.provisional(tr.key, rec, images)
            tr.status = "provisional"
            tr.logged_plate = res.plate
            self._announce(tr, res, "provisional")
        elif res.plate != tr.logged_plate:
            rec, images = self._record(tr, res, now)
            rec["provisional_plate"] = res.plate
            self.store.update(tr.key, rec, images)
            tr.logged_plate = res.plate

    def _record(self, tr, res, now):
        W, H = self._wh
        crop = snap = None
        score = 0.0
        # Proof: the best crop whose reading agrees with the plate.
        agree = [v for k, v in tr.best_by_text.items() if res.plate and hamming(k, res.plate) <= 1]
        if agree:
            score, crop, snap = max(agree, key=lambda v: v[0])
        elif tr.best_any is not None:
            score, crop, snap = tr.best_any
        if snap is None and tr.best_vehicle is not None:
            snap = tr.best_vehicle[1]
        speed = tr.motion.speed_px_s()
        rec = dict(
            track_id=int(tr.ids[0]),
            plate=res.plate or "",
            confidence=round(res.confidence, 1),
            support=res.support,
            reads=res.n,
            vehicle_type=tr.vehicle_type,
            plate_type=lpr.plate_type(res.plate, _unpad(crop), snap)
            if crop is not None and res.plate else "",
            direction=geometry.direction(tr.motion, self.camera, W, H),
            speed_px_s=round(speed, 1),
            speed_kmh=_round(geometry.speed_kmh(speed, self.camera["meters_per_pixel"])),
            first_seen=tr.first_seen,
            last_seen=tr.last_seen,
            first_read_at=tr.first_read_at,
            confident_read_at=tr.confident_read_at,
            video_time=_video_time(tr.first_pos) if self.video else "",
            _t_first_read=tr.t_first_read,
            _t_confident_read=tr.t_confident_read,
        )
        return rec, dict(crop=crop, snapshot=snap, quality=score)

    def _announce(self, tr, res, kind):
        self.events_logged += 1 if kind == "provisional" else 0
        self.last_event = dict(plate=res.plate, vehicle=tr.vehicle_type, kind=kind,
                               conf=res.confidence, track=tr.ids[0],
                               direction=geometry.direction(tr.motion, self.camera, *self._wh))
        log.info("[%s] %s %-11s %-8s conf %3.0f support %d/%d id %s%s",
                 self.camera["name"], kind.upper(), res.plate, tr.vehicle_type, res.confidence,
                 res.support, res.n, tr.ids[0],
                 f" video {_video_time(tr.first_pos)}" if self.video else "")

    def _finalize_lost(self, now):
        lost_s = self.cfg["track"]["lost_seconds"]
        max_s = self.cfg["track"]["max_track_seconds"]
        for tr in list(self.tracks.values()):
            if now - tr.last_seen >= lost_s:
                self._finalize(tr, now, "lost")
            elif now - tr.first_seen > max_s:
                self._finalize(tr, now, "too long")
        keep = self.cfg["track"]["stitch_seconds"]
        self.lost = [t for t in self.lost if now - t.last_seen <= keep]
        if len(self.by_id) > 500:
            live = set(map(id, self.tracks.values())) | set(map(id, self.lost))
            self.by_id = {k: t for k, t in self.by_id.items() if id(t) in live}

    def _finalize(self, tr, now, reason):
        self.tracks.pop(tr.tid, None)
        if tr.finalized:
            return
        tr.finalized = True
        self.lost.append(tr)
        res = tr.vote.result(final=True)
        tr.result = res
        ecfg = self.cfg["events"]

        if tr.status in ("provisional", "final"):
            # Logged already: write the final vote (more readings than the
            # provisional one had).
            rec, images = self._record(tr, res, now)
            self.store.final(tr.key, rec, images)
            tr.status = "final"
        elif res.confident and self._can_log(tr):
            rec, images = self._record(tr, res, now)
            self.store.final(tr.key, rec, images)   # also upgrades an "unread" row
            tr.status = "final"
            tr.logged_plate = res.plate
            self._announce(tr, res, "final")
        elif tr.status == "unread":
            rec, images = self._record(tr, res, now)
            self.store.update(tr.key, rec, images)
        elif (ecfg["log_unread"] and self._can_log(tr) and tr.was_in_zone
              and tr.vehicle_type not in self.cfg["vehicle"]["no_plate_types"]
              and tr.last_seen - tr.first_seen >= ecfg["unread_min_seconds"]
              and tr.max_h >= ecfg["unread_min_box_height"]):
            rec, images = self._record(tr, res, now)
            self.store.unread(tr.key, rec, images)
            tr.status = "unread"
            log.info("[%s] UNREAD     %-11s %-8s id %s (%d reads)%s", self.camera["name"],
                     res.plate or "-", tr.vehicle_type, tr.ids[0], res.n,
                     f" video {_video_time(tr.first_pos)}" if self.video else "")

        if self._tracks_file:
            self._debug_track(tr, res, tr.status, reason)

    def _debug_track(self, tr, res, status, reason):
        name = ""
        best = None
        if tr.best_by_text:
            best = max(tr.best_by_text.values(), key=lambda v: v[0])
        elif tr.best_any is not None:
            best = tr.best_any
        if best is not None and best[1] is not None:
            name = f"{tr.ids[0]}_{_video_time(tr.first_pos).replace(':', '')}_{res.plate or 'none'}.jpg"
            cv2.imwrite(os.path.join(self.output_dir, "debug_tracks", name), best[1])
        self._tracks_file.write(json.dumps(dict(
            track=tr.ids[0], ids=tr.ids, first=round(tr.first_pos, 2), last=round(tr.last_pos, 2),
            vehicle=tr.vehicle_type, max_h=round(tr.max_h), travel=round(tr.motion.travel(), 2),
            plate_seen=tr.plate_seen, ocr_calls=tr.ocr_calls, reads=res.n, plate=res.plate,
            conf=round(res.confidence, 1), support=res.support, confident=res.confident,
            status=status, reason=reason, junk=tr.junk, crop=name,
            texts=sorted({r.text for r in tr.vote.readings}))) + "\n")

    # -- display data ----------------------------------------------------------

    def _frame_result(self, frame, seen, W, H):
        out = FrameResult(index=frame.index, shape=frame.image.shape,
                          zone=geometry.to_pixels(self.camera["zone"], W, H),
                          line=geometry.to_pixels(self.camera["line"], W, H),
                          last_event=self.last_event)
        now = self.clock(frame)
        for tr in seen.values():
            res = tr.result
            plate = res.plate if res.confident else ""
            state = "done" if tr.status else ("parked" if tr.stationary else "active")
            out.vehicles.append((tr.box, tr.ids[0], tr.vehicle_type, tr.conf, plate, state))
            if tr.plate_box is not None and tr.plate_at == now:
                if plate:
                    out.plates.append((tr.plate_box, plate, "confirmed"))
                elif tr.latest[0]:
                    out.plates.append((tr.plate_box, f"Reading: {tr.latest[0]}", "reading"))
                else:
                    out.plates.append((tr.plate_box, "Reading...", "searching"))
        return out


def _unpad(crop, pad_x=0.04, pad_y=0.10):
    """The plate box without the margin _plate_crop added (for the plate
    colour: the margin shows the car body, e.g. red paint around a white
    plate)."""
    h, w = crop.shape[:2]
    dx = int(round(w * pad_x / (1 + 2 * pad_x)))
    dy = int(round(h * pad_y / (1 + 2 * pad_y)))
    inner = crop[dy:h - dy, dx:w - dx]
    return inner if inner.size else crop


def _video_time(pos_s):
    if pos_s is None or pos_s < 0:
        return ""
    s = int(pos_s)
    return f"{s // 60:02d}:{s % 60:02d}"


def _round(v, n=1):
    return None if v is None else round(v, n)
