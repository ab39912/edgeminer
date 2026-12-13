"""
Multi-object tracking in the global ground plane, and the track-gap signal.

Tracker: constant-velocity Kalman filter per object, Hungarian assignment with
a Mahalanobis gate, matching only within a class group (so a car that YOLO
calls a truck for one frame keeps its track). A nearest-neighbour baseline
(no motion model, fixed distance gate) is included so the Kalman tracker is
compared against something, not reported alone.

Track gap: a confirmed track that is unmatched in a frame but matched again
afterwards. The object was being followed before and after, so the frame in
between most likely holds a detector miss. This is computed offline over a
whole drive, which is how data mining runs anyway.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

# COCO ids from the detector -> class group used for matching.
CLASS_GROUP = {0: "person", 1: "two_wheeler", 3: "two_wheeler", 2: "vehicle", 5: "vehicle", 7: "vehicle"}
CHI2_2DOF_99 = 9.21


def class_group(cls: int) -> str:
    return CLASS_GROUP.get(int(cls), f"other_{int(cls)}")


@dataclass
class TrackerConfig:
    use_motion: bool = True        # False = nearest-neighbour baseline
    min_hits: int = 2              # matches before a track is confirmed
    max_misses: int = 2            # consecutive misses before deletion (1 s at 2 Hz)
    accel_std: float = 3.0         # m/s^2, process noise
    meas_std: float = 0.7          # m, position noise of a lifted detection
    init_vel_std: float = 8.0      # m/s, unknown initial speed
    gate_chi2: float = CHI2_2DOF_99
    baseline_gate_m: float = 4.0   # distance gate for the baseline


@dataclass
class Track:
    id: int
    group: str
    x: np.ndarray                  # [px, py, vx, vy]
    P: np.ndarray
    hits: int = 1
    misses: int = 0
    z: float = 0.0                 # last measured height, for drawing only

    @property
    def confirmed(self) -> bool:
        return self._confirmed

    _confirmed: bool = field(default=False, repr=False)


class Tracker:
    def __init__(self, cfg: TrackerConfig | None = None):
        self.cfg = cfg or TrackerConfig()
        self.tracks: list[Track] = []
        self._next_id = 0

    def reset(self) -> None:
        self.tracks = []

    # ---- Kalman pieces ----

    def _predict(self, t: Track, dt: float) -> None:
        if not self.cfg.use_motion:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        q = self.cfg.accel_std ** 2
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]])
        t.x = F @ t.x
        t.P = F @ t.P @ F.T + q * G @ G.T

    def _innovation(self, t: Track, z: np.ndarray):
        S = t.P[:2, :2] + self.cfg.meas_std ** 2 * np.eye(2)
        return z - t.x[:2], S

    def _update(self, t: Track, z: np.ndarray) -> None:
        if not self.cfg.use_motion:
            t.x[:2] = z
            return
        y, S = self._innovation(t, z)
        K = t.P[:, :2] @ np.linalg.inv(S)
        t.x = t.x + K @ y
        t.P = (np.eye(4) - K[:, :2] @ np.eye(2, 4)) @ t.P

    def _cost(self, t: Track, z: np.ndarray) -> float:
        if not self.cfg.use_motion:
            d = float(np.linalg.norm(z - t.x[:2]))
            return d if d <= self.cfg.baseline_gate_m else np.inf
        y, S = self._innovation(t, z)
        m = float(y @ np.linalg.solve(S, y))
        return m if m <= self.cfg.gate_chi2 else np.inf

    # ---- one frame ----

    def step(self, detections: list, dt: float) -> list:
        """
        Advance one frame.

        detections: dicts with "xyz_global" (3,), "cls", and optionally "det_index".
        Returns one record per live track after the update:
            {"track_id", "group", "xy", "z", "matched": bool, "det_index", "confirmed"}
        """
        for t in self.tracks:
            self._predict(t, dt)

        zs = [np.asarray(d["xyz_global"][:2], dtype=np.float64) for d in detections]
        groups = [class_group(d["cls"]) for d in detections]
        cost = np.full((len(self.tracks), len(detections)), np.inf)
        for i, t in enumerate(self.tracks):
            for j, z in enumerate(zs):
                if groups[j] == t.group:
                    cost[i, j] = self._cost(t, z)

        matched_t, matched_d = {}, set()
        if cost.size and np.isfinite(cost).any():
            big = 1e9
            rows, cols = linear_sum_assignment(np.where(np.isfinite(cost), cost, big))
            for r, c in zip(rows, cols):
                if np.isfinite(cost[r, c]):
                    matched_t[r] = c
                    matched_d.add(c)

        for i, t in enumerate(self.tracks):
            if i in matched_t:
                j = matched_t[i]
                self._update(t, zs[j])
                t.z = float(detections[j]["xyz_global"][2])
                t.hits += 1
                t.misses = 0
                if t.hits >= self.cfg.min_hits:
                    t._confirmed = True
            else:
                t.misses += 1

        records = []
        for i, t in enumerate(self.tracks):
            j = matched_t.get(i)
            records.append({
                "track_id": t.id, "group": t.group, "xy": t.x[:2].tolist(), "z": t.z,
                "matched": j is not None,
                "det_index": detections[j].get("det_index") if j is not None else None,
                "confirmed": t.confirmed,
            })
        self.tracks = [t for t in self.tracks if t.misses <= self.cfg.max_misses]

        for j, z in enumerate(zs):
            if j in matched_d:
                continue
            P = np.diag([self.cfg.meas_std ** 2] * 2 + [self.cfg.init_vel_std ** 2] * 2)
            t = Track(id=self._next_id, group=groups[j], x=np.r_[z, 0.0, 0.0], P=P,
                      z=float(detections[j]["xyz_global"][2]))
            t._confirmed = self.cfg.min_hits <= 1
            self._next_id += 1
            self.tracks.append(t)
            records.append({"track_id": t.id, "group": t.group, "xy": z.tolist(), "z": t.z,
                            "matched": True, "det_index": detections[j].get("det_index"),
                            "confirmed": t.confirmed})
        return records


def run_sequence(frames: list, cfg: TrackerConfig | None = None) -> list:
    """
    Track one drive. frames: list of {"timestamp": microseconds, "detections": [...]}
    in time order. Returns per-frame track records (see Tracker.step).
    """
    tracker = Tracker(cfg)
    out, prev_ts = [], None
    for f in frames:
        dt = 0.5 if prev_ts is None else max(1e-3, (f["timestamp"] - prev_ts) / 1e6)
        out.append(tracker.step(f["detections"], dt))
        prev_ts = f["timestamp"]
    return out


def find_gaps(records_per_frame: list) -> list:
    """
    Frames where a confirmed track was unmatched but matched again later.

    Returns, per frame, a list of {"track_id", "group", "xy", "z"} for each gap:
    the tracker's predicted position of the object the detector missed.
    """
    history: dict = {}
    for f, recs in enumerate(records_per_frame):
        for r in recs:
            history.setdefault(r["track_id"], []).append((f, r))
    gaps = [[] for _ in records_per_frame]
    for seq in history.values():
        matched_frames = [f for f, r in seq if r["matched"]]
        if not matched_frames:
            continue
        last_match = matched_frames[-1]
        for f, r in seq:
            if (not r["matched"]) and r["confirmed"] and f < last_match:
                gaps[f].append({k: r[k] for k in ("track_id", "group", "xy", "z")})
    return gaps


def evaluate_tracking(frames: list, match_dist: float = 3.0) -> dict:
    """
    CLEAR-MOT style scoring against ground-truth object identities.

    frames: per frame {"tracks": [(track_id, (x, y), group)], "gt": [(instance_id, (x, y), group)]}
    Only matched, confirmed tracks should be passed as "tracks" (a tracker's output).
    `match_dist` is generous (3 m) because a lifted position is the visible
    surface of the object, not its centre.
    """
    n_gt = tp = fp = fn = idsw = 0
    last_match: dict = {}
    for f in frames:
        tr, gt = f["tracks"], f["gt"]
        n_gt += len(gt)
        cost = np.full((len(gt), len(tr)), np.inf)
        for i, (_, gxy, gg) in enumerate(gt):
            for j, (_, txy, tg) in enumerate(tr):
                if gg == tg:
                    d = float(np.hypot(gxy[0] - txy[0], gxy[1] - txy[1]))
                    if d <= match_dist:
                        cost[i, j] = d
        pairs = []
        if cost.size and np.isfinite(cost).any():
            r, c = linear_sum_assignment(np.where(np.isfinite(cost), cost, 1e9))
            pairs = [(i, j) for i, j in zip(r, c) if np.isfinite(cost[i, j])]
        tp += len(pairs)
        fn += len(gt) - len(pairs)
        fp += len(tr) - len(pairs)
        for i, j in pairs:
            g_id, t_id = gt[i][0], tr[j][0]
            if g_id in last_match and last_match[g_id] != t_id:
                idsw += 1
            last_match[g_id] = t_id
    return {
        "gt_objects": n_gt, "true_positives": tp, "false_negatives": fn,
        "false_positives": fp, "id_switches": idsw,
        "mota": 1 - (fn + fp + idsw) / n_gt if n_gt else float("nan"),
        "recall": tp / n_gt if n_gt else float("nan"),
        "precision": tp / (tp + fp) if (tp + fp) else float("nan"),
    }
