"""
Find where a hand stops reporting finger bending in a folder of recorded sequences.

Each sequence file is a Python-repr list of  (datetime, DataFrame(...))  tuples.  Every
hand is a Skeleton whose first rigid body is the hand itself (world position/rotation)
and whose remaining rigid bodies are the finger bones.  The finger bones' rotations are
relative to their parent bone, so they only change when a finger bends -- moving or
rotating the whole hand does not affect them.  That is what this checks.

A hand counts as FROZEN over a stretch of at least `window_s` seconds when no finger
joint rotated by more than `motion_thresh_deg` about any axis during that stretch.
Frames with no skeleton for a hand at all are reported as MISSING.

Usage (PowerShell):
    python find_frozen.py path\\to\\folder [--pattern *.txt] [--window-s 1.0]
                                [--thresh-deg 0.1] [--csv-dir results]

Or from Python:
    from find_frozen import check_hand_bending, check_hand_frames
    report = check_hand_bending("path/to/folder")      # every sequence file in a folder
    report = check_hand_frames(my_frames)              # ONE sequence already in memory:
                                                       #   [(timestamp, frame), ...]
    print(report.summary)      # one row per (file, hand)
    print(report.segments)     # one row per frozen / missing stretch
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import warnings
from dataclasses import dataclass
from datetime import datetime

import numpy as np
import pandas as pd

# --------------------------------------------------------------------------------------
# Parsing  (regex over the repr text: no eval(), no need for the DataFrame/Skeleton classes)
# --------------------------------------------------------------------------------------
_ENTRY = re.compile(rb"\(datetime\.datetime\(([\d, ]+)\), DataFrame\(prefix=FramePrefix\(frame_number=(\d+)\)")
_SKEL = re.compile(rb"Skeleton\(id_num=(\d+), rigid_bodies=\(")
_RB = re.compile(
    rb"RigidBody\(id_num=\d+, pos=\(([^)]*)\), rot=\(([^)]*)\), markers=None, "
    rb"tracking_valid=(True|False)"
)
_MSET = re.compile(rb"MarkerSet\(model_name='([^']*)', marker_pos_list=\(((?:\([^)]*\)(?:, )?)*)\)\)")
_NUM = re.compile(rb"-?\d+\.?\d*(?:[eE][-+]?\d+)?")


def _floats(b: bytes) -> np.ndarray:
    return np.array(b.split(b","), dtype=float)


@dataclass
class _Sequence:
    path: str
    frame_number: np.ndarray            # (T,) int
    t: np.ndarray                       # (T,) seconds since first entry
    hands: dict                         # name -> dict(present, root_valid, finger_valid, finger_q)


def _load_sequence(path: str, hand_map: dict | None) -> _Sequence:
    with open(path, "rb") as fh:
        data = fh.read().strip()
    if not (data.startswith(b"[") and data.endswith(b"]")):
        raise ValueError(f"{path}: does not look like a Python list repr")
    body = data[1:-1]
    starts = list(_ENTRY.finditer(body))
    if not starts:
        raise ValueError(f"{path}: no (datetime, DataFrame) entries found")
    if body.count(b"(datetime.datetime(") != len(starts):
        raise ValueError(f"{path}: some entries don't match the expected format")

    T = len(starts)
    frame_number = np.empty(T, dtype=np.int64)
    stamps = []
    per_entry = []                      # per entry: {skeleton_id: [(pos, rot, valid), ...]}
    marker_centroids = {}               # name -> list of centroids from the first entries
    root_pos_seen = {}                  # skeleton id -> list of root positions (first entries)

    for i, m in enumerate(starts):
        end = starts[i + 1].start() if i + 1 < T else len(body)
        e = body[m.start():end]
        stamps.append(datetime(*[int(x) for x in m.group(1).split(b",")]))
        frame_number[i] = int(m.group(2))

        skels = {}
        sk = list(_SKEL.finditer(e))
        for j, s in enumerate(sk):
            seg = e[s.end(): sk[j + 1].start() if j + 1 < len(sk) else len(e)]
            rbs = _RB.findall(seg)
            if seg.count(b"RigidBody(") != len(rbs):
                raise ValueError(f"{path}: entry {i}: rigid bodies in an unexpected format")
            skels[int(s.group(1))] = [(_floats(p), _floats(r), v == b"True") for p, r, v in rbs]
        per_entry.append(skels)

        if i < 20:                      # used only to work out which skeleton is which hand
            for name, pts in _MSET.findall(e):
                if name == b"all":
                    continue
                xyz = np.array(_NUM.findall(pts), dtype=float).reshape(-1, 3)
                marker_centroids.setdefault(name.decode(), []).append(xyz.mean(axis=0))
            for sid, rbs in skels.items():
                if rbs:
                    root_pos_seen.setdefault(sid, []).append(rbs[0][0])

    return _assemble(path, frame_number, _seconds(stamps), per_entry,
                     marker_centroids, root_pos_seen, hand_map)


def _seconds(stamps):
    """Seconds since the first stamp; stamps are datetimes or plain numbers (seconds)."""
    if isinstance(stamps[0], datetime):
        return np.array([(s - stamps[0]).total_seconds() for s in stamps])
    a = np.asarray(stamps, dtype=float)
    return a - a[0]


def _assemble(label, frame_number, t, per_entry, marker_centroids, root_pos_seen, hand_map):
    """Turn per-entry skeleton data (from text or from live objects) into a _Sequence."""
    T = len(t)
    back = np.flatnonzero(np.diff(t) < 0)
    if len(back):
        raise ValueError(f"{label}: timestamps go backwards at entry {int(back[0]) + 1}. Is this more than "
                         f"one sequence, or out of order? Check one sequence at a time, sorted by time.")
    # ---- which skeleton id is the left / right hand? -------------------------------
    sk_ids = sorted({sid for s in per_entry for sid in s})
    if hand_map is None:
        hand_map = {}
        names = [n for n in marker_centroids if "left" in n.lower() or "right" in n.lower()]
        if names and all(sid in root_pos_seen for sid in sk_ids):
            for sid in sk_ids:
                root = np.mean(root_pos_seen[sid], axis=0)
                dist = {n: np.linalg.norm(root - np.mean(marker_centroids[n], axis=0)) for n in names}
                hand_map[sid] = min(dist, key=dist.get).replace("_hand", "").lower()
        if sorted(hand_map.values()) != sorted(set(hand_map.values())) or not hand_map:
            hand_map = {sid: f"skeleton{sid}" for sid in sk_ids}
            warnings.warn(f"{os.path.basename(label)}: couldn't match skeletons to left/right hands "
                          f"from marker positions; using skeleton ids {sk_ids}. "
                          f"Pass hand_map={{id: 'left'/'right'}} to override.")
    # ---- build per-hand arrays ------------------------------------------------------
    hands = {}
    for sid in sk_ids:
        n_bodies = {len(s[sid]) for s in per_entry if sid in s}
        if len(n_bodies) != 1:
            raise ValueError(f"{label}: skeleton {sid} has varying numbers of rigid bodies {n_bodies}")
        nb = n_bodies.pop() - 1         # first rigid body is the hand itself
        present = np.zeros(T, bool)
        root_valid = np.zeros(T, bool)
        finger_valid = np.zeros((T, nb), bool)
        finger_q = np.full((T, nb, 4), np.nan)
        for i, s in enumerate(per_entry):
            if sid not in s:
                continue
            rbs = s[sid]
            present[i] = True
            root_valid[i] = rbs[0][2]
            for b, (_, rot, valid) in enumerate(rbs[1:]):
                finger_q[i, b] = rot
                finger_valid[i, b] = valid
        hands[hand_map.get(sid, f"skeleton{sid}")] = dict(
            skeleton_id=sid, present=present, root_valid=root_valid,
            finger_valid=finger_valid, finger_q=finger_q)
    return _Sequence(label, frame_number, t, hands)


def _sequence_from_frames(frames, label, hand_map):
    """Build a _Sequence from live objects: [(timestamp, DataFrame), ...] or bare DataFrames."""
    frames = list(frames)
    if not frames:
        raise ValueError("frames is empty")
    T = len(frames)
    frame_number = np.empty(T, dtype=np.int64)
    stamps, per_entry = [], []
    marker_centroids, root_pos_seen = {}, {}
    for i, item in enumerate(frames):
        if isinstance(item, (tuple, list)) and len(item) == 2:
            stamp, fr = item
        else:                           # bare frame: fall back to the timestamp inside the frame
            fr = item
            stamp = getattr(getattr(fr, "suffix", None), "timestamp", None)
            if stamp is None:
                raise ValueError(f"entry {i} has no timestamp: pass (timestamp, frame) tuples")
        stamps.append(stamp)
        frame_number[i] = fr.prefix.frame_number
        skels = {}
        for sk in (getattr(fr, "skeletons", None) or ()):
            skels[int(sk.id_num)] = [(np.asarray(rb.pos, dtype=float), np.asarray(rb.rot, dtype=float),
                                      bool(rb.tracking_valid)) for rb in sk.rigid_bodies]
        per_entry.append(skels)
        if i < 20:                      # used only to work out which skeleton is which hand
            for ms in (getattr(fr, "marker_sets", None) or ()):
                xyz = np.asarray(ms.marker_pos_list, dtype=float).reshape(-1, 3)
                if ms.model_name != "all" and len(xyz):
                    marker_centroids.setdefault(ms.model_name, []).append(xyz.mean(axis=0))
            for sid, rbs in skels.items():
                if rbs:
                    root_pos_seen.setdefault(sid, []).append(rbs[0][0])
    return _assemble(label, frame_number, _seconds(stamps), per_entry,
                     marker_centroids, root_pos_seen, hand_map)


# --------------------------------------------------------------------------------------
# Maths
# --------------------------------------------------------------------------------------
def _normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def _quat_mul(a, b):                    # (x, y, z, w) order, broadcasting
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw,
                     aw * bw - ax * bx - ay * by - az * bz], axis=-1)


def _joint_rotvecs_deg(q):
    """
    q: (N, B, 4) finger-bone rotations (relative to parent bone), no NaNs.
    Returns (N, B*3): each bone's rotation expressed as a rotation vector (degrees)
    relative to that bone's typical pose in this sequence.  Using each bone's own
    local rotation means hand translation/rotation cannot leak into the numbers.
    """
    q = _normalize(q)
    # reference pose per bone: component-wise median after putting all signs on one hemisphere
    sign = np.where(np.sum(q * q[0], axis=-1, keepdims=True) < 0, -1.0, 1.0)
    ref = _normalize(np.median(q * sign, axis=0))                    # (B, 4)
    ref_conj = ref * np.array([-1, -1, -1, 1.0])
    rel = _quat_mul(ref_conj, q)                                      # (N, B, 4)
    rel = rel * np.where(rel[..., 3:4] < 0, -1.0, 1.0)                # w >= 0
    v, w = rel[..., :3], rel[..., 3]
    n = np.linalg.norm(v, axis=-1)
    angle = 2.0 * np.arctan2(n, w)
    factor = np.divide(angle, n, out=2.0 / np.maximum(w, 1e-12), where=n > 1e-12)
    return np.degrees(v * factor[..., None]).reshape(len(q), -1)


def _runs(mask):
    """[(first_idx, last_idx), ...] for each run of True in a boolean array."""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    d = np.diff(m)
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1) - 1))


def _windowed_spread_deg(t, rv, window_s, min_samples):
    """
    For every sample k: the largest range (max - min) of any joint axis, in degrees, over
    the trailing window [t_k - window_s, t_k].  NaN where the window isn't fully inside the
    recording or holds fewer than `min_samples` samples.
    """
    idx = pd.to_datetime(t, unit="s")
    df = pd.DataFrame(rv, index=idx)
    roll = df.rolling(pd.Timedelta(seconds=window_s), closed="both")
    spread = (roll.max() - roll.min()).max(axis=1).to_numpy(dtype=float, copy=True)
    count = roll.count().iloc[:, 0].to_numpy(copy=True)
    covered = (t - t[0]) >= window_s - 1e-9
    spread[(count < min_samples) | ~covered] = np.nan
    return spread


def _frozen_samples(t, rv, spread, window_s, thresh_deg, min_samples):
    """Samples lying inside at least one frozen window of length window_s."""
    flagged = np.flatnonzero(spread < thresh_deg)     # NaN compares False
    diff = np.zeros(len(t) + 1, int)
    first_in_window = np.searchsorted(t, t[flagged] - window_s - 1e-9, side="left")
    np.add.at(diff, first_in_window, 1)
    np.add.at(diff, flagged + 1, -1)
    mask = np.cumsum(diff[:-1]) > 0
    # the trailing windows above can't start before the first sample lands exactly on a
    # window edge, so also judge the window that starts at the very first sample
    lead = np.flatnonzero(t <= t[0] + window_s + 1e-9)
    if len(lead) >= min_samples and np.ptp(rv[lead], axis=0).max() < thresh_deg:
        mask[lead] = True
    return mask


def _analyze(seq, fname, window_s, motion_thresh_deg, entire_fraction, min_samples,
             summary_rows, seg_rows):
    """Analyse one _Sequence; appends rows to summary_rows / seg_rows."""
    T = len(seq.t)
    duration = float(seq.t[-1] - seq.t[0])
    eff_window = min(window_s, duration) if duration > 0 else window_s
    full_frozen = {}                # hand -> bool mask over all T entries

    def add_segment(hand, kind, lo, hi):
        seg_rows.append(dict(
            file=fname, hand=hand, kind=kind,
            start_frame=int(seq.frame_number[lo]), end_frame=int(seq.frame_number[hi]),
            start_s=round(float(seq.t[lo]), 4), end_s=round(float(seq.t[hi]), 4),
            duration_s=round(float(seq.t[hi] - seq.t[lo]), 4), n_entries=int(hi - lo + 1)))

    for hand, h in seq.hands.items():
        present = h["present"]
        ok = present & ~np.isnan(h["finger_q"]).any(axis=(1, 2))
        n_ok = int(ok.sum())
        row = dict(file=fname, hand=hand, n_entries=T, duration_s=round(duration, 3),
                   rate_hz=round(float((T - 1) / duration), 1) if duration > 0 else np.nan,
                   missing_entries=int((~present).sum()),
                   root_valid_frac=round(float(h["root_valid"][present].mean()), 3) if present.any() else np.nan,
                   finger_valid_frac=round(float(h["finger_valid"][present].mean()), 3) if present.any() else np.nan)
        full_frozen[hand] = np.zeros(T, bool)

        for lo, hi in _runs(~present):
            add_segment(hand, "missing", lo, hi)

        if n_ok < 2:
            row.update(status="NO FINGER DATA")
            summary_rows.append(row)
            continue

        where = np.flatnonzero(ok)
        t = seq.t[where]
        q = h["finger_q"][where]
        rv = _joint_rotvecs_deg(q)

        # fraction of consecutive samples whose finger values are bit-identical (a driver
        # holding the last value shows up here; a jittering rest pose does not)
        row["exact_repeat_frac"] = round(float(np.mean(np.all(q[1:] == q[:-1], axis=(1, 2)))), 3)
        row["whole_seq_spread_deg"] = float(np.ptp(rv, axis=0).max())

        spread = _windowed_spread_deg(t, rv, eff_window, min_samples)
        judged = ~np.isnan(spread)
        row["window_spread_p50_deg"] = float(np.nanmedian(spread)) if judged.any() else np.nan
        row["window_spread_p95_deg"] = float(np.nanpercentile(spread, 95)) if judged.any() else np.nan

        frozen_sub = _frozen_samples(t, rv, spread, eff_window, motion_thresh_deg, min_samples)
        frozen_s = 0.0
        first_at = np.nan
        n_seg = 0
        for a, b in _runs(frozen_sub):
            lo, hi = int(where[a]), int(where[b])
            add_segment(hand, "frozen", lo, hi)
            full_frozen[hand][lo:hi + 1] = True
            frozen_s += seq.t[hi] - seq.t[lo]
            first_at = seq.t[lo] if n_seg == 0 else first_at
            n_seg += 1
        frac = frozen_s / duration if duration > 0 else float(frozen_sub.all())
        row.update(frozen_segments=n_seg, frozen_s=round(float(frozen_s), 3),
                   frozen_fraction=round(float(frac), 3),
                   first_frozen_at_s=round(float(first_at), 3) if n_seg else np.nan)
        if not judged.any():
            row["status"] = "TOO SHORT TO JUDGE"
        elif frac >= entire_fraction:
            row["status"] = "FROZEN ENTIRE SEQUENCE"
        elif n_seg:
            row["status"] = "FROZEN PART OF SEQUENCE"
        else:
            row["status"] = "OK"
        if row["missing_entries"]:
            row["status"] += "; HAS MISSING FRAMES"
        summary_rows.append(row)

    # stretches where both hands are frozen at the same time
    if len(full_frozen) == 2:
        both = np.logical_and.reduce(list(full_frozen.values()))
        for lo, hi in _runs(both):
            add_segment("both", "frozen", lo, hi)



# --------------------------------------------------------------------------------------
# Public API
# --------------------------------------------------------------------------------------
@dataclass
class HandBendingReport:
    summary: pd.DataFrame               # one row per (file, hand)
    segments: pd.DataFrame              # one row per frozen / missing stretch

    def __str__(self):
        key = ["file", "hand", "duration_s", "status", "frozen_s", "frozen_fraction",
               "first_frozen_at_s", "missing_entries"]
        key = [c for c in key if c in self.summary.columns]
        with pd.option_context("display.width", 220, "display.max_columns", 30,
                               "display.max_colwidth", 45):
            return (f"SUMMARY (full columns in .summary / summary.csv)\n{self.summary[key]}"
                    f"\n\nSEGMENTS (times in seconds from the start of each file)\n{self.segments}")


def check_hand_bending(folder, pattern="*.txt", *, window_s=1.0, motion_thresh_deg=0.1,
                       entire_fraction=0.99, min_samples=3, hand_map=None) -> HandBendingReport:
    """
    Check every sequence file in `folder` for hands whose fingers stopped moving.

    window_s           a hand is 'frozen' once its fingers move less than the threshold for
                       at least this many seconds
    motion_thresh_deg  the most any finger joint may rotate (about any axis) within a window
                       and still count as not moving
    entire_fraction    frozen for >= this fraction of the recording => 'FROZEN ENTIRE SEQUENCE'
    min_samples        windows holding fewer samples than this (data holes) are not judged
    hand_map           optional {skeleton_id: 'left'|'right'}; by default worked out per file by
                       matching each skeleton's position to the left_hand / right_hand markers

    Returns a HandBendingReport with `.summary` and `.segments` DataFrames.  Segment times
    are seconds from the start of that file; `kind` is 'frozen', 'missing' (no skeleton
    reported for that hand), or 'frozen' with hand='both' where both hands are frozen at once.
    """
    paths = sorted(glob.glob(os.path.join(folder, pattern)))
    if not paths:
        raise FileNotFoundError(f"no files matching {pattern!r} in {folder!r}")

    summary_rows, seg_rows = [], []
    for path in paths:
        seq = _load_sequence(path, hand_map)
        _analyze(seq, os.path.basename(path), window_s, motion_thresh_deg, entire_fraction,
                 min_samples, summary_rows, seg_rows)
    return _report(summary_rows, seg_rows)


def check_hand_frames(frames, name="frames", *, window_s=1.0, motion_thresh_deg=0.1,
                      entire_fraction=0.99, min_samples=3, hand_map=None) -> HandBendingReport:
    """
    Check ONE sequence that is already in memory, e.g.  [(timestamp, frame), (timestamp, frame), ...]

    `frames` may also be bare frame objects, in which case frame.suffix.timestamp is used as the
    time.  Frames are read by attribute (frame.prefix.frame_number, frame.skeletons[i].id_num /
    .rigid_bodies[j].rot / .tracking_valid, frame.marker_sets[k].model_name / .marker_pos_list), so
    your real classes work as they are.  Timestamps can be datetimes or plain seconds, and must be
    in time order -- pass one sequence per call.

    `name` is only the label shown in the `file` column.  All other arguments are the same as
    check_hand_bending(); the result is the same HandBendingReport.

        report = check_hand_frames(my_frames)
        report.summary["status"]     # e.g. 'OK', 'FROZEN PART OF SEQUENCE', ...
    """
    seq = _sequence_from_frames(frames, name, hand_map)
    summary_rows, seg_rows = [], []
    _analyze(seq, name, window_s, motion_thresh_deg, entire_fraction, min_samples,
             summary_rows, seg_rows)
    return _report(summary_rows, seg_rows)


def _report(summary_rows, seg_rows):
    summary = pd.DataFrame(summary_rows)
    segments = pd.DataFrame(seg_rows, columns=[
        "file", "hand", "kind", "start_frame", "end_frame", "start_s", "end_s", "duration_s", "n_entries"])
    return HandBendingReport(summary, segments)


# --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Find frozen / missing finger data in hand-tracking sequences.")
    ap.add_argument("folder")
    ap.add_argument("--pattern", default="*.txt")
    ap.add_argument("--window-s", type=float, default=1.0, help="min seconds of no finger movement to call a hand frozen")
    ap.add_argument("--thresh-deg", type=float, default=0.1, help="max joint rotation (deg) still counted as 'not moving'")
    ap.add_argument("--csv-dir", help="also write summary.csv and segments.csv here")
    a = ap.parse_args()

    rep = check_hand_bending(a.folder, a.pattern, window_s=a.window_s, motion_thresh_deg=a.thresh_deg)
    print(rep)
    if a.csv_dir:
        os.makedirs(a.csv_dir, exist_ok=True)
        rep.summary.to_csv(os.path.join(a.csv_dir, "summary.csv"), index=False)
        rep.segments.to_csv(os.path.join(a.csv_dir, "segments.csv"), index=False)


if __name__ == "__main__":
    main()