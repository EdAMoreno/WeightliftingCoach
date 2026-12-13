"""Feedback video: shows the path the arm should take, over the patient's video."""

import math
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_TARGETS = {
    "curl": {"elbow_deg": (165, 45), "upper_arm_deg": (8, 8), "torso_lean_deg": (3, 3)},
    "arm_abduction": {"elbow_deg": (170, 170), "upper_arm_deg": (15, 90),
                      "torso_lean_deg": (3, 3)},
    "arm_vw": {"elbow_deg": (170, 90), "upper_arm_deg": (165, 80), "torso_lean_deg": (3, 3)},
}

GREEN = (90, 210, 90)      # target (BGR)
ORANGE = (0, 150, 255)     # actual wrist path / off-target arm
WHITE = (255, 255, 255)
AMBER = (40, 190, 255)
PANEL = (28, 28, 28)


# ---- Targets and cues ----

class Targets:
    """Target angle at any point of a rep (phase 0 = start, 1 = end)."""

    def __init__(self, exercise, bundle=None):
        self.curves, self.source = {}, "default targets (rough; have a therapist review)"
        learned = (bundle or {}).get("reference_curves") or {}
        if learned:
            from scipy.interpolate import PchipInterpolator
            for column, values in learned.items():
                grid = np.linspace(0.0, 1.0, len(values))
                self.curves[column] = PchipInterpolator(grid, values)
            self.source = "learned from correct reps in the training data"
        for column, (rest, peak) in DEFAULT_TARGETS[exercise].items():
            if column not in self.curves:
                self.curves[column] = (
                    lambda p, r=rest, k=peak: r + (k - r) * (0.5 - 0.5 * np.cos(2 * np.pi * p)))

    def at(self, column, phase):
        return float(self.curves[column](np.clip(phase, 0.0, 1.0)))


def cues_for(exercise, actual, target, phase):
    """(message, is_arm_problem) pairs for this moment of the rep."""
    def diff(column):
        a = actual.get(column)
        return None if a is None or np.isnan(a) else a - target(column)

    cues = []
    mid = 0.3 <= phase <= 0.7
    upper, elbow, lean = diff("upper_arm_deg"), diff("elbow_deg"), diff("torso_lean_deg")
    if exercise == "curl":
        if upper is not None and upper > 15:
            cues.append(("Keep your elbow by your side", True))
        if mid and elbow is not None and elbow > 25:
            cues.append(("Curl higher", True))
    elif exercise == "arm_abduction":
        if mid and upper is not None and upper < -15:
            cues.append(("Raise your arm to shoulder height", True))
        if mid and upper is not None and upper > 20:
            cues.append(("Not so high", True))
        if elbow is not None and elbow < -25:
            cues.append(("Keep your arm straight", True))
    else:
        if upper is not None and abs(upper) > 20:
            cues.append(("Follow the green arm", True))
        if elbow is not None and abs(elbow) > 25:
            cues.append(("Match the elbow bend of the green arm", True))
    if lean is not None and lean > 10:
        cues.append(("Keep your body still", False))
    return cues


# ---- Geometry ----

def rotate(v, degrees):
    """Rotate a 2D vector (image coordinates)."""
    a = math.radians(degrees)
    return np.array([v[0] * math.cos(a) - v[1] * math.sin(a),
                     v[0] * math.sin(a) + v[1] * math.cos(a)])


def unit(v):
    """Unit vector, or None for a zero vector."""
    n = np.linalg.norm(v)
    return v / n if n > 1e-6 else None


def cross(a, b):
    """2D cross product (sign tells the bend direction)."""
    return a[0] * b[1] - a[1] * b[0]


def target_arm(shoulder, torso_dir, upper_len, fore_len, s_upper, s_elbow,
               upper_deg, elbow_deg):
    """Elbow and wrist positions of the target arm, from the shoulder."""
    upper_dir = rotate(torso_dir, s_upper * upper_deg)
    elbow = shoulder + upper_len * upper_dir
    fore_dir = rotate(-upper_dir, s_elbow * elbow_deg)
    return elbow, elbow + fore_len * fore_dir


class RepGeometry:
    """Arm lengths and bend directions for one rep, measured from the patient."""

    def __init__(self, marks, side, start, end):
        part = marks.iloc[start:end + 1]

        def pts(joint):
            return part[[f"{side}_{joint}_x", f"{side}_{joint}_y"]].to_numpy(float)

        shoulder, elbow, wrist, hip = pts("shoulder"), pts("elbow"), pts("wrist"), pts("hip")
        self.upper_len = float(np.nanmedian(np.linalg.norm(elbow - shoulder, axis=1)))
        self.fore_len = float(np.nanmedian(np.linalg.norm(wrist - elbow, axis=1)))
        s_upper = s_elbow = 0.0
        for sh, el, wr, hp in zip(shoulder, elbow, wrist, hip):
            torso = unit(hp - sh) if not np.isnan(hp).any() else np.array([0.0, 1.0])
            if np.isnan(sh).any() or np.isnan(el).any() or torso is None:
                continue
            s_upper += cross(torso, el - sh)
            if not np.isnan(wr).any():
                s_elbow += cross(sh - el, wr - el)
        self.s_upper = 1.0 if s_upper >= 0 else -1.0
        self.s_elbow = 1.0 if s_elbow >= 0 else -1.0
        self.ok = (np.isfinite(self.upper_len) and np.isfinite(self.fore_len)
                   and self.upper_len > 5 and self.fore_len > 5)


# ---- Drawing ----

def open_writer(cv2, path, fps, size):
    """MPEG-4 writer (same format as annotated.mp4)."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Could not create {path}")
    return writer


def text(cv2, img, message, org, scale, color, thick=1):
    """Anti-aliased text."""
    cv2.putText(img, message, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def rep_spans(marks, reps):
    """(start frame, end frame, side, geometry, rep row) for every rep."""
    times = marks["t_s"].to_numpy(float)
    rep_info = []
    for _, rep in reps.iterrows():
        start = int(np.searchsorted(times, rep["t_start"]))
        end = int(np.searchsorted(times, rep["t_end"]))
        side = rep["side"] if rep["side"] in ("left", "right") else "right"
        geometry = RepGeometry(marks, side, start, max(end, start + 1))
        rep_info.append((start, end, side, geometry, rep))
    return rep_info


def draw_target(cv2, frame, shoulder, torso, geo, targets, phase, scale):
    """Green target arm for this moment, plus green dots along the target wrist path."""
    overlay = frame.copy()
    for p in np.linspace(0.0, 1.0, 36):
        _, w = target_arm(shoulder, torso, geo.upper_len, geo.fore_len,
                          geo.s_upper, geo.s_elbow,
                          targets.at("upper_arm_deg", p), targets.at("elbow_deg", p))
        cv2.circle(overlay, tuple(int(v) for v in w), int(3 * scale), GREEN, -1,
                   cv2.LINE_AA)
    t_elbow, t_wrist = target_arm(
        shoulder, torso, geo.upper_len, geo.fore_len, geo.s_upper, geo.s_elbow,
        targets.at("upper_arm_deg", phase), targets.at("elbow_deg", phase))
    chain = [tuple(int(v) for v in pt) for pt in (shoulder, t_elbow, t_wrist)]
    cv2.line(overlay, chain[0], chain[1], GREEN, int(12 * scale), cv2.LINE_AA)
    cv2.line(overlay, chain[1], chain[2], GREEN, int(12 * scale), cv2.LINE_AA)
    return cv2.addWeighted(overlay, 0.55, frame, 0.45, 0)


def draw_actual(cv2, frame, marks, start, frame_index, side, joints, arm_off, scale):
    """Orange wrist trail so far, and the patient's arm (orange when off target)."""
    trail = []
    for i in range(start, frame_index + 1):
        r = marks.iloc[i]
        x, y = r[f"{side}_wrist_x"], r[f"{side}_wrist_y"]
        if not (pd.isna(x) or pd.isna(y)):
            trail.append((int(x), int(y)))
    if len(trail) > 1:
        cv2.polylines(frame, [np.array(trail, np.int32)], False, ORANGE,
                      max(2, int(3 * scale)), cv2.LINE_AA)

    color = ORANGE if arm_off else WHITE
    for a, b in zip(joints[:-1], joints[1:]):
        if a is not None and b is not None:
            cv2.line(frame, tuple(int(v) for v in a), tuple(int(v) for v in b), color,
                     max(2, int(4 * scale)), cv2.LINE_AA)
    for pt in joints:
        if pt is not None:
            cv2.circle(frame, tuple(int(v) for v in pt), int(6 * scale), color, -1,
                       cv2.LINE_AA)


def rep_status(rep, n_reps, threshold):
    """Panel headline for a rep, its focus cue, and whether the model flagged it."""
    status = f"Rep {int(rep['rep'])} of {n_reps}"
    focus, flagged_rep = "", False
    if "p_correct" in rep and not pd.isna(rep["p_correct"]):
        flagged = rep["p_correct"] < threshold
        verdict = "CHECK" if flagged else "OK"
        status += f"   {verdict} ({rep['p_correct']:.0%} correct)"
        flagged_rep = flagged
        guess = rep.get("fault_guess")
        if isinstance(guess, str) and guess != "correct" and flagged:
            status += f"   likely: {guess.replace('_', ' ')}"
        if flagged and isinstance(rep.get("focus"), str) and rep["focus"]:
            focus = rep["focus"]
    elif isinstance(rep.get("focus"), str) and rep["focus"]:
        focus = rep["focus"]
    return status, focus, flagged_rep


def steady_cues(recent):
    """Cues seen in at least half of the last few frames (so they don't flicker)."""
    counts = {}
    for frame_cues in recent:
        for message in frame_cues:
            counts[message] = counts.get(message, 0) + 1
    return [m for m, n in counts.items() if n >= max(1, len(recent) // 2)]


def draw_panel(cv2, width, scale, status, in_rep, steady, focus, flagged_rep):
    """Dark text panel under the video: status, live cue, focus cue and legend."""
    panel_h = int(140 * scale)
    panel = np.full((panel_h, width, 3), PANEL, np.uint8)
    text(cv2, panel, status, (int(14 * scale), int(30 * scale)), 0.7 * scale, WHITE,
         max(1, int(scale + 0.5)))
    if in_rep:
        if steady:
            cue_line, cue_color = "  |  ".join(steady), AMBER
        elif focus or flagged_rep:
            cue_line, cue_color = "Follow the green arm", WHITE
        else:
            cue_line, cue_color = "Good - follow the green arm", GREEN
        text(cv2, panel, cue_line, (int(14 * scale), int(64 * scale)), 0.75 * scale,
             cue_color, max(1, int(2 * scale)))
        if focus:
            text(cv2, panel, f"Focus: {focus}", (int(14 * scale), int(96 * scale)),
                 0.7 * scale, WHITE, max(1, int(2 * scale)))
    text(cv2, panel, "Green arm: where your arm should be now   Green dots: target wrist path"
         "   Orange: your wrist path", (int(14 * scale), int(128 * scale)), 0.45 * scale,
         (170, 170, 170))
    return panel


def make_feedback_video(session, exercise, reps, bundle=None, angles=None):
    """Write feedback.mp4 for a session. reps: DataFrame from coach.py."""
    import cv2

    # Inputs: joint positions, angles, target movement and rep spans
    session = Path(session)
    marks_path = session / "landmarks.csv"
    if not marks_path.exists():
        return None
    marks = pd.read_csv(marks_path)
    if angles is None:
        angles = pd.read_csv(session / "angles_both.csv")
    targets = Targets(exercise, bundle)
    threshold = (bundle or {}).get("threshold", 0.5)
    rep_info = rep_spans(marks, reps)

    cap = cv2.VideoCapture(str(session / "video.mp4"))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out_path = session / "feedback.mp4"
    writer = None
    recent = deque(maxlen=10)
    frame_index = 0

    # Draw every frame
    while True:
        ok, frame = cap.read()
        if not ok or frame_index >= len(marks):
            break
        width = frame.shape[1]
        scale = max(0.5, width / 1000.0)
        current = next((r for r in rep_info if r[0] <= frame_index <= r[1]), None)
        status, focus, flagged_rep = "Rest", "", False

        if current is not None:
            start, end, side, geo, rep = current
            phase = (frame_index - start) / max(end - start, 1)
            row = marks.iloc[frame_index]

            def point(joint, r=row, s=side):
                x, y = r[f"{s}_{joint}_x"], r[f"{s}_{joint}_y"]
                return None if pd.isna(x) or pd.isna(y) else np.array([x, y], float)

            # Where the arm is, and the cues for how it differs from the target
            shoulder, elbow, wrist, hip = (point(j) for j in ("shoulder", "elbow", "wrist", "hip"))
            torso = unit(hip - shoulder) if (hip is not None and shoulder is not None) else None
            torso = torso if torso is not None else np.array([0.0, 1.0])
            actual = {c: float(angles.iloc[frame_index].get(f"{side}_{c}", np.nan))
                      for c in ("upper_arm_deg", "elbow_deg", "torso_lean_deg")}
            cues = cues_for(exercise, actual, lambda c: targets.at(c, phase), phase)
            recent.append(tuple(m for m, _ in cues))

            # Target arm, actual arm and wrist trail
            if shoulder is not None and geo.ok:
                frame = draw_target(cv2, frame, shoulder, torso, geo, targets, phase, scale)
            arm_off = any(is_arm for _, is_arm in cues)
            draw_actual(cv2, frame, marks, start, frame_index, side, [shoulder, elbow, wrist],
                        arm_off, scale)
            status, focus, flagged_rep = rep_status(rep, len(rep_info), threshold)
        else:
            recent.clear()

        # Text panel under the frame, then write it
        panel = draw_panel(cv2, width, scale, status, current is not None,
                           steady_cues(recent), focus, flagged_rep)
        canvas = np.vstack([frame, panel])
        if writer is None:
            writer = open_writer(cv2, out_path, fps, (canvas.shape[1], canvas.shape[0]))
        writer.write(canvas)
        frame_index += 1

    cap.release()
    if writer is not None:
        writer.release()
    print(f"Target movement: {targets.source}")
    return out_path if writer is not None else None
