"""Shared feature code for the rehab coach model."""

import math
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

# ---- Joint angles ----
# (same definitions as pose_angles.py, kept here so this file does not
# depend on what that script is named on your machine)

JOINTS = {  # MediaPipe pose landmark indices: (left, right)
    "shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16),
    "hip": (23, 24), "knee": (25, 26), "ankle": (27, 28),
}
EARS = (7, 8)
ANGLE_COLUMNS = ["elbow_deg", "knee_deg", "hip_deg", "torso_lean_deg", "upper_arm_deg"]
MIN_VISIBILITY = 0.5

ANGLE3D_SIDE = ["elbow3d_deg", "upper_arm3d_deg", "arm_plane3d_deg",
                "wrist_height3d", "shrug3d"]
ANGLE3D_BODY = ["trunk_lean3d_deg", "shoulder_tilt3d_deg"]
WORLD_COLUMNS = ([f"{s}_{c}" for s in ("left", "right") for c in ANGLE3D_SIDE]
                 + ANGLE3D_BODY)
TEMPO_FEATURES = {"duration_s", "lift_fraction", "pose_peak_speed", "pose_sparc"}


def has_3d(df):
    """True if a per-frame angle table includes the 3D (world landmark) columns."""
    return WORLD_COLUMNS[0] in df.columns


def angle_at(a, b, c):
    """Angle ABC in degrees (at vertex b) between 2D points."""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1, n2 = math.hypot(*v1), math.hypot(*v2)
    if n1 == 0 or n2 == 0:
        return None
    cos = (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def compute_angles(points):
    """points: joint name -> (x, y) in pixels, or None if not visible."""
    def angle(a, b, c):
        if points[a] is None or points[b] is None or points[c] is None:
            return None
        return angle_at(points[a], points[b], points[c])

    lean = None
    if points["hip"] and points["shoulder"]:
        hip = points["hip"]
        lean = angle_at((hip[0], hip[1] - 100.0), hip, points["shoulder"])
    return {
        "elbow_deg": angle("shoulder", "elbow", "wrist"),
        "knee_deg": angle("hip", "knee", "ankle"),
        "hip_deg": angle("shoulder", "hip", "knee"),
        "torso_lean_deg": lean,
        "upper_arm_deg": angle("hip", "shoulder", "elbow"),
    }


def _unit(v):
    """Unit vector, or None for a zero vector."""
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else None


def _angle3(u, v):
    """Angle between two 3D vectors (deg)."""
    u, v = _unit(u), _unit(v)
    if u is None or v is None:
        return np.nan
    return math.degrees(math.acos(float(np.clip(u @ v, -1.0, 1.0))))


def world_angles_from_array(pts, visible):
    """3D measures for one frame."""
    pts = np.asarray(pts, float)
    out = dict.fromkeys(WORLD_COLUMNS, np.nan)
    up_cam = np.array([0.0, -1.0, 0.0])
    ls, rs = JOINTS["shoulder"]
    lh, rh = JOINTS["hip"]

    # Body frame: shoulder line and the torso's up direction
    both_shoulders = bool(visible[ls] and visible[rs])
    shoulder_vec = pts[rs] - pts[ls]
    shoulder_width = float(np.linalg.norm(shoulder_vec))
    if shoulder_width < 1e-6:
        both_shoulders = False

    up = None
    if both_shoulders and visible[lh] and visible[rh]:
        up = _unit((pts[ls] + pts[rs]) / 2 - (pts[lh] + pts[rh]) / 2)
    if both_shoulders:
        out["shoulder_tilt3d_deg"] = math.degrees(math.asin(float(np.clip(
            (pts[rs][1] - pts[ls][1]) / shoulder_width, -1.0, 1.0))))

    # Per arm: trunk lean, shrug, arm raise, arm direction, elbow, wrist height
    for index, side in enumerate(("left", "right")):
        s, e, w, h = (JOINTS[j][index] for j in ("shoulder", "elbow", "wrist", "hip"))
        side_up = up
        if side_up is None and visible[s] and visible[h]:
            side_up = _unit(pts[s] - pts[h])
        if side_up is not None and np.isnan(out["trunk_lean3d_deg"]):
            out["trunk_lean3d_deg"] = _angle3(side_up, up_cam)
        if side_up is None:
            side_up = up_cam

        lateral = forward = None
        if both_shoulders:
            lateral = _unit(shoulder_vec - (shoulder_vec @ side_up) * side_up)
            forward = _unit(np.cross(side_up, lateral)) if lateral is not None else None
            ear = EARS[index]
            if visible[ear] and visible[s]:
                out[f"{side}_shrug3d"] = float((pts[ear] - pts[s]) @ side_up) / shoulder_width

        if not (visible[s] and visible[e]):
            continue
        # Upper arm: raise height and direction (side vs forward)
        upper = pts[e] - pts[s]
        out[f"{side}_upper_arm3d_deg"] = _angle3(upper, -side_up)
        if lateral is not None and forward is not None:
            flat = upper - (upper @ side_up) * side_up
            if np.linalg.norm(flat) >= 0.25 * np.linalg.norm(upper):
                outward = lateral if side == "right" else -lateral
                out[f"{side}_arm_plane3d_deg"] = math.degrees(math.atan2(
                    abs(float(flat @ forward)), float(flat @ outward)))
        if not visible[w]:
            continue
        # Forearm: elbow angle and wrist height
        fore = pts[w] - pts[e]
        out[f"{side}_elbow3d_deg"] = _angle3(pts[s] - pts[e], fore)
        arm_len = float(np.linalg.norm(upper) + np.linalg.norm(fore))
        if arm_len > 1e-6:
            out[f"{side}_wrist_height3d"] = float((pts[w] - pts[s]) @ side_up) / arm_len
    return out


def world_angles(world_landmarks, image_landmarks):
    """3D measures from one MediaPipe result (world + image landmarks)."""
    pts = np.array([[lm.x, lm.y, lm.z] for lm in world_landmarks], float)
    visible = [lm.visibility >= MIN_VISIBILITY for lm in image_landmarks]
    return world_angles_from_array(pts, visible)


# ---- Exercises ----

EXERCISES = {
    "curl":          {"angle": "elbow_deg",     "rest": "high", "side": "auto"},
    "arm_abduction": {"angle": "upper_arm_deg", "rest": "low",  "side": "auto"},
    "arm_vw":        {"angle": "upper_arm_deg", "rest": "high", "side": "auto"},
}

SHAPE_POINTS = 9          # samples of each angle's time-normalized curve (odd, so mid-rep is one)
MIN_ROM_DEG = 20.0        # smaller movements are not counted as reps


# ---- Pose tracking ----

def side_points(landmarks, index, width, height):
    """Pixel coordinates for one body side (0 = left, 1 = right); None if hidden."""
    points = {}
    for name, pair in JOINTS.items():
        lm = landmarks[pair[index]]
        points[name] = ((lm.x * width, lm.y * height)
                        if lm.visibility >= MIN_VISIBILITY else None)
    return points


def frame_angles(result, width, height):
    """All per-frame angle columns (2D both sides + 3D) for one MediaPipe result."""
    row = {}
    for prefix in ("left_", "right_"):
        row.update({prefix + c: np.nan for c in ANGLE_COLUMNS})
    row.update(dict.fromkeys(WORLD_COLUMNS, np.nan))
    if not result.pose_landmarks:
        return row
    landmarks = result.pose_landmarks[0]
    for index, prefix in ((0, "left_"), (1, "right_")):
        angles = compute_angles(side_points(landmarks, index, width, height))
        row.update({prefix + k: (np.nan if v is None else v) for k, v in angles.items()})
    world = getattr(result, "pose_world_landmarks", None)
    if world:
        row.update(world_angles(world[0], landmarks))
    return row


def extract_pose_angles(video_path, model_path, progress=False):
    """Run MediaPipe Pose on a video, measuring both sides of the body."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.VIDEO)
    rows = []
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        frame_index = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, int(frame_index * 1000 / fps))
            height, width = frame.shape[:2]
            row = {"frame": frame_index, "t_s": frame_index / fps}
            row.update(frame_angles(result, width, height))
            rows.append(row)
            frame_index += 1
            if progress and frame_index % 500 == 0:
                print(f"    {frame_index}/{total_frames} frames", flush=True)
    cap.release()
    return pd.DataFrame(rows)


def pick_side(df, primary, side="auto"):
    """Plain angle columns for one body side of df (left_/right_ columns)."""
    if "left_" + primary not in df.columns:
        return df, "single"
    if side == "auto":
        best, best_range = "right", -1.0
        for candidate in ("left", "right"):
            values = df[f"{candidate}_{primary}"].to_numpy(float)
            ok = ~np.isnan(values)
            if ok.mean() < 0.5:
                continue
            spread = np.nanpercentile(values, 95) - np.nanpercentile(values, 5)
            if spread > best_range:
                best, best_range = candidate, spread
        side = best
    other = "left" if side == "right" else "right"
    out = df[["frame", "t_s"]].copy() if "frame" in df else df[["t_s"]].copy()
    for column in ANGLE_COLUMNS:
        out[column] = df[f"{side}_{column}"].to_numpy(float)
    nan = np.full(len(df), np.nan)
    for column in ANGLE3D_SIDE:
        for name, which in ((column, side), (f"other_{column}", other)):
            key = f"{which}_{column}"
            out[name] = df[key].to_numpy(float) if key in df else nan
    for column in ANGLE3D_BODY:
        out[column] = df[column].to_numpy(float) if column in df else nan
    return out, side


def fill_gaps(values, max_gap=15):
    """Linearly interpolate short NaN gaps (dropped pose frames)."""
    series = pd.Series(values, dtype=float)
    return series.interpolate(limit=max_gap, limit_area="inside").to_numpy()


def smooth(values, window):
    """Moving average with edge padding."""
    if window <= 1:
        return values
    kernel = np.ones(window) / window
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")


# ---- Rep segmentation ----

def segment_reps(t_s, angle, rest="low", min_rom=MIN_ROM_DEG, min_period_s=0.8):
    """Split a session into reps using one joint angle."""
    from scipy.signal import find_peaks

    t_s = np.asarray(t_s, float)
    angle = fill_gaps(angle)
    valid = ~np.isnan(angle)
    if valid.sum() < 10:
        return []
    angle = np.interp(np.arange(len(angle)), np.flatnonzero(valid), angle[valid])
    dt = np.median(np.diff(t_s)) if len(t_s) > 1 else 1 / 30
    signal = smooth(angle, max(1, int(round(0.2 / dt))))
    activity = signal if rest == "low" else -signal
    distance = max(1, int(round(min_period_s / dt)))
    peaks, _ = find_peaks(activity, prominence=min_rom, distance=distance)
    if len(peaks) == 0:
        return []

    bounds = [int(np.argmin(activity[:peaks[0] + 1]))]
    for a, b in zip(peaks[:-1], peaks[1:]):
        bounds.append(a + int(np.argmin(activity[a:b + 1])))
    bounds.append(peaks[-1] + int(np.argmin(activity[peaks[-1]:])))

    reps = []
    for i, peak in enumerate(peaks):
        start, end = bounds[i], bounds[i + 1]
        rom = activity[peak] - max(activity[start], activity[end])
        if rom < min_rom * 0.75:
            continue
        threshold_start = activity[start] + 0.1 * (activity[peak] - activity[start])
        threshold_end = activity[end] + 0.1 * (activity[peak] - activity[end])
        moving = np.flatnonzero(activity[start:peak + 1] >= threshold_start)
        start = max(start, start + int(moving[0]) - 1)
        moving = np.flatnonzero(activity[peak:end + 1] >= threshold_end)
        end = min(end, peak + int(moving[-1]) + 1)
        if end - start >= 3:
            reps.append((start, end))
    return reps


# ---- Per-rep features: pose ----

def sparc(speed, fs, fc=10.0, amp_th=0.05, padlevel=4):
    """Spectral arc length smoothness (Balasubramanian et al. 2015)."""
    speed = np.asarray(speed, float)
    if len(speed) < 4 or not np.any(speed):
        return np.nan
    nfft = int(2 ** (math.ceil(math.log2(len(speed))) + padlevel))
    freqs = np.arange(nfft) * fs / nfft
    mag = np.abs(np.fft.fft(speed, nfft))
    mag = mag / mag.max()
    keep = freqs <= fc
    freqs, mag = freqs[keep], mag[keep]
    above = np.flatnonzero(mag >= amp_th)
    freqs, mag = freqs[above[0]:above[-1] + 1], mag[above[0]:above[-1] + 1]
    if len(freqs) < 2:
        return 0.0
    df = np.diff(freqs) / (freqs[-1] - freqs[0])
    return float(-np.sum(np.sqrt(df ** 2 + np.diff(mag) ** 2)))


def main_peak(t_s, main):
    """Index of the movement's peak (furthest from the start) in one rep, or None."""
    main = fill_gaps(main)
    ok = ~np.isnan(main)
    if ok.sum() < 6:
        return None
    main = np.interp(np.arange(len(main)), np.flatnonzero(ok), main[ok])
    return int(np.argmax(np.abs(main - main[0])))


def pose_rep_features(t_s, angles, primary):
    """Features from one rep's 2D pose angles. angles: column -> 1D array."""
    t_s = np.asarray(t_s, float)
    out = {"duration_s": float(t_s[-1] - t_s[0])}
    grid = np.linspace(0.0, 1.0, SHAPE_POINTS)
    phase = (t_s - t_s[0]) / max(t_s[-1] - t_s[0], 1e-6)
    for column in ANGLE_COLUMNS:
        values = fill_gaps(angles[column])
        ok = ~np.isnan(values)
        name = column.replace("_deg", "")
        if ok.sum() < max(3, 0.5 * len(values)):
            for stat in ("mean", "std", "min", "max", "range"):
                out[f"{name}_{stat}"] = np.nan
            for i in range(SHAPE_POINTS):
                out[f"{name}_shape{i}"] = np.nan
            continue
        v = values[ok]
        out[f"{name}_mean"] = float(v.mean())
        out[f"{name}_std"] = float(v.std())
        out[f"{name}_min"] = float(v.min())
        out[f"{name}_max"] = float(v.max())
        out[f"{name}_range"] = float(v.max() - v.min())
        shape = np.interp(grid, phase[ok], v)
        for i, s in enumerate(shape):
            out[f"{name}_shape{i}"] = float(s)

    main = fill_gaps(angles[primary])
    ok = ~np.isnan(main)
    if ok.sum() >= 6:
        main = np.interp(np.arange(len(main)), np.flatnonzero(ok), main[ok])
        dt = np.median(np.diff(t_s))
        speed = np.abs(np.gradient(main, dt))
        peak = int(np.argmax(np.abs(main - main[0])))
        out["lift_fraction"] = float(phase[peak])
        out["pose_peak_speed"] = float(speed.max())
        out["pose_sparc"] = sparc(speed, 1.0 / dt)
    else:
        out["lift_fraction"] = out["pose_peak_speed"] = out["pose_sparc"] = np.nan
    return out


def _column(part, name):
    """One column of a rep as floats, short gaps filled (all NaN if missing)."""
    if name in part:
        return fill_gaps(part[name].to_numpy(float))
    return np.full(len(part), np.nan)


def _enough(values):
    """True when at least 3 values, and half of them, are present."""
    return (~np.isnan(values)).sum() >= max(3, 0.5 * len(values))


def _at(values, index):
    """Value at index, or the median of the nearest few frames if it is missing."""
    if index is None:
        return np.nan
    if not np.isnan(values[index]):
        return float(values[index])
    window = values[max(0, index - 3):index + 4]
    return float(np.nanmedian(window)) if np.any(~np.isnan(window)) else np.nan


def pose3d_rep_features(part, peak):
    """Features from one rep's 3D measures (columns made by pick_side)."""
    out = {}
    for column in ANGLE3D_SIDE:
        name = column.replace("_deg", "")
        v = _column(part, column)
        if not _enough(v):
            for stat in ("min", "max", "range", "at_peak"):
                out[f"{name}_{stat}"] = np.nan
            continue
        out[f"{name}_min"] = float(np.nanmin(v))
        out[f"{name}_max"] = float(np.nanmax(v))
        out[f"{name}_range"] = float(np.nanmax(v) - np.nanmin(v))
        out[f"{name}_at_peak"] = _at(v, peak)

    lean = _column(part, "trunk_lean3d_deg")
    ok = _enough(lean)
    out["trunk_lean3d_max"] = float(np.nanmax(lean)) if ok else np.nan
    out["trunk_lean3d_range"] = float(np.nanmax(lean) - np.nanmin(lean)) if ok else np.nan
    tilt = _column(part, "shoulder_tilt3d_deg")
    ok = _enough(tilt)
    out["shoulder_tilt3d_absmax"] = float(np.nanmax(np.abs(tilt))) if ok else np.nan
    out["shoulder_tilt3d_range"] = float(np.nanmax(tilt) - np.nanmin(tilt)) if ok else np.nan

    for column in ("upper_arm3d_deg", "elbow3d_deg", "wrist_height3d"):
        name = column.replace("_deg", "")
        a, b = _column(part, column), _column(part, f"other_{column}")
        both = ~np.isnan(a) & ~np.isnan(b)
        out[f"asym_{name}"] = (float(np.mean(np.abs(a[both] - b[both])))
                               if both.sum() >= max(3, 0.5 * len(a)) else np.nan)
    other = _column(part, "other_upper_arm3d_deg")
    out["other_upper_arm3d_range"] = (float(np.nanmax(other) - np.nanmin(other))
                                      if _enough(other) else np.nan)
    return out


# ---- Per-rep features: wrist IMU ----

RAW_IMU = {"ax_g": "accel_x", "ay_g": "accel_y", "az_g": "accel_z",
           "gx_dps": "gyro_x", "gy_dps": "gyro_y", "gz_dps": "gyro_z"}

IMU_QUALITY = {
    "accel_tilt_range":   "forearm range of motion from the accelerometer (deg)",
    "accel_ldlj":         "jerkiness from the accelerometer (LDLJ-A; higher = smoother)",
    "accel_mag_std":      "bursts of acceleration (g)",
    "gyro_mag_peak":      "peak rotation speed (deg/s)",
    "gyro_mag_mean":      "average rotation speed (deg/s)",
    "gyro_peak_ratio":    "sudden swing: peak vs average rotation speed",
    "gyro_sparc":         "smoothness from the gyroscope (SPARC; closer to 0 = smoother)",
    "gyro_axis_purity":   "rotation in one plane (1 = clean hinge, lower = twisting)",
    "gyro_lower_vs_lift": "lowering vs lifting speed (>1 = dropping the weight, <1 = jerking it up)",
    "gyro_tremor_frac":   "shaking: share of rotation energy at 4-12 Hz",
}

IMU_FEATURES = ([f"{name}_{stat}" for name in RAW_IMU.values()
                 for stat in ("mean", "std", "min", "max")] + list(IMU_QUALITY))


def ldlj_accel(accel, fs):
    """Log dimensionless jerk from acceleration (LDLJ-A, Melendez-Calderon et al.)."""
    a = accel - accel.mean(axis=0)
    peak = np.max(np.linalg.norm(a, axis=1))
    if peak <= 0 or len(a) < 4:
        return np.nan
    jerk = np.gradient(a, 1.0 / fs, axis=0)
    duration = len(a) / fs
    integral = np.sum(np.sum(jerk ** 2, axis=1)) / fs
    value = duration * integral / peak ** 2
    return float(-np.log(value)) if value > 0 else np.nan


def imu_rep_features(imu, t_start, t_end):
    """Features from the wrist IMU between t_start and t_end (seconds)."""
    from scipy.signal import welch

    out = dict.fromkeys(IMU_FEATURES, np.nan)
    if imu is None:
        return out
    window = imu[(imu["t_s"] >= t_start) & (imu["t_s"] <= t_end)]
    if len(window) < 8:
        return out
    # Raw axis statistics
    for column, name in RAW_IMU.items():
        v = window[column].to_numpy(float)
        out[f"{name}_mean"] = float(v.mean())
        out[f"{name}_std"] = float(v.std())
        out[f"{name}_min"] = float(v.min())
        out[f"{name}_max"] = float(v.max())

    # Resample onto an even time grid
    t = window["t_s"].to_numpy(float)
    fs = 1.0 / np.median(np.diff(t))
    grid = np.arange(t[0], t[-1], 1.0 / fs)
    if len(grid) < 8:
        return out
    accel = np.column_stack([np.interp(grid, t, window[c]) for c in ("ax_g", "ay_g", "az_g")])
    gyro = np.column_stack([np.interp(grid, t, window[c]) for c in ("gx_dps", "gy_dps", "gz_dps")])
    gyro_mag = np.linalg.norm(gyro, axis=1)

    # Forearm tilt from gravity, jerkiness
    slow = np.column_stack([smooth(accel[:, i], max(1, int(0.2 * fs))) for i in range(3)])
    ref = slow[:max(1, int(0.1 * fs))].mean(axis=0)
    cos = (slow @ ref) / (np.linalg.norm(slow, axis=1) * np.linalg.norm(ref) + 1e-9)
    tilt = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    out["accel_tilt_range"] = float(tilt.max())
    out["accel_ldlj"] = ldlj_accel(accel, fs)
    out["accel_mag_std"] = float(np.linalg.norm(accel, axis=1).std())

    # Rotation speed: peak, swing and smoothness
    out["gyro_mag_peak"] = float(gyro_mag.max())
    out["gyro_mag_mean"] = float(gyro_mag.mean())
    out["gyro_peak_ratio"] = float(gyro_mag.max() / max(gyro_mag.mean(), 1e-6))
    out["gyro_sparc"] = sparc(gyro_mag, fs, fc=min(10.0, fs / 2 - 0.5))

    # Rotation in one plane (1 = clean hinge)
    eigen = np.linalg.eigvalsh(gyro.T @ gyro)
    out["gyro_axis_purity"] = float(eigen[-1] / max(eigen.sum(), 1e-9))

    # Lowering vs lifting speed (split at the top of the rep)
    turn = int(np.argmax(tilt))
    if 2 <= turn <= len(gyro_mag) - 3:
        out["gyro_lower_vs_lift"] = float(gyro_mag[turn:].mean()
                                          / max(gyro_mag[:turn].mean(), 1e-6))

    # Tremor: share of rotation energy at 4-12 Hz
    top = min(12.0, fs / 2 - 0.5)
    if top > 4.0:
        freqs, power = welch(gyro_mag - gyro_mag.mean(), fs=fs,
                             nperseg=min(len(gyro_mag), 128))
        band = (freqs >= 0.3) & (freqs <= top)
        total = power[band].sum()
        if total > 0:
            out["gyro_tremor_frac"] = float(power[(freqs >= 4.0) & (freqs <= top)].sum() / total)
    return out


# ---- Plain-language names for the features ----

POSE_DESCRIPTIONS = {
    "elbow_range": "elbow range of motion (deg)",
    "elbow_min": "most bent elbow angle (deg)",
    "elbow_max": "straightest elbow angle (deg)",
    "upper_arm_range": "upper arm movement, e.g. elbow drifting (deg)",
    "upper_arm_max": "arm raise height (deg)",
    "torso_lean_range": "torso movement (deg)",
    "torso_lean_max": "torso lean (deg)",
    "duration_s": "rep time (s)",
    "lift_fraction": "share of the rep spent lifting",
    "pose_peak_speed": "peak joint speed from the camera (deg/s)",
    "pose_sparc": "smoothness from the camera (SPARC; closer to 0 = smoother)",
    "upper_arm3d_max": "arm raise height, 3D (deg; 90 = shoulder height)",
    "arm_plane3d_at_peak": "arm direction at the top (deg; 0 = out to the side, 90 = forward)",
    "elbow3d_min": "most bent elbow, 3D (deg)",
    "wrist_height3d_max": "wrist height at the top (arm lengths; 0 = shoulder level)",
    "shrug3d_min": "shoulder-to-ear gap at its smallest (lower = shrugging)",
    "shrug3d_range": "shoulder shrug during the rep (change in shoulder-to-ear gap)",
    "trunk_lean3d_max": "torso lean, 3D (deg)",
    "trunk_lean3d_range": "torso movement, 3D (deg)",
    "shoulder_tilt3d_absmax": "shoulders tilted (deg)",
    "asym_upper_arm3d": "difference between left and right arm height (deg)",
    "asym_elbow3d": "difference between left and right elbow bend (deg)",
}


def feature_info(name):
    """(sensor, description) for a feature name."""
    if name in IMU_QUALITY:
        return ("Accel" if name.startswith("accel") else "Gyro"), IMU_QUALITY[name]
    if name.startswith("accel_"):
        return "Accel", name.replace("_", " ") + " (g)"
    if name.startswith("gyro_"):
        return "Gyro", name.replace("_", " ") + " (deg/s)"
    return "Pose", POSE_DESCRIPTIONS.get(name, name.replace("_", " "))


def is_3d_feature(name):
    """True for features from the 3D (body-frame) measures."""
    return "3d" in name


# ---- Model building blocks ----

class DeviationFeatures(BaseEstimator, TransformerMixin):
    """Adds, for every feature, how far a rep is from a typical correct rep."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        good = X[np.asarray(y) == 1] if y is not None else X
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            median = np.nanmedian(good, axis=0)
            spread = 1.4826 * np.nanmedian(np.abs(good - median), axis=0)
        self.median_ = median
        self.scale_ = np.where(np.isfinite(spread) & (spread > 1e-9), spread, 1.0)
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return np.hstack([X, np.abs(X - self.median_) / self.scale_])


class DropEmpty(BaseEstimator, TransformerMixin):
    """Drops columns with fewer than two distinct values in the training data."""

    def fit(self, X, y=None):
        X = np.asarray(X, float)
        self.keep_ = np.array([np.unique(c[np.isfinite(c)]).size >= 2 for c in X.T], bool)
        if not self.keep_.any():
            self.keep_[:] = True
        return self

    def transform(self, X):
        return np.asarray(X, float)[:, self.keep_]


# ---- Whole-session helpers ----

SMOOTH_FRAMES = 5   # rolling median window (about 0.17 s at 30 fps)


def smooth_angle_table(df, frames=SMOOTH_FRAMES):
    """Remove single-frame pose glitches from a per-frame angle table."""
    cols = [c for c in df.columns
            if c.endswith("_deg") or c in WORLD_COLUMNS or c.endswith("3d")]
    if not cols or frames <= 1:
        return df
    out = df.copy()
    out[cols] = df[cols].rolling(frames, center=True, min_periods=frames // 2 + 1).median()
    return out


def session_reps(angles_df, imu, exercise, rep_bounds=None, side=None):
    """Feature rows for every rep in one session."""
    config = EXERCISES[exercise]
    primary = config["angle"]
    side = side or config["side"]
    angles_df = smooth_angle_table(angles_df)
    t_s = angles_df["t_s"].to_numpy(float)
    if rep_bounds is None:
        whole, _ = pick_side(angles_df, primary, side)
        rep_bounds = segment_reps(t_s, whole[primary].to_numpy(float), rest=config["rest"])
    rows = []
    for number, (start, end) in enumerate(rep_bounds, 1):
        start, end = max(0, int(start)), min(len(angles_df) - 1, int(end))
        if end - start < 3:
            continue
        part, used_side = pick_side(angles_df.iloc[start:end + 1], primary, side)
        angles = {c: part[c].to_numpy(float) for c in ANGLE_COLUMNS}
        if np.isnan(angles[primary]).mean() > 0.5:
            continue
        part_t = part["t_s"].to_numpy(float)
        row = {"rep": number, "side": used_side,
               "t_start": float(t_s[start]), "t_end": float(t_s[end])}
        row.update(pose_rep_features(part_t, angles, primary))
        row.update(pose3d_rep_features(part, main_peak(part_t, angles[primary])))
        row.update(imu_rep_features(imu, t_s[start], t_s[end]))
        rows.append(row)
    return rows


def remove_gyro_bias(imu, window_s=1.0, still_dps=3.0):
    """Subtract the gyroscope's constant offset, measured while the arm is still."""
    cols = ["gx_dps", "gy_dps", "gz_dps"]
    if imu is None or len(imu) < 20:
        return imu, None
    t = imu["t_s"].to_numpy(float)
    rate = (len(t) - 1) / max(t[-1] - t[0], 1e-6)
    n = max(10, int(window_s * rate))
    if len(imu) < n:
        return imu, None
    g = imu[cols]
    spread = g.rolling(n).std().max(axis=1)
    end = spread.idxmin()
    if pd.isna(spread[end]) or spread[end] > still_dps:
        return imu, None
    stop = imu.index.get_loc(end) + 1
    bias = g.iloc[stop - n:stop].mean()
    out = imu.copy()
    out[cols] = g - bias
    return out, bias.to_numpy()


def load_imu_csv(path, correct_bias=True):
    """imu.csv as a DataFrame (gyro offset removed), or None."""
    try:
        df = pd.read_csv(path)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None
    if not len(df):
        return None
    if correct_bias:
        df, _ = remove_gyro_bias(df)
    return df
