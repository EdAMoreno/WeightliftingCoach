"""Loader for the UCI Weight Lifting Exercises (WLE) dataset: extra curl data."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import (IMU_FEATURES, RAW_IMU, imu_rep_features, remove_gyro_bias,
                      segment_reps, smooth)

CLASS_LABELS = {  # classe -> (correct, fault)
    "A": (1, ""), "B": (0, "elbow_drift"), "C": (0, "partial_range"),
    "D": (0, "partial_lowering"), "E": (0, "swing"),
}
NOMINAL_RATE = 45.0     # Hz, from the paper; used when timestamps are unusable
GAP_S = 1.0             # split a set where the recording jumps by more than this
RAW_AXIS_FEATURES = [f"{name}_{stat}" for name in RAW_IMU.values()
                     for stat in ("mean", "std", "min", "max")]
FILE_PATTERNS = ("*weight_lifting_exercises*.csv", "*biceps_curl*.csv", "pml-training*.csv")


# ---- Reading the file ----

def find_uci_file(root):
    """The WLE CSV somewhere under root, or None."""
    root = Path(root)
    found = {p for pattern in FILE_PATTERNS for p in root.glob(f"**/{pattern}")}
    if not found:
        return None
    return min(found, key=lambda p: (p.name.lower().startswith("example"), -p.stat().st_size))


def read_wle_csv(path):
    """The CSV as a DataFrame."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for skip, line in enumerate(f):
            if "user_name" in line and "classe" in line:
                break
        else:
            skip = 0
    return pd.read_csv(path, skiprows=skip, low_memory=False)


def sensor_columns(df, sensor):
    """(accel x/y/z, gyro x/y/z) column names for one sensor."""
    accel = [f"accel_{sensor}_{a}" for a in "xyz"]
    gyro = [f"gyros_{sensor}_{a}" for a in "xyz"]
    missing = [c for c in accel + gyro if c not in df.columns]
    if missing:
        raise SystemExit(f"UCI WLE file has no {missing}; is this the right file?")
    return accel, gyro


# ---- Units, timing and reps ----

def set_clock(part):
    """Seconds from the start of the set, from the file's timestamps when usable."""
    n = len(part)
    even = np.arange(n) / NOMINAL_RATE
    if {"raw_timestamp_part_1", "raw_timestamp_part_2"} <= set(part.columns):
        t = (pd.to_numeric(part["raw_timestamp_part_1"], errors="coerce").to_numpy(float)
             + pd.to_numeric(part["raw_timestamp_part_2"], errors="coerce").to_numpy(float)
             * 1e-6)
        if np.isfinite(t).all() and n > 10:
            t = t - t[0]
            steps = np.diff(t)
            rate = 1.0 / np.median(steps[steps > 0]) if (steps > 0).any() else 0
            if (steps >= 0).mean() > 0.99 and 10 <= rate <= 200:
                return t, "timestamps"
    return even, f"even {NOMINAL_RATE:.0f} Hz"


def accel_scale(accel):
    """Sensor counts per g: the median magnitude (the arm is mostly not accelerating)."""
    scale = float(np.nanmedian(np.linalg.norm(accel, axis=1)))
    return scale if scale > 0 else 1.0


def gyro_in_radians(gyro):
    """True when the gyro values are rad/s: a curl peaks at a few hundred deg/s, which is only a few rad/s."""
    return float(np.nanpercentile(np.abs(gyro), 99)) < 20


def forearm_tilt(imu):
    """Angle (deg) between gravity now and gravity at rest (arm still, hanging)."""
    t = imu["t_s"].to_numpy(float)
    fs = 1.0 / np.median(np.diff(t))
    accel = imu[["ax_g", "ay_g", "az_g"]].to_numpy(float)
    slow = np.column_stack([smooth(accel[:, i], max(1, int(0.2 * fs))) for i in range(3)])
    gyro = np.linalg.norm(imu[["gx_dps", "gy_dps", "gz_dps"]].to_numpy(float), axis=1)
    head = max(int(0.5 * fs), min(len(t), int(3.0 * fs)))
    win = max(1, int(0.5 * fs))
    still = pd.Series(gyro[:head]).rolling(win, min_periods=1).mean().to_numpy()
    end = int(np.argmin(still)) + 1
    ref = slow[max(0, end - win):end].mean(axis=0)
    cos = (slow @ ref) / (np.linalg.norm(slow, axis=1) * np.linalg.norm(ref) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def set_reps(imu):
    """[(t_start, t_end)] of each rep in one set, from the forearm tilt."""
    t = imu["t_s"].to_numpy(float)
    tilt = forearm_tilt(imu)
    return [(float(t[a]), float(t[b])) for a, b in segment_reps(t, tilt, rest="low")]


# ---- Dataset rows ----

def uci_rows(path, sensor="forearm", filtering=True, verbose=True):
    """Dataset rows (one per rep) from the UCI WLE file, in build_dataset's format."""
    from imu_filter import CHANNELS, clean_imu

    # Read the chosen sensor's columns
    df = read_wle_csv(path)
    if "user_name" not in df.columns or "classe" not in df.columns:
        raise SystemExit(f"{path} has no user_name / classe columns; is it the UCI WLE file?")
    accel_cols, gyro_cols = sensor_columns(df, sensor)
    for c in accel_cols + gyro_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna(subset=accel_cols + gyro_cols)
    if verbose:
        print(f"UCI WLE: {len(df)} samples, {df['user_name'].nunique()} people, "
              f"{sensor} sensor")
        if Path(path).name.lower().startswith("example") or len(df) < 15000:
            print("  ! This looks like the small EXAMPLE file (about a tenth of the data, "
                  "with most person/class sets missing or cut short). Use the full file "
                  "for training: download pml-training.csv, see the README.")

    # Unit conversion: accel to g (per person), gyro to deg/s
    radians = gyro_in_radians(df[gyro_cols].to_numpy(float))
    scales = {user: accel_scale(g[accel_cols].to_numpy(float))
              for user, g in df.groupby("user_name")}
    if verbose:
        print(f"  units: gyro {'rad/s -> deg/s' if radians else 'already deg/s'}; "
              f"accel counts per g {min(scales.values()):.0f}-{max(scales.values()):.0f} "
              "(per person)")

    rows = []
    # One set per person and class: clean it, find reps, measure each
    for (user, classe), part in df.groupby(["user_name", "classe"], sort=True):
        classe = str(classe).strip().upper()
        if classe not in CLASS_LABELS:
            continue
        correct, fault = CLASS_LABELS[classe]
        sort_cols = [c for c in ("raw_timestamp_part_1", "raw_timestamp_part_2")
                     if c in part.columns]
        part = part.sort_values(sort_cols) if sort_cols else part
        t, clock = set_clock(part)
        accel = part[accel_cols].to_numpy(float) / scales[user]
        gyro = part[gyro_cols].to_numpy(float)
        gyro = np.degrees(gyro) if radians else gyro
        raw = pd.DataFrame(np.column_stack([t, accel, gyro]), columns=["t_s", *CHANNELS])
        rate = round(1.0 / np.median(np.diff(t)))
        breaks = np.flatnonzero(np.diff(t) > GAP_S) + 1
        reps_here = 0
        edges = [0, *breaks.tolist(), len(raw)]
        # Continuous stretches only (the file has jumps in time)
        for stretch in (raw.iloc[a:b] for a, b in zip(edges[:-1], edges[1:])):
            if len(stretch) < 3 * rate:
                continue
            imu = (clean_imu(stretch, rate=rate, cutoff_hz=min(15.0, rate / 2 - 1))
                   if filtering else stretch.reset_index(drop=True))
            imu = imu.dropna(subset=list(CHANNELS)).reset_index(drop=True)
            imu, _ = remove_gyro_bias(imu)
            for t_start, t_end in set_reps(imu):
                features = imu_rep_features(imu, t_start, t_end)
                for f in RAW_AXIS_FEATURES:
                    features[f] = np.nan
                reps_here += 1
                rows.append({"source": "uci_wle", "session": f"uci_{user}_{classe}",
                             "person": f"uci_{user}", "exercise": "curl", "camera": "none",
                             "label": correct, "fault": fault, "direction": "",
                             "lighting": "", "rep": reps_here, "side": "",
                             "t_start": t_start, "t_end": t_end, **features})
        if verbose:
            what = "correct" if correct else fault
            print(f"  {user:9s} class {classe} ({what:16s}): {reps_here:2d} reps  [{clock}]")
    return rows


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file", nargs="?", help="UCI WLE CSV (default: found in this folder)")
    parser.add_argument("--sensor", default="forearm",
                        choices=["forearm", "arm", "belt", "dumbbell"])
    parser.add_argument("--no-filter", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    path = Path(args.file) if args.file else find_uci_file(Path(__file__).resolve().parent)
    if path is None or not path.exists():
        raise SystemExit("UCI WLE file not found. Download it from "
                         "https://archive.ics.uci.edu/dataset/273 and put the CSV here.")
    rows = uci_rows(path, args.sensor, filtering=not args.no_filter)
    table = pd.DataFrame(rows)
    if table.empty:
        raise SystemExit("No reps found.")
    print(f"\n{len(table)} reps: "
          + ", ".join(f"{k or 'correct'} {v}" for k, v in
                      table["fault"].value_counts().sort_index().items()))
    shown = [f for f in IMU_FEATURES if f not in RAW_AXIS_FEATURES][:5]
    print(table.groupby(table["fault"].replace("", "correct"))[shown].median().round(2)
          .to_string())


if __name__ == "__main__":
    main()
