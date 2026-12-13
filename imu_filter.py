"""Clean up a recorded IMU stream: fill short gaps, remove spikes, low-pass filter."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

RATE_HZ = 100.0
MAX_GAP_S = 0.10      # fill gaps up to 100 ms (about 10 dropped samples)
CUTOFF_HZ = 15.0
MEDIAN_SAMPLES = 3
CHANNELS = ["ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"]


def clean_imu(raw, rate=RATE_HZ, max_gap_s=MAX_GAP_S, cutoff_hz=CUTOFF_HZ,
              median=MEDIAN_SAMPLES):
    """raw: DataFrame with t_s and CHANNELS (as imu_raw.csv). Returns a cleaned copy."""
    from scipy.signal import butter, filtfilt

    df = raw.dropna(subset=["t_s"]).sort_values("t_s").drop_duplicates("t_s")
    if len(df) < 10:
        return pd.DataFrame(columns=["t_s", *CHANNELS, "filled"])
    # 1. Even 100 Hz timeline, keeping only gaps short enough to fill
    t = df["t_s"].to_numpy(float)
    step = 1.0 / rate
    grid = np.arange(np.ceil(t[0] / step) * step, t[-1] + step / 2, step)

    nxt = np.clip(np.searchsorted(t, grid), 1, len(t) - 1)
    gap = t[nxt] - t[nxt - 1]
    keep = gap <= max_gap_s
    near = np.minimum(np.abs(t[nxt] - grid), np.abs(grid - t[nxt - 1]))
    grid, near = grid[keep], near[keep]
    if len(grid) < 10:
        return pd.DataFrame(columns=["t_s", *CHANNELS, "filled"])

    # 2. Fill short gaps by interpolation (marked 'filled')
    out = pd.DataFrame({"t_s": grid})
    for c in CHANNELS:
        out[c] = np.interp(grid, t, df[c].to_numpy(float))
    out["filled"] = (near > 0.75 * step).astype(int)

    # 3-4. Per continuous stretch: median (spikes), then zero-phase low-pass
    breaks = np.flatnonzero(np.diff(grid) > 1.5 * step) + 1
    b, a = butter(2, cutoff_hz / (rate / 2.0))
    pad = 3 * max(len(a), len(b))
    for segment in np.split(np.arange(len(grid)), breaks):
        if len(segment) < 3:
            continue
        idx = out.index[segment]
        for c in CHANNELS:
            v = out.loc[idx, c]
            if median > 1:
                v = v.rolling(median, center=True, min_periods=1).median()
            v = v.to_numpy(float)
            if len(v) > pad:
                v = filtfilt(b, a, v)
            out.loc[idx, c] = v
    return out


def save_clean(session, rate=RATE_HZ, max_gap_s=MAX_GAP_S, cutoff_hz=CUTOFF_HZ):
    """Read session/imu_raw.csv, write session/imu.csv (cleaned). Returns the frame."""
    session = Path(session)
    raw = pd.read_csv(session / "imu_raw.csv")
    clean = clean_imu(raw, rate, max_gap_s, cutoff_hz)
    fmt = {c: "{:.5f}".format for c in CHANNELS}
    with open(session / "imu.csv", "w", newline="") as f:
        f.write(",".join(["t_s", *CHANNELS, "filled"]) + "\n")
        for row in clean.itertuples(index=False):
            f.write(f"{row.t_s:.5f}," + ",".join(fmt[c](getattr(row, c)) for c in CHANNELS)
                    + f",{int(row.filled)}\n")
    return clean


def summary(raw, clean):
    """One line describing what the cleaning did."""
    if clean.empty:
        return "  filter: too little IMU data to clean"
    filled = int(clean["filled"].sum())
    return (f"  filter: {len(raw)} raw -> {len(clean)} samples at {RATE_HZ:.0f} Hz, "
            f"{filled} filled across dropped samples ({filled / len(clean):.1%}), "
            f"low-pass {CUTOFF_HZ:.0f} Hz")


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description="Re-clean the IMU data of recorded sessions.")
    parser.add_argument("sessions", nargs="+", help="session folders (with imu_raw.csv)")
    parser.add_argument("--cutoff", type=float, default=CUTOFF_HZ, help="low-pass cutoff (Hz)")
    parser.add_argument("--max-gap", type=float, default=MAX_GAP_S,
                        help="longest gap to fill (s)")
    return parser.parse_args()


def main():
    args = parse_args()
    for s in args.sessions:
        s = Path(s)
        if not (s / "imu_raw.csv").exists():
            print(f"{s}: no imu_raw.csv (recorded before filtering was added); skipped")
            continue
        clean = save_clean(s, cutoff_hz=args.cutoff, max_gap_s=args.max_gap)
        print(f"{s.name}:\n{summary(pd.read_csv(s / 'imu_raw.csv'), clean)}")


if __name__ == "__main__":
    main()
