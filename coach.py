"""Rehab coach: per-rep feedback from pose, accelerometer and gyroscope.

Run: python coach.py   (feedback on the newest session; options: --help)
"""

import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd

from build_dataset import session_angles
from coaching import advice, coach_session
from features import (EXERCISES, IMU_QUALITY, POSE_DESCRIPTIONS, feature_info,
                      load_imu_csv, session_reps)

EXPLAINABLE = list(POSE_DESCRIPTIONS) + list(IMU_QUALITY)
FLAG_Z = 2.5          # how far from typical (in robust standard deviations) to flag
MAX_PER_SENSOR = 2

HINTS = {
    "curl": [
        ("elbow_range", lambda v: v < 90, "partial range of motion"),
        ("upper_arm_range", lambda v: v > 25, "elbow drifting forward"),
        ("torso_lean_range", lambda v: v > 10, "torso swinging"),
    ],
    "arm_abduction": [
        ("upper_arm_max", lambda v: v < 80, "arm not reaching shoulder height"),
        ("elbow_min", lambda v: v < 150, "elbow bending"),
        ("torso_lean_range", lambda v: v > 10, "leaning the torso"),
    ],
    "arm_vw": [
        ("torso_lean_range", lambda v: v > 10, "leaning the torso"),
        ("upper_arm_range", lambda v: v < 60, "small range of motion"),
    ],
}


def fmt(value):
    """Short number format for the report."""
    if abs(value) < 1:
        return f"{value:.2f}"
    return f"{value:.1f}" if abs(value) < 10 else f"{value:.0f}"


def deviations(rep, reference):
    """Sensor -> list of messages for measurements outside the typical range."""
    found = {"Pose": [], "Accel": [], "Gyro": []}
    for feature in EXPLAINABLE:
        if feature not in reference or pd.isna(rep.get(feature)):
            continue
        ref = reference[feature]
        z = (rep[feature] - ref["median"]) / ref["scale"]
        if abs(z) < FLAG_Z or abs(rep[feature] - ref["median"]) < 0.1 * abs(ref["median"]):
            continue
        sensor, description = feature_info(feature)
        found[sensor].append((abs(z), f"{description}: {fmt(rep[feature])} "
                                      f"(typical {fmt(ref['p10'])} to {fmt(ref['p90'])})"))
    return {s: [m for _, m in sorted(items, reverse=True)[:MAX_PER_SENSOR]]
            for s, items in found.items()}


def rule_hints(exercise, rep):
    """Simple pose rules, used when there is no trained model."""
    return [message for feature, test, message in HINTS.get(exercise, [])
            if not pd.isna(rep.get(feature, np.nan)) and test(rep[feature])]


def summary(table, primary, has_imu):
    """Session summary lines: range of motion, tempo, smoothness."""
    lines = []
    rom = table[f"{primary}_range"]
    line = f"Range of motion (camera): {rom.mean():.0f} deg average"
    if has_imu and table["accel_tilt_range"].notna().any():
        line += f"; forearm tilt (accelerometer): {table['accel_tilt_range'].mean():.0f} deg"
    lines.append(line)
    if len(table) > 1:
        d = table["duration_s"]
        lines.append(f"Tempo: {d.mean():.1f} s per rep, varying {d.std() / d.mean():.0%} "
                     "rep to rep")
    smooth_col = "gyro_sparc" if has_imu and table["gyro_sparc"].notna().any() else "pose_sparc"
    if len(table) >= 4 and table[smooth_col].notna().sum() >= 4:
        half = len(table) // 2
        first, second = table[smooth_col].iloc[:half].mean(), table[smooth_col].iloc[half:].mean()
        trend = ("getting less smooth (possible fatigue)" if second < first - 0.3
                 else "steady")
        source = "gyroscope" if smooth_col == "gyro_sparc" else "camera"
        lines.append(f"Smoothness ({source}): {first:.2f} first half, "
                     f"{second:.2f} second half, {trend}")
    return lines


def feedback_video(session, args, table, bundle):
    """Make feedback.mp4: the video with the target arm path drawn on it."""
    from feedback_video import make_feedback_video
    if not (session / "landmarks.csv").exists():
        if args.model is None:
            print("\nFeedback video skipped: no pose model found to locate the joints.")
            return None
        from pose_angles import process_session
        print("\nLocating joints for the feedback video (one-time for this session)...")
        process_session(session, args.model, progress=True)
    print("\nMaking the feedback video...")
    angles = pd.read_csv(session / "angles_both.csv")
    path = make_feedback_video(session, args.exercise, table, bundle, angles)
    if path:
        print(f"Saved {path}")
    return path


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("session", nargs="?",
                        help="session folder (default: the newest recording)")
    parser.add_argument("--exercise", choices=sorted(EXERCISES),
                        help="default: read from the session's label.txt")
    parser.add_argument("--model", help="pose .task file (default: found in this folder)")
    parser.add_argument("--models", default="models", help="folder from train_model.py")
    parser.add_argument("--side", choices=["left", "right"], help="force measured arm")
    parser.add_argument("--no-video", action="store_true",
                        help="skip the feedback video (target arm path overlay)")
    parser.add_argument("--no-open", action="store_true",
                        help="do not open the feedback video when it is done")
    return parser.parse_args()


def find_session(args):
    """The session folder to coach, with its exercise and the pose model."""
    from pose_angles import HERE, find_pose_model, latest_session
    session = Path(args.session) if args.session else latest_session()
    print(f"Session: {session}")
    args.model = find_pose_model(args.model)
    if args.model is None and not (session / "angles_both.csv").exists():
        raise SystemExit("This session has no pose results yet and no pose model was "
                         "found. Put pose_landmarker_full.task in the project folder.")
    if not Path(args.models).is_dir() and (HERE / args.models).is_dir():
        args.models = str(HERE / args.models)
    if not args.exercise:
        from build_dataset import read_label
        label = session / "label.txt"
        args.exercise = read_label(label).get("exercise") if label.exists() else None
        if args.exercise not in EXERCISES:
            raise SystemExit("Exercise unknown: record with record_session.py "
                             "(it asks) or pass --exercise.")
        print(f"Exercise from label.txt: {args.exercise}")
    return session


def predict(table, args):
    """Add p(correct) and the fault guess to each rep; returns (bundle, threshold)."""
    model_path = Path(args.models) / f"{args.exercise}.joblib"
    if not model_path.exists():
        print(f"No trained model at {model_path}; using simple pose rules only.")
        return None, 0.5
    import joblib
    bundle = joblib.load(model_path)
    threshold = bundle.get("threshold", 0.5)
    X = table.reindex(columns=bundle["features"])
    table["p_correct"] = bundle["model"].predict_proba(X)[:, 1]
    if bundle.get("fault_model") is not None:
        proba = bundle["fault_model"].predict_proba(X)
        classes = bundle["fault_model"].classes_
        best = proba.argmax(axis=1)
        table["fault_guess"] = classes[best]
        table["fault_conf"] = proba[np.arange(len(table)), best]
    if "model_type" in bundle:
        print(f"Model: {bundle['model_type']} on {bundle['feature_set']} features; "
              f"flags a rep when p(correct) < {threshold:.2f}")
    return bundle, threshold


def print_reps(table, coaching, exercise, bundle, threshold):
    """Print the verdict, issue and out-of-range measurements of every rep."""
    feedback_col = []
    for i, rep in table.iterrows():
        # Verdict line
        head = f"Rep {int(rep['rep'])}  {rep['duration_s']:.1f} s"
        flagged = "p_correct" in table and rep["p_correct"] < threshold
        if "p_correct" in table:
            verdict = "CHECK" if flagged else "OK"
            head += f"  {verdict} (correct {rep['p_correct']:.0%})"
        if "fault_guess" in table and rep["fault_guess"] != "correct" and flagged:
            head += f"  likely: {rep['fault_guess']} ({rep['fault_conf']:.0%})"
        print(head)

        # Coaching cue
        tip = coaching[i]
        if tip["issue"] and (flagged or not bundle or "p_correct" not in table):
            print(f"    Issue: {advice(exercise, tip['issue'])['name']}"
                  f"   ->  Focus: {tip['focus']}")
            print(f"    Fix:   {tip['fix']}")
        elif tip["issue"]:
            print(f"    Tip:   {tip['focus']}")

        # Measurements outside the typical range
        notes = []
        if bundle:
            for sensor, messages in deviations(rep, bundle["reference"]).items():
                for message in messages:
                    print(f"    {sensor:5s} measured {message}")
                    notes.append(f"{sensor}: {message}")
        else:
            for message in rule_hints(exercise, rep):
                print(f"    Pose  {message}")
                notes.append(f"Pose: {message}")
        if not notes:
            if bundle and flagged:
                print("    no single measurement stands out; the model flags the overall pattern")
            else:
                print("    all measurements in the typical range" if bundle else "    no issues")
        feedback_col.append(" | ".join(notes))
    table["feedback"] = feedback_col


def save_feedback(session, table, coaching, plan, session_lines, exercise, flagged_all):
    """Write feedback.txt (the coaching plan) and report.csv (one row per rep)."""
    text = [f"WeightliftingCoach feedback: {exercise}, {session.name}", ""]
    text += ["Coaching plan for your next set"] + [f"  {l}" for l in plan] + [""]
    text += ["Session"] + [f"  {l}" for l in session_lines] + ["", "Reps"]
    for (_, rep), tip, f in zip(table.iterrows(), coaching, flagged_all):
        verdict = ("CHECK" if f else "OK") if "p_correct" in table else ""
        line = f"  Rep {int(rep['rep'])}: {verdict}"
        if tip["issue"]:
            line += f"  {advice(exercise, tip['issue'])['name']}: {tip['focus']}"
        text.append(line.rstrip())
    (session / "feedback.txt").write_text("\n".join(text) + "\n", encoding="utf-8")
    print(f"\nSaved {session / 'feedback.txt'}")
    out = session / "report.csv"
    table.to_csv(out, index=False)
    print(f"\nSaved {out}")


def main():
    args = parse_args()
    session = find_session(args)

    # Find the reps and measure each one
    angles = session_angles(session, args.model)
    imu = load_imu_csv(session / "imu.csv")
    reps = session_reps(angles, imu, args.exercise, side=args.side)
    if not reps:
        raise SystemExit("No reps found. Check that the moving arm is in view.")
    table = pd.DataFrame(reps)
    has_imu = table["gyro_mag_mean"].notna().any()

    # Score each rep with the trained models
    bundle, threshold = predict(table, args)
    primary = EXERCISES[args.exercise]["angle"].replace("_deg", "")
    print(f"\n{args.exercise}: {len(table)} reps, "
          f"{'pose + wrist IMU' if has_imu else 'pose only (no imu.csv)'}\n")

    # Coaching: issue, focus cue and fix per rep, plus a plan for the next set
    flagged_all = ((table["p_correct"] < threshold).to_numpy() if "p_correct" in table
                   else np.zeros(len(table), bool))
    reference = bundle["reference"] if bundle else {}
    coaching, plan = coach_session(table, args.exercise, reference, threshold, flagged_all)
    table["issue"] = [c["issue"] for c in coaching]
    table["focus"] = [c["focus"] for c in coaching]
    table["fix"] = [c["fix"] for c in coaching]
    print_reps(table, coaching, args.exercise, bundle, threshold)

    # Session summary and coaching plan
    print("\nSession")
    session_lines = summary(table, primary, has_imu)
    for line in session_lines:
        print(f"  {line}")
    print("\nCoaching plan for your next set")
    for line in plan:
        print(f"  {line}")
    save_feedback(session, table, coaching, plan, session_lines, args.exercise, flagged_all)

    # Feedback video
    if not args.no_video:
        video = feedback_video(session, args, table, bundle)
        if video and not args.no_open and os.name == "nt":
            os.startfile(str(video))


if __name__ == "__main__":
    main()
