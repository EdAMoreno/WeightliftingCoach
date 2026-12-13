"""Build the training table: one row per repetition, with a correct/incorrect label.

Run: python build_dataset.py   (options: --help)
"""

import argparse
import re
from pathlib import Path

import pandas as pd

from features import (EXERCISES, extract_pose_angles, has_3d, load_imu_csv, session_reps)

REHAB24_EXERCISES = {1: "arm_abduction", 2: "arm_vw", 3: "table_pushup",
                     4: "leg_abduction", 5: "lunge", 6: "squat"}
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv"}


# ---- REHAB24-6 (public dataset) ----

def find_video(videos, video_id, camera):
    """Find the video file for one recording and camera (17 or 18)."""
    vid = str(video_id).lower()
    cam_tags = (f"camera{camera}", f"cam{camera}", f"camera_{camera}", f"c{camera}")
    matches = [p for p in videos if vid in p.stem.lower()]
    tagged = [p for p in matches if any(tag in str(p).lower() for tag in cam_tags)]
    if len(tagged) == 1:
        return tagged[0]
    if len(matches) == 1 and not tagged:
        return matches[0]
    return None


def read_segmentation(root, exercises, cameras):
    """REHAB24-6's rep table (Segmentation.csv), limited to the chosen exercises."""
    seg_path = next(iter(root.rglob("Segmentation.csv")), None)
    if seg_path is None:
        raise SystemExit(f"Segmentation.csv not found under {root}")
    seg = pd.read_csv(seg_path, sep=None, engine="python")
    seg.columns = [c.strip().lower() for c in seg.columns]
    needed = {"video_id", "exercise_id", "person_id", "first_frame", "last_frame",
              "correctness"}
    missing = needed - set(seg.columns)
    if missing:
        raise SystemExit(f"Segmentation.csv is missing columns {sorted(missing)}; "
                         f"found {list(seg.columns)}")

    dir_col = next((c for c in seg.columns if "dir" in c), None)
    light_col = next((c for c in seg.columns if "light" in c), None)

    seg["exercise"] = seg["exercise_id"].map(
        lambda v: REHAB24_EXERCISES.get(int(re.sub(r"\D", "", str(v)) or 0)))
    seg = seg[seg["exercise"].isin(exercises)]
    print(f"REHAB24-6: {len(seg)} reps of {', '.join(exercises)}, "
          f"camera{'s' if len(cameras) > 1 else ''} {', '.join(map(str, cameras))}")
    return seg, dir_col, light_col


def rehab24_rows(root, model, cameras, exercises, cache):
    """Feature rows for every labeled REHAB24-6 rep, for each chosen camera."""
    seg, dir_col, light_col = read_segmentation(root, exercises, cameras)
    videos = [p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES]
    if not videos and not any(cache.glob("*.csv")):
        raise SystemExit(f"No video files under {root} and no saved pose results in "
                         f"{cache}. Unzip videos.zip there first.")
    cache.mkdir(parents=True, exist_ok=True)

    rows = []
    for camera in cameras:
        for video_id, group in seg.groupby("video_id"):
            extra_col = f"extra_person_in_cam{camera}"
            if extra_col in group.columns:
                group = group[pd.to_numeric(group[extra_col], errors="coerce").fillna(0) < 2]
            if group.empty:
                continue
            # Joint angles for this video: saved results if there are any, else MediaPipe
            cached = cache / f"{video_id}_cam{camera}.csv"
            angles = pd.read_csv(cached) if cached.exists() else None
            video = find_video(videos, video_id, camera)
            if video is None and (angles is None or not has_3d(angles)):
                print(f"  ! no unique video file for {video_id}, camera {camera}; skipped")
                continue
            if angles is None or not has_3d(angles):
                note = " (adding 3D angles)" if angles is not None else ""
                print(f"  pose: {video.name}{note}", flush=True)
                angles = extract_pose_angles(video, model, progress=True)
                angles.to_csv(cached, index=False)

            # One feature row per labeled rep
            for exercise, ex_group in group.groupby("exercise"):
                bounds = list(zip(ex_group["first_frame"].astype(int),
                                  ex_group["last_frame"].astype(int)))
                reps = session_reps(angles, None, exercise, rep_bounds=bounds)
                labels = ex_group.reset_index(drop=True)
                for rep in reps:
                    info = labels.iloc[rep["rep"] - 1]
                    rows.append({"source": "rehab24", "session": f"{video_id}_cam{camera}",
                                 "person": f"rehab24_{info['person_id']}",
                                 "exercise": exercise, "camera": f"cam{camera}",
                                 "label": int(info["correctness"]), "fault": "",
                                 "direction": str(info[dir_col]) if dir_col else "",
                                 "lighting": str(info[light_col]) if light_col else "",
                                 **rep})
    return rows


# ---- Own recordings ----

def read_label(path):
    """label.txt -> dict (exercise, person, correct, fault)."""
    info = {}
    for line in path.read_text().splitlines():
        if "=" in line and not line.strip().startswith("#"):
            key, value = line.split("=", 1)
            info[key.strip().lower()] = value.strip()
    return info


def session_angles(session, model):
    """Both-sides pose angles (2D + 3D) for a session, cached as angles_both.csv."""
    cached = session / "angles_both.csv"
    if cached.exists():
        angles = pd.read_csv(cached)
        if has_3d(angles) or model is None:
            if not has_3d(angles):
                print(f"  ! {session.name}: no 3D angles cached and no pose model; "
                      "3D features will be empty")
            return angles
        print(f"  pose: {session / 'video.mp4'} (adding 3D angles)", flush=True)
    else:
        print(f"  pose: {session / 'video.mp4'}", flush=True)
    angles = extract_pose_angles(session / "video.mp4", model)
    frames = session / "frames.csv"
    if frames.exists():
        times = pd.read_csv(frames)["t_s"].to_numpy(float)
        n = min(len(times), len(angles))
        angles = angles.iloc[:n].copy()
        angles["t_s"] = times[:n]
    angles.to_csv(cached, index=False)
    return angles


def own_rows(sessions_dir, model):
    """Feature rows for every labeled set in the sessions folder."""
    rows = []
    for label_file in sorted(Path(sessions_dir).rglob("label.txt")):
        session = label_file.parent
        info = read_label(label_file)
        exercise = info.get("exercise", "")
        if exercise not in EXERCISES:
            print(f"  ! {label_file}: exercise must be one of {sorted(EXERCISES)}; skipped")
            continue
        if info.get("correct") not in ("0", "1"):
            continue
        if not (session / "video.mp4").exists() and not (session / "angles_both.csv").exists():
            print(f"  ! {session}: no video.mp4 or saved angles; skipped")
            continue
        angles = session_angles(session, model)
        imu = load_imu_csv(session / "imu.csv")
        reps = session_reps(angles, imu, exercise, side=info.get("side"))
        print(f"  {session.name}: {exercise}, {len(reps)} reps, "
              f"{'correct' if info['correct'] == '1' else info.get('fault', 'incorrect')}")
        for rep in reps:
            rows.append({"source": "own", "session": session.name,
                         "person": info.get("person", "unknown"), "exercise": exercise,
                         "camera": "own", "label": int(info["correct"]),
                         "fault": info.get("fault", ""), "direction": "own",
                         "lighting": "", **rep})
    return rows


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", help="pose .task file (default: found in this folder)")
    parser.add_argument("--rehab24", help="folder with REHAB24-6 Segmentation.csv + videos")
    parser.add_argument("--cameras", nargs="+", type=int, default=[17, 18],
                        choices=[17, 18], help="REHAB24-6 cameras to use (each camera "
                        "adds a second copy of every rep, seen from another angle)")
    parser.add_argument("--exercises", nargs="+", default=["arm_abduction", "arm_vw"],
                        choices=["arm_abduction", "arm_vw"],
                        help="REHAB24-6 exercises to use")
    parser.add_argument("--sessions", help="folder containing your labeled sessions")
    parser.add_argument("--uci", help="UCI Weight Lifting Exercises CSV (curl IMU data; "
                        "default: found in the project folder)")
    parser.add_argument("--no-uci", action="store_true", help="leave out the UCI curl data")
    parser.add_argument("--cache", default="cache/rehab24", help="pose cache folder")
    parser.add_argument("--out", default="dataset.csv")
    return parser.parse_args()


def main():
    args = parse_args()

    # Find the pose model, the sessions folder and the public data
    from pose_angles import HERE, require_pose_model, sessions_root
    args.model = str(require_pose_model(args.model))
    if not args.uci and not args.no_uci:
        from uci_wle import find_uci_file
        found_uci = find_uci_file(HERE)
        args.uci = str(found_uci) if found_uci else None
    if not args.rehab24 and not args.sessions:
        args.sessions = str(sessions_root())
        found = next(iter(HERE.glob("**/Segmentation.csv")), None)
        if found is not None:
            args.rehab24 = str(found.parent)
        print(f"Using sessions: {args.sessions}"
              + (f"; REHAB24-6: {args.rehab24}" if args.rehab24 else
                 " (no REHAB24-6 folder found in the project folder)"))

    # Collect reps from every source
    rows = []
    if args.rehab24:
        rows += rehab24_rows(Path(args.rehab24), args.model, args.cameras,
                             args.exercises, Path(args.cache))
    if args.sessions:
        print("Own sessions:")
        rows += own_rows(args.sessions, args.model)
    if args.uci and not args.no_uci:
        from uci_wle import uci_rows
        rows += uci_rows(args.uci)
    else:
        print("UCI curl data: not used (put its CSV in the project folder, or pass --uci)")
    if not rows:
        raise SystemExit("No repetitions found.")

    # Save dataset.csv and print reps per exercise, source and label
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(f"\nWrote {args.out}: {len(table)} reps")
    summary = table.groupby(["exercise", "source", "camera", "label"]).size().unstack(fill_value=0)
    summary.columns = [{0: "incorrect", 1: "correct"}[c] for c in summary.columns]
    print(summary.to_string())
    if args.rehab24 and len(args.cameras) > 1:
        print("\nNote: with both REHAB24-6 cameras every rep appears twice (once per view).")
    print(f"\nDone: dataset built ({len(table)} reps). "
          "Next: train the models (menu option 4, or run train_model.py).")


if __name__ == "__main__":
    main()
