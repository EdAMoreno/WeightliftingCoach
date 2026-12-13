"""Save demo stills: the best and the worst reps of coaching sessions.

Run: python pick_stills.py   (saves to stills/; options: --help)
"""

import argparse
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

GREEN = (90, 200, 90)
AMBER = (40, 170, 255)
WHITE = (255, 255, 255)


# ---- Choosing reps ----

def pick_reps(report, n_good, n_bad, threshold=0.5):
    """(good rows, bad rows) from a coach.py report table."""
    if "p_correct" in report and report["p_correct"].notna().any():
        ok = report[report["p_correct"] >= threshold].sort_values("p_correct", ascending=False)
        bad = report[report["p_correct"] < threshold].sort_values("p_correct")
    else:
        has_issue = report.get("issue", pd.Series("", index=report.index)).fillna("") != ""
        ok, bad = report[~has_issue], report[has_issue]
    # Worst reps: named mistakes first, one per mistake, then fill up
    named = bad["issue"].fillna("").astype(str).ne("") if "issue" in bad else bad.index == bad.index
    bad = pd.concat([bad[named], bad[~named]])
    picked, seen = [], set()
    for _, row in bad.iterrows():
        issue = issue_of(row)
        if issue not in seen:
            picked.append(row)
            seen.add(issue)
        if len(picked) == n_bad:
            break
    if len(picked) < n_bad:
        chosen = {int(r["rep"]) for r in picked}
        picked += [r for _, r in bad.iterrows() if int(r["rep"]) not in chosen][:n_bad - len(picked)]
    return [r for _, r in ok.head(n_good).iterrows()], picked


def issue_of(row):
    """The coaching issue of a rep, else the fault model's guess, else ''."""
    for key in ("issue", "fault_guess"):
        value = row.get(key)
        if isinstance(value, str) and value and value != "correct":
            return value
    return ""


def peak_time(row):
    """Time of the top of the rep (where the arm is furthest from rest)."""
    t0, t1 = float(row["t_start"]), float(row["t_end"])
    frac = row.get("lift_fraction")
    if frac is None or pd.isna(frac):
        frac = 0.5
    return t0 + float(np.clip(frac, 0.2, 0.8)) * (t1 - t0)


# ---- Frames and images ----

def grab(cv2, video, times, t):
    """The feedback-video frame closest to time t."""
    index = int(np.clip(np.searchsorted(times, t), 0, len(times) - 1))
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = video.read()
    return frame if ok else None


def label(row, good):
    """Caption under a still, e.g. 'Rep 9  CHECK (1% correct)  swing'."""
    verdict = "OK" if good else "CHECK"
    text = f"Rep {int(row['rep'])}  {verdict}"
    if "p_correct" in row and not pd.isna(row.get("p_correct")):
        text += f" ({row['p_correct']:.0%} correct)"
    issue = issue_of(row)
    if not good and issue:
        text += f"  {issue.replace('_', ' ')}"
    return text


def overview(cv2, tiles, title):
    """Tiles side by side with a caption bar under each and a title on top."""
    height = 420
    scaled = []
    for frame, caption, good in tiles:
        h, w = frame.shape[:2]
        img = cv2.resize(frame, (int(w * height / h), height), interpolation=cv2.INTER_AREA)
        bar = np.full((44, img.shape[1], 3), 30, np.uint8)
        cv2.putText(bar, caption, (10, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    GREEN if good else AMBER, 2, cv2.LINE_AA)
        scaled.append(np.vstack([img, bar]))
    gap = np.full((scaled[0].shape[0], 12, 3), 255, np.uint8)
    row = scaled[0]
    for img in scaled[1:]:
        row = np.hstack([row, gap, img])
    head = np.full((50, row.shape[1], 3), 255, np.uint8)
    cv2.putText(head, title, (10, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (40, 40, 40), 2,
                cv2.LINE_AA)
    return np.vstack([head, row])


# ---- One session ----

NAMES = {"curl": "Curl", "arm_abduction": "Side arm raise", "arm_vw": "V-to-W"}


def session_exercise(session):
    """Plain exercise name from the session's label.txt."""
    label_file = session / "label.txt"
    if label_file.exists():
        for line in label_file.read_text().splitlines():
            if line.startswith("exercise="):
                return NAMES.get(line.split("=", 1)[1].strip(), "Exercise")
    return "Exercise"


def process(cv2, session, out, n_good, n_bad):
    """Save the stills and the overview image for one session."""
    report = pd.read_csv(session / "report.csv")
    marks = session / "landmarks.csv"
    times = pd.read_csv(marks)["t_s"].to_numpy(float) if marks.exists() else None
    video = cv2.VideoCapture(str(session / "feedback.mp4"))
    if times is None:
        fps = video.get(cv2.CAP_PROP_FPS) or 30.0
        times = np.arange(int(video.get(cv2.CAP_PROP_FRAME_COUNT))) / fps
    # Pick reps and save the frame at the top of each
    good, bad = pick_reps(report, n_good, n_bad)
    tiles = []
    for rows, is_good in ((good, True), (bad, False)):
        for row in rows:
            frame = grab(cv2, video, times, peak_time(row))
            if frame is None:
                continue
            issue = issue_of(row) if not is_good else ""
            name = f"{session.name}_rep{int(row['rep'])}_{'OK' if is_good else 'CHECK'}"
            name += f"_{issue}" if issue else ""
            cv2.imwrite(str(out / f"{name}.png"), frame)
            tiles.append((frame, label(row, is_good), is_good))
            print(f"  saved {name}.png")
    video.release()

    # Overview image and a copy of the coaching plan
    if tiles:
        exercise = session_exercise(session)
        title = f"{exercise} coaching session: best rep vs. reps the coach flagged"
        cv2.imwrite(str(out / f"{session.name}_overview.png"), overview(cv2, tiles, title))
        print(f"  saved {session.name}_overview.png")
    if (session / "feedback.txt").exists():
        shutil.copy(session / "feedback.txt", out / f"{session.name}_feedback.txt")
    if not good:
        print("  (no rep was rated OK in this session)")
    return len(tiles)


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("sessions", nargs="*", help="session folders (default: all with feedback)")
    parser.add_argument("--good", type=int, default=1, help="best reps to save per session")
    parser.add_argument("--bad", type=int, default=2, help="flagged reps to save per session")
    parser.add_argument("--out", default="stills", help="output folder")
    return parser.parse_args()


def main():
    args = parse_args()

    import cv2
    from pose_angles import HERE, sessions_root
    if args.sessions:
        sessions = [Path(s) for s in args.sessions]
    else:
        sessions = sorted(p.parent for p in sessions_root().glob("*/feedback.mp4")
                          if (p.parent / "report.csv").exists())
    if not sessions:
        raise SystemExit("No sessions with feedback.mp4 and report.csv. Run coach.py "
                         "(menu option 2) on a coaching session first.")
    out = Path(args.out)
    if not out.is_absolute():
        out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for session in sessions:
        print(f"{session.name}:")
        total += process(cv2, session, out, args.good, args.bad)
    print(f"\nSaved {total} still(s) to {out}")


if __name__ == "__main__":
    main()
