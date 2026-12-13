"""Extract joint angles from a recorded session video.

Run: python pose_angles.py   (newest session; --live for a camera check; options: --help)
"""

import argparse
import bisect
import csv
import math
from pathlib import Path

JOINTS = {
    "shoulder": (11, 12), "elbow": (13, 14), "wrist": (15, 16),
    "hip": (23, 24), "knee": (25, 26), "ankle": (27, 28),
}
BONES = [("wrist", "elbow"), ("elbow", "shoulder"), ("shoulder", "hip"),
         ("hip", "knee"), ("knee", "ankle")]
LANDMARK_JOINTS = ["shoulder", "elbow", "wrist", "hip"]
COLUMNS = ["elbow_deg", "knee_deg", "hip_deg", "torso_lean_deg", "upper_arm_deg"]
MIN_VISIBILITY = 0.5


HERE = Path(__file__).resolve().parent
MODEL_NAMES = ["pose_landmarker_full.task", "pose_landmarker.task",
               "pose_landmarker_heavy.task", "pose_landmarker_lite.task"]


# ---- Finding files ----

def find_pose_model(given=None):
    """The MediaPipe model: the given path, else a known name in this folder."""
    if given:
        return Path(given) if Path(given).exists() else None
    for folder in (Path.cwd(), HERE):
        for name in MODEL_NAMES:
            if (folder / name).exists():
                return folder / name
        others = sorted(folder.glob("pose_landmarker*.task"))
        if others:
            return others[0]
    return None


def require_pose_model(given=None):
    """The pose model, or exit with how to get one."""
    model = find_pose_model(given)
    if model is None:
        raise SystemExit("No pose model found. Put pose_landmarker_full.task in "
                         f"{HERE} (download it from the MediaPipe Pose Landmarker "
                         "page; see the README).")
    return model


def sessions_root(name="sessions"):
    """The sessions folder, looked up from the current folder or this script's."""
    for folder in (Path.cwd(), HERE):
        if (folder / name).is_dir():
            return folder / name
    return Path(name)


def latest_session(root=None):
    """The most recently recorded session folder (one with a video.mp4)."""
    root = Path(root) if root else sessions_root()
    found = [p.parent for p in root.glob("*/video.mp4")]
    if not found:
        raise SystemExit(f"No recorded sessions found in {root.resolve()}.")
    return max(found, key=lambda p: (p / "video.mp4").stat().st_mtime)


# ---- Joint angles ----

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
        hip, shoulder = points["hip"], points["shoulder"]
        above_hip = (hip[0], hip[1] - 100.0)
        lean = angle_at(above_hip, hip, shoulder)
    return {
        "elbow_deg": angle("shoulder", "elbow", "wrist"),
        "knee_deg": angle("hip", "knee", "ankle"),
        "hip_deg": angle("shoulder", "hip", "knee"),
        "torso_lean_deg": lean,
        "upper_arm_deg": angle("hip", "shoulder", "elbow"),
    }


def pick_points(landmarks, side, width, height):
    """Pixel coordinates for one side of the body; None for hidden joints."""
    if side == "auto":
        score = [sum(landmarks[pair[i]].visibility for pair in JOINTS.values())
                 for i in (0, 1)]
        side = "left" if score[0] >= score[1] else "right"
    index = 0 if side == "left" else 1
    points = {}
    for name, pair in JOINTS.items():
        lm = landmarks[pair[index]]
        visible = lm.visibility >= MIN_VISIBILITY
        points[name] = (lm.x * width, lm.y * height) if visible else None
    return points, side


# ---- Drawing ----

ARM_COLORS = {"left": (255, 170, 60), "right": (60, 200, 255)}   # BGR: blue-ish / orange-ish


def draw_skeleton(cv2, frame, landmarks, width, height):
    """Draw both arms and the torso; joints MediaPipe cannot see are skipped."""
    sides = {}
    for body_side in ("left", "right"):
        pts, _ = pick_points(landmarks, body_side, width, height)
        sides[body_side] = {k: (int(p[0]), int(p[1])) for k, p in pts.items() if p}
    for body_side, pts in sides.items():
        color = ARM_COLORS[body_side]
        for a, b in BONES:
            if a in pts and b in pts:
                cv2.line(frame, pts[a], pts[b], color, 3, cv2.LINE_AA)
        for p in pts.values():
            cv2.circle(frame, p, 6, color, -1, cv2.LINE_AA)
    for joint in ("shoulder", "hip"):
        a, b = sides["left"].get(joint), sides["right"].get(joint)
        if a and b:
            cv2.line(frame, a, b, (230, 230, 230), 2, cv2.LINE_AA)


# ---- Session data ----

def load_frame_times(session, count_hint, fps):
    """Capture time of each video frame (frames.csv), else frame / fps."""
    path = session / "frames.csv"
    if path.exists():
        with open(path, newline="") as f:
            return [float(row["t_s"]) for row in csv.DictReader(f)]
    return [i / fps for i in range(count_hint)]


def load_imu(session):
    """imu.csv as column name -> list of floats, or None if there is no data."""
    path = session / "imu.csv"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return {key: [float(row[key]) for row in rows] for key in rows[0] if key != "seq"}


class StripChart:
    """Scrolling line chart of one IMU signal; the right edge is 'now'."""

    WINDOW_S = 4.0
    TEXT = (225, 225, 225)
    MUTED = (140, 140, 140)
    GRID = (75, 75, 75)

    def __init__(self, times, values, title, unit, color):
        self.times, self.values = times, values
        self.title, self.unit, self.color = title, unit, color
        self.limit = max(max(abs(v) for v in values) * 1.1, 1e-6)

    def draw(self, cv2, np, canvas, x, y, w, h, t_now):
        font, scale = cv2.FONT_HERSHEY_SIMPLEX, max(0.45, w / 900.0)
        small = scale * 0.8
        pad, header = int(12 * scale / 0.45), int(26 * scale / 0.45)
        x0, x1 = x + pad, x + w - pad
        y0, y1 = y + header, y + h - pad
        mid, half = (y0 + y1) // 2, (y1 - y0) / 2.0

        decimals = 1 if self.limit < 10 else 0
        cv2.rectangle(canvas, (x0, y0), (x1, y1), self.GRID, 1)
        cv2.line(canvas, (x0, mid), (x1, mid), self.GRID, 1)
        cv2.putText(canvas, f"+{self.limit:.{decimals}f}", (x0 + 4, y0 + int(16 * scale / 0.45)),
                    font, small, self.MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, f"-{self.limit:.{decimals}f}", (x0 + 4, y1 - 6),
                    font, small, self.MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, self.title, (x0, y + header - 8),
                    font, scale, self.TEXT, 1, cv2.LINE_AA)

        lo = bisect.bisect_left(self.times, t_now - self.WINDOW_S)
        hi = bisect.bisect_right(self.times, t_now)
        if hi <= lo:
            return
        points = [(x1 - (t_now - self.times[i]) / self.WINDOW_S * (x1 - x0),
                   mid - self.values[i] / self.limit * half) for i in range(lo, hi)]
        cv2.polylines(canvas, [np.array(points, np.int32)], False, self.color, 2, cv2.LINE_AA)
        tip = (int(points[-1][0]), int(points[-1][1]))
        cv2.circle(canvas, tip, 4, self.color, -1, cv2.LINE_AA)

        decimals = 2 if self.limit < 10 else 0
        value = f"{self.values[hi - 1]:+.{decimals}f} {self.unit}"
        (text_w, _), _ = cv2.getTextSize(value, font, scale, 2)
        cv2.putText(canvas, value, (x1 - text_w, y + header - 8),
                    font, scale, self.color, 2, cv2.LINE_AA)


def _cell(value, digits=3):
    """CSV cell for an optional float: blank when missing."""
    if value is None or value != value:
        return ""
    return f"{value:.{digits}f}"


# ---- Pose tracking on a recorded session ----

def imu_charts(session, accel_axis, gyro_axis):
    """Scrolling charts of wrist acceleration and rotation speed (empty without imu.csv)."""
    imu = load_imu(session)
    if not imu:
        print("No imu.csv data in this session; video will have no IMU charts.")
        return []
    return [
        StripChart(imu["t_s"], imu[f"a{accel_axis}_g"],
                   f"Wrist acceleration, {accel_axis.upper()} axis", "g",
                   (60, 170, 255)),
        StripChart(imu["t_s"], imu[f"g{gyro_axis}_dps"],
                   f"Wrist rotation speed, {gyro_axis.upper()} axis", "deg/s",
                   (255, 200, 90)),
    ]


def measure_frame(result, side, width, height):
    """Angles for one frame: (side used, its angles, both-side values, joint positions)."""
    from features import WORLD_COLUMNS, world_angles
    landmarks = result.pose_landmarks[0]
    points, used = pick_points(landmarks, side, width, height)
    angles = compute_angles(points)
    both, marks = [], []
    for body_side in ("left", "right"):
        side_points = pick_points(landmarks, body_side, width, height)[0]
        side_angles = compute_angles(side_points)
        both += ["" if side_angles[c] is None else f"{side_angles[c]:.1f}"
                 for c in COLUMNS]
        for joint in LANDMARK_JOINTS:
            point = side_points[joint]
            marks += ["", ""] if point is None else [f"{point[0]:.1f}",
                                                     f"{point[1]:.1f}"]
    world = (world_angles(result.pose_world_landmarks[0], landmarks)
             if getattr(result, "pose_world_landmarks", None) else {})
    both += [_cell(world.get(c)) for c in WORLD_COLUMNS]
    return used, angles, both, marks


def add_charts(cv2, np, frame, charts, t_s):
    """The frame with the IMU chart panel underneath."""
    if not charts:
        return frame
    height, width = frame.shape[:2]
    panel_h = max(130, int(height * 0.3))
    panel = np.full((panel_h, width, 3), 28, np.uint8)
    chart_w = width // len(charts)
    for i, chart in enumerate(charts):
        chart.draw(cv2, np, panel, i * chart_w, 0, chart_w, panel_h, t_s)
    return np.vstack([frame, panel])


def write_table(path, header, rows):
    """Write a CSV file with a header row."""
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def process_session(session, model, side="auto", show=False, save=False,
                    accel_axis="y", gyro_axis="x", progress=False):
    """Run pose tracking on a session's video."""
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision

    from features import WORLD_COLUMNS

    # Open the video and its frame times
    session = Path(session)
    if not Path(model).exists():
        raise SystemExit(f"Pose model not found at {model}. Download it from the "
                         "MediaPipe Pose Landmarker page (see the README).")
    cap = cv2.VideoCapture(str(session / "video.mp4"))
    if not cap.isOpened():
        raise SystemExit(f"Could not open {session / 'video.mp4'}.")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frame_times = load_frame_times(session, frame_count, fps)

    draw = show or save
    charts = imu_charts(session, accel_axis, gyro_axis) if draw else []
    writer = None
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO)

    # Output tables: angles.csv (one side), angles_both.csv, landmarks.csv
    both_rows, landmark_rows = [], []
    both_header = (["frame", "t_s"] + [f"{s}_{c}" for s in ("left", "right") for c in COLUMNS]
                   + WORLD_COLUMNS)
    landmark_header = ["frame", "t_s"] + [f"{s}_{j}_{axis}" for s in ("left", "right")
                                          for j in LANDMARK_JOINTS for axis in ("x", "y")]
    found = total = 0
    last_ms = -1
    stopped_early = False
    with vision.PoseLandmarker.create_from_options(options) as landmarker, \
            open(session / "angles.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "t_s", "side", *COLUMNS])
        while True:
            # Run MediaPipe on the next frame
            ok, frame = cap.read()
            if not ok:
                break
            t_s = frame_times[total] if total < len(frame_times) else total / fps
            last_ms = max(last_ms + 1, int(round(t_s * 1000)))
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, last_ms)

            # Measure angles (blank row when no person was found)
            row = [total, f"{t_s:.6f}", "", *[""] * len(COLUMNS)]
            both = [total, f"{t_s:.6f}"] + [""] * (len(both_header) - 2)
            marks = [total, f"{t_s:.6f}"] + [""] * (len(landmark_header) - 2)
            if result.pose_landmarks:
                height, width = frame.shape[:2]
                used, angles, both_values, mark_values = measure_frame(result, side, width, height)
                row = [total, f"{t_s:.6f}", used,
                       *("" if angles[c] is None else f"{angles[c]:.1f}" for c in COLUMNS)]
                both = [total, f"{t_s:.6f}"] + both_values
                marks = [total, f"{t_s:.6f}"] + mark_values
                found += 1
                if draw:
                    draw_skeleton(cv2, frame, result.pose_landmarks[0], width, height)
            out.writerow(row)
            both_rows.append(both)
            landmark_rows.append(marks)
            total += 1
            if progress and not show and total % 150 == 0:
                print(f"  pose tracking: {total}/{frame_count} frames", flush=True)

            # Annotated video and preview
            if not draw:
                continue
            canvas = add_charts(cv2, np, frame, charts, t_s)
            if save:
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(session / "annotated.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                        fps, (canvas.shape[1], canvas.shape[0]))
                writer.write(canvas)
            if show:
                cv2.imshow("Pose (q to quit)", canvas)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    stopped_early = True
                    break

    # Close up and save the both-side tables (skipped if stopped early)
    cap.release()
    if writer is not None:
        writer.release()
        print(f"Wrote {session / 'annotated.mp4'}.")
    if show:
        cv2.destroyAllWindows()
    if not stopped_early:
        write_table(session / "angles_both.csv", both_header, both_rows)
        write_table(session / "landmarks.csv", landmark_header, landmark_rows)
    print(f"Wrote {session / 'angles.csv'}: pose found in {found} of {total} frames.")
    return found, total


# ---- Live camera check ----

def live_check(model, camera=0):
    """Live webcam preview for setting up the camera before recording."""
    import time
    import cv2
    import numpy as np
    import mediapipe as mp
    from mediapipe.tasks import python as mp_tasks
    from mediapipe.tasks.python import vision
    from features import world_angles

    cap = cv2.VideoCapture(camera)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {camera}.")
    options = vision.PoseLandmarkerOptions(
        base_options=mp_tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=vision.RunningMode.VIDEO)
    names = {"shoulder": "shoulder", "elbow": "elbow", "wrist": "wrist", "hip": "hip"}
    start, last_ms = time.perf_counter(), -1
    print("Live check: press q in the window to quit.")
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            # Track the pose in the newest frame
            last_ms = max(last_ms + 1, int((time.perf_counter() - start) * 1000))
            image = mp.Image(image_format=mp.ImageFormat.SRGB,
                             data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = landmarker.detect_for_video(image, last_ms)
            height, width = frame.shape[:2]
            # Elbow angle per arm (2D and 3D) and which joints are hidden
            lines, warnings = [], []
            if result.pose_landmarks:
                landmarks = result.pose_landmarks[0]
                draw_skeleton(cv2, frame, landmarks, width, height)
                world = (world_angles(result.pose_world_landmarks[0], landmarks)
                         if getattr(result, "pose_world_landmarks", None) else {})
                for body_side in ("left", "right"):
                    pts, _ = pick_points(landmarks, body_side, width, height)
                    a2 = compute_angles(pts)["elbow_deg"]
                    a3 = world.get(f"{body_side}_elbow3d_deg")
                    hidden = [names[j] for j in names if pts[j] is None]
                    text = (f"{body_side.upper()} elbow  2D {'--' if a2 is None else f'{a2:.0f}'}"
                            f"   3D {'--' if a3 is None or a3 != a3 else f'{a3:.0f}'}")
                    lines.append((text, ARM_COLORS[body_side]))
                    if hidden:
                        warnings.append(f"{body_side} {', '.join(hidden)} not visible")
            else:
                warnings.append("no person found: step back so the whole upper body is in view")
            # Text panel under the preview
            panel = np.full((40 + 30 * (len(lines) + len(warnings)), width, 3), 28, np.uint8)
            y = 30
            for text, color in lines:
                cv2.putText(panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
                y += 30
            for text in warnings:
                cv2.putText(panel, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 255), 1,
                            cv2.LINE_AA)
                y += 30
            cv2.imshow("Live check (q to quit)", np.vstack([frame, panel]))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


# ---- Command line ----

def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("session", nargs="?",
                        help="session folder (default: the newest recording)")
    parser.add_argument("--side", choices=["left", "right", "auto"], default="auto",
                        help="body side facing the camera")
    parser.add_argument("--model", help="pose .task file (default: found in this folder)")
    parser.add_argument("--show", action="store_true",
                        help="preview with skeleton and IMU charts")
    parser.add_argument("--save", action="store_true",
                        help="write the preview to annotated.mp4 in the session folder")
    parser.add_argument("--live", action="store_true",
                        help="live webcam check of the camera position (no recording)")
    parser.add_argument("--camera", type=int, default=0, help="webcam index for --live")
    parser.add_argument("--accel-axis", choices=["x", "y", "z"], default="y")
    parser.add_argument("--gyro-axis", choices=["x", "y", "z"], default="x")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.live:
        live_check(require_pose_model(args.model), args.camera)
        return
    if args.session is None:
        args.session = latest_session()
        args.show = args.save = True
        print(f"Session: {args.session}")
    process_session(args.session, require_pose_model(args.model), args.side, args.show, args.save,
                    args.accel_axis, args.gyro_axis, progress=True)


if __name__ == "__main__":
    main()
