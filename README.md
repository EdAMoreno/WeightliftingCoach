# WeightliftingCoach

Upper-body rehab form coach: an Arduino Nano 33 BLE Sense wrist sensor plus a
webcam (MediaPipe pose) scores each rep of curls, side raises and V-to-W raises,
names the mistake and gives coaching cues, tempo and weight advice.

Exercises: `curl` (elbow flexion), `arm_abduction` (side raise), `arm_vw`
(V-to-W raise).

## Demo

My latest coaching session (bicep curls, not used for training): a correct rep,
then a swinging rep flagged CHECK. The **green arm** is where the arm should be,
the **dots** are the target wrist path and the **orange line** is the actual
wrist path; flagged reps show the likely mistake and a focus cue. In every
video the tracked arm is the one wearing the wrist sensor
(`coach.py --side left|right`).

![Curl coaching session: a correct rep, then a swinging rep flagged CHECK](demo/curl_feedback_demo.gif)

[Full video](demo/curl_feedback_demo.mp4) (16 reps: 7 correct, then swinging,
elbow drift and partial range) and the
[coaching plan](demo/curl_feedback_demo_feedback.txt) the coach wrote for it.

### Training videos

One correct set and one deliberate-mistake set per exercise, from my training
recordings. The models were trained on these sets, so they show how the coach
works, not its accuracy on new people (see the report for tested results).

**Bicep curl**: correct, then swinging the weight
([full video](demo/curl_demo.mp4), [coaching plan](demo/curl_demo_feedback.txt))

![Curl: a correct rep, then a swinging rep flagged CHECK](demo/curl_demo.gif)

**Side arm raise**: correct, then leaning the body
([full video](demo/side_raise_demo.mp4), [coaching plan](demo/side_raise_demo_feedback.txt))

![Side raise: a correct rep, then a leaning rep flagged CHECK](demo/side_raise_demo.gif)

**V-to-W raise**: correct, then uneven arms
([full video](demo/v_to_w_demo.mp4), [coaching plan](demo/v_to_w_demo_feedback.txt))

![V-to-W: a correct rep, then an uneven-arms rep flagged CHECK](demo/v_to_w_demo.gif)

> Research prototype, not a medical device. A physical therapist should choose
> the exercises and decide what counts as correct form for each patient.

## What is in this repository

| Folder / file | What it is |
|---|---|
| `*.py`, `start_coach.bat`, `WristImu/` | The code and the Arduino sketch |
| `models/` | Trained models (curl, side raise, V-to-W) |
| `pose_landmarker_full.task` | MediaPipe pose model |
| `Segmentation.csv` | REHAB24-6 rep labels (videos not included: download `videos.zip` from [Zenodo](https://zenodo.org/records/13305826) and unzip it into `videos/`) |
| `cache/rehab24/` | Saved pose results for the REHAB24-6 videos, so the dataset can be rebuilt without them |
| `sessions/` | My own recordings without video: `imu.csv` (cleaned wrist sensor), `imu_raw.csv` (newer sets), `angles_both.csv` (joint angles from pose tracking) and `label.txt`. 35 labeled training sets (curl, side raise, V-to-W; correct and deliberate mistakes) plus 4 curl coaching sets |
| `demo/` | Feedback videos, previews and coaching plans for each exercise |
| `report/` | Project report (`WeightliftingCoach_report.pdf`) |
| `UCI_WLE/pml-training.csv` | UCI Weight Lifting Exercises curl data ([source](https://archive.ics.uci.edu/dataset/273)) |

No videos are needed: `build_dataset.py` rebuilds the full training table
(1,373 reps: own, REHAB24-6 and UCI) from these files alone. Not included:
the recording videos, `dataset.csv` and `results/` (both are regenerated).

## Datasets and sources

Everything needed is already in this repository. To get the originals:

| Dataset | Where to get it | License |
|---|---|---|
| REHAB24-6 (rehab exercises, 10 people; this project uses exercises 1 and 2) | [Zenodo record 13305826](https://zenodo.org/records/13305826): `Segmentation.csv` and `videos.zip` (2.7 GB) | CC BY-NC 4.0 (non-commercial) |
| UCI Weight Lifting Exercises (dumbbell curls, 6 people) | [UCI repository](https://archive.ics.uci.edu/dataset/273) (small example file only); full file: [`pml-training.csv`](https://d396qusza40orc.cloudfront.net/predmachlearn/pml-training.csv) | CC BY 4.0 |
| MediaPipe Pose Landmarker model | [MediaPipe Pose Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker) | Apache 2.0 |

To use the REHAB24-6 videos, unzip `videos.zip` into `videos/` next to
`Segmentation.csv`; `build_dataset.py` finds them by itself.

## Files

| File | What it does |
|---|---|
| `start_coach.bat` | **Start here** (Windows): opens the menu in the `lift` environment |
| `run.py` | The menu: record, feedback, build, train, IMU and camera checks |
| `WristImu/WristImu.ino` | Arduino sketch: streams raw accelerometer and gyroscope data over USB **and** Bluetooth |
| `record_session.py` | Records webcam video and the IMU on one clock, one set or a full training plan |
| `usb_imu.py` | Reads the IMU over USB (also a stand-alone test) |
| `imu_filter.py` | Cleans the IMU data after each set (raw data is kept) |
| `pose_angles.py` | Joint angles from video; annotated video; live camera check |
| `features.py` | Rep detection and per-rep measurements |
| `build_dataset.py` | Builds `dataset.csv` from your sessions, REHAB24-6 and UCI |
| `uci_wle.py` | Reads the UCI curl dataset for `build_dataset.py` |
| `train_model.py` | Trains the correctness model, fault model and reference ranges |
| `coach.py` | Per-rep feedback and a coaching plan for a recording |
| `coaching.py` | The coaching text: cues, fixes, drills, tempo and weight advice |
| `feedback_video.py` | Draws the target arm path over the recording |
| `pick_stills.py` | Saves stills of the best and flagged reps (menu option **v**) |

## Setup (once)

**Arduino.** In the Arduino IDE install *Arduino Mbed OS Nano Boards* and the
libraries **ArduinoBLE** and **Arduino_BMI270_BMM150**, then upload
`WristImu/WristImu.ino`. LED: slow blink = waiting, solid = streaming, short
blips = Bluetooth connected but not streaming, fast blink = start-up failed. For
Bluetooth the board advertises as **LiftIMU**; do not pair it in Windows.

**Python** (Anaconda Prompt, not the Spyder console):

```
conda create -n lift python=3.11 -y
conda activate lift
python -m pip install mediapipe opencv-python bleak pyserial scikit-learn pandas scipy joblib
```

If `conda` fails because of the space in the Windows user name, use
`python -m conda create -n lift python=3.11 -y`, then
`"%USERPROFILE%\anaconda3\envs\lift\python.exe" -m pip install ...`.

**Pose model.** `pose_landmarker_full.task` is included; others are on the
[MediaPipe Pose Landmarker page](https://ai.google.dev/edge/mediapipe/solutions/vision/pose_landmarker).

## Quick start

Double-click `start_coach.bat`, press **U** (USB cable, most reliable) or **B**
(Bluetooth), then pick from the menu:

| Key | Action |
|---|---|
| 1 | Record a new session (then runs pose tracking) |
| 2 | Feedback on the newest session |
| 3 | Build the training dataset |
| 4 | Train the models |
| 5 | Redo pose tracking on the newest session |
| 6 / 7 | Check Python setup / live camera check |
| 8 / 9 | Find the IMU / test it (4 s stream, rate and drops) |
| i | Switch USB / Bluetooth |
| v | Save demo stills |

Every script also runs on its own with sensible defaults; `--help` lists its
options.

## Recording

The recorder asks for the exercise, a person ID and what the set is for:
**coaching** (feedback only), **correct** (every rep correct) or a **deliberate
mistake** (pick it from a list). Its label goes in `label.txt`, so each rep
inherits it. The **full training plan** records 4 × 10 correct reps and
2 × 8 reps per mistake in one sitting, with a rest screen between sets
(SPACE = next set, R = redo last, ESC = finish).

- **Camera** (check with menu option 7): curls from a three-quarter view, 30–45°
  off side-on; raises from the front; whole upper body and hips in frame.
- **Sensor:** same spot every time, back of the wrist above the wrist bone, snug.
- **Each set:** hold still 2 s (measures the gyroscope offset), tap the sensor
  once (sync check), then do the reps.
- If the IMU signal is lost, recording pauses and resumes by itself.

Each set is saved in `sessions\<date>_<exercise>_<person>_<label>\`:
`video.mp4`, `frames.csv`, `imu_raw.csv`, `imu.csv` (cleaned), `angles_both.csv`,
`landmarks.csv`, `annotated.mp4` and `label.txt`.

**IMU cleaning:** samples are put on an even 100 Hz grid, gaps up to 100 ms are
filled (longer gaps stay gaps), single-sample spikes are removed with a
3-sample median, then a 15 Hz zero-phase low-pass filter smooths the data.

## Data

- **Your recordings** in `sessions\` (the saved angles are used when there is no video).
- **REHAB24-6:** 10 people doing arm abduction and V-to-W, with correct and
  incorrect reps. Found automatically from `Segmentation.csv`; uses the saved
  pose results in `cache\rehab24\`, or the videos if they are there.
- **UCI curls:** 6 people, correct plus 4 mistakes, IMU only. It did **not**
  carry over to these rehab curls (ROC AUC 0.49), so training leaves it out
  unless you pass `--sources own rehab24 uci_wle`.

## Build and train

Menu options 3 and 4, or:

```
python build_dataset.py
python train_model.py --importance
```

For each exercise the trainer compares 3 feature sets (2D, 3D, 2D+3D) × 3 model
types (logistic, logistic + deviation features, gradient boosting), keeps the
best, and reports:

- ROC AUC and balanced accuracy, tested on **people** it never saw (3+ people)
  or on whole **sets** it never saw (one person);
- an **honest (nested)** estimate, with the model choice repeated without the
  test data: the number to quote;
- a **sensor comparison** (pose only, IMU only, both) and a **fault model**
  with a confusion table.

Reps are flagged when p(correct) < 0.5. Models go to `models\<exercise>.joblib`;
results to `results\<date_time>\` (one text file per exercise plus
`summary.csv`) and `results\summary_all.csv`.

Useful options: `--exercise curl`, `--no-nested` (faster), `--features 3D`,
`--model-type logistic`, `--sources own`, `--rehab-camera cam17`.

## Feedback

Menu option 2, or `python coach.py` (newest session). For each rep it prints the
verdict (OK / CHECK with p(correct)), the likely mistake, a focus cue and a fix,
plus measurements outside the typical range. It then writes a **coaching plan
for the next set** to `feedback.txt`: what went well, the main issue with why it
matters, how to fix it and drills to try, tempo against a target (curls 2 s up,
3 s down), weight advice (lower it when a load-related issue appears in a third
of the reps or the movement gets less smooth), and a form checklist.

`feedback.mp4` shows the recording with the **target arm** (green), the target
wrist path (green dots), your wrist path (orange) and short live cues.
`report.csv` has one row per rep.

## Measurements

| Sensor | Measurement | Shows |
|---|---|---|
| Pose | Elbow range, upper-arm movement, torso lean | Range of motion, elbow drift, swinging |
| Pose 3D | Arm raise height and direction, shoulder-to-ear gap, left-right difference | Height, side vs forward, shrugging, uneven arms |
| Pose | Rep time, share spent lifting, smoothness (SPARC) | Tempo and control |
| Accel | Forearm tilt range, jerkiness (LDLJ) | Range of motion and jerky movement, without the camera |
| Gyro | Peak vs average speed, lowering vs lifting speed | Swinging, dropping the weight |
| Gyro | Rotation in one plane, smoothness (SPARC), 4–12 Hz energy | Twisting, smoothness, shaking |

## Troubleshooting

| Problem | Fix |
|---|---|
| `SyntaxError` on a `python ...` line | Typed in the Spyder console; use Anaconda Prompt or `start_coach.bat` |
| NumPy or `typing_extensions` errors | Use the `lift` environment |
| USB: no Arduino found / no data | Close the Arduino Serial Monitor, use a data cable; option 8 lists ports; `--port COM5` |
| Bluetooth: `LiftIMU` not found | LED should slow-blink; remove LiftIMU from Windows Bluetooth devices if paired; reset the board; option 8 scans |
| Bluetooth drops | Laptop within 2 m; turn Bluetooth off and on after uploading; or press **U** for USB |
| `no data for 3 s while connected` | The board froze; it resets itself within 4 s and the recorder reconnects |
| Pose found in few frames | Whole upper body in view, better light, camera placement as above |
| `No reps found` | The moving arm is out of view or moves less than 20° |
| `Exercise unknown` | The session has no `label.txt`; add `--exercise curl` |
