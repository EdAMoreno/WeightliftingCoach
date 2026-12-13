"""Record a synced IMU + webcam session, one set or the full training plan.

Run: python record_session.py   (answer the questions; options: --help)
"""

import argparse
import asyncio
import csv
import os
import struct
import threading
import time
import types
from pathlib import Path

SERVICE_UUID = "19b10000-e8f2-537e-4f6c-d104768a1214"
CHAR_UUID = "19b10001-e8f2-537e-4f6c-d104768a1214"
BATCH_UUID = "19b10002-e8f2-537e-4f6c-d104768a1214"   # samples per notification
MAX_BATCH = 6                                          # most the firmware accepts
BATCH_LIMIT = 1        # samples per packet by default (most stable); --batch N to try more
PACKET = struct.Struct("<HI6h")  # seq, t_us, accel xyz, gyro xyz
ACC_SCALE = 8000.0   # must match the firmware
GYRO_SCALE = 16.0
SCAN_ATTEMPTS = 3
SCAN_TIMEOUT_S = 8.0
STALL_S = 3.0        # no IMU data for this long counts as a lost link
PAUSE_AFTER_S = 0.5  # recording pauses when no IMU sample arrived for this long
LOG_FILE = "imu_log.txt"   # link events, in the output folder


def default_imu():
    """The link chosen in start_coach.bat (WC_IMU), else USB."""
    value = os.environ.get("WC_IMU", "usb").strip().lower()
    return value if value in ("usb", "ble") else "usb"


# Screen colors (BGR)
WHITE = (255, 255, 255)
GREEN = (90, 210, 90)
AMBER = (0, 190, 255)
RED = (60, 60, 255)
GREY = (200, 200, 200)


def log(state, message):
    """Print a connection event and keep it for the log file."""
    stamp = time.strftime("%H:%M:%S")
    state.setdefault("log", []).append(f"{stamp}  [Bluetooth] {message}")
    print(f"  [Bluetooth] {message}")

# Full training plan per person and exercise
PLAN_CORRECT_SETS, PLAN_CORRECT_REPS = 4, 10   # 40 correct reps
PLAN_FAULT_SETS, PLAN_FAULT_REPS = 2, 8        # 16 reps per mistake
PLAN_REST_S = 60

# Exercise -> (name, camera placement, mistakes to record)
EXERCISES = {
    "curl": ("Bicep curl (elbow flexion)",
             "camera at a THREE-QUARTER view from the working arm's side (30-45 deg off side-on)",
             ["elbow_drift", "swing", "partial_range", "fast_lowering"]),
    "arm_abduction": ("Side arm raise (shoulder abduction)", "camera in FRONT",
                      ["shrug", "lean", "bent_elbow", "partial_range"]),
    "arm_vw": ("V-to-W arm raise", "camera in FRONT",
               ["lean", "partial_range", "uneven_arms"]),
}
SET_TYPES = {"coach": "Coaching session (get feedback, not used for training)",
             "correct": "Training data: every rep done CORRECTLY",
             "fault": "Training data: every rep done with ONE deliberate mistake"}

CHECKLIST = """What to check:
  1. The board's LED (with WristImu.ino uploaded):
       slow blink  = waiting for the laptop (good)
       solid / short blips = already connected to something else: close other
                     Bluetooth apps (nRF Connect, a second recorder), or
                     unplug and replug the board
       off / fast blink = the sketch is not running, or the IMU/Bluetooth
                     failed: re-upload the sketch, then unplug and replug
  2. Windows Settings > Bluetooth & devices: if LiftIMU (or "Arduino") is
     listed, choose Remove device. The recorder connects directly; pairing in
     Windows makes Windows hold the connection.
  3. After a recording that crashed or was closed early, press the board's
     reset button (or unplug and replug it).
  4. Bluetooth is on in Windows, and the board is within a couple of metres.
  5. Run: python record_session.py --scan   to see what the laptop can find.
  6. After uploading new firmware: turn Bluetooth off and on in Windows.
     If the LED shows a repeating pattern of 4 long and 4 short blinks, the
     board crashed: press reset and upload the current sketch.
  7. Device Manager > Bluetooth > your adapter > Power Management: untick
     "Allow the computer to turn off this device to save power".
  If Bluetooth keeps failing, choose USB in start_coach.bat: WristImu.ino
  streams over the cable too, no re-upload needed."""


# ---- Questions and labels ----

def choose(title, options):
    """Numbered menu; returns the chosen key."""
    keys = list(options)
    print(f"\n{title}")
    for i, key in enumerate(keys, 1):
        print(f"  {i}. {options[key]}")
    while True:
        answer = input(f"Choose 1-{len(keys)}: ").strip()
        if answer.isdigit() and 1 <= int(answer) <= len(keys):
            return keys[int(answer) - 1]
        if answer in keys:
            return answer
        print("  Please type one of the numbers.")


def clean_name(text):
    """Safe name for folders: letters, digits, - and _."""
    return "".join(c if c.isalnum() or c in "-_" else "_" for c in text.strip()).strip("_")


def write_label(session, exercise, person, set_type, fault):
    """Write label.txt (exercise, person, correct or the mistake)."""
    lines = [f"exercise={exercise}", f"person={person}"]
    if set_type == "correct":
        lines.append("correct=1")
    elif set_type == "fault":
        lines += ["correct=0", f"fault={fault}"]
    (session / "label.txt").write_text("\n".join(lines) + "\n")


# ---- Training plan ----

def build_plan(mode, fault, exercise, args):
    """List of sets to record: (kind, fault, target_reps)."""
    if mode == "coach":
        return [("coach", "", None)]
    if mode == "correct":
        return [("correct", "", args.reps_correct)]
    if mode == "fault":
        return [("fault", fault, args.reps_fault)]
    faults = [clean_name(f) for f in (args.faults or EXERCISES[exercise][2])]
    correct = [("correct", "", args.reps_correct)] * max(0, args.correct_sets)
    wrong = [("fault", f, args.reps_fault) for f in faults for _ in range(max(0, args.fault_sets))]
    if args.order == "grouped" or not correct or not wrong:
        return correct + wrong
    plan, c, w = [], 0, 0
    while c < len(correct) or w < len(wrong):
        if w >= len(wrong) or (c < len(correct) and c / len(correct) <= w / len(wrong)):
            plan.append(correct[c])
            c += 1
        else:
            plan.append(wrong[w])
            w += 1
    return plan


def describe(item):
    """One-line description of a planned set."""
    kind, fault, reps = item
    if kind == "coach":
        return "Coaching set (do your normal reps)"
    if kind == "correct":
        return f"CORRECT form, {reps} reps"
    return f"MISTAKE: {fault.replace('_', ' ')}, {reps} reps"


def ask_mode(args):
    """What to record: one set, or the full training plan."""
    if args.plan:
        return "plan"
    if args.set:
        return args.set
    return choose("What do you want to record?", {
        "plan": "FULL TRAINING PLAN (recommended): correct sets, then sets for each mistake",
        "correct": "One training set: every rep done CORRECTLY",
        "fault": "One training set: every rep with ONE deliberate mistake",
        "coach": "One coaching set (get feedback, not used for training)"})


# ---- Bluetooth (only with --imu ble) ----

def is_imu(device, adv, name):
    """True for our board: matched by advertised name or by its service ID."""
    seen = adv.local_name or device.name or ""
    uuids = [u.lower() for u in (adv.service_uuids or [])]
    return seen == name or SERVICE_UUID in uuids


async def find_imu(name, attempts=SCAN_ATTEMPTS, timeout=SCAN_TIMEOUT_S):
    """Scan several times; return the board, or None."""
    from bleak import BleakScanner
    for attempt in range(1, attempts + 1):
        device = await BleakScanner.find_device_by_filter(
            lambda d, adv: is_imu(d, adv, name), timeout=timeout)
        if device is not None:
            return device
        if attempt < attempts:
            print(f"  {name} not found yet, scanning again ({attempt + 1}/{attempts})...")
    return None


async def nearby_devices(name, timeout=6.0):
    """[(label, rssi, address, is_ours)] of advertising devices, strongest first."""
    from bleak import BleakScanner
    found = await BleakScanner.discover(timeout=timeout, return_adv=True)
    rows = [(adv.local_name or d.name or "(no name)", adv.rssi, d.address, is_imu(d, adv, name))
            for d, adv in found.values()]
    return sorted(rows, key=lambda r: -(r[1] if r[1] is not None else -999))


def not_found_message(name, devices):
    """Why the board was not found, with what the laptop can see."""
    lines = [f"No Bluetooth device named {name!r} found after {SCAN_ATTEMPTS} scans."]
    if devices:
        shown = ", ".join(f"{label} ({rssi} dBm)" for label, rssi, _, _ in devices[:8])
        lines.append(f"The laptop can see: {shown}")
    else:
        lines.append("The laptop sees no Bluetooth devices at all: Bluetooth may be off, "
                     "or the laptop's Bluetooth adapter is not working.")
    lines.append(CHECKLIST)
    return "\n".join(lines)


CONNECT_METHODS = [("device", True), ("address", True), ("address", False), ("device", False)]
CONFIG_FILE = "ble_config.json"   # remembers the method that worked, in the output folder


def method_label(method):
    """Readable name of a Bluetooth connection method."""
    target, fresh = method
    return f"{target}, {'fresh' if fresh else 'cached'} layout"


def make_client(device, method, on_disconnect=None):
    """Bluetooth client for one connection method."""
    from bleak import BleakClient
    target = device.address if method[0] == "address" else device
    kwargs = {"timeout": 20.0, "disconnected_callback": on_disconnect}
    if method[1]:
        try:
            return BleakClient(target, winrt={"use_cached_services": False}, **kwargs)
        except TypeError:
            pass
    return BleakClient(target, **kwargs)


async def reconnect(name, state):
    """Find the board again and connect quickly with the method that worked."""
    device = await find_imu(name, attempts=1, timeout=5.0)
    if device is None:
        return None
    method = tuple(state.get("method") or CONNECT_METHODS[0])
    await asyncio.sleep(0.5)
    client = make_client(device, method)
    try:
        await asyncio.wait_for(client.connect(), timeout=10.0)
        if client.services.get_characteristic(CHAR_UUID) is None:
            raise RuntimeError("IMU data channel missing")
        log(state, f"reconnected ({device.address})")
        return client
    except Exception as exc:  # noqa: BLE001
        log(state, f"reconnect failed: {type(exc).__name__}: {exc}")
        try:
            await client.disconnect()
        except Exception:  # noqa: BLE001
            pass
        return None


async def connect(device, state, on_disconnect=None):
    """Connect, trying each connection method in turn (the remembered one first)."""
    preferred = state.get("method")
    methods = ([tuple(preferred)] if preferred else []) + [
        m for m in CONNECT_METHODS if list(m) != list(preferred or [])]
    last = None
    for attempt, method in enumerate(methods, 1):
        await asyncio.sleep(0.5 if attempt == 1 else 1.5)
        client = make_client(device, method, on_disconnect)
        try:
            await client.connect()
            if client.services.get_characteristic(CHAR_UUID) is None:
                raise RuntimeError("connected, but the IMU data channel is missing")
            log(state, f"connected ({method_label(method)})")
            state["method"] = list(method)
            return client
        except Exception as exc:  # noqa: BLE001 - report the last one
            last = exc
            log(state, f"connection attempt {attempt} ({method_label(method)}) failed: "
                       f"{type(exc).__name__}: {exc}")
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass
    raise last


def load_ble_config(out_dir):
    """The connection method that worked last time."""
    import json
    try:
        return json.loads((Path(out_dir) / CONFIG_FILE).read_text())
    except (OSError, ValueError):
        return {}


def save_ble_config(out_dir, state):
    """Remember the connection method that worked."""
    import json
    if state.get("method"):
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / CONFIG_FILE).write_text(json.dumps({"method": state["method"]}))


async def connection_test(name, state, seconds=4.0):
    """Find the board, connect, stream for a few seconds, report what happened."""
    import platform
    try:
        from importlib.metadata import version
        bleak_version = version("bleak")
    except Exception:  # noqa: BLE001
        bleak_version = "unknown"
    log(state, f"Python {platform.python_version()}, bleak {bleak_version}, "
               f"{platform.system()} {platform.release()}")
    device = await find_imu(name)
    if device is None:
        log(state, "board not found")
        print(not_found_message(name, await nearby_devices(name)))
        return False
    log(state, f"found {device.address}")
    try:
        client = await connect(device, state)
    except Exception:  # noqa: BLE001
        log(state, "every connection method failed")
        return False
    count = [0]

    def on_data(_sender, data):
        count[0] += len(data) // PACKET.size

    try:
        await set_batch(client, state)
        await client.start_notify(CHAR_UUID, on_data)
        await asyncio.sleep(seconds)
        await client.stop_notify(CHAR_UUID)
    except Exception as exc:  # noqa: BLE001
        log(state, f"connected but streaming failed: {type(exc).__name__}: {exc}")
        return False
    finally:
        try:
            await client.disconnect()
        except Exception:  # noqa: BLE001
            pass
    rate = count[0] / seconds
    log(state, f"streamed {count[0]} samples in {seconds:.0f} s ({rate:.0f} Hz)")
    return count[0] > 0


def test_connection(name, out_dir):
    """--test-connect: run the Bluetooth connection test in a worker thread."""
    state = load_ble_config(out_dir)
    result = {}
    worker = threading.Thread(target=lambda: result.update(
        ok=asyncio.run(connection_test(name, state))))
    worker.start()
    worker.join()
    save_ble_config(out_dir, state)
    save_log(types.SimpleNamespace(state=state), Path(out_dir))
    if result.get("ok"):
        print(f"\nConnection test PASSED using: {method_label(state['method'])}. "
              "The recorder will use this method.")
    else:
        print(f"\nConnection test FAILED. Send {LOG_FILE} from the sessions folder.\n"
              + CHECKLIST)


async def set_batch(client, state):
    """Ask the board to pack several samples per notification, if the link allows."""
    mtu = getattr(client, "mtu_size", None) or 23
    batch = max(1, min(MAX_BATCH, state.get("batch_limit", BATCH_LIMIT),
                       state.get("batch_cap", MAX_BATCH), (mtu - 3) // PACKET.size))
    try:
        if client.services.get_characteristic(BATCH_UUID) is None:
            state["batch"] = 1
            return
        await client.write_gatt_char(BATCH_UUID, bytes([batch]), response=True)
        state["batch"] = batch
    except Exception as exc:  # noqa: BLE001 - fall back to one sample per notification
        log(state, f"could not set batch size ({exc}); using 1 sample per packet")
        state["batch"] = 1
    state["mtu"] = mtu
    log(state, f"MTU {mtu}, {state['batch']} sample(s) per packet")


async def ble_stream(name, rows, state, stop):
    """Stream IMU samples into rows until stop is set, reconnecting when lost."""
    # Find the board and connect
    log(state, f"scanning for {name}")
    device = await find_imu(name)
    if device is None:
        log(state, "not found")
        state["error"] = not_found_message(name, await nearby_devices(name))
        return
    log(state, f"found {device.address}")

    def on_data(_sender, data):
        host = time.perf_counter()
        state["last_rx"] = host
        for offset in range(0, len(data) - PACKET.size + 1, PACKET.size):
            rows.append((host, *PACKET.unpack_from(data, offset)))

    state["reconnects"] = 0
    try:
        client = await connect(device, state)
    except Exception as exc:  # noqa: BLE001
        state["error"] = f"Found {name} but could not connect: {exc}\n{CHECKLIST}"
        return

    # Stream; if the link is lost, reconnect and carry on
    while not stop.is_set():
        try:
            await set_batch(client, state)
            state["last_rx"] = time.perf_counter()
            await client.start_notify(CHAR_UUID, on_data)
            state["connected"] = True
            state["link"] = "up"
            while not stop.is_set() and client.is_connected:
                await asyncio.sleep(0.05)
                if time.perf_counter() - state["last_rx"] > STALL_S:
                    log(state, f"no data for {STALL_S:.0f} s while connected "
                               "(the board stopped sending); reconnecting")
                    break
            if not client.is_connected and not stop.is_set():
                log(state, "board disconnected")
            if client.is_connected and stop.is_set():
                try:
                    await client.stop_notify(CHAR_UUID)
                except Exception:  # noqa: BLE001
                    pass
        except Exception as exc:  # noqa: BLE001
            log(state, f"streaming error: {type(exc).__name__}: {exc}")
        finally:
            try:
                await client.disconnect()
            except Exception:  # noqa: BLE001
                pass
        if stop.is_set():
            break
        state["link"] = "lost"
        state["reconnects"] += 1
        client = None
        while client is None and not stop.is_set():
            client = await reconnect(name, state)
            if client is None:
                await asyncio.sleep(1.0)


def ble_thread(name, rows, state, stop):
    """Thread target: run the Bluetooth stream."""
    try:
        asyncio.run(ble_stream(name, rows, state, stop))
    except Exception as exc:
        state["error"] = f"Bluetooth error: {exc}\n{CHECKLIST}"


def scan_only(name):
    """--scan: list what the laptop can see over Bluetooth, marking the board."""
    print("Scanning for Bluetooth devices for 8 seconds...")
    try:
        devices = asyncio.run(nearby_devices(name, timeout=8.0))
    except Exception as exc:  # noqa: BLE001
        raise SystemExit(f"Bluetooth scan failed: {exc}\nIs Bluetooth turned on in Windows?")
    if not devices:
        raise SystemExit("No devices found. Bluetooth may be off, or the adapter is not working.")
    for label, rssi, address, ours in devices:
        mark = "  <-- the IMU" if ours else ""
        print(f"  {label:28s} {rssi if rssi is not None else '?':>5} dBm  {address}{mark}")
    if not any(ours for *_, ours in devices):
        print(f"\n{name} is not among them.\n{CHECKLIST}")


# ---- IMU link (USB or Bluetooth), shared by every set of a sitting ----

class ImuLink:
    """Runs the IMU stream in a background thread for the whole sitting."""

    def __init__(self, transport, name, port, state):
        self.transport, self.rows, self.state = transport, [], state
        self.stop = threading.Event()
        if transport == "usb":
            from usb_imu import usb_thread
            target = lambda: usb_thread(port, self.rows, self.state, self.stop)  # noqa: E731
        else:
            target = lambda: ble_thread(name, self.rows, self.state, self.stop)  # noqa: E731
        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    @property
    def error(self):
        return self.state.get("error")

    def wait_connected(self, timeout=60.0):
        """True once data flows; False on an error or after timeout seconds."""
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            if self.state.get("connected"):
                return True
            if self.error or not self.thread.is_alive():
                self.state.setdefault("error", "The IMU stream stopped before any data arrived.")
                return False
            time.sleep(0.05)
        self.state["error"] = f"No IMU data within {timeout:.0f} s."
        return False

    def up(self):
        """True while samples are arriving."""
        return (self.state.get("link") == "up"
                and time.perf_counter() - self.state.get("last_rx", 0) < PAUSE_AFTER_S)

    def close(self):
        self.stop.set()
        self.thread.join(timeout=3.0)


def save_log(link, out_dir):
    """Append this sitting's link events to the log file in the output folder."""
    lines = link.state.get("log")
    if not lines:
        return
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / LOG_FILE, "a") as f:
        f.write(f"=== {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n" + "\n".join(lines) + "\n")


class ImuMonitor:
    """Live IMU rate and drop rate for the preview window (not the saved video)."""

    def __init__(self, rows):
        self.rows, self.done, self.t, self.text = rows, len(rows), time.perf_counter(), "IMU: waiting"
        self.color = GREY

    def update(self):
        now = time.perf_counter()
        if now - self.t < 1.0:
            return
        new = self.rows[self.done:]
        self.done += len(new)
        rate = len(new) / (now - self.t)
        self.t = now
        if len(new) >= 2:
            span = (new[-1][1] - new[0][1]) % 65536 + 1
            drop = max(0.0, 1 - len(new) / span)
        else:
            drop = 1.0
        self.text = f"IMU {rate:.0f} Hz, {drop:.0%} dropped"
        ok = rate >= 80 and drop <= 0.05
        self.color = GREEN if ok else RED


# ---- Recorder screens ----

def put_lines(cv2, frame, lines, top=30):
    """Outlined text lines at the top-left of the frame."""
    y = top
    for text, color in lines:
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4,
                    cv2.LINE_AA)
        cv2.putText(frame, text, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2, cv2.LINE_AA)
        y += 30


def put_center(cv2, frame, text, color):
    """Large outlined text in the middle of the frame."""
    h, w = frame.shape[:2]
    scale = max(1.0, w / 640)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 3)
    org = ((w - tw) // 2, (h + th) // 2)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 8, cv2.LINE_AA)
    cv2.putText(frame, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 3, cv2.LINE_AA)


WINDOW = "WeightliftingCoach recorder"


def rest_screen(cv2, cap, link, lines, rest_s, can_redo):
    """Live preview between sets. Returns "go", "redo" or "stop"."""
    monitor = ImuMonitor(link.rows)
    start = time.perf_counter()
    keys = "SPACE = start set" + ("   R = redo last set" if can_redo else "") + "   ESC = finish"
    no_signal = ("IMU: no signal (check the cable / board)" if link.transport == "usb"
                 else "IMU: no Bluetooth signal (reconnecting...)")
    while True:
        ok, frame = cap.read()
        if not ok:
            time.sleep(0.01)
            continue
        monitor.update()
        left = rest_s - (time.perf_counter() - start)
        shown = frame.copy()
        imu_line = (monitor.text, monitor.color) if link.up() else (no_signal, AMBER)
        put_lines(cv2, shown, [*lines, imu_line, (keys, GREY)])
        if left > 0:
            put_center(cv2, shown, f"REST {left:.0f} s", AMBER)
        else:
            put_center(cv2, shown, "READY: press SPACE", GREEN)
        cv2.imshow(WINDOW, shown)
        key = cv2.waitKey(1) & 0xFF
        if key == 32:
            return "go"
        if key in (ord("r"), ord("R")) and can_redo:
            return "redo"
        if key == 27:
            return "stop"


# ---- Recording one set ----

def write_raw_imu(path, imu):
    """Write IMU samples to a CSV file."""
    with open(path, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["t_s", "seq", "ax_g", "ay_g", "az_g", "gx_dps", "gy_dps", "gz_dps"])
        for t_s, seq, *values in imu:
            out.writerow([f"{t_s:.5f}", seq, *(f"{v:.5f}" for v in values)])


def record_set(cv2, cap, link, session, header, fps, filtering=True):
    """Record one set into session/. Returns a result dict, or None if cancelled."""
    import shutil
    session.mkdir(parents=True, exist_ok=True)
    monitor = ImuMonitor(link.rows)
    start_row = len(link.rows)
    writer, t0, frame_times, pauses, paused_since = None, None, [], [], None
    # Live preview; video is written only while IMU data is arriving
    keys = "SPACE or q = end set   ESC = cancel set"
    cancelled = False
    while True:
        ok, frame = cap.read()
        host = time.perf_counter()
        if not ok:
            time.sleep(0.01)
            continue
        monitor.update()
        shown = frame.copy()
        if not link.up():
            if paused_since is None:
                paused_since = host
            put_lines(cv2, shown, [*header, ("IMU signal lost: waiting for it to come back",
                                             RED), (keys, GREY)])
            put_center(cv2, shown, "PAUSED", RED)
        else:
            if paused_since is not None:
                if t0 is not None:
                    pauses.append(host - paused_since)
                paused_since = None
            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(session / "video.mp4"),
                                         cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                t0 = host
            writer.write(frame)
            frame_times.append(host - t0)
            elapsed = frame_times[-1]
            put_lines(cv2, shown, [*header,
                                   (f"REC {int(elapsed // 60)}:{int(elapsed % 60):02d}"
                                    "   hold still 2 s, tap the sensor, then start", RED),
                                   (monitor.text, monitor.color), (keys, GREY)])
        cv2.imshow(WINDOW, shown)
        key = cv2.waitKey(1) & 0xFF
        if key in (32, ord("q")):
            break
        if key == 27:
            cancelled = True
            break
    if writer is not None:
        writer.release()
    if cancelled or not frame_times:
        shutil.rmtree(session, ignore_errors=True)
        return None

    # Save frame times, then the IMU samples (raw + cleaned)
    with open(session / "frames.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["frame", "t_s"])
        out.writerows((i, f"{t:.4f}") for i, t in enumerate(frame_times))

    imu, dropped = align_imu(link.rows[start_row:], t0)
    filter_line = None
    if filtering:
        write_raw_imu(session / "imu_raw.csv", imu)
        try:
            import pandas as pd
            from imu_filter import save_clean, summary
            clean = save_clean(session)
            filter_line = summary(pd.read_csv(session / "imu_raw.csv"), clean)
        except Exception as exc:  # noqa: BLE001 - never lose a set over the filter
            write_raw_imu(session / "imu.csv", imu)
            filter_line = f"  filter: skipped ({type(exc).__name__}: {exc}); imu.csv is raw"
    else:
        write_raw_imu(session / "imu.csv", imu)
    return {"session": session, "imu": imu, "dropped": dropped,
            "duration": frame_times[-1], "pauses": pauses, "filter": filter_line}


def imu_quality(imu, dropped, transport="usb"):
    """Summary lines and warnings about the recorded IMU stream."""
    if len(imu) < 2:
        return ["  imu:   no samples received"]
    t = [row[0] for row in imu]
    rate = (len(imu) - 1) / max(t[-1] - t[0], 1e-6)
    gap = max(b - a for a, b in zip(t, t[1:]))
    share = dropped / (len(imu) + dropped)
    lines = [f"  imu:   {len(imu)} samples, {rate:.1f} Hz, {dropped} dropped ({share:.1%}), "
             f"longest gap {gap * 1000:.0f} ms"]
    if rate < 80 or share > 0.05:
        hint = ("Check the USB cable and that nothing else is reading the port."
                if transport == "usb" else
                "Move the laptop closer, close other Bluetooth apps, or use USB.")
        lines.append(f"  warning: IMU data is patchy (below 80 Hz or over 5% dropped). {hint}")
    return lines


def align_imu(rows, t0):
    """Convert raw (host, seq, t_us, 6 x int16) rows to rows on the shared clock."""
    out, dropped = [], 0
    # Split where the board restarted; undo counter wrap-around
    segments, current = [], []
    seq_hi = us_hi = 0
    prev_seq = prev_us = None
    for host, seq, t_us, *raw in rows:
        if prev_us is not None and t_us < prev_us:
            if prev_us > (1 << 32) - 20_000_000:
                us_hi += 1 << 32
            else:
                segments.append(current)
                current, seq_hi, us_hi, prev_seq = [], 0, 0, None
        if prev_seq is not None and seq < prev_seq:
            seq_hi += 1 << 16
        prev_seq, prev_us = seq, t_us
        current.append((host, seq + seq_hi, (t_us + us_hi) * 1e-6, raw))
    segments.append(current)

    # Map board time onto the laptop clock, scale to g and deg/s
    for segment in segments:
        if not segment:
            continue
        offset = min(host - dev for host, _, dev, _ in segment)
        last_seq = None
        for _host, seq, dev, raw in segment:
            if last_seq is not None:
                dropped += max(0, seq - last_seq - 1)
            last_seq = seq
            accel = [v / ACC_SCALE for v in raw[:3]]
            gyro = [v / GYRO_SCALE for v in raw[3:]]
            out.append((dev + offset - t0, seq, *accel, *gyro))
    out.sort(key=lambda r: r[0])
    return out, dropped


# ---- After recording ----

def run_pose_tracking(session, args):
    """Run MediaPipe on the new recording: angles + annotated.mp4."""
    try:
        from pose_angles import find_pose_model, process_session
    except ImportError:
        print("\nPose tracking skipped: put pose_angles.py in this folder.")
        return
    model = find_pose_model(args.model)
    if model is None:
        print("\nPose tracking skipped: no pose_landmarker*.task model found here "
              "(or pass --model).")
        return
    print(f"\nRunning pose tracking on {session.name} with {model.name}...")
    process_session(session, model, show=args.show_pose, save=True, progress=True)


# ---- Command line and the recording session ----

def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--camera", type=int, default=0, help="webcam index")
    parser.add_argument("--imu", choices=["usb", "ble"], default=default_imu(),
                        help="IMU link: usb (cable) or ble (Bluetooth); default: the choice "
                             "made in start_coach.bat, else usb")
    parser.add_argument("--port", default="auto", help="USB serial port, e.g. COM5 "
                        "(default: find the Arduino)")
    parser.add_argument("--name", default="LiftIMU", help="BLE device name (--imu ble)")
    parser.add_argument("--out", default="sessions", help="output folder")
    parser.add_argument("--scan", action="store_true",
                        help="only list nearby Bluetooth devices, then exit")
    parser.add_argument("--test-connect", action="store_true",
                        help="test the Bluetooth connection, then exit")
    parser.add_argument("--batch", type=int, default=BATCH_LIMIT,
                        help=f"samples per Bluetooth packet (1-{MAX_BATCH}; --imu ble only)")
    parser.add_argument("--no-filter", action="store_true",
                        help="save the raw IMU samples as imu.csv (no smoothing)")
    parser.add_argument("--exercise", choices=sorted(EXERCISES), help="skip the exercise question")
    parser.add_argument("--person", help="person ID, e.g. p01")
    parser.add_argument("--set", choices=sorted(SET_TYPES),
                        help="record one set: coach, correct or fault")
    parser.add_argument("--fault", help="mistake name for --set fault, e.g. elbow_drift")
    parser.add_argument("--plan", action="store_true", help="record the full training plan")
    parser.add_argument("--correct-sets", type=int, default=PLAN_CORRECT_SETS)
    parser.add_argument("--fault-sets", type=int, default=PLAN_FAULT_SETS,
                        help="sets per mistake")
    parser.add_argument("--reps-correct", type=int, default=PLAN_CORRECT_REPS)
    parser.add_argument("--reps-fault", type=int, default=PLAN_FAULT_REPS)
    parser.add_argument("--faults", nargs="+", help="mistakes to include (default: all listed)")
    parser.add_argument("--order", choices=["grouped", "interleaved"], default="grouped",
                        help="grouped: all correct sets first, then the mistakes; interleaved: "
                             "correct sets spread between the mistakes")
    parser.add_argument("--rest", type=int, default=PLAN_REST_S, help="rest between sets (s)")
    parser.add_argument("--model", help="MediaPipe pose .task file "
                        "(default: pose_landmarker_full.task etc. in this folder)")
    parser.add_argument("--no-pose", action="store_true",
                        help="skip pose tracking after recording")
    parser.add_argument("--show-pose", action="store_true",
                        help="show the annotated video while pose tracking runs")
    return parser.parse_args()


def ask_person(args, out_dir):
    """Person ID from --person, else asked (Enter reuses the last one)."""
    person = args.person
    if not person:
        last_file = out_dir / "last_person.txt"
        last = last_file.read_text().strip() if last_file.exists() else ""
        prompt = f"\nPerson ID (e.g. p01){f' [Enter = {last}]' if last else ''}: "
        while not person:
            person = clean_name(input(prompt)) or last
        out_dir.mkdir(parents=True, exist_ok=True)
        last_file.write_text(person)
    return clean_name(person)


def ask_fault(args, mode, exercise):
    """Name of the deliberate mistake for a single fault set ('' otherwise)."""
    fault = clean_name(args.fault or "")
    if mode == "fault" and not fault:
        options = {f: f.replace("_", " ") for f in EXERCISES[exercise][2]}
        options["other"] = "other (type a name)"
        fault = choose("Which mistake will be done on purpose?", options)
        while fault == "other" or not fault:
            fault = clean_name(input("Mistake name (e.g. elbow_drift): ").lower())
    return fault


def confirm_plan(plan, args):
    """Show a multi-set plan and ask to start; False if the user says no."""
    if len(plan) <= 1:
        return True
    reps = sum(r or 0 for _, _, r in plan)
    minutes = (sum((r or 10) * 3 + 20 for _, _, r in plan) + args.rest * (len(plan) - 1)) / 60
    print(f"Plan: {len(plan)} sets, {reps} reps, about {minutes:.0f} minutes ({args.order}):")
    for n, item in enumerate(plan, 1):
        print(f"  {n:2d}. {describe(item)}")
    if args.order == "grouped":
        print("  Tip: with --order interleaved the correct sets are spread between the "
              "mistakes, so tiredness late in the session is not mistaken for bad form.")
    return not input("Start? [Enter = yes, n = no] ").strip().lower().startswith("n")


def connect_imu(args, out_dir):
    """Start the IMU link and wait for data; exits with the reason if it fails."""
    if args.imu == "usb":
        state = {}
        print("Looking for the IMU on USB...")
    else:
        state = {**load_ble_config(out_dir), "batch_limit": args.batch}
        print(f"Looking for {args.name} over Bluetooth...")
    link = ImuLink(args.imu, args.name, args.port, state)
    if not link.wait_connected():
        link.close()
        save_log(link, out_dir)
        print("\nTip: test the IMU on its own first (menu option 9).")
        raise SystemExit(link.error)
    print("IMU streaming over USB." if args.imu == "usb" else
          f"IMU connected over Bluetooth ({link.state.get('batch', 1)} sample(s) per packet).")
    return link


def open_camera(cv2, args, link):
    """Open the webcam; returns (capture, frames per second)."""
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        link.close()
        raise SystemExit(f"Could not open camera {args.camera}.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:
        fps = 30.0
    return cap, fps


def session_folder(out_dir, plan, index, exercise, person):
    """Folder name for one set, e.g. 20261209_101500_curl_p01_swing_s03."""
    kind, set_fault, _ = plan[index]
    tag = {"coach": "", "correct": "_correct"}.get(kind, f"_{set_fault}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = f"_s{index + 1:02d}" if len(plan) > 1 else ""
    return out_dir / f"{stamp}_{exercise}_{person}{tag}{suffix}"


def report_set(result, index, args):
    """Print what was saved for one set: IMU quality, filtering, pauses."""
    print(f"Saved set {index + 1}: {result['session'].name}")
    for line in imu_quality(result["imu"], result["dropped"], args.imu):
        print(line)
    if result["filter"]:
        print(result["filter"])
    if result["pauses"]:
        print(f"  paused {len(result['pauses'])} time(s), {sum(result['pauses']):.0f} s "
              "in total. If a rep was cut, press R on the next screen to redo the set.")


def wrap_up(done, link, args):
    """Summary of the sitting, then pose tracking on every new set."""
    if not done:
        print("No sets recorded.")
        return
    print(f"\nRecorded {len(done)} set(s):")
    for r in done:
        rate = ((len(r["imu"]) - 1) / max(r["imu"][-1][0] - r["imu"][0][0], 1e-6)
                if len(r["imu"]) > 1 else 0)
        print(f"  {r['session'].name:55s} {r['duration']:5.0f} s  IMU {rate:4.0f} Hz"
              + (f"  paused {len(r['pauses'])}x" if r["pauses"] else ""))
    if link.state.get("reconnects"):
        print(f"  the IMU link was lost and recovered {link.state['reconnects']} time(s)")
    if not args.no_pose:
        for r in done:
            run_pose_tracking(r["session"], args)
    if any(r["item"][0] == "coach" for r in done):
        print("\nFor feedback, run coach.py (it uses the newest session).")
    elif len(done) > 1:
        print("\nNext: build the dataset (menu option 3), then train (option 4).")


def main():
    args = parse_args()

    # Bluetooth tools that run on their own
    if args.scan:
        scan_only(args.name)
        return
    if args.test_connect:
        test_connection(args.name, args.out)
        return

    # Questions: exercise, person, what to record
    out_dir = Path(args.out)
    print(f"IMU link: {'USB cable' if args.imu == 'usb' else 'Bluetooth'}"
          f"{'' if not args.no_filter else ' (no filtering)'}")
    exercise = args.exercise or choose(
        "Which exercise will be done?", {k: v[0] for k, v in EXERCISES.items()})
    person = ask_person(args, out_dir)
    mode = ask_mode(args)
    fault = ask_fault(args, mode, exercise)
    plan = build_plan(mode, fault, exercise, args)
    if not plan:
        raise SystemExit("The plan is empty: check --correct-sets / --fault-sets / --faults.")

    title, camera_hint, _ = EXERCISES[exercise]
    print(f"\n{title} | person {person}")
    if not confirm_plan(plan, args):
        return
    print(f"Place the {camera_hint}, with the whole upper body in view.")

    # Connect the IMU and the camera
    import cv2
    link = connect_imu(args, out_dir)
    cap, fps = open_camera(cv2, args, link)

    # Record the sets: rest screen, then the set (R on the rest screen redoes the last one)
    done, index, last = [], 0, None
    try:
        while index < len(plan):
            nxt = [(f"Next: set {index + 1}/{len(plan)}  {describe(plan[index])}", WHITE)]
            choice = rest_screen(cv2, cap, link, nxt, args.rest if index > 0 else 0,
                                 can_redo=last is not None)
            if choice == "stop":
                break
            if choice == "redo":
                import shutil
                shutil.rmtree(last["session"], ignore_errors=True)
                done.remove(last)
                index -= 1
                last = None
                print(f"Redoing set {index + 1}.")
            kind, set_fault, _ = plan[index]
            session = session_folder(out_dir, plan, index, exercise, person)
            header = [(f"Set {index + 1}/{len(plan)}: {describe(plan[index])}",
                       GREEN if kind == "correct" else AMBER if kind == "fault" else WHITE)]
            result = record_set(cv2, cap, link, session, header, fps,
                                filtering=not args.no_filter)
            if result is None:
                print("Set cancelled; nothing saved.")
                last = None
                continue
            write_label(session, exercise, person, kind, set_fault)
            result["item"] = plan[index]
            done.append(result)
            last = result
            report_set(result, index, args)
            index += 1
    finally:
        cap.release()
        cv2.destroyAllWindows()
        link.close()
        if args.imu == "ble":
            save_ble_config(out_dir, link.state)
        save_log(link, out_dir)

    # Summary and pose tracking
    wrap_up(done, link, args)


if __name__ == "__main__":
    main()
