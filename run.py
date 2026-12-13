"""WeightliftingCoach launcher: press Run and pick what to do."""

import os
import sys

LINKS = {"usb": "USB cable", "ble": "Bluetooth"}

# Menu: key -> (label, script to run; None = handled here)
ACTIONS = {
    "1": ("Record a new session", "record_session"),
    "2": ("Feedback on the newest session", "coach"),
    "3": ("Build the training dataset", "build_dataset"),
    "4": ("Train the models", "train_model"),
    "5": ("Redo pose tracking on the newest session", "pose_angles"),
    "6": ("Check Python setup", None),
    "7": ("Live camera check (set up the camera before recording)", None),
    "8": ("Find the IMU", None),
    "9": ("Test the IMU (stream for 4 s)", None),
    "i": ("Switch the IMU link", None),
    "v": ("Save demo stills (best rep and flagged reps from each feedback video)", "pick_stills"),
}

# Packages the project needs (import name -> pip name when different)
NEEDED = ["numpy", "pandas", "scipy", "sklearn", "joblib", "cv2", "mediapipe", "serial",
          "bleak"]
PIP_NAMES = {"sklearn": "scikit-learn", "cv2": "opencv-python", "serial": "pyserial"}


# ---- IMU link (USB or Bluetooth) ----

def ask_link():
    """Ask USB or Bluetooth; returns "usb" or "ble"."""
    print("\nHow is the wrist IMU connected?")
    print("  1. USB cable  (most reliable)")
    print("  2. Bluetooth  (wireless)")
    while True:
        answer = input("Choose 1-2 [Enter = 1]: ").strip().lower()
        if answer in ("", "1", "u", "usb"):
            return "usb"
        if answer in ("2", "b", "ble", "bluetooth"):
            return "ble"
        print("  Please type 1 or 2.")


def current_link():
    """The link chosen in start_coach.bat, if any."""
    value = os.environ.get("WC_IMU", "").strip().lower()
    return value if value in LINKS else None


def set_link(link):
    """Pass the link choice on to the scripts."""
    os.environ["WC_IMU"] = link


# ---- Menu actions ----

def check_packages():
    """Report which Python is running and which packages fail to import."""
    import importlib
    print(f"\nPython: {sys.executable}")
    broken = {}
    for name in NEEDED:
        try:
            importlib.import_module(name)
        except Exception as error:
            broken[name] = f"{type(error).__name__}: {str(error).splitlines()[0][:100]}"
    if not broken:
        print("All packages import correctly.")
        return
    for name, error in broken.items():
        print(f"  {name:10s} {error}")
    if "envs" not in sys.executable.lower():
        print("\nThis is the base Anaconda Python, whose packages are mixed up.\n"
              "Close this and double-click start_coach.bat instead (it uses the\n"
              "'lift' environment), or set Spyder's interpreter to lift's python.exe.")
    else:
        names = " ".join(PIP_NAMES.get(n, n) for n in broken)
        print(f'\nFix: in Anaconda Prompt run\n  "{sys.executable}" -m pip install '
              f"--force-reinstall {names}")


def live_camera_check():
    """Live webcam preview with both arms' tracked angles (pose_angles --live)."""
    try:
        from pose_angles import live_check, require_pose_model
        live_check(require_pose_model())
    except SystemExit as stop:
        if stop.code not in (None, 0):
            print(stop.code)
    except Exception as error:
        print(f"\nLive check stopped: {type(error).__name__}: {str(error).splitlines()[0][:200]}")
        check_packages()


def run(module_name, args=()):
    """Run one script's main() as if it were started with the given arguments."""
    try:
        module = __import__(module_name)
    except Exception as error:
        print(f"\nCould not start {module_name}.py: {type(error).__name__}: "
              f"{str(error).splitlines()[0][:200]}")
        check_packages()
        return
    saved = sys.argv
    sys.argv = [f"{module_name}.py", *args]
    try:
        module.main()
    except SystemExit as stop:
        if stop.code not in (None, 0):
            print(stop.code if isinstance(stop.code, str) else f"Stopped ({stop.code}).")
    except KeyboardInterrupt:
        print("\nStopped.")
    except Exception:
        import traceback
        traceback.print_exc()
        print(f"\n{module_name}.py stopped with the error above. Send it over if it is unclear.")
    finally:
        sys.argv = saved


def find_imu(link):
    """List serial ports (USB) or scan for the board (Bluetooth)."""
    if link == "usb":
        run("usb_imu", ["--list"])
    else:
        run("record_session", ["--scan"])


def test_imu(link):
    """Stream for 4 s over the chosen link and report."""
    if link == "usb":
        run("usb_imu", [])
    else:
        run("record_session", ["--test-connect"])


# ---- Menu loop ----

def main():
    link = current_link() or ask_link()
    set_link(link)
    while True:
        print(f"\nWeightliftingCoach   (IMU link: {LINKS[link]})")
        # Show the menu
        for key, (label, _) in ACTIONS.items():
            extra = ""
            if key == "8":
                extra = " (list USB ports)" if link == "usb" else " (Bluetooth scan)"
            elif key == "9":
                extra = f" over {LINKS[link]}"
            elif key == "i":
                extra = f" (now {LINKS[link]})"
            print(f"  {key}. {label}{extra}")
        print("  q. Quit")
        # Run the chosen action
        choice = input("Choose: ").strip().lower()
        if choice in ("q", "quit", ""):
            break
        if choice == "6":
            check_packages()
        elif choice == "7":
            live_camera_check()
        elif choice == "8":
            find_imu(link)
        elif choice == "9":
            test_imu(link)
        elif choice == "i":
            link = ask_link()
            set_link(link)
        elif choice in ACTIONS:
            run(ACTIONS[choice][1])
        else:
            print("Please type 1-9, i, v or q.")


if __name__ == "__main__":
    main()
