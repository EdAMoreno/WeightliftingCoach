"""Read the wrist IMU over the USB cable (board running WristImu.ino).

Run: python usb_imu.py   (stream 4 s and report; --list shows serial ports)
"""

import argparse
import struct
import threading
import time

PACKET = struct.Struct("<HI6h")   # seq, t_us, accel xyz, gyro xyz (as WristImu.ino)
SYNC = b"\xA5\x5A"
FRAME = len(SYNC) + PACKET.size + 1   # sync + record + XOR check = 21 bytes
ACC_SCALE = 8000.0    # must match WristImu.ino
GYRO_SCALE = 16.0
ARDUINO_VID = 0x2341
STALL_S = 3.0         # no data for this long counts as a lost link

def log(state, message):
    """Print a link event and keep it for the session log."""
    stamp = time.strftime("%H:%M:%S")
    state.setdefault("log", []).append(f"{stamp}  [USB] {message}")
    print(f"  [USB] {message}")


# ---- Decoding the byte stream ----

class FrameParser:
    """Turn a raw byte stream into decoded sample records."""

    def __init__(self):
        self.buf = bytearray()
        self.bad = 0

    def feed(self, data):
        """Add bytes; return every complete, checked record."""
        self.buf += data
        out = []
        while True:
            # Find the next frame start (A5 5A)
            start = self.buf.find(SYNC)
            if start < 0:
                del self.buf[:max(0, len(self.buf) - 1)]
                return out
            if start:
                del self.buf[:start]
            if len(self.buf) < FRAME:
                return out
            # Keep the frame only if its XOR check byte matches
            record = bytes(self.buf[2:2 + PACKET.size])
            check = 0
            for b in record:
                check ^= b
            if check == self.buf[FRAME - 1]:
                out.append(PACKET.unpack(record))
                del self.buf[:FRAME]
            else:
                self.bad += 1
                del self.buf[:1]


# ---- Finding the board ----

def list_ports():
    """Serial ports the PC can see."""
    from serial.tools import list_ports as lp
    return list(lp.comports())


def find_port():
    """The Arduino's COM port, or None."""
    ports = list_ports()
    for p in ports:
        if p.vid == ARDUINO_VID:
            return p.device
    for p in ports:
        text = f"{p.description} {p.manufacturer or ''}".lower()
        if "arduino" in text or "nano 33" in text:
            return p.device
    return None


def not_found_message():
    """Why no board was found, with the ports the PC can see."""
    ports = list_ports()
    lines = ["No Arduino found on USB."]
    if ports:
        lines.append("Serial ports the PC can see: "
                     + ", ".join(f"{p.device} ({p.description})" for p in ports))
        lines.append("If the board is one of these, pass it with --port, e.g. --port COM5.")
    else:
        lines.append("The PC sees no serial ports at all: check the cable (data, not "
                     "charge-only) and that the board's LED is blinking.")
    return "\n".join(lines)


def open_port(port):
    """Open the board's serial port and clear old bytes."""
    import serial
    ser = serial.Serial(port, 115200, timeout=0.05)
    ser.dtr = True
    ser.reset_input_buffer()
    return ser


# ---- Streaming ----

def usb_stream(port, rows, state, stop):
    """Stream IMU samples into rows until stop is set."""
    import serial
    state["reconnects"] = 0
    state["batch"] = 1
    auto = port in (None, "", "auto")
    first = True
    while not stop.is_set():
        # Find and open the port (keep retrying after the first success)
        device = find_port() if auto else port
        if device is None:
            if first:
                state["error"] = not_found_message()
                log(state, "board not found")
                return
            time.sleep(1.0)
            continue
        try:
            ser = open_port(device)
        except (serial.SerialException, OSError) as exc:
            if first:
                state["error"] = (f"Found {device} but could not open it: {exc}\n"
                                  "Is the Arduino Serial Monitor (or another recorder) "
                                  "still open?")
                log(state, f"could not open {device}: {exc}")
                return
            time.sleep(1.0)
            continue
        log(state, f"{'opened' if first else 'reopened'} {device}")
        first = False
        # Read frames until the board goes quiet or the port is lost
        parser = FrameParser()
        state["last_rx"] = time.perf_counter()
        got_data = False
        try:
            while not stop.is_set():
                data = ser.read(ser.in_waiting or 1)
                host = time.perf_counter()
                if data:
                    for record in parser.feed(data):
                        rows.append((host, *record))
                        state["last_rx"] = host
                        if not got_data:
                            got_data = True
                            state["connected"] = True
                            state["link"] = "up"
                if host - state["last_rx"] > STALL_S:
                    log(state, f"no data for {STALL_S:.0f} s (board stopped or reset); "
                               "reopening")
                    break
        except (serial.SerialException, OSError) as exc:
            log(state, f"port lost: {type(exc).__name__}: {exc}")
        finally:
            try:
                ser.close()
            except Exception:  # noqa: BLE001
                pass
            if parser.bad:
                log(state, f"{parser.bad} corrupted frame(s) skipped")
        # Lost: mark it and reopen
        if stop.is_set():
            break
        state["link"] = "lost"
        state["reconnects"] += 1
        time.sleep(0.5)


def usb_thread(port, rows, state, stop):
    """Thread target, same shape as record_session.ble_thread."""
    try:
        usb_stream(port, rows, state, stop)
    except ImportError:
        state["error"] = "pyserial is not installed: python -m pip install pyserial"
    except Exception as exc:
        state["error"] = f"USB IMU error: {exc}"


# ---- Stand-alone test ----

def test_stream(port="auto", seconds=4.0):
    """Find the board, stream for a few seconds, report rate, drops and a gravity check."""
    rows, state, stop = [], {}, threading.Event()
    worker = threading.Thread(target=usb_thread, args=(port, rows, state, stop), daemon=True)
    worker.start()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds + 3 and not state.get("error"):
        if state.get("connected") and time.perf_counter() - state.get("t_start", 1e18) > seconds:
            break
        if state.get("connected") and "t_start" not in state:
            state["t_start"] = time.perf_counter()
            start_index = len(rows)
        time.sleep(0.05)
    stop.set()
    worker.join(timeout=2)
    if state.get("error"):
        print(state["error"])
        return False
    if not state.get("connected"):
        print("Port opened but no IMU data arrived.")
        return False
    got = rows[start_index:]
    if len(got) < 2:
        print("Almost no samples arrived.")
        return False
    span = got[-1][0] - got[0][0]
    sent = (got[-1][1] - got[0][1]) % 65536 + 1
    drop = max(0, sent - len(got))
    ax, ay, az = (v / ACC_SCALE for v in got[-1][3:6])
    g = (ax * ax + ay * ay + az * az) ** 0.5
    print(f"Streamed {len(got)} samples in {span:.1f} s ({(len(got) - 1) / span:.0f} Hz), "
          f"{drop} dropped ({drop / sent:.1%}).")
    print(f"Gravity check: |accel| = {g:.2f} g (should be close to 1.00 when still).")
    return True


def parse_args():
    """Command-line options."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--port", default="auto", help="COM port, e.g. COM5 (default: find it)")
    parser.add_argument("--seconds", type=float, default=4.0)
    parser.add_argument("--list", action="store_true", help="list serial ports and exit")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.list:
        ports = list_ports()
        if not ports:
            print("No serial ports found.")
        for p in ports:
            mark = "  <-- Arduino" if p.vid == ARDUINO_VID else ""
            print(f"  {p.device:8s} {p.description}{mark}")
        return
    ok = test_stream(args.port, args.seconds)
    print("\nUSB test PASSED." if ok else "\nUSB test FAILED.")


if __name__ == "__main__":
    main()
