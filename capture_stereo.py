"""Preview and save raw ZED stereo pairs. ZED SDK is optional for preview."""
import argparse
import os
from pathlib import Path
import sys
from threading import Event, Lock, Thread
from time import monotonic

import cv2
import numpy as np


def read_camera(publish, stop):
    try:
        import pyzed.sl as sl
    except (ImportError, OSError, ValueError):
        publish("ZED SDK unavailable")
        return

    while not stop.is_set():
        publish("Connecting to ZED...")
        camera = sl.Camera()
        try:
            settings = sl.InitParameters()
            settings.camera_resolution = sl.RESOLUTION.HD720
            settings.camera_fps = 30
            settings.depth_mode = sl.DEPTH_MODE.NONE
            status = camera.open(settings)
            if status != sl.ERROR_CODE.SUCCESS:
                publish(f"ZED unavailable: {status}")
            else:
                runtime = sl.RuntimeParameters()
                left, right = sl.Mat(), sl.Mat()
                while not stop.is_set():
                    status = camera.grab(runtime)
                    if status != sl.ERROR_CODE.SUCCESS:
                        publish(f"ZED grab failed: {status}")
                        break
                    left_status = camera.retrieve_image(left, sl.VIEW.LEFT_UNRECTIFIED)
                    right_status = camera.retrieve_image(right, sl.VIEW.RIGHT_UNRECTIFIED)
                    if (left_status, right_status) != (sl.ERROR_CODE.SUCCESS,) * 2:
                        publish("Could not retrieve both ZED images")
                        break
                    publish("ZED connected", (left.get_data().copy(), right.get_data().copy()))
        except Exception as exc:
            publish(f"ZED error: {exc}")
        finally:
            camera.close()
        stop.wait(2)


def preview(image, pattern):
    scaled = cv2.resize(image, (640, 360), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
    display = cv2.cvtColor(scaled, cv2.COLOR_BGRA2BGR) if scaled.shape[2] == 4 else scaled
    found, corners = cv2.findChessboardCorners(
        gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_FAST_CHECK
    )
    if found:
        cv2.drawChessboardCorners(display, pattern, corners, found)
    return display, corners if found else None


class Coverage:
    def __init__(self, pattern):
        cols, rows = pattern
        self.board = np.zeros((cols * rows, 3), dtype=np.float32)
        self.board[:, :2] = np.mgrid[:cols, :rows].T.reshape(-1, 2)
        # Approximate intrinsics for the 640 x 360 preview.
        self.intrinsics = np.array([[350., 0, 320], [0, 350., 180], [0, 0, 1]])
        self.minimum = np.full((2, 4), np.inf)
        self.maximum = np.full((2, 4), -np.inf)
        self.count = 0

    def add(self, detections):
        if any(corners is None for corners in detections):
            return
        metrics = []
        for corners in detections:
            x, y = corners.reshape(-1, 2).mean(axis=0)
            area = cv2.contourArea(cv2.convexHull(corners))
            ok, rotation, _ = cv2.solvePnP(self.board, corners, self.intrinsics, None)
            if not ok:
                return
            normal_z = abs(cv2.Rodrigues(rotation)[0][2, 2])
            tilt = np.degrees(np.arccos(np.clip(normal_z, 0, 1)))
            metrics.append((x / 640, y / 360, area / (640 * 360), tilt))
        self.minimum = np.minimum(self.minimum, metrics)
        self.maximum = np.maximum(self.maximum, metrics)
        self.count += 1

    def scores(self):
        if not self.count:
            return np.zeros(4)
        ranges = self.maximum - self.minimum
        ranges[:, 3] = self.maximum[:, 3]
        return 100 * np.clip(ranges.min(axis=0) / [0.8, 0.8, 0.38, 30], 0, 1)

    def draw(self, footer):
        font = cv2.FONT_HERSHEY_SIMPLEX
        white = (230, 230, 230)
        cv2.putText(footer, f"Coverage | detected pairs: {self.count}", (12, 77),
                    font, 0.56, white, 1, cv2.LINE_AA)
        for column, (label, score) in enumerate(zip(
            ("X", "Y", "Size", "Skew (approx.)"), self.scores()
        )):
            x = 12 + column * 320
            cv2.putText(footer, f"{label}  {score:.0f}%", (x, 106),
                        font, 0.56, white, 1, cv2.LINE_AA)
            cv2.rectangle(footer, (x, 116), (x + 290, 129), (65, 65, 65), -1)
            width = round(290 * score / 100)
            if width:
                cv2.rectangle(footer, (x, 116), (x + width - 1, 129), (113, 188, 74), -1)


def existing_detections(folder, pattern):
    for left in sorted((folder / "left").glob("left_*.png")):
        right = folder / "right" / left.name.replace("left_", "right_", 1)
        if right.is_file():
            frames = [cv2.imread(str(path)) for path in (left, right)]
            if all(frame is not None for frame in frames):
                yield tuple(preview(frame, pattern)[1] for frame in frames)
                continue
        yield None


def save_pair(folder, pairs):
    directories = [folder / side for side in ("left", "right")]
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    used = [
        int(path.stem.rsplit("_", 1)[-1])
        for directory in directories
        for path in directory.glob(f"{directory.name}_*.png")
        if path.stem.rsplit("_", 1)[-1].isascii()
        and path.stem.rsplit("_", 1)[-1].isdigit()
    ]
    index = max(used, default=0) + 1
    created = []
    try:
        for directory, frame in zip(directories, pairs):
            path = directory / f"{directory.name}_{index:03d}.png"
            ok, png = cv2.imencode(".png", frame)
            if not ok:
                raise OSError(f"Cannot encode {path.name}")
            with path.open("xb") as stream:
                created.append(path)
                stream.write(png.tobytes())
    except (OSError, cv2.error):
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("calib_frames"))
    parser.add_argument("--cols", type=int, default=9, help="inner corners horizontally")
    parser.add_argument("--rows", type=int, default=6, help="inner corners vertically")
    args = parser.parse_args()
    if min(args.cols, args.rows) < 3:
        parser.error("--cols and --rows must each be at least 3")
    if sys.platform.startswith("linux") and not (
        os.getenv("DISPLAY") or os.getenv("WAYLAND_DISPLAY")
    ):
        parser.exit(1, "No graphical session. Run from a desktop or VNC session.\n")

    window = "ZED stereo capture"
    try:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL | cv2.WINDOW_GUI_EXPANDED)
    except cv2.error as exc:
        parser.exit(1, f"Could not open a window. Install OpenCV with GUI support.\n{exc}\n")

    stop, lock = Event(), Lock()
    state = ("Starting...", None, 0.0)

    def publish(status, pair=None):
        nonlocal state
        with lock:
            state = (status, pair, monotonic())

    worker = Thread(target=read_camera, args=(publish, stop), daemon=True)
    worker.start()
    blank = np.zeros((720 // 2, 1280, 3), dtype=np.uint8)
    last_stamp = None
    image = blank
    pattern = (args.cols, args.rows)
    coverage = Coverage(pattern)
    stored = existing_detections(args.out, pattern)
    detections = (None, None)
    saved = 0
    message = ""
    message_until = 0.0
    try:
        while True:
            previous = next(stored, None)
            if previous is not None:
                coverage.add(previous)
            with lock:
                status, pair, stamp = state
            if pair is not None and monotonic() - stamp > 1:
                status, pair = "Waiting for fresh ZED frames...", None
            if pair is None:
                image = blank
                last_stamp = None
            elif stamp != last_stamp:
                views, detections = zip(*(preview(frame, pattern) for frame in pair))
                image = np.hstack(views)
                last_stamp = stamp

            subtitle = message if monotonic() < message_until else (
                f"S / Space: save pair    Q / Esc: exit    Saved this session: {saved}"
            )
            footer = np.zeros((142, 1280, 3), dtype=np.uint8)
            for y, line in ((23, status), (49, subtitle)):
                cv2.putText(footer, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX,
                            0.56, (230, 230, 230), 1, cv2.LINE_AA)
            coverage.draw(footer)
            cv2.imshow(window, np.vstack((image, footer)))
            key = cv2.waitKey(25) & 0xFF
            if key in (ord("q"), ord("Q"), 27) or cv2.getWindowProperty(
                window, cv2.WND_PROP_VISIBLE
            ) < 1:
                break
            if key in (ord("s"), ord("S"), 32):
                with lock:
                    _, current_pair, _ = state
                if pair is None or current_pair is None or monotonic() - stamp > 1:
                    message = "No fresh stereo pair"
                else:
                    try:
                        index = save_pair(args.out, pair)
                        coverage.add(detections)
                        saved += 1
                        message = f"Saved pair {index:03d}"
                    except (OSError, cv2.error) as exc:
                        print(exc, file=sys.stderr)
                        message = "Save failed. See terminal."
                message_until = monotonic() + 2.5
    finally:
        stop.set()
        cv2.destroyAllWindows()
        worker.join(timeout=1)


if __name__ == "__main__":
    main()
