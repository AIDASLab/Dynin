"""Acquire RGB-D and overview snapshots from the robot desktop camera monitor."""

from contextlib import contextmanager, suppress
from dataclasses import dataclass
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np


@dataclass(frozen=True)
class WristCapture:
    color_bgr: np.ndarray
    depth_mm: np.ndarray
    intrinsics: dict
    acquired_at_ns: int


class DesktopCameras:
    def __init__(self, monitor_directory=None):
        runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
        self.snapshot_directory = runtime / "robot-camera-snapshot"
        self.monitor_directory = Path(monitor_directory or Path.home() / "camera-monitor")
        self.lock_path = runtime / "tabletop-camera.lock"

    @contextmanager
    def _capture_lock(self):
        with self.lock_path.open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError("Another capture already owns the camera") from error
            yield

    @staticmethod
    def _signal_monitor(signal_name):
        subprocess.run(
            ["systemctl", "--user", "kill", f"--signal={signal_name}", "robot-camera-monitor"],
            check=True,
            capture_output=True,
            text=True,
            timeout=2,
        )

    def capture_wrist_rgbd(self):
        with self._capture_lock():
            started = time.time_ns()
            self._signal_monitor("USR2")
            try:
                time.sleep(0.4)
                env = os.environ.copy()
                libraries = str(self.monitor_directory / "depth-libs")
                env["PYTHONPATH"] = os.pathsep.join(filter(None, (libraries, env.get("PYTHONPATH"))))
                result = subprocess.run(
                    ["/usr/bin/python3", str(self.monitor_directory / "capture_depth.py")],
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
            finally:
                with suppress(OSError, subprocess.SubprocessError):
                    self._signal_monitor("WINCH")
            if result.returncode:
                raise RuntimeError(f"Wrist RGB-D capture failed: {result.stderr.strip()}")

            color_path = self.snapshot_directory / "wrist-rgb.jpg"
            depth_path = self.snapshot_directory / "wrist-depth.npy"
            intrinsics_path = self.snapshot_directory / "wrist-depth.json"
            written = [path.stat().st_mtime_ns for path in (color_path, depth_path, intrinsics_path)]
            if min(written) <= started:
                raise RuntimeError("Wrist capture did not refresh every RGB-D file")

            color = cv2.imread(str(color_path), cv2.IMREAD_COLOR)
            raw_depth = np.load(depth_path, allow_pickle=False)
            intrinsics = json.loads(intrinsics_path.read_text())
            scale = float(intrinsics["depth_scale_m"]) * 1000
            if (
                color is None
                or color.shape[:2] != raw_depth.shape
                or raw_depth.dtype != np.uint16
                or not np.isfinite(scale)
                or scale <= 0
                or not raw_depth.any()
            ):
                raise ValueError("Wrist RGB, depth, or depth scale is invalid")
            return WristCapture(color, raw_depth.astype(np.float32) * scale, intrinsics, min(written))

    def capture_overviews(self, webcams=(1, 2, 3), require_all=True):
        """Return fresh frames; shared USB webcams may be sampled in different slots."""
        pending = set(webcams)
        if not pending or not pending <= {1, 2, 3}:
            raise ValueError("Overview webcams must be selected from 1, 2, and 3")
        images = {}
        with self._capture_lock():
            started = time.time_ns()
            deadline = time.monotonic() + (7 if pending & {2, 3} else 2)
            next_signal = 0.0
            prefer_overview = self.snapshot_directory.parent / "tabletop-camera-prioritize-overview"
            if pending == {3}:
                prefer_overview.touch()
            try:
                while pending and time.monotonic() < deadline:
                    now = time.monotonic()
                    if now >= next_signal:
                        self._signal_monitor("USR1")
                        next_signal = now + 0.35
                    for webcam in sorted(pending):
                        path = self.snapshot_directory / f"camera-{webcam + 1}.jpg"
                        try:
                            if path.stat().st_mtime_ns <= started:
                                continue
                        except FileNotFoundError:
                            continue
                        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
                        if image is not None:
                            images[webcam] = image
                            pending.remove(webcam)
                    if pending:
                        time.sleep(0.05)
            finally:
                prefer_overview.unlink(missing_ok=True)
        if (pending and require_all) or not images:
            raise RuntimeError(f"No fresh overview frame from webcams {sorted(pending)}")
        return images

    def capture_overview(self, webcam=1):
        return self.capture_overviews((webcam,))[webcam]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory to write captured images and depth")
    parser.add_argument("--wrist", action="store_true", help="Capture aligned wrist RGB and depth")
    parser.add_argument("--webcams", type=int, choices=(1, 2, 3), nargs="+", default=[])
    args = parser.parse_args()
    if not (args.wrist or args.webcams):
        parser.error("Select --wrist, --webcams, or both")
    args.output.mkdir(parents=True, exist_ok=True)
    cameras = DesktopCameras()
    if args.wrist:
        wrist = cameras.capture_wrist_rgbd()
        if not cv2.imwrite(str(args.output / "wrist-rgb.png"), wrist.color_bgr):
            raise RuntimeError("Could not write the wrist RGB snapshot")
        np.save(args.output / "wrist-depth-mm.npy", wrist.depth_mm, allow_pickle=False)
        metadata = {**wrist.intrinsics, "acquired_at_ns": wrist.acquired_at_ns}
        (args.output / "wrist-intrinsics.json").write_text(json.dumps(metadata))
    if args.webcams:
        for webcam, image in cameras.capture_overviews(args.webcams).items():
            if not cv2.imwrite(str(args.output / f"webcam-{webcam}.png"), image):
                raise RuntimeError(f"Could not write the Webcam {webcam} snapshot")


if __name__ == "__main__":
    main()
