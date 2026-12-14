"""UR telemetry and verified single-segment motions for this tabletop cell."""

from contextlib import contextmanager
from dataclasses import dataclass
import math
import socket
import struct
import time

import cv2
import numpy as np

SAMPLE = struct.Struct("!B12diiI")


class Rejected(RuntimeError):
    """A motion was rejected by the controller before movement."""


HIGH_CLEARANCE_TRAVEL_MM_S = 65
VERTICAL_LIFT_MM_S = 40


def speed_allowed(speed, start, target, orientation_change):
    if speed <= 35:
        return True
    if orientation_change > 0.017:
        return False
    if min(start[2], target[2]) >= 170:
        return True
    return speed <= VERTICAL_LIFT_MM_S and target[2] > start[2] and np.linalg.norm(target[:2] - start[:2]) < 0.75


@dataclass(frozen=True)
class State:
    xyz: np.ndarray
    rotation: np.ndarray
    speed: tuple
    modes: tuple

    @property
    def stopped(self):
        return self.modes == (7, 1, 1) and max(map(abs, self.speed)) < 0.001


class UR:
    def __init__(self, host, workspace, floor):
        self.host = host
        self.workspace = np.float32(workspace)
        self.floor = floor

    @contextmanager
    def samples(self):
        with socket.create_connection((self.host, 30004), 3) as sock, sock.makefile("rb") as stream:
            def receive(expected):
                while True:
                    header = stream.read(3)
                    if len(header) != 3:
                        raise RuntimeError("Robot RTDE disconnected")
                    size, kind = struct.unpack("!HB", header)
                    if size < 3:
                        raise RuntimeError("Incorrect RTDE packet size")
                    payload = stream.read(size - 3)
                    if len(payload) != size - 3:
                        raise RuntimeError("Incomplete RTDE packet")
                    if kind == expected:
                        return payload
                    if kind != 77:
                        raise RuntimeError(f"Unexpected RTDE packet type {kind}")

            def request(kind, data=b""):
                sock.sendall(struct.pack("!HB", len(data) + 3, kind) + data)
                return receive(kind)

            if request(86, struct.pack("!H", 2)) != b"\x01":
                raise RuntimeError("RTDE v2 unavailable")
            fields = b"actual_TCP_pose,actual_TCP_speed,robot_mode,safety_status,runtime_state"
            recipe = request(79, struct.pack("!d", 20) + fields)
            if not recipe[0] or recipe[1:] != b"VECTOR6D,VECTOR6D,INT32,INT32,UINT32":
                raise RuntimeError(f"Unexpected RTDE recipe {recipe!r}")
            if request(83) != b"\x01":
                raise RuntimeError("Robot telemetry failed to start")

            def sample():
                data = SAMPLE.unpack(receive(85))
                if data[0] != recipe[0] or not np.isfinite(data[1:13]).all():
                    raise RuntimeError("Invalid robot telemetry")
                return State(np.array(data[1:4]) * 1000, np.array(data[4:7]), data[7:13], data[13:])

            yield sample

    def state(self):
        with self.samples() as sample:
            return sample()

    def check_remote(self):
        expected = ("true", "Program running: false", "Safetystatus: NORMAL")
        with socket.create_connection((self.host, 29999), 3) as sock, sock.makefile("rwb", buffering=0) as dash:
            dash.readline()
            answers = []
            for query in ("is in remote control", "running", "safetystatus"):
                dash.write((query + "\n").encode())
                answers.append(dash.readline().decode().strip())
        if tuple(answers) != expected:
            raise RuntimeError(f"Robot is not idle in normal remote mode: {answers}")

    def move(self, xyz, rotation=None, speed_mm_s=30):
        xyz = np.asarray(xyz, dtype=float)
        if xyz.shape != (3,) or not np.isfinite(xyz).all() or not 0 < speed_mm_s <= HIGH_CLEARANCE_TRAVEL_MM_S:
            raise ValueError("Invalid motion target or velocity")
        if xyz[2] < self.floor or cv2.pointPolygonTest(self.workspace, tuple(xyz[:2]), False) < 0:
            raise Rejected(f"Target outside the commissioned station workspace: {xyz.tolist()}")
        self.check_remote()
        with self.samples() as sample, socket.create_connection((self.host, 30001), 3) as observer:
            consecutive = 0
            settle_deadline = time.monotonic() + 3
            while time.monotonic() < settle_deadline:
                start = sample()
                if start.modes[:2] != (7, 1):
                    raise RuntimeError(f"Robot mode changed before motion: {start.modes}")
                consecutive = consecutive + 1 if start.stopped else 0
                if consecutive >= 3:
                    break
            else:
                raise RuntimeError(f"Robot did not settle before motion: {start.modes}, speed {start.speed}")
            travel = float(np.linalg.norm(xyz - start.xyz))
            if travel > 260:
                raise Rejected(f"Segment exceeds the station's 260 mm travel bound: {travel:.1f} mm")
            if cv2.pointPolygonTest(self.workspace, tuple(start.xyz[:2]), False) < 0:
                raise Rejected("Starting TCP lies outside the station's commissioned workspace")
            rot = np.asarray(start.rotation if rotation is None else rotation, dtype=float)
            if rot.shape != (3,) or not np.isfinite(rot).all():
                raise ValueError("Invalid target orientation")
            old_rotation = cv2.Rodrigues(start.rotation)[0]
            new_rotation = cv2.Rodrigues(rot)[0]
            angle = float(np.linalg.norm(cv2.Rodrigues(new_rotation @ old_rotation.T)[0]))
            if travel < 0.65 and angle < 0.007:
                return start
            if angle > 0.017 and min(start.xyz[2], xyz[2]) < 115:
                raise Rejected("Wrist orientation changes require clearance above the tabletop")
            if (min(start.xyz[2], xyz[2]) < 115 and np.linalg.norm(xyz[:2] - start.xyz[:2]) > 3):
                raise Rejected("Travel below clearance must be vertical")
            if not speed_allowed(speed_mm_s, start.xyz, xyz, angle):
                raise Rejected("Higher speed requires a fixed orientation and either clearance height or a vertical lift")
            marker = f"CAP_REJECT_{time.monotonic_ns()}"
            target = ",".join(f"{n:.10f}" for n in (*tuple(xyz / 1000), *rot))
            origin = ",".join(f"{n:.10f}" for n in (*tuple(start.xyz / 1000), *start.rotation))
            terms = max(1, math.ceil(travel / 5), math.ceil(angle / 0.07))
            script = f"""def cap_tabletop_segment():
  target = p[{target}]
  current = get_actual_tcp_pose()
  expected = p[{origin}]
  near_joints = get_actual_joint_positions()
  valid = point_dist(current, expected) < 0.0015
  index = 1
  while index <= {terms}:
    waypoint = interpolate_pose(current, target, index / {terms}.0)
    if not is_within_safety_limits(waypoint, near_joints):
      valid = False
    end
    index = index + 1
  end
  if valid:
    movel(target, a=0.08, v={speed_mm_s / 1000:.5f}, r=0)
  else:
    textmsg("{marker}")
  end
end
"""
            with socket.create_connection((self.host, 30002), 3) as sock:
                sock.sendall(script.encode())
            observer.setblocking(False)
            settled = 0
            tail = b""
            deadline = time.monotonic() + 20 + 3 * (travel / speed_mm_s + angle / 0.2)
            while time.monotonic() < deadline:
                state = sample()
                try:
                    while True:
                        block = observer.recv(65536)
                        if not block:
                            break
                        data = tail + block
                        if marker.encode() in data:
                            raise Rejected("UR rejected a path sample before moving")
                        tail = data[-len(marker):]
                except BlockingIOError:
                    pass
                if state.modes[:2] != (7, 1):
                    raise RuntimeError(f"Robot changed mode during motion: {state.modes}")
                orientation_error = np.linalg.norm(cv2.Rodrigues(cv2.Rodrigues(state.rotation)[0] @ new_rotation.T)[0])
                at_target = np.linalg.norm(state.xyz - xyz) < 0.75 and orientation_error < 0.017
                settled = settled + 1 if at_target and state.stopped else 0
                if settled >= 3:
                    return state
            raise RuntimeError("Motion outcome unknown. Inspect the arm state before retrying.")


class Gripper:
    def __init__(self, host):
        self.host = host

    @contextmanager
    def connection(self):
        with socket.create_connection((self.host, 63352), 2) as sock:
            def query(message):
                sock.sendall((message + "\n").encode("ascii"))
                result = sock.recv(128).decode("ascii").strip()
                if not result:
                    raise RuntimeError("Robotiq returned no response")
                return result
            yield query

    def status(self):
        with self.connection() as query:
            return {field: query(f"GET {field}").split()[-1] for field in ("STA", "FLT", "OBJ", "POS")}

    def activate(self):
        with self.connection() as query:
            if query("GET STA") != "STA 3":
                if query("SET ACT 1").lower() != "ack":
                    raise RuntimeError("Robotiq rejected activation")
                deadline = time.monotonic() + 8
                while time.monotonic() < deadline:
                    if query("GET STA") == "STA 3":
                        break
                    time.sleep(0.2)
                else:
                    raise RuntimeError("Robotiq activation not confirmed")
            if query("GET FLT") != "FLT 00":
                raise RuntimeError("Robotiq reported a fault")

    def command(self, position, force):
        if position not in (0, 220, 255) or not 0 <= force <= 35:
            raise ValueError("Unexpected Robotiq request")
        with self.connection() as query:
            if query("GET STA") != "STA 3" or query("GET FLT") != "FLT 00":
                raise RuntimeError("Robotiq is not ready")
            if query(f"SET POS {position} SPE 55 FOR {force} GTO 1").lower() != "ack":
                raise RuntimeError("Robotiq rejected action")
            deadline = time.monotonic() + 7
            confirmed = 0
            while time.monotonic() < deadline:
                obj = int(query("GET OBJ").split()[-1])
                pos = int(query("GET POS").split()[-1])
                if query("GET FLT") != "FLT 00":
                    raise RuntimeError("Robotiq reported a fault during actuation")
                if position == 0 and pos <= 8 and obj == 3:
                    return True
                if position in (220, 255):
                    confirmed = confirmed + 1 if obj == 2 and pos > 8 else 0
                    if confirmed >= 2:
                        return True
                    if obj == 3 and pos >= position - 3:
                        return False
                time.sleep(0.15)
            raise RuntimeError("Robotiq did not finish actuation")
