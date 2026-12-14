"""Run tabletop pick and place, with optional GPT names during scanning."""

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict, replace
import fcntl
from itertools import permutations
import json
import os
from pathlib import Path
import subprocess
import sys
import shlex
from threading import Lock, Thread
import time

import cv2
import numpy as np

from camera import DesktopCameras, WristCapture
from models import DesktopObjectNamer, GPTScanNamer, GroundedSam, run_grasp_backend
from perception import (
    Scene, _camera_rays, _has_near_contact_evidence, _inside_polygon, assess_grasp, detect_objects,
    grasp_candidates, object_chroma,
    learned_grasp_seeds, rank_with_learned_grasps, whole_object_in_workspace,
)
from robot import HIGH_CLEARANCE_TRAVEL_MM_S, VERTICAL_LIFT_MM_S, Gripper, Rejected, UR
from placement_height import estimate_held_bottom_mm
from scan_planner import plan_inspection_views


@contextmanager
def station_lock(path):
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


EVENT_LOG = None
EVENT_LOG_LOCK = Lock()


def log(event, **data):
    line = json.dumps({"event": event, **data})
    with EVENT_LOG_LOCK:
        print(line, flush=True)
        if EVENT_LOG is not None:
            with EVENT_LOG.open("a", encoding="utf-8") as history:
                history.write(line + "\n")


class PickUnavailable(RuntimeError):
    """The selected item was skipped before commit or after a confirmed empty grasp."""


class TrayUnavailable(PickUnavailable):
    """The object is still selectable after tray space is restored."""


def grasp_kind_for_label(label):
    label = label.casefold()
    if "cup" in label:
        return "cup"
    if any(word in label for word in ("cable", "usb hub", "usb adapter", "electrical adapter", "plastic card",
                                       "playing card", "printed card", "flat card", "플라스틱 카드", "인쇄 카드",
                                       "초록색 카드", "납작한 카드")):
        return "low_profile"
    if any(word in label for word in ("paper", "cloth", "towel", "tissue", "napkin",
                                      "종이", "수건", "휴지", "천 조각")):
        return "cloth"
    return "generic"


def match_scene_boxes(local, proposed):
    """Pair only unambiguous, overlapping boxes. The local box remains the pick target."""
    if not local or not proposed:
        return {}
    a = np.asarray([x.naming_box_xyxy or x.box_xyxy for x in local], dtype=float)
    b = np.asarray([x.box_xyxy for x in proposed], dtype=float)
    size = np.maximum(np.minimum(a[:, None, 2:], b[None, :, 2:])
                      - np.maximum(a[:, None, :2], b[None, :, :2]), 0)
    intersection = size.prod(axis=2)
    union = (a[:, 2:] - a[:, :2]).prod(axis=1)[:, None] + (b[:, 2:] - b[:, :2]).prod(axis=1)[None, :] - intersection
    overlap = intersection / union
    pairs = {}
    for i, j in enumerate(np.argmax(overlap, axis=1)):
        score = overlap[i, j]
        if score >= 0.32 and score - np.delete(overlap[i], j).max(initial=0) >= 0.12 and (
                score - np.delete(overlap[:, j], i).max(initial=0) >= 0.12):
            pairs[i] = int(j)
    return pairs


def _cable_fragment_connected(gray, valid_mask, cable_box, fragment_box):
    cable, fragment = (np.rint(box).astype(int) for box in (cable_box, fragment_box))
    cable_width, fragment_width = cable[2] - cable[0], fragment[2] - fragment[0]
    cable_height, fragment_height = cable[3] - cable[1], fragment[3] - fragment[1]
    if min(cable_width, fragment_width, cable_height, fragment_height) <= 0:
        return False
    if fragment_width < 2.3 * fragment_height:
        return False
    left, right = sorted((cable, fragment), key=lambda box: box[0])
    width = min(cable_width, fragment_width)
    gap = right[0] - left[2]
    overlap_y = min(cable[3], fragment[3]) - max(cable[1], fragment[1])
    if not -0.15 * width <= gap <= 0.05 * width or overlap_y < 0.75 * min(cable_height, fragment_height):
        return False
    x0, y0 = min(cable[0], fragment[0]), min(cable[1], fragment[1])
    x1, y1 = max(cable[2], fragment[2]), max(cable[3], fragment[3])
    allowed = valid_mask[y0:y1, x0:x1]
    pixels = gray[y0:y1, x0:x1]
    if np.count_nonzero(allowed) < 0.65 * allowed.size or not allowed.size:
        return False
    # Require a dark component to bridge most of both boxes at native
    # resolution. Dilation could join separate objects or their shadows.
    dark = (allowed & (pixels < 0.50 * np.median(pixels[allowed]))).astype(np.uint8)
    for x, _, span, _, area in cv2.connectedComponentsWithStats(dark, connectivity=8)[2][1:]:
        start, end = x0 + x, x0 + x + span
        if (area >= 0.07 * (cable_width * cable_height + fragment_width * fragment_height)
                and min(end, left[2]) - max(start, left[0]) >= 0.70 * (left[2] - left[0])
                and min(end, right[2]) - max(start, right[0]) >= 0.70 * (right[2] - right[0])):
            return True
    return False


def _cable_joins_hub_below(gray, valid_mask, cable_box, hub_box):
    cable, hub = (np.rint(box).astype(int) for box in (cable_box, hub_box))
    width, height = cable[2] - cable[0], cable[3] - cable[1]
    hub_height = hub[3] - hub[1]
    if width <= 0 or height < 1.45 * width or hub_height <= 0:
        return False
    overlap = min(cable[2], hub[2]) - max(cable[0], hub[0])
    if overlap < 0.80 * width or not -0.2 * height <= hub[1] - cable[3] <= 0.10 * height:
        return False
    x0, x1 = min(cable[0], hub[0]), max(cable[2], hub[2])
    y0, y1 = cable[1], max(cable[3], hub[3])
    allowed = valid_mask[y0:y1, x0:x1]
    if not allowed.size or allowed.mean() < 0.8:
        return False
    pixels = gray[y0:y1, x0:x1]
    dark = (allowed & (pixels < 0.55 * np.median(pixels[allowed]))).astype(np.uint8)
    for _, y, _, span, area in cv2.connectedComponentsWithStats(dark, connectivity=8)[2][1:]:
        top, bottom = y0 + y, y0 + y + span
        if (area >= 0.08 * allowed.size and top <= cable[1] + 0.25 * height
                and bottom >= hub[1] + 0.65 * hub_height):
            return True
    return False


def without_overhead_gripper(overview, valid_mask, detections):
    """Exclude the dark T-shaped gripper silhouette that enters from above the table crop."""
    gray = cv2.cvtColor(overview, cv2.COLOR_BGR2GRAY)
    kept = []
    for item in detections:
        x1, y1, x2, y2 = np.rint(item.box_xyxy).astype(int)
        width, height = x2 - x1, y2 - y1
        if y1 > 3 or width < 65 or height < 35:
            kept.append(item)
            continue
        pixels, allowed = gray[y1:y2, x1:x2], valid_mask[y1:y2, x1:x2]
        if not allowed.any():
            continue
        dark = (allowed & (pixels < 0.55 * np.median(pixels[allowed]))).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
        is_gripper = False
        for index, (_, top, _, span, _) in enumerate(stats[1:], 1):
            if top > 2 or span < 0.85 * height:
                continue
            connected = labels == index
            upper_width = connected[:max(4, height // 6)].sum(axis=1).max()
            stem = connected[height // 3:3 * height // 4].sum(axis=1)
            if upper_width >= 0.60 * width and 0.10 * width <= np.median(stem) <= 0.36 * width:
                is_gripper = True
                break
        if not is_gripper:
            kept.append(item)
    return kept


def _cable_continues_into_tray(gray, valid_mask, tray, box):
    x1, y1, x2, y2 = np.rint(box).astype(int)
    left, top = max(0, x1 - 8), max(0, y1 - 8)
    right, bottom = min(gray.shape[1], x2 + 8), min(gray.shape[0], y2 + 15)
    inside = tray[top:bottom, left:right]
    if not inside.any():
        return False
    usable = valid_mask[top:bottom, left:right]
    pixels = gray[top:bottom, left:right]
    if not usable.any():
        return False
    dark = ((inside | usable) & (pixels < 0.60 * np.median(pixels[usable]))).astype(np.uint8)
    _, components = cv2.connectedComponents(dark, connectivity=8)
    core = np.s_[y1 - top:y2 - top, x1 - left:x2 - left]
    tray_interior = cv2.erode(tray.astype(np.uint8), np.ones((9, 9), np.uint8))[top:bottom, left:right] != 0
    labels, counts = np.unique(components[core][usable[core]], return_counts=True)
    return any(label > 0 and amount >= 24 and np.count_nonzero((components == label) & tray_interior) >= 12
               for label, amount in zip(labels, counts))


def suppress_cable_fragments(overview, valid_mask, detections):
    """Give a connected cable and hub one row while keeping the cable's pick coordinates."""
    cables = [index for index, item in enumerate(detections)
              if item.score >= 0.40 and "cable" in item.label.casefold().split()]
    if not cables:
        return detections
    gray = cv2.cvtColor(overview, cv2.COLOR_BGR2GRAY)
    merged = list(detections)
    removed = set()
    for index, item in enumerate(detections):
        label = item.label.casefold()
        if "black cube" not in label and "adapter" not in label and "usb hub" not in label:
            continue
        connected = []
        for cable_index in cables:
            if cable_index in removed or cable_index == index:
                continue
            cable_box = detections[cable_index].box_xyxy
            if _cable_joins_hub_below(gray, valid_mask, cable_box, item.box_xyxy):
                connected.append((cable_index, True))
            elif item.score < 0.45 and _cable_fragment_connected(gray, valid_mask, cable_box, item.box_xyxy):
                connected.append((cable_index, False))
        if len(connected) != 1:
            continue
        cable_index, use_hub_box = connected[0]
        cable = merged[cable_index]
        x1, y1, x2, y2 = cable.naming_box_xyxy or cable.box_xyxy
        a, b, c, d = item.box_xyxy
        naming_box = (min(x1, a), min(y1, b), max(x2, c), max(y2, d))
        if use_hub_box:
            merged[index] = replace(item, label="USB hub", naming_box_xyxy=naming_box)
            removed.add(cable_index)
        else:
            merged[cable_index] = replace(cable, naming_box_xyxy=naming_box)
            removed.add(index)
    return [item for index, item in enumerate(merged) if index not in removed]


class Policy:
    def __init__(self, config, output, prompt, backend=None, preview=False, empty_table=None, recognize=False):
        self.config = config
        self.output = output
        self.prompt = prompt.strip()
        self.backend = backend
        self.preview = preview
        self.empty_table = empty_table
        self.cameras = DesktopCameras()
        self.floor = config["table_z_mm"] + 8
        self.robot = UR(config["host"], config["motion_workspace_xy_mm"], self.floor)
        self.gripper = Gripper(config["host"])
        self.reference_rotation = np.array(config["reference_tool_rotation"])
        self.detector = GroundedSam() if self.prompt else None
        self.namer = DesktopObjectNamer() if recognize else None
        self.scan_count = 0
        self.attempted = []
        self.target_xy = None
        self.inventory = []
        self.inventory_ids = []
        self.colors = {}
        self.labels = {}
        self.selected_kind = None
        self.overview_detections = []
        self.overview_image = None
        self.overview_scan_id = 0
        self.overview_lock = Lock()
        self.held_bottom_mm = None
        self.held_state_path = None
        self.gpu_backend = None
        self.cloth_backend = None
        self.gpu_backend_unavailable = False

    def record_held_bottom(self, offset):
        self.held_bottom_mm = offset
        if self.held_state_path is None:
            return
        if offset is None:
            self.held_state_path.unlink(missing_ok=True)
        else:
            pending = self.held_state_path.with_suffix(".tmp")
            pending.write_text(json.dumps({"bottom_below_tcp_mm": float(offset)}))
            pending.replace(self.held_state_path)

    def tray_release_height(self):
        offset = self.held_bottom_mm
        if offset is None or not np.isfinite(offset) or not 0 <= offset <= self.config["max_object_height_mm"] + 10:
            raise TrayUnavailable("The held object's height is unavailable. Use the pendant to recover it.")
        return max(28.0, self.config["tray_floor_mm"] + offset + 16)

    def scene(self, capture, xyz, rotation, tray=False):
        transform = self.camera_to_base(xyz, rotation)
        if tray:
            workspace = self.config["tray_inner_xy_mm"]
            floor = self.config["tray_floor_mm"]
        else:
            workspace = self.config["observation_workspace_xy_mm"]
            floor = self.config["table_z_mm"]
        exclusions = ()
        if not tray:
            rim = np.asarray(self.config["tray_inner_xy_mm"])
            low = rim.min(axis=0) - 32
            high = rim.max(axis=0) + 32
            exclusions = ([(low[0], low[1]), (high[0], low[1]), (high[0], high[1]), (low[0], high[1])],)
        return Scene.from_rgbd(
            capture.color_bgr, capture.depth_mm, capture.intrinsics, transform, floor, workspace,
            exclude_xy_mm=exclusions, level_surface=not tray,
        )

    def camera_to_base(self, xyz, rotation):
        tcp = np.eye(4)
        tcp[:3, :3] = cv2.Rodrigues(rotation)[0]
        tcp[:3, 3] = xyz
        return tcp @ self.config["camera_to_tcp"]

    def stationary_for_capture(self, timeout=2.0):
        deadline = time.monotonic() + timeout
        with self.robot.samples() as sample:
            while time.monotonic() < deadline:
                state = sample()
                if state.modes[:2] != (7, 1):
                    raise RuntimeError(f"Robot stopped reporting normal safety state: {state.modes}")
                if state.stopped:
                    return state
        raise RuntimeError("Robot did not settle for depth capture")

    def capture(self, name, tray=False):
        before = self.stationary_for_capture()
        capture = self.cameras.capture_wrist_rgbd()
        after = self.stationary_for_capture()
        if np.linalg.norm(after.xyz - before.xyz) > 0.4 or np.linalg.norm(after.rotation - before.rotation) > 0.007:
            raise RuntimeError("TCP position changed during image acquisition")
        cv2.imwrite(str(self.output / f"{name}.jpg"), capture.color_bgr)
        np.savez_compressed(
            self.output / f"{name}.npz", depth_mm=capture.depth_mm,
            intrinsics=json.dumps(capture.intrinsics), xyz=after.xyz, rotation=after.rotation,
        )
        return capture, self.scene(capture, after.xyz, after.rotation, tray=tray)

    def replay(self, path):
        with np.load(path, allow_pickle=False) as values:
            color = cv2.imread(str(path.with_suffix(".jpg")))
            capture = WristCapture(color, values["depth_mm"], json.loads(str(values["intrinsics"])), 0)
            return capture, self.scene(capture, values["xyz"], values["rotation"])

    def rotate_for(self, yaw):
        reference = cv2.Rodrigues(self.reference_rotation)[0]
        joint_yaw = np.arctan2(reference[1, 0], reference[0, 0])
        difference = (yaw - joint_yaw + np.pi / 2) % np.pi - np.pi / 2
        around_z = cv2.Rodrigues(np.array([0.0, 0.0, difference]))[0]
        return cv2.Rodrigues(around_z @ reference)[0].ravel()

    def move_clear(self, xyz, rotation=None, *, stay_at_clearance=False):
        xyz = np.asarray(xyz, dtype=float)
        current = self.robot.state()
        state = current
        transit = max(175, current.xyz[2], xyz[2])
        if current.xyz[2] < transit - 0.7:
            state = self.robot.move([*current.xyz[:2], transit])
        distance = np.linalg.norm(xyz[:2] - current.xyz[:2])
        segments = int(np.ceil(distance / 250)) if distance >= 0.65 else 0
        for part in range(1, segments + 1):
            point = current.xyz[:2] + (xyz[:2] - current.xyz[:2]) * (part / segments)
            state = self.robot.move([*point, transit], speed_mm_s=HIGH_CLEARANCE_TRAVEL_MM_S)
        if rotation is not None:
            relative = cv2.Rodrigues(np.asarray(rotation))[0] @ cv2.Rodrigues(current.rotation)[0].T
            if np.linalg.norm(cv2.Rodrigues(relative)[0]) >= 0.007:
                state = self.robot.move([*xyz[:2], transit], rotation)
        if not stay_at_clearance and abs(xyz[2] - transit) > 0.7:
            state = self.robot.move(xyz)
        return state

    @property
    def kind(self):
        if self.selected_kind is not None:
            return self.selected_kind
        text = self.prompt.lower()
        if any(word in text for word in ("towel", "cloth", "rag")):
            return "cloth"
        return "cup" if "cup" in text else "generic"

    def candidates(self, capture, scene, baseline=None, camera_to_base=None):
        ranked = []
        for obj in self.candidate_objects(capture, scene, baseline):
            if self.target_xy is not None and np.linalg.norm(self.target_xy - obj.center_base_mm[:2]) > 55:
                continue
            candidates = self.rank_object_grasps(capture, scene, obj, camera_to_base)
            def already_tried(candidate):
                for earlier in self.attempted:
                    distance = np.linalg.norm(np.asarray(candidate.center_base_mm) - earlier.center_base_mm)
                    angle = abs((candidate.yaw_rad - earlier.yaw_rad + np.pi/2) % np.pi - np.pi/2)
                    if distance < 13 and angle < 0.30:
                        return True
                return False
            candidates = [candidate for candidate in candidates if not already_tried(candidate)]
            ranked.append((obj, candidates))
        ranked.sort(key=lambda item: item[1][0].score if item[1] else -1, reverse=True)
        return ranked

    def candidate_objects(self, capture, scene, baseline=None):
        masks = None
        if self.detector:
            grounded = self.detector.segment(cv2.cvtColor(capture.color_bgr, cv2.COLOR_BGR2RGB), self.prompt)
            if not grounded:
                return []
            eligible = []
            for item in grounded:
                in_workspace = np.count_nonzero(item.mask & scene.workspace & ~scene.excluded)
                if in_workspace > 0.70 * np.count_nonzero(item.mask) and in_workspace > 100:
                    eligible.append(item)
            if not eligible:
                return []
            best = eligible[0]
            for other in eligible[1:]:
                overlap = np.count_nonzero(best.mask & other.mask) / np.count_nonzero(best.mask | other.mask)
                if overlap < 0.35 and other.score > best.score - 0.06:
                    raise RuntimeError("Target description matched multiple objects. Add a visual distinction.")
            masks = [best.mask]
        search = {
            "min_height_mm": 9, "max_height_mm": self.config["max_object_height_mm"], "min_area_px": 280,
        }
        if self.kind in {"cloth", "low_profile"}:
            search.update(min_height_mm=6, min_area_px=120)
        objects = detect_objects(scene, baseline, instance_masks=masks, **search)
        if masks and len(objects) == 1:
            def overlap_score(component):
                union = np.count_nonzero(component.mask | masks[0])
                return np.count_nonzero(component.mask & masks[0]) / max(1, union)
            components = detect_objects(scene, baseline, **search)
            evidence = max(components, key=overlap_score, default=None)
            if evidence is not None and overlap_score(evidence) >= 0.42:
                refined = detect_objects(scene, baseline, instance_masks=[masks[0] | evidence.mask], **search)
                objects = refined or objects
        return objects

    def rank_object_grasps(self, capture, scene, obj, camera_to_base):
        candidates = []
        if self.target_has_pick_evidence(scene, obj):
            learned = []
            if (self.backend or self.gpu_backend or self.cloth_backend) and camera_to_base is not None:
                learned = self.predict_target_grasps(capture, obj, camera_to_base)
            seeds = learned_grasp_seeds(learned, camera_to_base) if learned else ()
            candidates = grasp_candidates(
                scene, obj, self.kind, max_jaw_opening_mm=self.config["max_jaw_mm"], seeds=seeds,
                accept_candidate=lambda candidate: self.grasp_in_observed_area(scene, obj, candidate),
            )
            if not candidates and self.kind == "cloth":
                candidates = grasp_candidates(
                    scene, obj, self.kind, max_jaw_opening_mm=self.config["max_jaw_mm"],
                    accept_candidate=lambda candidate: self.grasp_in_observed_area(scene, obj, candidate),
                    search_raised_folds=True,
                )
            if not candidates and (self.kind == "low_profile" or not whole_object_in_workspace(
                scene, obj, self.config["pick_workspace_xy_mm"]
            )):
                points = self.observed_pick_points(scene, obj)
                if len(points):
                    _, grid = np.unique(np.floor(points / 7), axis=0, return_index=True)
                    seeds = [(point, angle) for point in points[grid] for angle in np.arange(12) * np.pi / 12]
                    candidates = grasp_candidates(
                        scene, obj, self.kind, max_jaw_opening_mm=self.config["max_jaw_mm"], seeds=seeds,
                        accept_candidate=lambda grasp: (
                            self.grasp_in_observed_area(scene, obj, grasp)
                            and _has_near_contact_evidence(scene, obj, grasp)
                        ),
                    )
            if learned:
                candidates = rank_with_learned_grasps(candidates, learned, camera_to_base)
        if self.backend and candidates and self.preview and camera_to_base is None:
            intrinsics = capture.intrinsics
            matrix = np.array([[intrinsics["fx"],0,intrinsics["ppx"]], [0,intrinsics["fy"],intrinsics["ppy"]], [0,0,1]])
            rgb = cv2.cvtColor(capture.color_bgr, cv2.COLOR_BGR2RGB)
            depth_m = capture.depth_mm / 1000
            optical = _camera_rays(depth_m.shape, intrinsics) * depth_m[..., None]
            try:
                learned = run_grasp_backend(
                    self.backend, rgb, depth_m, matrix, obj.mask, points_camera_m=optical,
                    approach_camera=None if camera_to_base is None else camera_to_base[:3, :3].T @ [0, 0, -1],
                )
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                log("optional-backend-unavailable", reason=str(error))
            else:
                log("learned-proposals", count=len(learned))
                if camera_to_base is not None:
                    candidates = rank_with_learned_grasps(candidates, learned, camera_to_base)
        return candidates

    def baseline(self, name="tray-before"):
        state = self.robot.state()
        angle = np.linalg.norm(cv2.Rodrigues(
            cv2.Rodrigues(state.rotation)[0] @ cv2.Rodrigues(np.asarray(self.config["verify_rotation"]))[0].T
        )[0])
        if np.linalg.norm(state.xyz - self.config["verify_pose_mm"]) > 0.6 or angle > 0.01:
            self.move_clear(self.config["verify_pose_mm"], self.config["verify_rotation"])
        _, scene = self.capture(name, tray=True)
        covered = scene.workspace & np.isfinite(scene.height_mm) & (abs(scene.height_mm) < 18)
        if np.count_nonzero(covered) < 3000:
            raise RuntimeError("Tray floor is not visible at the commissioned pose")
        outside = ~scene.workspace & np.isfinite(scene.height_mm) & (abs(scene.height_mm) < 18)
        luminance = cv2.cvtColor(scene.color_bgr, cv2.COLOR_BGR2GRAY)
        if np.count_nonzero(outside) < 3000 or np.median(luminance[outside]) - np.median(luminance[covered]) < 14:
            raise RuntimeError("Could not distinguish the tray interior from the surrounding table")
        return scene

    def record_empty_table(self):
        if self.gripper.status()["OBJ"] == "2":
            raise RuntimeError("Remove the held object before recording the empty table")
        for index, xyz in enumerate(self.config["scan_poses_mm"], 1):
            self.move_clear(xyz, self.reference_rotation)
            self.capture(f"empty-{index}")
            log("table-view-recorded", view=index)

    @staticmethod
    def describe_object(scene, obj):
        pixels = scene.color_bgr[obj.mask]
        if not len(pixels):
            return "물체"
        hsv = cv2.cvtColor(pixels[:, None, :], cv2.COLOR_BGR2HSV)[:, 0]
        hue, saturation, value = np.median(hsv, axis=0)
        floor = scene.workspace & (np.abs(scene.relief_mm) < 4)
        table_value = float(np.median(np.max(scene.color_bgr[floor], axis=1))) if floor.any() else 170
        if value < min(92, table_value * 0.58):
            color = "검은색"
        elif saturation < 46:
            color = "흰색" if value > 150 else "회색"
        elif hue < 10 or hue > 166:
            color = "빨간색"
        elif hue < 24:
            color = "주황색"
        elif hue <= 52:
            color = "노란색"
        elif hue <= 94:
            color = "초록색"
        elif hue <= 134:
            color = "파란색"
        else:
            color = "보라색"
        cloud = scene.points_base_mm[obj.mask & (scene.relief_mm >= 4)]
        points = cloud[:, :2]
        if len(points) >= 30:
            _, _, axes = np.linalg.svd(points - np.median(points, axis=0), full_matrices=False)
            spans = np.ptp(np.quantile(points @ axes.T, [0.10, 0.90], axis=0), axis=0)
            if spans[0] / max(spans[1], 1) >= 1.85 and spans[0] >= 50:
                return f"{color} 긴 물체"
        return f"{color} 물체"

    @staticmethod
    def recognition_crop(scene, obj):
        rows, cols = np.nonzero(obj.mask)
        height, width = scene.color_bgr.shape[:2]
        padding = max(8, round(0.13 * max(np.ptp(rows), np.ptp(cols))))
        ys = slice(max(0, rows.min() - padding), min(height, rows.max() + padding + 1))
        xs = slice(max(0, cols.min() - padding), min(width, cols.max() + padding + 1))
        crop = scene.color_bgr[ys, xs]
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        background = scene.workspace & ~scene.excluded & (np.abs(scene.relief_mm) < 4)
        if np.count_nonzero(background) >= 300:
            sample = scene.color_bgr[background][::4]
            reference = np.median(sample, axis=0)[::-1]
            gains = np.clip(np.mean(reference) / np.maximum(reference, 30), 0.65, 1.7)
            rgb = np.clip(rgb * gains, 0, 255).astype(np.uint8)
            support = cv2.dilate(obj.mask[ys, xs].astype(np.uint8), np.ones((5, 5), np.uint8))
            rgb[support == 0] = np.round(np.mean(reference)).astype(np.uint8)
        return rgb

    @staticmethod
    def scan_route(current, poses):
        points = tuple(enumerate(poses, 1))

        def travel(route):
            stops = np.array([current, *(xyz for _, xyz in route)], dtype=float)
            return float(np.linalg.norm(np.diff(stops[:, :2], axis=0), axis=1).sum())

        return min(permutations(points), key=travel)

    def find(self):
        self.overview_detections = []
        self.overview_image = None
        self.gpu_backend_unavailable = False
        with ThreadPoolExecutor(max_workers=1) as naming:
            overview_job = None
            calibrated_overview = False
            if isinstance(self.namer, DesktopObjectNamer) and self.namer.ready():
                started = time.monotonic()
                try:
                    settings = self.config["recognition_overview"]
                    overview, aligned = self.capture_fixed_overview(settings)
                    calibrated_overview = aligned is not None
                    if calibrated_overview:
                        overview = aligned
                    overview, valid_mask = self.crop_recognition_overview(overview, settings, include_mask=True)
                    if calibrated_overview:
                        self.overview_image = overview
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    log("overview-unavailable", reason=str(error))
                else:
                    overview_job = naming.submit(
                        self.recognize_overview_inventory, overview, valid_mask, started,
                        use_gpt=calibrated_overview,
                    )
            intrinsics = self.config.get("wrist_view_intrinsics")
            if (overview_job is not None and calibrated_overview and intrinsics
                    and not self.prompt and self.target_xy is None and not self.empty_table):
                detections = overview_job.result()
                return self.survey_overview(detections, intrinsics)
            return self.survey(naming, overview_job, calibrated_overview)

    def survey_overview(self, detections, intrinsics):
        started = time.monotonic()
        self.colors.clear()
        self.labels.clear()
        self.selected_kind = None
        self.overview_detections = detections
        self.inventory = []
        if detections:
            self.complete_overview_grasps(self.inventory, detections, intrinsics)
        self.inventory_ids = list(range(1, len(self.inventory) + 1))
        log("survey-duration", seconds=round(time.monotonic() - started, 1), mode="overview-targeted")
        self.publish_inventory()
        return sorted([(obj, grasps) for obj, grasps, _ in self.inventory],
                      key=lambda item: item[1][0].score, reverse=True)

    def scan_interactive_overview(self):
        started = time.monotonic()
        with self.overview_lock:
            self.overview_scan_id += 1
            scan_id = self.overview_scan_id
            self.overview_detections = []
        self.overview_image = None
        self.inventory = []
        self.inventory_ids = []
        self.colors.clear()
        self.labels.clear()
        self.selected_kind = None
        self.gpu_backend_unavailable = False

        try:
            settings = self.config["recognition_overview"]
            _, aligned = self.capture_fixed_overview(settings)
            if aligned is None:
                raise RuntimeError("Overview camera shifted. Restore its alignment, then rescan.")
            overview, valid_mask = self.crop_recognition_overview(aligned, settings, include_mask=True)
            astra = Future()
            Thread(target=self.read_astra_overview, args=(astra, overview, valid_mask), daemon=True).start()
            if not self.namer.ready():
                raise RuntimeError("The tabletop detector is unavailable. Try rescanning.")
            detections = self.filter_interactive_detections(
                overview, valid_mask, self.namer.overview_detections(overview, valid_mask),
            )
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            log("selection-error", reason=str(error))
            return

        self.overview_image = overview
        self.overview_detections = list(detections)
        self.publish_interactive_overview("overview-inventory", started)
        Thread(target=self.name_interactive_overview,
               args=(scan_id, overview, valid_mask, detections, started, astra), daemon=True).start()

    @staticmethod
    def read_astra_overview(result, overview, valid_mask):
        try:
            result.set_result(GPTScanNamer().scene_detections(overview, valid_mask))
        except (OSError, RuntimeError, ValueError):
            result.set_result(([], "request-failed"))

    def filter_interactive_detections(self, overview, valid_mask, detections):
        detections = without_overhead_gripper(overview, valid_mask, detections)
        settings = self.config["recognition_overview"]
        if polygon := settings.get("tray_polygon_px"):
            origin = np.min(settings["table_polygon_px"], axis=0)
            tray = np.zeros(valid_mask.shape, dtype=np.uint8)
            cv2.fillConvexPoly(tray, np.int32(np.asarray(polygon) - origin), 1)
            tray = tray != 0
            gray = cv2.cvtColor(overview, cv2.COLOR_BGR2GRAY)
            detections = [
                item for item in detections if "cable" not in item.label.casefold().split()
                or not _cable_continues_into_tray(gray, valid_mask, tray, item.box_xyxy)
            ]
        return suppress_cable_fragments(overview, valid_mask, detections)

    def publish_interactive_overview(self, event, started, *, source=None):
        active = [(index, item.name) for index, item in enumerate(self.overview_detections, 1) if item is not None]
        names = [name for _, name in active]
        log(event, scan_id=self.overview_scan_id, seconds=round(time.monotonic() - started, 2), source=source,
            objects=[{"id": -index, "label": f"{name} {index}" if names.count(name) > 1 else name,
                      "base_label": name, "candidates": 0, "locate": True} for index, name in active])

    def name_interactive_overview(self, scan_id, overview, valid_mask, detections, started, astra):
        proposals, source = astra.result()
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
        if not proposals:
            log("astra-overview-fallback", source=source)
            Thread(target=self.discover_interactive_overview,
                   args=(scan_id, overview, valid_mask, detections, started), daemon=True).start()
            self.rename_interactive_detections(scan_id, overview, valid_mask, detections, started)
            return
        pairs = match_scene_boxes(detections, proposals)
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
            for i, j in pairs.items():
                if self.overview_detections[i] is not None:
                    self.overview_detections[i] = replace(self.overview_detections[i], display_label=proposals[j].name)
            if pairs:
                self.publish_interactive_overview("overview-update", started, source="gpt")

        unmatched = [item for j, item in enumerate(proposals) if j not in pairs.values()]
        if not unmatched:
            return
        try:
            grounded = self.namer.ground_scene_proposals(overview, valid_mask, unmatched)
        except (OSError, RuntimeError, ValueError) as error:
            log("overview-discovery-unavailable", reason=str(error))
            return
        grounded = self.filter_interactive_detections(overview, valid_mask, grounded)
        additions = []
        for i, j in match_scene_boxes(grounded, unmatched).items():
            item = grounded[i]
            if any(self.namer._same_overview_region(item.box_xyxy, known.box_xyxy)
                   or self.namer._same_overview_region(item.box_xyxy, known.naming_box_xyxy or known.box_xyxy)
                   for known in [*detections, *additions]):
                continue
            additions.append(replace(item, display_label=unmatched[j].name))
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
            if additions:
                self.overview_detections.extend(additions)
                self.publish_interactive_overview("overview-update", started, source="gpt")

    def discover_interactive_overview(self, scan_id, overview, valid_mask, detections, started):
        clean_table = overview.copy()
        clean_table[~valid_mask] = np.median(overview[valid_mask], axis=0).astype(np.uint8)
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
        try:
            discovered = self.namer.discover_overview_detections(clean_table, detections, valid_mask)
        except (OSError, RuntimeError, ValueError) as error:
            log("overview-discovery-unavailable", reason=str(error))
            return
        filtered = self.filter_interactive_detections(overview, valid_mask, discovered)
        initial_boxes = {item.box_xyxy for item in detections}
        additions = [item for item in filtered if item.box_xyxy not in initial_boxes]
        if not additions:
            return
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
            self.overview_detections.extend(additions)
            self.publish_interactive_overview("overview-update", started)
        self.rename_interactive_detections(scan_id, overview, valid_mask, additions, started, offset=len(detections))

    def rename_interactive_detections(self, scan_id, overview, valid_mask, detections, started, *, offset=0):
        if not detections:
            return
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
        named, source = GPTScanNamer().name_detections(overview, valid_mask, detections)
        with self.overview_lock:
            if scan_id != self.overview_scan_id:
                return
            for index, item in enumerate(named, offset):
                if self.overview_detections[index] is not None:
                    self.overview_detections[index] = item
            if any(item and item.display_label for item in self.overview_detections):
                source = "gpt"
            self.publish_interactive_overview("overview-update", started, source=source)

    @staticmethod
    def overview_marker_aligned(frame, settings):
        if not hasattr(cv2, "aruco") or list(frame.shape[:2][::-1]) != settings["size_px"]:
            return False
        m = settings["reference_marker"]
        target = np.float32([[0, 0], [79, 0], [79, 79], [0, 79]])
        transform = cv2.getPerspectiveTransform(np.float32(m["corners_px"]), target)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        patch = cv2.warpPerspective(gray, transform, (80, 80))
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
        reference = cv2.aruco.generateImageMarker(dictionary, m["id"], 80)
        return np.count_nonzero((patch[5::10, 5::10] > 130) == (reference[5::10, 5::10] > 128)) >= 62

    @classmethod
    def align_fixed_overview(cls, frame, settings):
        if cls.overview_marker_aligned(frame, settings):
            return frame
        if not hasattr(cv2, "aruco") or list(frame.shape[:2][::-1]) != settings["size_px"]:
            return None
        marker = settings["reference_marker"]
        reference = np.float32(marker["corners_px"])
        dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_6X6_50)
        corners, tags, _ = cv2.aruco.ArucoDetector(dictionary).detectMarkers(frame)
        if tags is None:
            return None
        matching = np.flatnonzero(tags.ravel() == marker["id"])
        if len(matching) != 1:
            return None
        observed = corners[matching[0]].reshape(4, 2)
        difference = observed - reference
        drift = np.median(difference, axis=0)
        if np.linalg.norm(drift) > 3.5 or np.max(np.linalg.norm(difference - drift, axis=1)) > 1.7:
            return None
        transform = np.float32([[1, 0, -drift[0]], [0, 1, -drift[1]]])
        aligned = cv2.warpAffine(frame, transform, tuple(settings["size_px"]))
        return aligned if cls.overview_marker_aligned(aligned, settings) else None

    def capture_fixed_overview(self, settings):
        for attempt in range(3):
            if attempt:
                time.sleep(0.15)
            frame = self.cameras.capture_overview(settings["webcam"])
            aligned = self.align_fixed_overview(frame, settings)
            if aligned is not None:
                return frame, aligned
        return frame, None

    @staticmethod
    def crop_recognition_overview(frame, settings, *, include_mask=False):
        if list(frame.shape[:2][::-1]) != settings["size_px"]:
            raise RuntimeError("The recognition webcam resolution has changed")
        table = np.int32(settings["table_polygon_px"])
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillPoly(mask, [table], 1)
        cv2.fillPoly(mask, [np.int32(polygon) for polygon in settings["exclude_polygons_px"]], 0)
        display_mask = mask.copy()
        if tray := settings.get("tray_polygon_px"):
            cv2.fillConvexPoly(mask, np.int32(tray), 0)
        x, y, width, height = cv2.boundingRect(table)
        neutral = np.median(frame[mask != 0], axis=0).astype(np.uint8)
        cropped = frame[y:y+height, x:x+width].copy()
        valid = mask[y:y+height, x:x+width] != 0
        keep = display_mask[y:y+height, x:x+width] != 0 if include_mask else valid
        cropped[~keep] = neutral
        return (cropped, valid) if include_mask else cropped

    def publish_overview_inventory(self, names, started):
        if names:
            log("overview-inventory", seconds=round(time.monotonic() - started, 2), objects=[
                {"id": index, "label": f"{name} {index}" if names.count(name) > 1 else name,
                 "base_label": name, "candidates": 0}
                for index, name in enumerate(names, 1)
            ])

    def recognize_overview_inventory(self, overview, valid_mask, started, *, use_gpt=False):
        detections = self.namer.overview_detections(overview, valid_mask)
        clean_table = overview.copy()
        clean_table[~valid_mask] = np.median(overview[valid_mask], axis=0).astype(np.uint8)
        if not detections:
            self.publish_overview_inventory(self.namer.overview_names(clean_table), started)
            return []
        refined = self.namer.refine_overview_detections(overview, detections)
        discovered = self.namer.discover_overview_detections(clean_table, refined, valid_mask)
        if use_gpt:
            log("naming-objects", count=len(discovered))
            discovered, source = GPTScanNamer().name_detections(clean_table, valid_mask, discovered)
            log("scan-label-source", source=source, count=len(discovered))
        self.publish_overview_inventory([item.name for item in discovered], started)
        return discovered

    def project_overview(self, detections, *, for_association=False):
        settings = self.config["recognition_overview"]
        origin = np.min(settings["table_polygon_px"], axis=0)
        camera_points = []
        for item in detections:
            x1, y1, x2, y2 = item.box_xyxy
            rows = [y2 - 4]
            if for_association:
                # A low hub can be measured anywhere along its visible top.
                rows.append(y1 + 0.65 * (y2 - y1) if "usb hub" in item.label.casefold() else rows[0])
            camera_points.extend((x1 + fraction * (x2 - x1), row)
                                 for row in rows for fraction in (0.2, 0.5, 0.8))
        camera_points = np.float32(camera_points) + origin
        target_xy = cv2.perspectiveTransform(camera_points[None], np.asarray(settings["plane_to_base"]))[0]
        target_xy = target_xy.reshape(len(detections), -1, 2)
        edge = self.config.get("edge_pick_view")
        if edge:
            for index, detection in enumerate(detections):
                if self.is_edge_detection(detection):
                    target_xy[index] += edge["overview_offset_xy_mm"]
        return target_xy

    def is_edge_detection(self, detection):
        edge = self.config.get("edge_pick_view")
        if not edge:
            return False
        left, top, right, bottom = edge["overview_window_px"]
        origin = np.min(self.config["recognition_overview"]["table_polygon_px"], axis=0)
        x1, y1, x2, y2 = detection.box_xyxy
        x, y = origin + [(x1 + x2) / 2, (y1 + y2) / 2]
        return left <= x <= right and top <= y <= bottom

    def is_edge_grasp(self, grasp):
        edge = self.config.get("edge_pick_view")
        return bool(edge and grasp.center_base_mm[1] > edge["min_target_y_mm"])

    def edge_jaws_over_table(self, scene, grasp):
        if not self.is_edge_grasp(grasp):
            return True
        return self.jaw_footprint_over_table(scene, grasp)

    def target_has_pick_evidence(self, scene, obj):
        polygon = np.float32(self.config["pick_workspace_xy_mm"])
        if whole_object_in_workspace(scene, obj, polygon):
            return True
        if not obj.depth_supported or obj.valid_depth_fraction < 0.55:
            return False
        rows, cols = np.nonzero(obj.mask)
        height, width = obj.mask.shape
        if not len(rows) or min(cols.min(), rows.min(), width - cols.max() - 1, height - rows.max() - 1) < 5:
            return False
        if cv2.pointPolygonTest(polygon, tuple(obj.center_base_mm[:2]), False) >= 0:
            return True
        return len(self.observed_pick_points(scene, obj)) >= 120

    def observed_pick_points(self, scene, obj):
        points = scene.points_base_mm[obj.mask & (scene.relief_mm >= 8), :2]
        polygon = self.config["pick_workspace_xy_mm"]
        return points[_inside_polygon(points, polygon)]

    def grasp_in_observed_area(self, scene, obj, grasp):
        if not self.jaws_in_workspace(grasp):
            return False
        polygon = np.float32(self.config["pick_workspace_xy_mm"])
        if whole_object_in_workspace(scene, obj, polygon):
            return self.edge_jaws_over_table(scene, grasp)
        return (obj.depth_supported and obj.valid_depth_fraction >= 0.55
                and cv2.pointPolygonTest(polygon, tuple(grasp.center_base_mm[:2]), False) >= 0
                and self.jaw_footprint_over_table(scene, grasp))

    def jaw_footprint_over_table(self, scene, grasp):
        floor = scene.points_base_mm[np.isfinite(scene.relief_mm) & (np.abs(scene.relief_mm) < 4), :2]
        if not len(floor):
            return False
        center = np.asarray(grasp.center_base_mm[:2])
        closing = np.array([np.cos(grasp.yaw_rad), np.sin(grasp.yaw_rad)])
        cross = np.array([-closing[1], closing[0]])
        return all(np.count_nonzero(np.linalg.norm(floor - (center + i * closing * 50.5 + j * cross * 18),
                                                 axis=1) < 10) >= 25
                   for i in (-1, 1) for j in (-1, 1))

    def match_overview(self, inventory, detections):
        if not inventory or not detections:
            return {}
        target_xy = self.project_overview(detections, for_association=True)
        wrist_xy = [item.center_base_mm[:2] for item, _, _ in inventory]
        distances = np.linalg.norm(target_xy[:, :, None, :] - np.asarray(wrist_xy)[None, None, :, :], axis=-1).min(axis=1)
        associations = {}
        for index, column in enumerate(distances.T):
            matched = int(np.argmin(column))
            gap = np.partition(column, 1)[1] - column[matched] if len(column) > 1 else np.inf
            competitor = np.partition(distances[matched], 1)[1] - column[matched] if len(inventory) > 1 else np.inf
            if column[matched] <= 42 and min(gap, competitor) >= 16:
                associations[index] = matched
        return associations

    def overview_footprint(self, detection, *, margin_px=0):
        settings = self.config["recognition_overview"]
        origin = np.min(settings["table_polygon_px"], axis=0)
        x1, y1, x2, y2 = detection.box_xyxy
        corners = np.float32([
            [x1 - margin_px, y1 - margin_px], [x2 + margin_px, y1 - margin_px],
            [x2 + margin_px, y2 + margin_px], [x1 - margin_px, y2 + margin_px],
        ]) + origin
        projected = cv2.perspectiveTransform(corners[None], np.asarray(settings["plane_to_base"]))[0]
        return projected.astype(np.float32)

    def match_selected_footprint(self, scene, objects, selected, others):
        # A raised object seen at an angle extends past its table-plane back-projection.
        target = self.overview_footprint(selected, margin_px=12)
        adjacent = [self.overview_footprint(item, margin_px=4) for item in others]
        compatible = []
        for obj in objects:
            if not obj.depth_supported or cv2.pointPolygonTest(target, tuple(obj.center_base_mm[:2]), False) < 0:
                continue
            measured = scene.points_base_mm[obj.mask & np.isfinite(scene.relief_mm) & (scene.relief_mm >= 3), :2]
            if len(measured) < 100:
                continue
            measured = measured[::max(1, len(measured) // 1200)]
            coverage = np.mean(_inside_polygon(measured, target))
            competing = max((np.mean(_inside_polygon(measured, region)) for region in adjacent), default=0)
            if coverage >= 0.65 and coverage - competing >= 0.35:
                compatible.append(obj)
        return compatible[0] if len(compatible) == 1 else None

    def shallow_target_mask(self, scene, detection):
        """Find a visibly distinct near-table object inside the selected footprint."""
        target = self.overview_footprint(detection)
        relief = scene.relief_mm
        xyz = scene.points_base_mm
        measured = scene.workspace & ~scene.excluded & np.isfinite(relief) & (relief > -8) & (relief < 23)
        inside = _inside_polygon(xyz[..., :2], target) & measured
        if np.count_nonzero(inside) < 300:
            return None
        nearby = _inside_polygon(xyz[..., :2], self.overview_footprint(detection, margin_px=15))
        ring = nearby & measured & ~inside & (np.abs(relief) < 3)
        if np.count_nonzero(ring) < 100:
            return None
        lab = cv2.cvtColor(scene.color_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        background = np.median(lab[ring], axis=0)
        contrast = np.linalg.norm(lab - background, axis=2)
        cutoff = max(24.0, float(np.quantile(contrast[ring], 0.85)) + 9)
        foreground = (inside & (contrast >= cutoff)).astype(np.uint8)
        _, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
        if len(stats) < 2:
            return None
        component = int(np.argmax(stats[1:, cv2.CC_STAT_AREA])) + 1
        mask = labels == component
        if np.count_nonzero(mask) < max(180, int(np.count_nonzero(inside) * 0.15)):
            return None
        return mask

    def associate_overview(self, inventory, detections):
        return {index: detections[matched].label for index, matched in self.match_overview(inventory, detections).items()}

    def survey(self, naming, overview_job=None, calibrated_overview=False):
        inventory = []
        crops = {}
        names = {}
        self.colors.clear()
        self.labels.clear()
        if self.target_xy is None:
            self.selected_kind = None
        started = time.monotonic()
        route = self.scan_route(self.robot.state().xyz, self.config["scan_poses_mm"])
        for sequence, (index, xyz) in enumerate(route, 1):
            log("scanning-view", view=sequence, total=len(route))
            state = self.move_clear(xyz, self.reference_rotation)
            self.scan_count += 1
            capture, scene = self.capture(f"scan-{self.scan_count}")
            baseline = None
            if self.empty_table:
                _, baseline = self.replay(self.empty_table / f"empty-{index}.npz")
            ranked = self.candidates(capture, scene, baseline, self.camera_to_base(state.xyz, state.rotation))
            log("scan", view=self.scan_count, objects=[
                {"center_mm": obj.center_base_mm, "candidates": len(candidates), "area_px": int(obj.area_px)}
                for obj, candidates in ranked
            ])
            matched = set()
            for obj, candidates in ranked:
                if not candidates and not whole_object_in_workspace(scene, obj, self.config["pick_workspace_xy_mm"]):
                    continue
                self.colors[id(obj)] = object_chroma(scene, obj)
                self.labels[id(obj)] = self.describe_object(scene, obj)
                color = self.colors[id(obj)]
                distances = [
                    (np.linalg.norm(np.asarray(obj.center_base_mm[:2]) - previous.center_base_mm[:2]), previous_index)
                    for previous_index, (previous, _, _) in enumerate(inventory)
                    if previous_index not in matched and color is not None and self.colors[id(previous)] is not None
                    and np.linalg.norm(np.asarray(color) - self.colors[id(previous)]) <= 20
                ]
                distance, previous_index = min(distances, default=(float("inf"), -1))
                if distance <= 52:
                    previous, previous_candidates, previous_scene = inventory[previous_index]
                    representative = max((obj, previous), key=lambda item: (not item.clipped, item.area_px))
                    if self.namer and representative is obj:
                        crops[previous_index] = self.recognition_crop(scene, obj)
                        outdated = names.pop(previous_index, None)
                        if outdated is not None:
                            outdated.cancel()
                    center = np.asarray(representative.center_base_mm[:2])
                    combined = sorted(
                        previous_candidates + candidates,
                        key=lambda grasp: grasp.score - 0.0025 * np.linalg.norm(center - grasp.center_base_mm[:2]),
                        reverse=True,
                    )
                    best_scene = scene if representative is obj else previous_scene
                    inventory[previous_index] = (representative, combined, best_scene)
                else:
                    previous_index = len(inventory)
                    inventory.append((obj, candidates, scene))
                    if self.namer:
                        crops[previous_index] = self.recognition_crop(scene, obj)
                matched.add(previous_index)
            if self.namer:
                for index in matched:
                    obj = inventory[index][0]
                    if not obj.clipped and index not in names:
                        names[index] = naming.submit(self.namer.name, crops[index])
            if self.target_xy is not None and any(candidates for _, candidates, _ in inventory):
                break
        detections = overview_job.result() if overview_job else []
        if calibrated_overview:
            self.overview_detections = detections
        if self.namer and inventory:
            log("recognizing", count=len(inventory))
            grounded_labels = self.associate_overview(inventory, detections) if calibrated_overview else {}
            for index, (obj, candidates, scene) in enumerate(inventory):
                name = grounded_labels.get(index)
                if not name:
                    job = names.get(index)
                    if job is None:
                        job = naming.submit(self.namer.name, crops[index])
                    name = job.result()
                self.labels[id(obj)] = name or f"Unknown object {index+1}"
                kind = grasp_kind_for_label(name or "")
                if kind != "generic" and whole_object_in_workspace(scene, obj, self.config["pick_workspace_xy_mm"]):
                    specialized = grasp_candidates(scene, obj, kind, max_jaw_opening_mm=self.config["max_jaw_mm"])
                    specialized = [candidate for candidate in specialized if self.jaws_in_workspace(candidate)]
                    inventory[index] = (obj, specialized or candidates, None)
        inventory = [(obj, candidates, None) for obj, candidates, _ in inventory if candidates]
        if calibrated_overview and detections and not self.prompt and self.target_xy is None:
            self.complete_overview_grasps(inventory, detections, capture.intrinsics)
        self.inventory = inventory
        self.inventory_ids = list(range(1, len(inventory)+1))
        log("survey-duration", seconds=round(time.monotonic() - started, 1))
        self.publish_inventory()
        if self.detector and len(inventory) > 1:
            raise RuntimeError("The description matched multiple locations across views")
        ranked = [(obj, candidates) for obj, candidates, _ in inventory if candidates]
        return sorted(ranked, key=lambda item: item[1][0].score, reverse=True)

    def complete_overview_grasps(self, inventory, detections, intrinsics):
        matched = set(self.match_overview(inventory, detections).values())
        projected = self.project_overview(detections)
        workspace = np.float32(self.config["pick_workspace_xy_mm"])
        outstanding = [
            index for index, choices in enumerate(projected)
            if index not in matched and any(cv2.pointPolygonTest(workspace, tuple(point), True) >= -15 for point in choices)
        ]
        previous_kind = self.selected_kind
        try:
            if not outstanding:
                return
            mask = self.config["wrist_self_mask"]
            views = plan_inspection_views(
                projected, outstanding, self.robot.state().xyz[:2],
                self.camera_to_base([0, 0, 215], self.reference_rotation), intrinsics,
                self.config["motion_workspace_xy_mm"], self.config["table_z_mm"], 215,
                mask["color_size_px"], mask["first_row_px"],
            )
            for view_number, view in enumerate(views, 1):
                log("inspecting-selection", label=", ".join(detections[i].label for i in view.target_ids))
                state = self.move_clear(view.xyz_mm, self.reference_rotation)
                capture, scene = self.capture(f"scan-extra-{view_number}")
                transform = self.camera_to_base(state.xyz, state.rotation)
                options = [(obj, grasps, None) for obj, grasps in self.candidates(capture, scene, camera_to_base=transform)]
                matches = self.match_overview(options, detections)
                for candidate, index in matches.items():
                    if index not in view.target_ids:
                        continue
                    obj, grasps, _ = options[candidate]
                    name = detections[index].label
                    kind = grasp_kind_for_label(name)
                    if kind != "generic" and self.target_has_pick_evidence(scene, obj):
                        extra = grasp_candidates(
                            scene, obj, kind, max_jaw_opening_mm=self.config["max_jaw_mm"],
                            accept_candidate=lambda candidate: self.grasp_in_observed_area(scene, obj, candidate),
                        )
                        grasps = extra or grasps
                    if not grasps or any(np.linalg.norm(np.asarray(obj.center_base_mm[:2]) - other.center_base_mm[:2]) < 28
                                         for other, _, _ in inventory):
                        continue
                    self.colors[id(obj)] = object_chroma(scene, obj)
                    self.labels[id(obj)] = name
                    inventory.append((obj, grasps, None))
        finally:
            self.selected_kind = previous_kind

    def publish_inventory(self):
        with self.overview_lock:
            active = [(index, item) for index, item in enumerate(self.overview_detections, 1) if item is not None]
            association = self.match_overview(self.inventory, [item for _, item in active])
            labels = [active[association[row]][1].name if row in association else self.labels.get(id(obj), "물체")
                      for row, (obj, _, _) in enumerate(self.inventory)]
            log("inventory", count=len(self.inventory), locate_ids=[-index for index, _ in active],
                retired_overview_ids=[-index for index, item in enumerate(self.overview_detections, 1)
                                      if item is None], objects=[
                {"id": index, "label": f"{label} {index}" if labels.count(label) > 1 else label,
                 "base_label": label, "center_mm": obj.center_base_mm, "candidates": len(candidates),
                 "overview_id": -active[association[row]][0] if row in association else None}
                for row, (index, (obj, candidates, _), label) in enumerate(zip(self.inventory_ids, self.inventory, labels))
            ])

    def inspect_overview_target(self, index, name="selected-view"):
        detection = self.overview_detections[index]
        settings = self.config["recognition_overview"]
        _, current = self.capture_fixed_overview(settings)
        if current is None:
            raise PickUnavailable("Overview camera shifted. Rescan before selecting this object.")
        current = self.crop_recognition_overview(current, settings)
        x1, y1, x2, y2 = np.rint(detection.box_xyxy).astype(int)
        prior = self.overview_image[y1:y2, x1:x2].astype(np.float32)
        difference = current[y1:y2, x1:x2].astype(np.float32) - prior
        drift = np.median(difference, axis=(0, 1)).clip(-14, 14)
        if np.mean(np.max(np.abs(difference - drift), axis=2) > 33) > 0.16:
            raise PickUnavailable("The selected object moved or became occluded. Rescan and select it again.")

        views = self.selected_inspection_views(detection, self.robot.state().rotation)
        if not views:
            raise PickUnavailable("The wrist camera cannot inspect this position from the verified motion area.")
        self.target_xy = None
        self.attempted.clear()
        grasp_label = " ".join((detection.label, detection.display_label))
        self.selected_kind = grasp_kind_for_label(grasp_label)
        active = [(original, item) for original, item in enumerate(self.overview_detections) if item is not None]
        adjacent = [item for original, item in active if original != index]
        matched_target = False
        flat_views = 0
        for view_number, (xyz, rotation) in enumerate(views, 1):
            log("inspecting-selection", label=detection.name, view=view_number)
            state = self.move_clear(xyz, rotation)
            capture, scene = self.capture(name if view_number == 1 else f"{name}-{view_number}")
            options = [(obj, [], None) for obj in self.candidate_objects(capture, scene)]
            matches = self.match_overview(options, [item for _, item in active])
            matching = [i for i, j in matches.items() if active[j][0] == index]
            obj = options[matching[0]][0] if len(matching) == 1 else self.match_selected_footprint(
                scene, [item for item, _, _ in options], detection, adjacent,
            )
            if obj is None:
                mask = self.shallow_target_mask(scene, detection)
                if mask is not None:
                    if np.quantile(scene.points_base_mm[mask, 2], 0.95) < self.floor:
                        flat_views += 1
                    else:
                        shallow = detect_objects(
                            scene, instance_masks=[mask], min_height_mm=3, max_height_mm=23, min_area_px=120,
                        )
                        obj = self.match_selected_footprint(scene, shallow, detection, adjacent)
            if obj is None:
                log("selected-view-result", label=detection.label, view=view_number, matched=False)
                continue
            matched_target = True
            transform = self.camera_to_base(state.xyz, state.rotation)
            candidates = self.rank_object_grasps(capture, scene, obj, transform)
            log("selected-view-result", label=detection.label, view=view_number, matched=True,
                candidates=len(candidates))
            if candidates:
                self.colors[id(obj)] = object_chroma(scene, obj)
                self.labels[id(obj)] = grasp_label
                return obj, candidates
        if not matched_target:
            if flat_views >= 2:
                raise PickUnavailable("책상 위에서 물체를 확인했어요. 현재 그리퍼가 양옆을 물 수 있는 높이가 부족해요.")
            raise PickUnavailable("선택한 물체의 위치를 확인하지 못했어요. 물체 주변을 비우고 다시 스캔해 주세요.")
        raise PickUnavailable("물체는 확인했지만, 양쪽 접촉과 작업 범위를 모두 만족하는 파지점을 찾지 못했어요.")

    def wrist_view_coverage(self, points, xyz, rotation):
        intrinsics = self.config["wrist_view_intrinsics"]
        mask = self.config["wrist_self_mask"]
        transform = self.camera_to_base(xyz, rotation)
        optical = (np.asarray(points) - transform[:3, 3]) @ transform[:3, :3]
        depth = optical[:, 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = intrinsics["ppx"] + intrinsics["fx"] * optical[:, 0] / depth
            v = intrinsics["ppy"] + intrinsics["fy"] * optical[:, 1] / depth
        width, height = mask["color_size_px"]
        return ((depth > 100) & (u > 30) & (u < width - 30)
                & (v > 24) & (v < min(height - 24, mask["first_row_px"] - 12)))

    def selected_inspection_views(self, detection, current_rotation):
        point = self.project_overview([detection])[0, 1]
        height = 215.0
        table_z = self.config["table_z_mm"]
        footprint = self.overview_footprint(detection)
        nearby = np.vstack([point, footprint.mean(axis=0), footprint])
        visible_points = np.column_stack([
            np.tile(nearby, (2, 1)), np.repeat([table_z + 3, table_z + 22], len(nearby)),
        ])
        camera = self.camera_to_base([0, 0, height], current_rotation)
        forward = camera[:3, 2]
        workspace = np.float32(self.config["motion_workspace_xy_mm"])
        low, high = workspace.min(axis=0) + 15, workspace.max(axis=0) - 15
        fixed_views = []
        if forward[2] < -0.65:
            origin = camera[:3, 3]
            aim = origin + forward * ((table_z - origin[2]) / forward[2])
            for offset in ([0, 0], [30, 0], [-30, 0], [0, 30], [0, -30]):
                xy = np.clip(point - aim[:2] + offset, low, high)
                if cv2.pointPolygonTest(workspace, tuple(xy), True) < 7:
                    continue
                pose = np.r_[xy, height]
                visible = self.wrist_view_coverage(visible_points, pose, current_rotation)
                if visible.reshape(2, len(nearby))[:, :2].all() and visible.sum() >= 8:
                    fixed_views.append((pose, int(visible.sum())))
        preferred = []
        if fixed_views:
            fixed_views.sort(key=lambda entry: entry[1], reverse=True)
            first = fixed_views[0][0]
            second = next((pose for pose, _ in fixed_views[1:] if np.linalg.norm(pose - first) >= 20), None)
            if second is not None:
                return [(first, None), (second, None)]
            preferred.append((first, None))

        # Some edge targets are outside the usable image at the current wrist angle.
        if self.is_edge_detection(detection):
            edge = self.config["edge_pick_view"]
            return preferred + [(edge["xyz_mm"], self.rotate_for(edge["yaw_rad"]))]
        rotations = [self.reference_rotation]
        rotations.extend(self.rotate_for(yaw) for yaw in np.arange(4) * np.pi / 4)
        options = []
        for rotation in rotations:
            if any(np.linalg.norm(rotation - entry[1]) < 0.05 for entry in options):
                continue
            camera = self.camera_to_base([0, 0, height], rotation)
            origin, forward = camera[:3, 3], camera[:3, 2]
            if forward[2] >= -1e-4:
                continue
            aim = origin + forward * ((self.config["table_z_mm"] - origin[2]) / forward[2])
            xy = np.clip(point - aim[:2], low, high)
            residual = float(np.linalg.norm(xy + aim[:2] - point))
            if residual <= 125 and cv2.pointPolygonTest(workspace, tuple(xy), True) >= 7:
                bias = 45 if rotation is self.reference_rotation else 0
                options.append(([*xy, height], rotation, residual - bias))
        options.sort(key=lambda option: option[2])
        return preferred + [(xyz, rotation) for xyz, rotation, _ in options[:2 - len(preferred)]]

    def jaws_in_workspace(self, grasp):
        polygon = np.float32(self.config["motion_workspace_xy_mm"])
        xy = np.asarray(grasp.center_base_mm[:2])
        closing = np.array([np.cos(grasp.yaw_rad), np.sin(grasp.yaw_rad)])
        transverse = np.array([-closing[1], closing[0]])
        for side in (-1, 1):
            for end in (-1, 1):
                corner = xy + side * (self.config["max_jaw_mm"] / 2 + 8) * closing + end * 18 * transverse
                if cv2.pointPolygonTest(polygon, tuple(corner), False) < 0:
                    return False
        return True

    def predict_target_grasps(self, wrist, obj, transform):
        i = wrist.intrinsics
        matrix = np.array([[i["fx"], 0, i["ppx"]], [0, i["fy"], i["ppy"]], [0, 0, 1]])
        approach = transform[:3, :3].T @ [0, 0, -1]
        rgb = cv2.cvtColor(wrist.color_bgr, cv2.COLOR_BGR2RGB)
        depth_m = wrist.depth_mm / 1000
        backends = []
        if self.kind == "cloth" and self.cloth_backend:
            backends.append(("cedirnet", self.cloth_backend))
        if self.gpu_backend and not self.gpu_backend_unavailable:
            backends.append(("graspgenx", self.gpu_backend))
        if self.backend:
            backends.append(("grconvnet", self.backend))
        for name, command in backends:
            try:
                result = run_grasp_backend(command, rgb, depth_m, matrix, obj.mask,
                                           approach_camera=approach, timeout_s=4)
            except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
                log("optional-backend-unavailable", backend=name, reason=str(error))
                if name == "graspgenx":
                    self.gpu_backend_unavailable = True
            else:
                log("learned-proposals", backend=name, count=len(result))
                if result and (name not in {"graspgenx", "cedirnet"} or learned_grasp_seeds(result, transform)):
                    return result
        return []

    def grasp(self, grasp, chroma, attempt, *, retry_empty_grip=False):
        rotation = self.rotate_for(grasp.yaw_rad)
        point = np.asarray(grasp.center_base_mm)
        hover = max(120, grasp.pregrasp_base_mm[2])
        edge_grasp = self.is_edge_grasp(grasp)
        current = self.robot.state()
        hover_pose = [*point[:2], hover]
        surface = grasp.surface_z_mm if grasp.surface_z_mm is not None else point[2] + 6
        target = [[*point[:2], surface]]
        if edge_grasp:
            edge = self.config["edge_pick_view"]
            hover = edge["xyz_mm"][2]
            edge_visible = self.wrist_view_coverage(target, edge["xyz_mm"], current.rotation)[0]
            state = self.move_clear(edge["xyz_mm"], None if edge_visible else self.rotate_for(edge["yaw_rad"]))
        else:
            workspace = np.float32(self.config["motion_workspace_xy_mm"])
            views = (np.asarray(hover_pose) + offset for offset in (
                [0, 0, 0], [-25, 0, 0], [25, 0, 0], [0, -25, 0], [0, 25, 0],
            ))
            fixed = next((pose for pose in views
                          if cv2.pointPolygonTest(workspace, tuple(pose[:2]), False) >= 0
                          and self.wrist_view_coverage(target, pose, current.rotation)[0]), None)
            state = self.move_clear(hover_pose, rotation) if fixed is None else self.move_clear(fixed)
        wrist, local = self.capture(f"approach-{attempt}")
        # The D405 sees part of its own mount and open gripper. In this
        # commissioned camera mode those points occupy the near bottom strip.
        mask = self.config["wrist_self_mask"]
        if list(wrist.depth_mm.shape[::-1]) != mask["color_size_px"]:
            raise RuntimeError("Wrist image resolution differs from the commissioned self-mask")
        rows = np.arange(wrist.depth_mm.shape[0])[:, None]
        own_tool = ((rows >= mask["first_row_px"]) & (wrist.depth_mm > 0)
                    & (wrist.depth_mm < mask["max_optical_depth_mm"]))
        local = replace(local, workspace=local.workspace & ~own_tool, excluded=local.excluded | own_tool)
        tall_target = grasp.surface_z_mm is not None and grasp.surface_z_mm - local.table_z_mm >= 90
        retry_depth = (0, 8, 13)[attempt - 1] if retry_empty_grip and self.kind == "generic" else 0
        def rank_candidates(scene, obj, ranked):
            transform = self.camera_to_base(state.xyz, state.rotation)
            learned = self.predict_target_grasps(wrist, obj, transform)
            return rank_with_learned_grasps(ranked, learned, transform)

        result = assess_grasp(
            local, grasp, target_chroma=chroma, kind=self.kind,
            pick_workspace_xy_mm=self.config["pick_workspace_xy_mm"],
            max_jaw_opening_mm=self.config["max_jaw_mm"],
            # A tall target can show its side in the survey and its top at
            # hover. Use the measured local contacts rather than the lower
            # survey estimate, within bounded position and yaw corrections.
            max_xy_adjustment_mm=22 if tall_target else 16,
            max_z_adjustment_mm=30 if tall_target else 16,
            max_yaw_adjustment_rad=np.deg2rad(50 if self.kind == "cloth" or tall_target else 30),
            empty_close_retry_mm=retry_depth,
            rank_candidates=rank_candidates if self.backend or self.gpu_backend or self.cloth_backend else None,
            allow_local_grasp=self.grasp_in_observed_area,
        )
        if result.candidate is None:
            raise Rejected(result.reason)
        grasp = result.candidate
        if not self.jaws_in_workspace(grasp):
            raise Rejected("The open jaws would cross the validated motion area")
        if not self.edge_jaws_over_table(local, grasp):
            raise Rejected("The measured tabletop is not visible beneath both jaws near this edge")
        point = np.asarray(grasp.center_base_mm).copy()
        point[2] = max(point[2], self.floor + 0.25)
        if tall_target and grasp.surface_z_mm is not None:
            align_height = max(hover, grasp.surface_z_mm + 50)
            if align_height > hover + 0.7:
                self.robot.move([*state.xyz[:2], align_height])
                hover = align_height
        if edge_grasp:
            self.move_clear([*point[:2], hover], self.rotate_for(grasp.yaw_rad))
        else:
            self.robot.move([*point[:2], hover], self.rotate_for(grasp.yaw_rad), speed_mm_s=28)
        log("grasp-refined", center_mm=point.tolist(), yaw_rad=grasp.yaw_rad)
        self.robot.move(point, speed_mm_s=22)
        closing_position = 255 if self.kind in {"cloth", "low_profile"} else 220
        detected = self.gripper.command(closing_position, grasp.force)
        if not detected and closing_position == 220 and self.kind == "generic":
            closing_position = 255
            detected = self.gripper.command(closing_position, min(grasp.force, 15))
        log("gripper-close", detected=detected, strategy=self.kind, target_position=closing_position)
        if not detected:
            log("grasp-missed", center_mm=grasp.center_base_mm)
            self.gripper.command(0, 12)
        else:
            self.record_held_bottom(max(0.0, float(point[2]) - self.config["table_z_mm"]))
        height = max(175 if detected else 150, point[2] + 120)
        self.robot.move([*point[:2], height], speed_mm_s=VERTICAL_LIFT_MM_S)
        if not detected:
            return False
        status = self.gripper.status()
        if status["OBJ"] != "2":
            raise RuntimeError("The gripper stopped reporting contact during lift")
        try:
            _, lift_scene = self.capture("lift")
            with np.load(self.output / "lift.npz", allow_pickle=False) as snapshot:
                offset = estimate_held_bottom_mm(lift_scene, snapshot["xyz"], self.held_bottom_mm,
                                                 wrist_self_mask=self.config["wrist_self_mask"])
            self.record_held_bottom(offset)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            log("lift-image-unavailable", reason=str(error))
            self.robot.check_remote()
            status = self.gripper.status()
            if status["OBJ"] != "2":
                raise RuntimeError("The gripper stopped reporting contact during lift verification") from error
        log("lift-verified", gripper=status)
        return True

    def tray_overview(self, name, settings):
        recognition = self.config.get("recognition_overview")
        if recognition and settings["webcam"] == recognition["webcam"]:
            _, frame = self.capture_fixed_overview(recognition)
            if frame is None:
                raise PickUnavailable("Tray camera alignment could not be confirmed")
        else:
            frame = self.cameras.capture_overview(settings["webcam"])
        if list(frame.shape[:2][::-1]) != settings["size_px"]:
            raise PickUnavailable("The tray overview camera resolution has changed")
        if not cv2.imwrite(str(self.output / f"{name}.jpg"), frame):
            raise RuntimeError("Could not save the tray overview")
        inside = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(inside, np.int32(settings["interior_polygon_px"]), 1)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2LAB).astype(np.int16), inside.astype(bool), settings

    def check_tray_overview(self):
        profiles = [self.config["tray_overview"]]
        if alternate := self.config.get("tray_overview_fallback"):
            profiles.insert(0, alternate)
        for profile in profiles:
            camera_id = profile["webcam"]
            try:
                overview = self.tray_overview(f"tray-before-{camera_id}", profile)
                try:
                    self.verify_tray_center(overview)
                except PickUnavailable:
                    if not self.tray_rim_visible(overview):
                        raise
                    log("tray-overhead-ready", webcam=camera_id)
                    return overview, True
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                log("tray-view-unavailable", webcam=camera_id, reason=str(error))
            else:
                log("tray-view-verified", webcam=camera_id)
                return overview, False
        raise TrayUnavailable("The fixed cameras could not confirm the tray position.")

    @staticmethod
    def tray_rim_visible(overview):
        colors, _, settings = overview
        pairs = settings.get("rim_contrast_px")
        if not pairs:
            return False
        def brightness(box):
            left, top, right, bottom = box
            return np.median(colors[top:bottom, left:right, 0])
        return all(brightness(table) - brightness(rim) >= 24 for rim, table in pairs)

    @staticmethod
    def verify_tray_center(overview):
        colors, inside, settings = overview
        tray = np.asarray(settings["empty_lab"])
        gray_floor = np.linalg.norm(colors - tray, axis=2) < 26
        if np.mean(gray_floor[inside]) < 0.80:
            raise PickUnavailable("Tray position or visibility changed. Check the fixed webcam and clear the tray.")
        left, top, right, bottom = settings["center_window_px"]
        center = inside[top:bottom, left:right]
        center_colors = colors[top:bottom, left:right][center]
        level = np.median(colors[inside & gray_floor], axis=0)
        differences = np.linalg.norm(center_colors - level, axis=1)
        if np.mean(differences > 22) > 0.025:
            raise PickUnavailable("Clear the center of the tray before picking another object.")

    def place_with_overview(self, before, tray, *, overhead=False):
        release_z = self.tray_release_height()
        if overhead:
            release_z = max(215, release_z + self.config["max_object_height_mm"])
        state = self.move_clear([*tray, max(175, release_z + (0 if overhead else 18))], stay_at_clearance=True)
        if self.gripper.status()["OBJ"] != "2":
            raise RuntimeError("Lost grip before reaching the tray")
        if not overhead:
            state = self.robot.move([*tray, release_z], speed_mm_s=24)
        log("tray-release-planned", tcp_z_mm=float(state.xyz[2]), overhead=overhead,
            object_below_tcp_mm=self.held_bottom_mm)
        self.gripper.command(0, 15)
        self.record_held_bottom(None)
        log("released")
        if state.xyz[2] < 199.5:
            self.robot.move([*tray, 200], speed_mm_s=VERTICAL_LIFT_MM_S)
        previous, pre_mask, settings = before
        try:
            colors, inside, _ = self.tray_overview("tray-after", settings)
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            log("placement-unconfirmed", reason=str(error))
            return
        arena = inside & pre_mask
        drift = np.median((colors - previous)[arena], axis=0)
        delta = np.linalg.norm(colors - previous - drift, axis=2)
        changed = cv2.morphologyEx(
            (arena & (delta >= 27)).astype(np.uint8), cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
        )
        count, _, stats, _ = cv2.connectedComponentsWithStats(changed)
        largest = int(stats[1:, cv2.CC_STAT_AREA].max(initial=0)) if count > 1 else 0
        if largest < 75:
            log("placement-unconfirmed", reason="No distinct change was visible in the tray after release")
        else:
            log("placed-and-verified", overview_changed_pixels=largest)

    def choose_tray_slot(self, baseline, grasp):
        tray_center = np.array(self.config["tray_xy_mm"], dtype=float)
        polygon = np.float32(self.config["tray_inner_xy_mm"])
        margin = max(39, grasp.jaw_width_mm / 2 + 21)
        objects = detect_objects(baseline, min_height_mm=20, max_height_mm=125, min_area_px=350)
        occupied = [baseline.points_base_mm[obj.mask & np.isfinite(baseline.height_mm), :2]
                    for obj in objects if obj.depth_supported]
        occupied_points = np.concatenate(occupied, axis=0) if occupied else np.empty((0, 2))
        candidates = []
        for x in range(-65, 66, 8):
            for y in range(-78, 79, 8):
                location = tray_center + (x, y)
                edge = cv2.pointPolygonTest(polygon, tuple(location), True)
                if edge < margin:
                    continue
                separation = np.min(np.linalg.norm(occupied_points - location, axis=1), initial=np.inf)
                clearance = min(edge, separation)
                if clearance >= margin:
                    candidates.append((clearance - 0.10 * np.linalg.norm(location - tray_center), location))
        if not candidates:
            raise PickUnavailable("No clear spot in the tray for this grasp")
        return max(candidates, key=lambda item: item[0])[1]

    def place(self, baseline, tray, chroma):
        release_z = self.tray_release_height()
        self.move_clear([*tray, max(175, release_z + 18)])
        if self.gripper.status()["OBJ"] != "2":
            raise RuntimeError("Lost grip before reaching the tray")
        self.capture("over-tray", tray=True)
        log("tray-release-planned", tcp_z_mm=release_z, object_below_tcp_mm=self.held_bottom_mm)
        self.robot.move([*tray, release_z], speed_mm_s=24)
        self.gripper.command(0, 15)
        self.record_held_bottom(None)
        log("released")
        self.move_clear(self.config["verify_pose_mm"], self.config["verify_rotation"])
        _, scene = self.capture("tray-after", tray=True)
        detected = detect_objects(
            scene, baseline, min_height_mm=10, max_height_mm=self.config["max_object_height_mm"],
            min_area_px=170, color_threshold=24,
        )
        changes = []
        for obj in detected:
            rise = (scene.height_mm - baseline.height_mm)[obj.mask]
            true_rise = np.isfinite(rise) & (rise > 8)
            near_release = np.linalg.norm(np.array(obj.center_base_mm[:2]) - tray) < 95
            apparent_color = object_chroma(scene, obj)
            appearance_matches = chroma is None or (
                apparent_color is not None and np.linalg.norm(np.asarray(apparent_color) - chroma) <= 30
            )
            if near_release and appearance_matches and obj.depth_supported and true_rise.mean() >= 0.4 and true_rise.sum() >= 250:
                changes.append(obj)
        if not changes:
            raise RuntimeError("Release observed, but no new raised object was verified near the tray release point")
        log("placed-and-verified", changes=[obj.center_base_mm for obj in changes])
        return scene

    def ready(self):
        if not self.robot.state().stopped:
            raise RuntimeError("Robot is not idle and in normal safety state")
        if self.gripper.status()["OBJ"] == "2":
            raise RuntimeError("Gripper is already holding an object")
        self.robot.check_remote()
        self.gripper.activate()
        self.gripper.command(0, 15)
        self.record_held_bottom(None)

    def place_held(self):
        state = self.robot.state()
        if not state.stopped:
            raise TrayUnavailable("The robot is stopped by its safety control or is moving. Check PolyScope.")
        if state.xyz[2] < 175 or self.gripper.status()["OBJ"] != "2":
            raise TrayUnavailable("No held object at the verified transfer height. Check the pendant.")
        if self.held_state_path is not None and self.held_state_path.is_file():
            self.held_bottom_mm = float(json.loads(self.held_state_path.read_text())["bottom_below_tcp_mm"])
        self.tray_release_height()
        self.robot.check_remote()
        overview, overhead = self.check_tray_overview()
        tray_key = "tray_overhead_xy_mm" if overhead else "tray_xy_mm"
        self.place_with_overview(overview, self.config[tray_key], overhead=overhead)

    def transfer(self, baseline, obj, candidates, *, fixed_before=None):
        self.target_xy = np.asarray(obj.center_base_mm[:2])
        label = self.labels.get(id(obj), "")
        kind = grasp_kind_for_label(label)
        self.selected_kind = kind if kind != "generic" else None
        self.attempted.clear()
        started = time.monotonic()
        chroma = self.colors.get(id(obj))
        original = candidates
        empty_close = False
        for attempt in range(3):
            if attempt:
                capture, scene = self.capture(f"retry-{attempt}")
                ranked = [(target, grasps) for target, grasps in self.candidates(capture, scene) if grasps]
                if ranked:
                    _, candidates = ranked[0]
                elif empty_close:
                    raise PickUnavailable("The object shifted or left the validated pick area. Rescan before trying again.")
                else:
                    candidates = [candidate for candidate in original if candidate not in self.attempted]
            if not candidates:
                break
            candidate = candidates[0]
            self.attempted.append(candidate)
            tray_key = "tray_overhead_xy_mm" if fixed_before is not None and fixed_before[1] else "tray_xy_mm"
            tray_slot = (self.choose_tray_slot(baseline, candidate) if fixed_before is None
                         else np.asarray(self.config[tray_key]))
            log("attempt", number=attempt+1, candidate=asdict(candidate), tray_xy_mm=tray_slot.tolist())
            try:
                held = self.grasp(candidate, chroma, attempt+1, retry_empty_grip=empty_close)
            except Rejected as error:
                log("rejected", reason=str(error))
                continue
            if held:
                if fixed_before is not None:
                    self.place_with_overview(fixed_before[0], tray_slot, overhead=fixed_before[1])
                    after = None
                else:
                    after = self.place(baseline, tray_slot, chroma)
                log("transfer-duration", seconds=round(time.monotonic() - started, 1), attempts=attempt+1)
                return after
            empty_close = True
        raise PickUnavailable("No grasp confirmed after the available alternatives")

    def run_interactive(self):
        fixed_scan = (isinstance(self.namer, DesktopObjectNamer) and "recognition_overview" in self.config
                      and not self.prompt and not self.empty_table)
        scan = self.scan_interactive_overview if fixed_scan else self.find
        prepared = not fixed_scan
        if prepared:
            self.ready()
        scan()
        parent = self.output
        pick_number = 0
        while True:
            log("awaiting-selection")
            line = sys.stdin.readline()
            if not line:
                return
            try:
                request = json.loads(line)
                if not isinstance(request, dict):
                    raise ValueError("Expected a JSON object")
            except ValueError as error:
                log("selection-error", reason=str(error))
                continue
            if request.get("quit"):
                return
            if request.get("rescan"):
                self.target_xy = None
                self.attempted.clear()
                self.output = parent
                log("scanning")
                scan()
                continue
            selected = request.get("pick")
            if type(selected) is not int:
                log("selection-error", reason="Choose one current inventory entry")
                continue
            overview_index = -selected - 1 if selected < 0 else None
            selected_index = None
            if overview_index is not None:
                if overview_index >= len(self.overview_detections) or self.overview_detections[overview_index] is None:
                    log("selection-error", reason="Choose one current inventory entry")
                    continue
            else:
                if selected not in self.inventory_ids:
                    log("selection-error", reason="Choose one current inventory entry")
                    continue
                selected_index = self.inventory_ids.index(selected)
                obj, candidates, preview = self.inventory[selected_index]
                if not candidates:
                    log("selection-error", reason="No executable grasp for the selected object")
                    continue
            pick_number += 1
            self.output = parent / f"pick-{pick_number}"
            self.output.mkdir(mode=0o700)
            log("selection-started", id=selected)
            if not prepared:
                try:
                    self.ready()
                except (OSError, RuntimeError) as error:
                    log("selection-error", id=selected, reason=str(error))
                    continue
                prepared = True
            log("checking-tray")
            try:
                fixed_before = self.check_tray_overview()
                if overview_index is not None:
                    obj, candidates = self.inspect_overview_target(overview_index)
            except (PickUnavailable, OSError) as error:
                log("selection-error", id=selected, reason=str(error))
                continue
            try:
                self.transfer(None, obj, candidates, fixed_before=fixed_before)
            except TrayUnavailable as error:
                log("selection-error", id=selected, reason=str(error))
                continue
            except PickUnavailable as error:
                log("pick-failed", id=selected, reason=str(error))
                if selected_index is not None:
                    self.inventory[selected_index] = (obj, [], preview)
            else:
                active = [(original, item) for original, item in enumerate(self.overview_detections) if item is not None]
                matches = self.match_overview(self.inventory, [item for _, item in active])
                if selected_index is not None and selected_index in matches:
                    overview_index = active[matches[selected_index]][0]
                if overview_index is not None:
                    with self.overview_lock:
                        self.overview_detections[overview_index] = None
                    if selected_index is None:
                        selected_index = next((index for index, match in matches.items()
                                               if active[match][0] == overview_index), None)
                if selected_index is not None:
                    del self.inventory[selected_index]
                    del self.inventory_ids[selected_index]
            self.publish_inventory()

    def run(self, replay=None):
        if replay or self.preview:
            capture, scene = self.replay(replay) if replay else self.capture("preview")
            ranked = self.candidates(capture, scene)
            log("offline-proposals" if replay else "live-proposals", objects=[
                {"center": obj.center_base_mm, "grasps": [asdict(grasp) for grasp in candidates[:3]]}
                for obj, candidates in ranked
            ])
            return
        self.ready()
        baseline = self.baseline()
        ranked = self.find()
        if not ranked:
            raise RuntimeError("No graspable target found in the surveyed area")
        self.transfer(baseline, *ranked[0])


def main():
    global EVENT_LOG
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", default="", help='Optional phrase such as "pick up the paper cup"')
    parser.add_argument("--station", type=Path, default=Path(__file__).with_name("station.json"))
    parser.add_argument("--count", type=int, default=1, help="Number of unnamed transfers to verify")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", type=Path)
    parser.add_argument("--recognize", action="store_true", help="Name detected tabletop objects during scanning")
    parser.add_argument("--empty-table", type=Path, help="Use an enrolled empty table to find new objects")
    parser.add_argument("--backend", help="Shell-quoted argv for a local grasp backend subprocess")
    parser.add_argument("--gpu-backend", help="Shell-quoted argv for the GPU proposal worker")
    parser.add_argument("--cloth-backend", help="Shell-quoted argv for an optional CeDiRNet cloth proposal worker")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--execute", action="store_true")
    mode.add_argument("--preview", action="store_true")
    mode.add_argument("--record-empty", action="store_true")
    mode.add_argument("--survey", action="store_true", help="Scan every station view to inventory objects")
    mode.add_argument("--interactive", action="store_true", help="Wait for an object selection on stdin")
    mode.add_argument("--place-held", action="store_true", help="Place an object already held at transfer height")
    args = parser.parse_args()
    if sum(map(bool, (args.replay, args.preview, args.execute, args.record_empty, args.survey, args.interactive, args.place_held))) != 1:
        parser.error("Choose --replay, --preview, --survey, --record-empty, --interactive, --place-held, or --execute")
    if not 1 <= args.count <= 4 or (args.count > 1 and (not args.execute or args.command.strip())):
        parser.error("--count accepts 1–4 for unnamed execution")
    args.output.mkdir(mode=0o700, parents=True, exist_ok=False)
    EVENT_LOG = args.output / "events.jsonl"
    config = json.loads(args.station.read_text())
    if args.replay and args.backend:
        parser.error("Use live preview to evaluate a learned backend against the calibrated station")
    runtime = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}"))
    lock_file = runtime / "tabletop-cap.lock" if runtime.is_dir() else args.station.with_suffix(".lock")
    with (nullcontext() if args.replay else station_lock(lock_file)):
        policy = Policy(config, args.output, args.command, shlex.split(args.backend) if args.backend else None,
                        args.preview, args.empty_table, args.recognize)
        policy.held_state_path = lock_file.with_suffix(".held.json")
        policy.gpu_backend = shlex.split(args.gpu_backend) if args.gpu_backend else None
        policy.cloth_backend = shlex.split(args.cloth_backend) if args.cloth_backend else None
        if args.record_empty:
            policy.record_empty_table()
        elif args.place_held:
            try:
                policy.place_held()
            except PickUnavailable as error:
                log("selection-error", reason=str(error))
                return 1
        elif args.interactive:
            log("scanning")
            policy.run_interactive()
        elif args.survey:
            if policy.gripper.status()["OBJ"] == "2":
                raise RuntimeError("Survey requires an empty gripper")
            policy.find()
        elif args.count > 1:
            for item in range(1, args.count + 1):
                policy.output = args.output / f"pick-{item}"
                policy.output.mkdir(mode=0o700)
                policy.scan_count = 0
                policy.attempted.clear()
                policy.target_xy = None
                policy.run()
                log("batch-progress", placed=item, requested=args.count)
        else:
            policy.run(args.replay)


if __name__ == "__main__":
    raise SystemExit(main())
