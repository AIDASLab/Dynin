"""Local tabletop segmentation and geometric grasp proposals.

All lengths use millimeters. A grasp yaw is the direction of finger travel in
robot Base XY, measured from +X toward +Y. The runner must map that axis to the
actual gripper's TCP orientation and validate the complete robot trajectory.
"""

from dataclasses import dataclass, replace
from typing import Mapping

import cv2
import numpy as np


@dataclass(frozen=True)
class Scene:
    color_bgr: np.ndarray
    depth_mm: np.ndarray
    points_base_mm: np.ndarray
    table_points_base_mm: np.ndarray
    table_z_mm: float
    workspace: np.ndarray
    excluded: np.ndarray
    surface_z_mm: np.ndarray | float | None = None

    @classmethod
    def from_rgbd(
        cls,
        color_bgr,
        depth_mm,
        intrinsics: Mapping,
        camera_to_base,
        table_z_mm,
        workspace_xy_mm,
        *,
        exclude_xy_mm=(),
        depth_range_mm=(45, 1000),
        level_surface=False,
    ):
        """Use synchronized aligned RGB and optical-axis depth from one camera.

        The 4x4 camera-to-Base transform has a metric rotation and translation
        in mm. The workspace and optional exclusions are Base XY polygons.
        A level surface allows only a constant camera-depth correction for segmentation.
        """
        image = np.asarray(color_bgr)
        depth = np.asarray(depth_mm, dtype=np.float32)
        if image.ndim != 3 or image.shape[:2] != depth.shape or image.shape[2] != 3:
            raise ValueError("Expected aligned H×W×3 BGR and H×W depth arrays")
        if image.dtype != np.uint8:
            raise ValueError("BGR image must use uint8 pixels")
        transform = np.asarray(camera_to_base, dtype=float)
        if transform.shape != (4, 4) or not np.isfinite(transform).all():
            raise ValueError("Camera-to-Base must be a finite 4×4 transform")
        rotation = transform[:3, :3]
        if (
            not np.allclose(transform[3], [0, 0, 0, 1])
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=0.003)
            or not np.isclose(np.linalg.det(rotation), 1, atol=0.003)
        ):
            raise ValueError("Camera-to-Base must be a proper rigid transform")
        table_z = float(table_z_mm)
        near, far = depth_range_mm
        if not (np.isfinite(table_z) and 0 < near < far):
            raise ValueError("Invalid table height or depth range")
        rays = _camera_rays(depth.shape, intrinsics) @ rotation.T
        origin = transform[:3, 3]
        valid = np.isfinite(depth) & (depth >= near) & (depth <= far)
        points = rays * np.where(valid, depth, np.nan)[..., None] + origin
        with np.errstate(divide="ignore", invalid="ignore"):
            travel = (table_z - origin[2]) / rays[..., 2]
            table_points = rays * travel[..., None] + origin
        table_points[~np.isfinite(travel) | (travel <= 0) | (travel > 2 * far)] = np.nan
        selection_xy = np.where(valid[..., None], points[..., :2], table_points[..., :2])
        workspace = _inside_polygon(selection_xy, workspace_xy_mm)
        excluded = np.zeros(depth.shape, dtype=bool)
        for polygon in exclude_xy_mm:
            excluded |= _inside_polygon(selection_xy, polygon)
        usable = workspace & ~excluded
        surface_z = (_estimate_level_background(points, usable, table_z) if level_surface
                     else _estimate_table_surface(points, usable, table_z))
        return cls(image, depth, points, table_points, table_z, workspace, excluded, surface_z)

    @property
    def height_mm(self):
        return self.points_base_mm[..., 2] - self.table_z_mm

    @property
    def relief_mm(self):
        surface = self.table_z_mm if self.surface_z_mm is None else self.surface_z_mm
        return self.points_base_mm[..., 2] - surface


@dataclass(frozen=True)
class DetectedObject:
    object_id: int
    mask: np.ndarray
    center_base_mm: tuple[float, float, float]
    top_z_mm: float
    valid_depth_fraction: float
    area_px: int
    depth_supported: bool
    clipped: bool = False
    view_quality: float = 1


@dataclass(frozen=True)
class GraspCandidate:
    center_base_mm: tuple[float, float, float]
    pregrasp_base_mm: tuple[float, float, float]
    yaw_rad: float
    jaw_width_mm: float
    force: int
    strategy: str
    score: float
    object_id: int
    surface_z_mm: float | None = None


@dataclass(frozen=True)
class GraspRefinement:
    candidate: GraspCandidate | None
    reason: str


def _estimate_level_background(points, workspace, nominal_z):
    """Estimate a scalar depth bias while leaving the taught plane unchanged."""
    z = points[::6, ::6, 2]
    samples = z[workspace[::6, ::6] & (np.abs(z - nominal_z) < 8)]
    if len(samples) < 70:
        return nominal_z
    center = np.median(samples)
    inliers = samples[np.abs(samples - center) < 3.4]
    return float(np.median(inliers)) if len(inliers) >= 70 else nominal_z


def _estimate_table_surface(points, workspace, nominal_z):
    """Fit a robust per-view background plane for segmentation only."""
    sample = points[::6, ::6]
    near_table = workspace[::6, ::6] & (np.abs(sample[..., 2] - nominal_z) < 12)
    samples = sample[near_table]
    if len(samples) < 70 or np.min(np.ptp(samples[:, :2], axis=0)) < 60:
        return nominal_z
    origin = np.median(samples[:, :2], axis=0)
    design = np.column_stack((samples[:, :2] - origin, np.ones(len(samples))))
    z = samples[:, 2] - nominal_z
    inliers = np.ones(len(samples), dtype=bool)
    for _ in range(3):
        if np.count_nonzero(inliers) < max(70, len(samples) * 0.50):
            return nominal_z
        coefficients, _, rank, _ = np.linalg.lstsq(design[inliers], z[inliers], rcond=None)
        residual = z - design @ coefficients
        inliers = np.abs(residual - np.median(residual[inliers])) < 3.4
    if rank != 3 or np.linalg.norm(coefficients[:2]) > 0.065 or abs(coefficients[2]) > 8:
        return nominal_z
    correction = (
        (points[..., 0] - origin[0]) * coefficients[0]
        + (points[..., 1] - origin[1]) * coefficients[1]
        + coefficients[2]
    )
    return nominal_z + np.clip(correction, -8, 8)


def _camera_rays(shape, intrinsics):
    fx, fy, cx, cy = (
        float(intrinsics[name]) for name in ("fx", "fy", "ppx", "ppy")
    )
    if not (np.isfinite((fx, fy, cx, cy)).all() and min(fx, fy) > 0):
        raise ValueError("Invalid camera intrinsics")
    yy, xx = np.indices(shape, dtype=np.float32)
    x, y = (xx - cx) / fx, (yy - cy) / fy
    coefficients = np.asarray(intrinsics.get("distortion", (0, 0, 0, 0, 0)), dtype=float)
    if coefficients.shape != (5,) or not np.isfinite(coefficients).all():
        raise ValueError("Expected five Brown–Conrady distortion coefficients")
    if np.any(coefficients):
        model = str(intrinsics.get("distortion_model", "brown_conrady")).lower()
        if "inverse_brown_conrady" in model:
            k1, k2, p1, p2, k3 = coefficients
            r2 = x * x + y * y
            radial = 1 + r2 * (k1 + r2 * (k2 + r2 * k3))
            x, y = (
                x * radial + 2 * p1 * x * y + p2 * (r2 + 2 * x * x),
                y * radial + p1 * (r2 + 2 * y * y) + 2 * p2 * x * y,
            )
        elif "brown_conrady" in model:
            camera = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)
            normalized = cv2.undistortPoints(
                np.stack((xx, yy), axis=-1).reshape(-1, 1, 2), camera, coefficients
            ).reshape(*shape, 2)
            x, y = normalized[..., 0], normalized[..., 1]
        else:
            raise ValueError(f"Unsupported camera distortion model: {model}")
    return np.stack((x, y, np.ones_like(x)), axis=-1)


def _inside_polygon(xy, vertices):
    polygon = np.asarray(vertices, dtype=float)
    if polygon.ndim != 2 or polygon.shape[1] != 2 or len(polygon) < 3:
        raise ValueError("Workspace and exclusion polygons need at least three XY vertices")
    if not np.isfinite(polygon).all() or abs(cv2.contourArea(polygon.astype(np.float32))) < 1:
        raise ValueError("Invalid XY polygon")
    x, y = xy[..., 0], xy[..., 1]
    inside = np.zeros(x.shape, dtype=bool)
    for (x1, y1), (x2, y2) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y1 != y2:
            inside ^= ((y1 > y) != (y2 > y)) & (x < (x2 - x1) * (y - y1) / (y2 - y1) + x1)
    return inside


def _registered_baseline(scene, baseline):
    current = scene.table_points_base_mm
    previous = baseline.table_points_base_mm
    if current.shape != previous.shape:
        raise ValueError("Baseline camera resolution changed")
    usable = np.isfinite(current).all(axis=-1) & np.isfinite(previous).all(axis=-1)
    if not usable.any() or np.max(np.linalg.norm(current[usable] - previous[usable], axis=-1)) > 2:
        raise ValueError("Baseline requires the same calibrated camera pose")


def detect_objects(
    scene,
    baseline=None,
    *,
    instance_masks=None,
    min_height_mm=4,
    max_height_mm=250,
    min_area_px=90,
    color_threshold=25,
):
    """Detect unlabelled objects above the table, or new objects since baseline.

    Optional 2D masks from a local detector stay separate, preserving instance
    identity even when masks touch. Depth-poor masks are retained for
    inspection and are marked as unsuitable for metric descent.
    """
    if not (0 < min_height_mm < max_height_mm and min_area_px >= 5 and color_threshold > 0):
        raise ValueError("Invalid object detection thresholds")
    workspace = scene.workspace & ~scene.excluded
    height = scene.relief_mm
    visible = (height >= min_height_mm) & (height <= max_height_mm)
    plausible = ~np.isfinite(height) | ((height >= -5) & (height <= max_height_mm))
    if baseline is None:
        foreground = visible
    else:
        _registered_baseline(scene, baseline)
        depth_delta = scene.height_mm - baseline.height_mm
        visible_new = visible & ((depth_delta >= min_height_mm) | ~np.isfinite(baseline.height_mm))
        current_lab = cv2.cvtColor(scene.color_bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
        previous_lab = cv2.cvtColor(baseline.color_bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
        color_change = current_lab - previous_lab
        exposed_table = workspace & (np.abs(height) < 3) & (np.abs(baseline.relief_mm) < 3)
        if np.count_nonzero(exposed_table) >= min_area_px:
            color_change = color_change - np.median(color_change[exposed_table], axis=0)
        color_error = np.linalg.norm(color_change, axis=-1)
        foreground = visible_new | ((color_error >= color_threshold) & plausible)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    masks = []
    if instance_masks is not None:
        for instance_mask in instance_masks:
            region = np.asarray(instance_mask, dtype=bool)
            if region.shape != foreground.shape:
                raise ValueError("Instance mask resolution differs from the scene")
            masks.append(region & workspace & plausible)
    else:
        foreground = cv2.morphologyEx((foreground & workspace).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
        foreground = cv2.morphologyEx(foreground, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        count, components, stats, _ = cv2.connectedComponentsWithStats(foreground)
        masks = [
            (components == index) & workspace
            for index in range(1, count)
            if stats[index, cv2.CC_STAT_AREA] >= min_area_px
        ]

    objects = []
    for mask in masks:
        area = np.count_nonzero(mask)
        if area < min_area_px:
            continue
        raised = mask & visible
        points = scene.points_base_mm[raised]
        valid_fraction = len(points) / area
        if len(points) >= max(20, min_area_px // 3) and valid_fraction >= 0.2:
            center = tuple(map(float, np.median(points, axis=0)))
            top = float(np.quantile(points[:, 2], 0.90))
            supported = True
        else:
            plane = scene.table_points_base_mm[mask]
            plane = plane[np.isfinite(plane).all(axis=1)]
            if len(plane) < min_area_px // 3:
                continue
            center = tuple(map(float, np.median(plane, axis=0)))
            top = float(scene.table_z_mm)
            supported = False
        clipped = _is_clipped(mask, workspace)
        measured_fraction = np.count_nonzero(mask & np.isfinite(height)) / area
        quality = float(np.clip(0.65 * measured_fraction + 0.35 * valid_fraction, 0, 1))
        if clipped:
            quality *= 0.72
        objects.append((mask, center, top, valid_fraction, area, supported, clipped, quality))
    objects.sort(key=lambda obj: obj[1][:2])
    return [DetectedObject(index, *obj) for index, obj in enumerate(objects, 1)]


def _is_clipped(mask, workspace):
    y, x = np.nonzero(mask)
    height, width = mask.shape
    if x.min() < 5 or y.min() < 5 or x.max() >= width - 5 or y.max() >= height - 5:
        return True
    # Compare the mask with its full crop so a boundary of the configured
    # workspace cannot masquerade as a fully visible object contour.
    rows = slice(max(0, y.min() - 3), y.max() + 4)
    cols = slice(max(0, x.min() - 3), x.max() + 4)
    boundary = cv2.dilate(mask[rows, cols].astype(np.uint8), np.ones((5, 5), np.uint8))
    return np.count_nonzero(boundary & ~workspace[rows, cols]) > max(8, len(y) // 40)


def whole_object_in_workspace(scene, obj, workspace_xy_mm):
    """Validate the observed footprint, allowing isolated edge depth artifacts."""
    if not obj.depth_supported or obj.clipped:
        return False
    points = scene.points_base_mm[obj.mask & (scene.relief_mm >= 3)]
    xy = points[np.isfinite(points).all(axis=1), :2]
    return len(xy) >= 30 and np.mean(_inside_polygon(xy, workspace_xy_mm)) >= 0.98


def _local_grasp(points, anchor, closing, half_span):
    perpendicular = np.array([-closing[1], closing[0]])
    delta = points[:, :2] - anchor
    lateral = delta @ perpendicular
    band = np.abs(lateral) <= half_span
    if np.count_nonzero(band) < 14:
        return None
    selected = points[band]
    projections = delta[band] @ closing
    left, right = np.quantile(projections, [0.04, 0.96])
    if left >= 0 or right <= 0:
        return None
    support = min(np.count_nonzero(projections < 0), np.count_nonzero(projections > 0))
    if support < max(6, len(projections) * 0.12):
        return None
    midpoint_projection = (left + right) / 2
    midpoint = anchor + midpoint_projection * closing
    left_points = selected[projections < midpoint_projection - 2]
    right_points = selected[projections > midpoint_projection + 2]
    if min(len(left_points), len(right_points)) < 7:
        return None
    left_top = float(np.quantile(left_points[:, 2], 0.86))
    right_top = float(np.quantile(right_points[:, 2], 0.86))
    return midpoint, float(right - left), min(left_top, right_top), max(left_top, right_top), 2 * support / len(projections)


def _scene_margin(obstacles, center, closing, opening, final_z, finger_clearance):
    """Check the observed approach volume near the finger and palm footprint."""
    if not len(obstacles):
        return True
    offset = obstacles[:, :2] - center
    cross = np.abs(offset @ np.array([-closing[1], closing[0]]))
    along = np.abs(offset @ closing)
    blocked = (
        (obstacles[:, 2] >= final_z - finger_clearance)
        & (cross <= finger_clearance + 10)
        & (along <= opening / 2 + finger_clearance)
    )
    return np.count_nonzero(blocked) < 3


GRASP_INSET_MM = {"generic": 13, "cloth": 5, "cup": 7, "low_profile": 5}


def grasp_candidates(
    scene,
    obj,
    kind="generic",
    *,
    max_jaw_opening_mm=85,
    min_jaw_opening_mm=7,
    pregrasp_clearance_mm=85,
    table_clearance_mm=8,
    finger_clearance_mm=8,
    limit=12,
    seeds=(),
    accept_candidate=None,
    search_raised_folds=False,
):
    """Rank top-down candidates using the target shape and nearby scene points.

    The cloth branch uses elevated fold/edge points. The cup branch uses
    shallower grasps and lower force. Unknown/depth-poor targets require a new
    view rather than a guessed descent.
    """
    if kind not in GRASP_INSET_MM:
        raise ValueError(f"Unknown grasp kind: {kind}")
    if not (
        0 < min_jaw_opening_mm < max_jaw_opening_mm
        and pregrasp_clearance_mm > table_clearance_mm > 0
        and finger_clearance_mm > 0
        and limit >= 1
    ):
        raise ValueError("Invalid gripper geometry or proposal limits")
    if not obj.depth_supported:
        return []
    height = scene.relief_mm
    points = scene.points_base_mm[obj.mask & (height >= 3)]
    points = points[np.isfinite(points).all(axis=1)]
    if len(points) < 30:
        return []
    # Tolerate mask/depth misregistration at the object's boundary. Depth
    # from the rest of the scene remains available for clearance checks.
    contact_halo = cv2.dilate(obj.mask.astype(np.uint8), np.ones((5, 5), np.uint8))
    obstacle_mask = scene.workspace & (contact_halo == 0) & (height > 8)
    obstacles = scene.points_base_mm[obstacle_mask]
    center = np.asarray(obj.center_base_mm[:2])
    vicinity = np.max(np.abs(obstacles[:, :2] - center), axis=1) < 160
    obstacles = obstacles[vicinity]
    _, _, components = np.linalg.svd(points[:, :2] - center, full_matrices=False)
    axis = components[0]
    yaw = float(np.arctan2(axis[1], axis[0]) + np.pi / 2)
    along = (points[:, :2] - center) @ axis
    span = np.quantile(along, [0.10, 0.90])
    half_length = max(1, max(abs(span)))
    anchor_offsets = [0, span[0] * 0.65, span[1] * 0.65]
    if kind == "cloth":
        anchor_offsets += [span[0] * 0.85, span[1] * 0.85]
    trials = [
        (center + offset * axis, (yaw + angle_delta) % np.pi, offset, angle_delta)
        for offset in anchor_offsets
        for angle_delta in (0, np.pi / 6, -np.pi / 6, np.pi / 2, np.pi / 3, -np.pi / 3)
    ]
    trials.extend((np.asarray(xy), angle % np.pi, float((np.asarray(xy) - center) @ axis), 0)
                  for xy, angle in seeds)
    if kind == "cloth" and search_raised_folds:
        raised = points[points[:, 2] >= scene.table_z_mm + table_clearance_mm + 1]
        if len(raised):
            _, grid = np.unique(np.floor(raised[:, :2] / 10), return_index=True, axis=0)
            for anchor in raised[grid, :2]:
                for angle in np.arange(12) * np.pi / 12:
                    trials.append((anchor, angle, float((anchor - center) @ axis), 0))
    candidates = []
    for anchor, angle, offset, angle_delta in trials:
        closing = np.array([np.cos(angle), np.sin(angle)])
        grasp = _local_grasp(points, anchor, closing, 12)
        if grasp is None:
            continue
        xy, width, contact_surface, surface, bilateral_support = grasp
        opening = width + 10
        if width < min_jaw_opening_mm or opening > max_jaw_opening_mm:
            continue
        if contact_surface - scene.table_z_mm < table_clearance_mm + 1:
            continue
        grasp_z = max(scene.table_z_mm + table_clearance_mm, contact_surface - GRASP_INSET_MM[kind])
        if not _scene_margin(obstacles, xy, closing, opening, grasp_z, finger_clearance_mm):
            continue
        pregrasp_z = max(grasp_z + pregrasp_clearance_mm, surface + 45)
        score = (
            0.63
            + 0.22 * obj.view_quality
            + 0.13 * bilateral_support
            - 0.16 * width / max_jaw_opening_mm
            - 0.08 * abs(angle_delta)
            - 0.09 * np.linalg.norm(xy - anchor) / max(width, 1)
            - 0.07 * min(surface - contact_surface, 30) / 30
        )
        if kind == "cloth":
            score += 0.2 * abs(offset) / half_length + min(surface - scene.table_z_mm, 35) / 150
        else:
            score -= 0.15 * abs(offset) / half_length
        candidates.append(GraspCandidate(
            (*map(float, xy), float(grasp_z)),
            (*map(float, xy), float(pregrasp_z)),
            float(angle),
            opening,
            {"generic": 25, "cloth": 20, "cup": 12, "low_profile": 20}[kind],
            {"generic": "top_down", "cloth": "raised_fold_or_edge", "cup": "shallow_low_force",
             "low_profile": "low_profile_body"}[kind],
            float(score),
            obj.object_id,
            surface,
        ))

    ranked = sorted(candidates, key=lambda candidate: candidate.score, reverse=True)
    kept = []
    for candidate in ranked:
        if accept_candidate is not None and not accept_candidate(candidate):
            continue
        if (kind == "low_profile" or (kind == "cloth" and search_raised_folds)) and not _has_near_contact_evidence(
            scene, obj, candidate
        ):
            continue
        if any(
            np.linalg.norm(np.asarray(candidate.center_base_mm) - previous.center_base_mm) < 7
            and abs((candidate.yaw_rad - previous.yaw_rad + np.pi / 2) % np.pi - np.pi / 2) < 0.20
            for previous in kept
        ):
            continue
        kept.append(candidate)
        if len(kept) >= limit:
            break
    return kept


def learned_grasp_seeds(predictions, camera_to_base):
    rotation = camera_to_base[:3, :3]
    translation = camera_to_base[:3, 3]
    seeds = []
    for prediction in predictions:
        axes = rotation @ prediction.rotation
        if axes[2, 2] <= -np.cos(np.deg2rad(22)):
            center = rotation @ (np.asarray(prediction.position_m) * 1000) + translation
            seeds.append((center[:2], np.arctan2(axes[1, 0], axes[0, 0])))
    return seeds


def rank_with_learned_grasps(candidates, predictions, camera_to_base):
    """Prefer geometry-checked grasps corroborated by a calibrated model.

    The planner is top-down. A learned 6D proposal contributes only when its
    approach, closing axis and position agree with an existing candidate. This
    leaves contact locations, clearance and the hover recheck under geometry.
    """
    if not candidates or not predictions:
        return candidates
    transform = np.asarray(camera_to_base, dtype=float)
    if transform.shape != (4, 4) or not np.isfinite(transform).all():
        raise ValueError("A calibrated camera-to-Base transform is required")
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    supported = []
    for prediction in predictions:
        axes = rotation @ prediction.rotation
        if axes[2, 2] > -np.cos(np.deg2rad(22)):
            continue
        center = rotation @ (np.asarray(prediction.position_m) * 1000) + translation
        yaw = np.arctan2(axes[1, 0], axes[0, 0])
        width = None if prediction.width_m is None else prediction.width_m * 1000
        supported.append((center, yaw, width))

    def corroborate(candidate):
        best = 0.0
        for center, yaw, width in supported:
            delta = center - candidate.center_base_mm
            xy = np.linalg.norm(delta[:2])
            z = abs(delta[2])
            angle = abs((yaw - candidate.yaw_rad + np.pi / 2) % np.pi - np.pi / 2)
            width_error = 0.0 if width is None else abs(width + 10 - candidate.jaw_width_mm)
            if xy <= 20 and z <= 18 and angle <= np.deg2rad(25) and width_error <= 20:
                best = max(best, 0.10 - 0.002 * xy - 0.002 * z - 0.035 * angle)
        return replace(candidate, score=candidate.score + best) if best else candidate

    return sorted(map(corroborate, candidates), key=lambda candidate: candidate.score, reverse=True)


def object_chroma(scene, obj):
    """Return a compact, luminance-independent signature for spatial rechecks."""
    pixels = scene.color_bgr[obj.mask]
    if not len(pixels):
        return None
    lab = cv2.cvtColor(pixels[:, None, :], cv2.COLOR_BGR2LAB)[:, 0, :]
    return tuple(map(float, np.median(lab[:, 1:], axis=0)))


def _has_near_contact_evidence(scene, obj, candidate):
    """Require visible depth on both fingers' sides of the grasp center."""
    ys, xs = np.where(obj.mask & (scene.relief_mm >= 3))
    points = scene.points_base_mm[ys, xs]
    center = np.asarray(candidate.center_base_mm)
    difference = points[:, :2] - center[:2]
    axis = np.array([np.cos(candidate.yaw_rad), np.sin(candidate.yaw_rad)])
    along = difference @ axis
    across = difference @ np.array([-axis[1], axis[0]])
    local = (np.abs(across) < 10) & (np.abs(along) < candidate.jaw_width_mm / 2 + 3)
    height, width = obj.mask.shape
    visible = local & (xs >= 8) & (xs < width - 8) & (ys >= 8) & (ys < height - 8)
    supported = visible & (points[:, 2] >= center[2] + 1.5)
    return (
        np.count_nonzero(supported & (along >= 2)) >= 8
        and np.count_nonzero(supported & (along <= -2)) >= 8
        and np.count_nonzero(visible) >= 0.8 * np.count_nonzero(local)
    )


def assess_grasp(
    scene,
    planned,
    *,
    target_xy_mm=None,
    target_chroma=None,
    pick_workspace_xy_mm=None,
    kind="generic",
    max_jaw_opening_mm=85,
    max_xy_adjustment_mm=16,
    max_z_adjustment_mm=16,
    max_yaw_adjustment_rad=np.pi / 6,
    empty_close_retry_mm=0,
    rank_candidates=None,
    allow_local_grasp=None,
):
    """Find a locally measured candidate close to the planned wrist approach."""
    point = np.asarray(planned.center_base_mm, dtype=float)
    target = np.asarray(target_xy_mm if target_xy_mm is not None else point[:2], dtype=float)
    if point.shape != (3,) or target.shape != (2,) or not np.isfinite(np.r_[point, target]).all():
        raise ValueError("Invalid planned grasp or target coordinates")
    if not (0 < max_xy_adjustment_mm <= 30 and 0 < max_z_adjustment_mm <= 35 and 0 < max_yaw_adjustment_rad <= np.pi / 2):
        raise ValueError("Invalid approach refinement limits")
    if not 0 <= empty_close_retry_mm <= 13:
        raise ValueError("Invalid empty-close retry depth")
    surface = planned.surface_z_mm
    if kind not in GRASP_INSET_MM:
        raise ValueError(f"Unknown grasp kind: {kind}")
    if surface is None:
        surface = point[2] + GRASP_INSET_MM[kind]
    if not np.isfinite(surface):
        raise ValueError("Invalid planned object surface height")
    maximum_height = float(np.clip(surface - scene.table_z_mm + 26, 14, 190))
    nearby = []
    min_height, min_area = (6, 120) if kind == "low_profile" else (5, 100)
    for obj in detect_objects(scene, min_height_mm=min_height, max_height_mm=maximum_height, min_area_px=min_area):
        if not obj.depth_supported or obj.valid_depth_fraction < 0.35:
            continue
        xy_distance = np.linalg.norm(np.asarray(obj.center_base_mm[:2]) - target)
        if kind in {"cloth", "low_profile"} and xy_distance > 35:
            measured = scene.points_base_mm[obj.mask & (scene.relief_mm >= 5), :2]
            close = np.linalg.norm(measured - target, axis=1) <= 10
            if np.count_nonzero(close) >= 15:
                xy_distance = 10.0
        if xy_distance > 35 or abs(obj.top_z_mm - surface) > 22:
            continue
        if target_chroma is not None and np.linalg.norm(np.asarray(object_chroma(scene, obj)) - target_chroma) > 24:
            continue
        nearby.append((xy_distance, obj))

    nearby.sort(key=lambda item: item[0])
    if not nearby:
        return GraspRefinement(None, "No target with consistent depth and position in the hover view")
    if len(nearby) > 1 and nearby[1][0] - nearby[0][0] < 9:
        return GraspRefinement(None, "Multiple objects could match the planned target")

    target_object = nearby[0][1]
    if (pick_workspace_xy_mm is not None and allow_local_grasp is None
            and not whole_object_in_workspace(scene, target_object, pick_workspace_xy_mm)):
        return GraspRefinement(None, "The full target footprint is outside or clipped at the pick area")
    def within_local_limits(candidate):
        difference = np.asarray(candidate.center_base_mm) - point
        yaw_change = abs((candidate.yaw_rad - planned.yaw_rad + np.pi / 2) % np.pi - np.pi / 2)
        return (np.linalg.norm(difference[:2]) <= max_xy_adjustment_mm
                and abs(difference[2]) <= max_z_adjustment_mm
                and yaw_change <= max_yaw_adjustment_rad
                and _has_near_contact_evidence(scene, target_object, candidate)
                and (allow_local_grasp is None or allow_local_grasp(scene, target_object, candidate)))

    ranked = grasp_candidates(scene, target_object, kind, max_jaw_opening_mm=max_jaw_opening_mm, limit=18,
                              seeds=[(point[:2], planned.yaw_rad)], accept_candidate=within_local_limits)
    if ranked and rank_candidates is not None:
        # Optional scoring may change preference. Contact poses still come
        # from the geometry evaluation of this measured target.
        scores = {
            replace(candidate, score=0): candidate.score
            for candidate in rank_candidates(scene, target_object, ranked)
            if np.isfinite(candidate.score)
        }
        ranked = [
            replace(candidate, score=scores.get(replace(candidate, score=0), candidate.score))
            for candidate in ranked
        ]
    accepted = []
    for candidate in ranked:
        difference = np.asarray(candidate.center_base_mm) - point
        xy_change = np.linalg.norm(difference[:2])
        z_change = abs(difference[2])
        yaw_change = abs((candidate.yaw_rad - planned.yaw_rad + np.pi / 2) % np.pi - np.pi / 2)
        score = candidate.score - 0.012 * xy_change - 0.01 * z_change - 0.35 * yaw_change
        accepted.append((score, candidate))
    if not accepted:
        return GraspRefinement(None, "The hover view lacks visible contact on both sides within the motion and clearance limits")
    _, refined = max(accepted, key=lambda item: item[0])
    if kind == "generic" and empty_close_retry_mm:
        x, y, z = refined.center_base_mm
        center = np.asarray((x, y))
        local_table_z = scene.table_z_mm
        if isinstance(scene.surface_z_mm, np.ndarray):
            within_jaws = np.max(np.abs(scene.points_base_mm[..., :2] - center), axis=-1) <= 45
            fitted = scene.surface_z_mm[within_jaws & scene.workspace]
            local_table_z = max(local_table_z, np.max(fitted, initial=local_table_z))
        elif scene.surface_z_mm is not None:
            local_table_z = max(local_table_z, scene.surface_z_mm)
        retry_z = max(z - empty_close_retry_mm, local_table_z + 8.25)
        closing = np.array([np.cos(refined.yaw_rad), np.sin(refined.yaw_rad)])
        halo = cv2.dilate(target_object.mask.astype(np.uint8), np.ones((5, 5), np.uint8))
        obstacles = scene.points_base_mm[scene.workspace & (halo == 0) & (scene.relief_mm > 8)]
        if (retry_z < z and abs(retry_z - point[2]) <= max_z_adjustment_mm
                and _scene_margin(obstacles, center, closing, refined.jaw_width_mm, retry_z, 8)):
            refined = replace(refined, center_base_mm=(x, y, retry_z))
    return GraspRefinement(refined, "Target geometry confirmed in the hover view")


def refine_grasp(scene, planned, **options):
    """Return the candidate approved by optional hover-view refinement."""
    return assess_grasp(scene, planned, **options).candidate
