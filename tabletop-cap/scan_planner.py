"""Plan measured-depth inspection views within the commissioned motion area."""

from dataclasses import dataclass
from itertools import combinations

import cv2
import numpy as np


@dataclass(frozen=True)
class InspectionView:
    xyz_mm: np.ndarray
    target_ids: tuple[int, ...]


def plan_inspection_views(
    projected_targets,
    target_ids,
    current_xy_mm,
    camera_at_scan_height,
    intrinsics,
    workspace_xy_mm,
    table_z_mm,
    scan_z_mm,
    image_size_px,
    self_mask_row,
    *,
    max_views=3,
):
    """Select wrist views that are likely to cover multiple pending detections.

    The projection only guides camera motion. Capture and independent grasp
    validation still establish visibility, reach, clearance and contact.
    """
    target_ids = tuple(target_ids)
    if not target_ids or max_views <= 0:
        return []
    targets = np.asarray(projected_targets, dtype=float)[list(target_ids)]
    camera = np.asarray(camera_at_scan_height, dtype=float)
    if not np.isfinite(targets).all() or not np.isfinite(camera).all():
        return []
    origin = camera[:3, 3]
    forward = camera[:3, 2]
    if forward[2] >= -1e-4:
        return []

    aim = origin + forward * ((table_z_mm + 25 - origin[2]) / forward[2])
    centers = targets[:, targets.shape[1] // 2]
    nominal = centers - aim[:2]
    proposals = list(nominal)
    proposals.extend((first + second) / 2 for first, second in combinations(nominal, 2))
    boundary = np.float32(workspace_xy_mm)
    low, high = boundary.min(axis=0) + 15, boundary.max(axis=0) - 15
    positions = np.unique(np.round(np.clip(proposals, low, high), 1), axis=0)

    # Check each outline point and a small Y margin across two likely
    # object heights so projected coverage does not require a centered pixel.
    depth_points = np.concatenate((targets, centers[:, None] + [0, -22], centers[:, None] + [0, 22]), axis=1)
    sample_count = depth_points.shape[1]
    xyz_points = np.concatenate([
        np.concatenate((depth_points, np.full((*depth_points.shape[:2], 1), table_z_mm + height)), axis=-1)
        for height in (5, 55)
    ], axis=1)
    width, height = image_size_px
    bottom = min(height - 25, self_mask_row - 12)
    fx, fy, cx, cy = (float(intrinsics[key]) for key in ("fx", "fy", "ppx", "ppy"))
    options = []
    for xy in positions:
        if cv2.pointPolygonTest(boundary, tuple(xy), True) < 14.9:
            continue
        optical = (xyz_points - origin - [*xy, 0]) @ camera[:3, :3]
        z = optical[..., 2]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = cx + optical[..., 0] * fx / z
            v = cy + optical[..., 1] * fy / z
        visible = (z > 100) & (32 <= u) & (u < width - 32) & (25 <= v) & (v < bottom)
        covered = np.count_nonzero(visible, axis=1) >= 2 * sample_count - 1
        if np.any(covered):
            options.append((xy, covered))

    pending = np.ones(len(target_ids), dtype=bool)
    position = np.asarray(current_xy_mm, dtype=float)
    views = []
    for _ in range(max_views):
        if not options or not pending.any():
            break
        xy, covered = max(options, key=lambda option: (
            np.count_nonzero(option[1] & pending),
            -float(np.linalg.norm(option[0] - position)),
        ))
        selected = covered & pending
        if not selected.any():
            break
        views.append(InspectionView(np.array([*xy, scan_z_mm]), tuple(
            target_ids[index] for index in np.flatnonzero(selected)
        )))
        pending[selected] = False
        position = xy
    return views
