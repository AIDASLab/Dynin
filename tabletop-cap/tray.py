"""Find free space from a calibrated wrist view after a tray placement."""

from dataclasses import dataclass

import cv2
import numpy as np

from perception import Scene, detect_objects


@dataclass(frozen=True)
class TrayOccupancy:
    origin_xy_mm: np.ndarray
    clearance_mm: np.ndarray
    cell_mm: float

    @property
    def maximum_jaw_width_mm(self):
        return max(0.0, 2 * (float(self.clearance_mm.max()) - 21))

    def choose(self, nominal_center, jaw_width_mm):
        """Return a measured slot with room for the gripper and held item."""
        radius_mm = max(39, jaw_width_mm / 2 + 21)
        rows, cols = np.nonzero(self.clearance_mm >= radius_mm)
        if not len(rows):
            return None
        xy = self.origin_xy_mm + (np.column_stack((cols, rows)) + 0.5) * self.cell_mm
        distance = np.linalg.norm(xy - nominal_center, axis=1)
        score = self.clearance_mm[rows, cols] - 0.10 * distance
        return xy[np.argmax(score)]


def fixed_camera_tray_slots(overview, plane_to_base, tray_polygon, motion_polygon):
    """Project visible tray-floor pixels onto the established robot Base plane."""
    colors, inside, settings = overview
    baseline = np.asarray(settings["empty_lab"])
    sample = inside & (np.linalg.norm(colors - baseline, axis=2) < 22)
    if np.count_nonzero(sample) < 0.30 * np.count_nonzero(inside):
        return None
    level = np.median(colors[sample], axis=0)
    # Shadows change tray luminance far more than its chroma. Keep sharp
    # boundaries blocked so a similar-colored object's rim is accounted for.
    luminance = cv2.GaussianBlur(colors[..., 0].astype(np.float32), (5, 5), 0)
    gx = cv2.Sobel(luminance, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(luminance, cv2.CV_32F, 0, 1)
    edges = cv2.dilate((np.hypot(gx, gy) > 29).astype(np.uint8), np.ones((3, 3), np.uint8))
    floor = inside & (edges == 0) & np.all(np.abs(colors - level) < (34, 9, 11), axis=2)

    tray = np.float32(tray_polygon)
    travel = np.float32(motion_polygon)
    step = 2.0
    origin = np.floor(tray.min(axis=0))
    size = np.ceil((tray.max(axis=0) - origin) / step).astype(int) + 1
    yy, xx = np.indices(size[::-1], dtype=np.float32)
    xy = origin + (np.stack((xx, yy), axis=-1) + 0.5) * step
    points = xy.reshape(-1, 2)
    pixels = cv2.perspectiveTransform(points[None], np.linalg.inv(plane_to_base))[0]
    u, v = np.rint(pixels).astype(int).T
    height, width = floor.shape
    visible = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    free = np.zeros(len(points), np.uint8)
    for index in np.flatnonzero(visible):
        point = tuple(map(float, points[index]))
        if (floor[v[index], u[index]] and cv2.pointPolygonTest(tray, point, True) >= 5
                and cv2.pointPolygonTest(travel, point, False) >= 0):
            free[index] = 1
    mask = np.pad(free.reshape(size[::-1]), 1)
    distance = cv2.distanceTransform(mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    return TrayOccupancy(origin, np.maximum(0, distance * step - step * np.sqrt(2)), step)


def measure_tray(scene: Scene, tray_polygon, motion_polygon):
    """Treat unobserved floor, visible obstructions, and tray edges as blocked."""
    lab = cv2.cvtColor(scene.color_bgr, cv2.COLOR_BGR2LAB).astype(np.int16)
    luminance, green_red, blue_yellow = np.moveaxis(lab, -1, 0)
    floor_sample = (
        scene.workspace & (np.abs(scene.height_mm) < 8) &
        (80 < luminance) & (luminance < 163) & (100 < green_red) & (green_red < 123) &
        (98 < blue_yellow) & (blue_yellow < 132)
    )
    if np.count_nonzero(floor_sample) < 2500:
        return None
    level = np.median(lab[floor_sample], axis=0)
    difference = np.abs(lab - level)
    floor_pixels = np.all(difference < (32, 8, 11), axis=2)
    blocked_pixels = np.zeros(scene.workspace.shape, dtype=bool)
    for obj in detect_objects(scene, min_height_mm=20, max_height_mm=125, min_area_px=350):
        if obj.depth_supported:
            blocked_pixels |= obj.mask

    tray = np.float32(tray_polygon)
    step = 4.0
    origin = np.floor(tray.min(axis=0))
    size = np.ceil((tray.max(axis=0) - origin) / step).astype(int) + 1
    seen = np.zeros(size[::-1], dtype=np.int32)
    floor = np.zeros_like(seen)
    floor_depth = np.zeros_like(seen)
    raised = np.zeros_like(seen)
    blocked = np.zeros_like(seen)
    for points, select, output in (
        (scene.table_points_base_mm, np.ones(floor_pixels.shape, dtype=bool), seen),
        (scene.table_points_base_mm, floor_pixels, floor),
        (scene.table_points_base_mm, floor_pixels & (np.abs(scene.height_mm) < 12), floor_depth),
        (scene.table_points_base_mm, scene.height_mm >= 21, raised),
        (scene.points_base_mm, blocked_pixels, blocked),
    ):
        xy = points[select & np.isfinite(points).all(axis=2), :2]
        indices = np.floor((xy - origin) / step).astype(int)
        inside = np.all((indices >= 0) & (indices < size), axis=1)
        np.add.at(output, tuple(indices[inside, ::-1].T), 1)

    interior = np.zeros(seen.shape, dtype=np.uint8)
    cv2.fillConvexPoly(interior, np.round((tray - origin) / step).astype(np.int32), 1)
    reachable = np.zeros_like(interior)
    cv2.fillConvexPoly(reachable, np.round((np.asarray(motion_polygon) - origin) / step).astype(np.int32), 1)
    obstacles = cv2.dilate((blocked >= 2).astype(np.uint8), np.ones((3, 3), dtype=np.uint8))
    floor_appearance = (seen >= 4) & (floor >= 0.87 * seen) & (raised < 0.35 * seen)
    floor_depth_observed = (floor_appearance & (floor_depth >= 3) & (floor_depth >= 0.10 * seen)).astype(np.uint8)
    if not np.any(floor_depth_observed):
        return None
    # A small stereo hole is usable only next to measured floor, with matching
    # appearance and no elevated surface in the same pixel rays.
    gap_mm = step * cv2.distanceTransform(1 - floor_depth_observed, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    free = (floor_appearance & (gap_mm <= 10) & (obstacles == 0) & (interior != 0)).astype(np.uint8)
    clearance = cv2.distanceTransform(np.pad(free, 1), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)[1:-1, 1:-1]
    clearance = np.maximum(0, clearance * step - step * np.sqrt(2))
    clearance[reachable == 0] = 0
    return TrayOccupancy(origin, clearance, step)


def same_tray_observation(before, after):
    """Check that a saved depth map still describes the tray seen by the fixed camera."""
    previous, previous_mask = before
    current, current_mask = after
    if (previous.shape != current.shape or not np.array_equal(previous_mask, current_mask)
            or not np.any(current_mask)):
        return False
    area = cv2.dilate(current_mask.astype(np.uint8), np.ones((29, 29), dtype=np.uint8)) != 0
    shift = np.median((current - previous)[area], axis=0)
    if np.linalg.norm(shift) > 18:
        return False
    change = np.linalg.norm(current - previous - shift, axis=2)
    changed = cv2.morphologyEx(
        (area & (change >= 23)).astype(np.uint8), cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
    )
    count, _, stats, _ = cv2.connectedComponentsWithStats(changed)
    largest = stats[1:, cv2.CC_STAT_AREA].max(initial=0) if count > 1 else 0
    return largest < 70 and np.mean(changed[area]) < 0.025
