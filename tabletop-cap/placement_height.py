"""Measure evidence of an object hanging below its recorded grasp height."""

import cv2
import numpy as np


def estimate_held_bottom_mm(scene, tcp_xyz_mm, nominal_bottom_mm, *, wrist_self_mask=None):
    """Return a conservative below-TCP extent from an aligned, stationary lift frame.

    The wrist camera can miss the underside of a held object, so the height
    measured during the original pickup remains the minimum. Only contiguous,
    grip-connected depth with support at its lower end can increase it.
    """
    tcp = np.asarray(tcp_xyz_mm, dtype=float)
    nominal = float(nominal_bottom_mm)
    if tcp.shape != (3,) or not np.isfinite(tcp).all() or not np.isfinite(nominal) or nominal < 0:
        raise ValueError("Expected a measured TCP and a nonnegative nominal object extent")

    points = scene.points_base_mm
    depth = scene.depth_mm
    if depth.ndim != 2 or points.shape != (*depth.shape, 3):
        return nominal
    if tcp[2] - scene.table_z_mm - nominal < 50:
        return nominal

    radial = np.linalg.norm(points[..., :2] - tcp[:2], axis=2)
    below = tcp[2] - points[..., 2]
    credible = np.isfinite(points).all(axis=2) & np.isfinite(depth) & (depth > 0)
    # The calibrated grasp line is near the TCP. Exclude the table and the
    # region near the wrist/upper jaws while retaining an attachment band.
    credible &= (radial < 85) & (below >= -20) & (points[..., 2] > scene.table_z_mm + 24)
    if wrist_self_mask is not None and list(depth.shape[::-1]) == wrist_self_mask["color_size_px"]:
        rows = np.arange(depth.shape[0])[:, None]
        credible &= ~((rows >= wrist_self_mask["first_row_px"]) & (depth < wrist_self_mask["max_optical_depth_mm"]))

    # Leave a one-pixel break at sharp depth jumps so that table clutter behind
    # the gripped object cannot join it solely through image-plane adjacency.
    filled = np.where(credible, depth, np.nan).astype(np.float32)
    jumps = np.zeros(depth.shape, dtype=bool)
    for axis in (0, 1):
        diff = np.abs(np.diff(filled, axis=axis)) > 11
        first = (slice(None, -1), slice(None)) if axis == 0 else (slice(None), slice(None, -1))
        second = (slice(1, None), slice(None)) if axis == 0 else (slice(None), slice(1, None))
        jumps[first] |= diff
        jumps[second] |= diff
    credible &= ~jumps

    anchor = credible & (radial <= 32) & (below <= min(nominal + 10, 35))
    extension = credible & (below > nominal + 5)
    if np.count_nonzero(anchor) < 25 or np.count_nonzero(extension) < 35:
        return nominal

    _, labels, stats, _ = cv2.connectedComponentsWithStats(credible.astype(np.uint8), connectivity=4)
    candidates = []
    for index in np.unique(labels[anchor]):
        if index == 0 or stats[index, cv2.CC_STAT_AREA] < 100:
            continue
        component = labels == index
        if np.count_nonzero(component & anchor) < 25:
            continue
        supported = below[component & extension]
        if len(supported) < 35:
            continue
        edge = float(np.quantile(supported, 0.96))
        if np.count_nonzero(supported >= edge - 4) >= 25:
            candidates.append(edge + 4)
    return max([nominal, *candidates])
