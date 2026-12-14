"""Worker for GraspGenX, GraspNet Baseline, AnyGrasp, CeDiRNet, and GR-ConvNet."""

import argparse
import contextlib
from functools import partial
import json
import math
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

import numpy as np


def load_scene(path, min_depth_m, max_depth_m):
    with np.load(path, allow_pickle=False) as capture:
        depth = capture["depth_m"]
        inside = capture["object_mask"]
        roi = np.isfinite(depth) & (depth >= min_depth_m) & (depth <= max_depth_m)
        if np.count_nonzero(roi & inside) < 100:
            return np.empty((0, 3), dtype=np.float32), np.empty(0, dtype=bool)
        if "points_camera_m" in capture:
            return np.ascontiguousarray(capture["points_camera_m"][roi], dtype=np.float32), inside[roi]
        intrinsics = capture["intrinsics"]
    yy, xx = np.nonzero(roi)
    z = depth[roi]
    x = (xx - intrinsics[0, 2]) * z / intrinsics[0, 0]
    y = (yy - intrinsics[1, 2]) * z / intrinsics[1, 1]
    return np.ascontiguousarray(np.column_stack((x, y, z)), dtype=np.float32), inside[roi]


def graspgenx_predictions(args, points, object_points):
    import msgpack
    import msgpack_numpy
    import zmq

    chosen = points[object_points]
    if len(chosen) > 20000:
        chosen = chosen[np.random.default_rng(0).choice(len(chosen), 20000, replace=False)]
    request = {
        "action": "infer",
        "point_cloud": chosen,
        "gripper_name": args.gripper,
        "num_grasps": max(80, args.limit),
        "grasp_threshold": -1.0,
        "topk_num_grasps": args.limit,
    }
    with zmq.Context.instance().socket(zmq.REQ) as socket:
        socket.setsockopt(zmq.LINGER, 0)
        socket.setsockopt(zmq.RCVTIMEO, args.timeout_ms)
        socket.setsockopt(zmq.SNDTIMEO, args.timeout_ms)
        socket.connect(args.server)
        try:
            socket.send(msgpack.packb(request, use_bin_type=True, default=msgpack_numpy.encode))
            result = msgpack.unpackb(socket.recv(), raw=False, object_hook=msgpack_numpy.decode)
        except zmq.error.Again as exc:
            raise TimeoutError(f"No response from configured GraspGenX server {args.server}") from exc
    if "error" in result:
        raise RuntimeError(f"GraspGenX rejected the request: {result['error']}")
    transforms = np.asarray(result["grasps"])
    scores = np.asarray(result["confidences"])
    if not transforms.size and not scores.size:
        return []
    if transforms.shape != (len(scores), 4, 4) or not np.allclose(
        transforms[:, 3], [0, 0, 0, 1], atol=2e-3
    ):
        raise ValueError("GraspGenX returned invalid SE(3) transforms")
    return [
        as_row(pose[:3, 3] + args.tcp_offset_m * pose[:3, 2], pose[:3, :3], None, confidence)
        for pose, confidence in zip(transforms, scores)
    ]


def as_row(point, rotation, width, score):
    return {
        "position_m": point.tolist(),
        "rotation": rotation.tolist(),
        "width_m": None if width is None else float(width),
        "score": float(score),
    }


def group_rows(group, limit, tcp_offset_m):
    # GraspNet and AnyGrasp use +X approach and +Y closing.
    return [
        as_row(
            grasp.translation + tcp_offset_m * grasp.rotation_matrix[:, 0],
            grasp.rotation_matrix[:, [1, 2, 0]],
            grasp.width,
            grasp.score,
        )
        for grasp in group.sort_by_score()[:limit]
    ]


def graspnet_predictions(args, points, object_points):
    import torch

    repo = args.repo.expanduser().resolve()
    sys.path[:0] = [str(repo / directory) for directory in ("models", "dataset", "utils")]
    from graspnet import GraspNet, pred_decode
    from graspnetAPI import GraspGroup
    from collision_detector import ModelFreeCollisionDetector

    device = torch.device(args.device)
    model = GraspNet(
        input_feature_dim=0, num_view=300, num_angle=12, num_depth=4,
        cylinder_radius=0.05, hmin=-0.02, hmax_list=[0.01, 0.02, 0.03, 0.04],
        is_training=False,
    ).to(device).eval()
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(checkpoint["model_state_dict"])
    rng = np.random.default_rng(0)
    selected = rng.choice(len(points), 20000, replace=len(points) < 20000)
    with torch.inference_mode():
        batch = dict(point_clouds=torch.as_tensor(points[selected][None], device=device))
        result = pred_decode(model(batch))[0].cpu().numpy()
    result = result[np.isfinite(result).all(axis=1) & (result[:, 1] > 0)]
    if not len(result):
        return []
    from scipy.spatial import cKDTree
    distances, _ = cKDTree(points[object_points]).query(result[:, 13:16])
    group = GraspGroup(result[distances < 0.008])
    if not len(group):
        return []
    group = group.sort_by_score()[:max(args.limit * 4, 200)]
    collision = ModelFreeCollisionDetector(points, voxel_size=0.005).detect(
        group, approach_dist=0.05, collision_thresh=0.01,
    )
    return group_rows(group[~collision].nms(), args.limit, args.tcp_offset_m)


def anygrasp_predictions(args, points, object_points):
    from gsnet import create_detector

    config = argparse.Namespace(
        checkpoint_path=str(args.checkpoint.expanduser().resolve()),
        max_gripper_width=args.max_gripper_width,
        gripper_height=args.gripper_height,
        top_down_grasp=False,
        debug=False,
    )
    model = create_detector(config)
    if model is None:
        raise RuntimeError("AnyGrasp did not initialize. Check the SDK installation and machine licence.")
    options = {
        "region_steering": object_points,
        "collision_detection": True,
        "dense_grasp": False,
    }
    result = model.get_grasp(points, options)
    if result is None or not len(result):
        return []
    return group_rows(result.nms(), args.limit, args.tcp_offset_m)


def grconvnet_predictions(args):
    """Lift CPU GR-ConvNet RGB-D hypotheses into optical metric poses."""
    import cv2
    import torch

    repo = args.repo.expanduser().resolve()
    sys.path.insert(0, str(repo))
    from inference.models.grconvnet3 import GenerativeResnet

    with np.load(args.scene, allow_pickle=False) as capture:
        image, depth, mask = capture["rgb"], capture["depth_m"], capture["object_mask"]
        k, approach = capture["intrinsics"], capture["approach_camera"]
        xyz = capture["points_camera_m"] if "points_camera_m" in capture else None
    if approach.shape != (3,) or not np.isclose(np.linalg.norm(approach), 1, atol=2e-3):
        raise ValueError("GR-ConvNet requires a unit tabletop approach vector in optical coordinates")
    valid = np.isfinite(depth) & (depth >= args.min_depth_m) & (depth <= args.max_depth_m)
    rows, cols = np.nonzero(valid & mask)
    size = 224
    if len(rows) < 100 or min(depth.shape) < size:
        return []
    left = int(np.clip(np.median(cols) - size / 2, 0, depth.shape[1] - size))
    top = int(np.clip(np.median(rows) - size / 2, 0, depth.shape[0] - size))
    roi = np.s_[top:top + size, left:left + size]
    if not np.any(valid[roi] & mask[roi]):
        return []
    window = depth[roi].astype(np.float32)
    window[~valid[roi]] = np.median(window[valid[roi]])
    rgb = image[roi].astype(np.float32) / 255
    data = np.concatenate(((window - window.mean())[None], (rgb - rgb.mean()).transpose(2, 0, 1)), axis=0)
    torch.set_num_threads(args.threads)
    model = GenerativeResnet(input_channels=4, channel_size=args.channel_size).eval()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True))
    with torch.inference_mode():
        quality, cos, sin, width = [output[0, 0].numpy() for output in model(torch.from_numpy(data[None]))]
    quality = cv2.GaussianBlur(quality, (0, 0), 2)
    width = cv2.GaussianBlur(width, (0, 0), 1) * 150
    cos = cv2.GaussianBlur(cos, (0, 0), 2)
    sin = cv2.GaussianBlur(sin, (0, 0), 2)
    maxima = quality == cv2.dilate(quality, np.ones((19, 19), dtype=np.uint8))
    ys, xs = np.nonzero(maxima & (quality >= 0.20) & mask[roi] & valid[roi])
    ranked = np.argsort(quality[ys, xs])[::-1]
    result = []
    for index in ranked:
        y, x = ys[index], xs[index]
        v, u = y + top, x + left
        z = float(depth[v, u])
        center = xyz[v, u] if xyz is not None else np.array([(u - k[0, 2]) * z / k[0, 0],
                                                            (v - k[1, 2]) * z / k[1, 1], z])
        angle = np.arctan2(sin[y, x], cos[y, x]) / 2
        axis = np.array([np.cos(angle) / k[0, 0], -np.sin(angle) / k[1, 1], 0.0])
        closing = axis - np.dot(axis, approach) * approach
        span = np.linalg.norm(closing)
        opening = width[y, x] * z * span
        if span <= 1e-6 or not 0.005 <= opening <= 0.10:
            continue
        closing /= span
        rotation = np.column_stack((closing, np.cross(approach, closing), approach))
        result.append(as_row(center, rotation, opening, quality[y, x]))
        if len(result) >= args.limit:
            break
    return result


def cloth_predictions(args):
    """Run upstream CeDiRNet's single-image inference and lift 2D grasps to 3D."""
    import torch
    from PIL import Image

    repo = args.repo.expanduser().resolve()
    sys.path.insert(0, str(repo / "src"))
    from infer import CeDiRNetInfer
    from datasets.ImageFolderDataset import ImageFolderDataset

    with np.load(args.scene, allow_pickle=False) as capture:
        image, depth = capture["rgb"], capture["depth_m"]
        mask, k = capture["object_mask"], capture["intrinsics"]
        xyz = capture["points_camera_m"] if "points_camera_m" in capture else None
        approach = capture["approach_camera"]
    if approach.shape != (3,) or not np.isclose(np.linalg.norm(approach), 1, atol=2e-3):
        raise ValueError("CeDiRNet requires a unit tabletop approach vector in optical coordinates")
    settings = json.loads(args.config.read_text(), object_hook=decode_json_booleans)
    if settings["model"]["kwargs"]["use_depth"]:
        raise ValueError("Select an upstream CeDiRNet RGB inference configuration")
    settings["model"]["kwargs"]["pretrained"] = False
    settings.update(cuda=args.cuda, display=False, display_to_file_only=True,
                    checkpoint_path=str(args.checkpoint.expanduser().resolve()))
    if args.localizer:
        settings["center_checkpoint_path"] = str(args.localizer.expanduser().resolve())
    model = CeDiRNetInfer(settings)
    with patch.object(torch, "load", partial(torch.load, map_location=model.device, weights_only=True)):
        model.initialize()
    model.model.eval()
    model.center_model.eval()
    with tempfile.TemporaryDirectory(prefix="tabletop-cloth-") as folder:
        Image.fromarray(image).save(Path(folder) / "scene.png")
        sample = ImageFolderDataset(
            root_dir=folder, pattern="scene.png", im_size=settings["size"], use_depth=False,
        )[0]
        with torch.inference_mode():
            predictions, orientations, scores, *_ = model.infer_image(
                sample["image"].to(model.device), settings["score_thr_final"],
            )
    if not len(scores):
        return []
    out = []
    scale_x = image.shape[1] / settings["size"][0]
    scale_y = image.shape[0] / settings["size"][1]
    for prediction, orientation, score in zip(predictions, orientations, scores):
        x, y = round(prediction[0] * scale_x), round(prediction[1] * scale_y)
        if not (1 <= x < image.shape[1] - 1 and 1 <= y < image.shape[0] - 1 and mask[y, x]):
            continue
        patch = (slice(y - 1, y + 2), slice(x - 1, x + 2))
        window = depth[patch]
        valid = np.isfinite(window) & (window >= args.min_depth_m) & (window <= args.max_depth_m) & mask[patch]
        if not np.any(valid):
            continue
        z = np.median(window[valid])
        if xyz is not None:
            point = np.median(xyz[patch][valid], axis=0)
        else:
            point = np.array([(x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z])
        theta = math.radians(float(orientation[0]) + args.angle_offset_deg)
        closing = np.array([math.cos(theta)*scale_x/k[0, 0], math.sin(theta)*scale_y/k[1, 1], 0.0])
        closing -= np.dot(closing, approach) * approach
        length = np.linalg.norm(closing)
        if length <= 1e-6:
            continue
        closing /= length
        rotation = np.column_stack((closing, np.cross(approach, closing), approach))
        out.append(as_row(point, rotation, None, score))
        if len(out) >= args.limit:
            break
    return out


def decode_json_booleans(settings):
    return {
        key: (value.lower() in {"true", "yes"} if isinstance(value, str)
              and value.lower() in {"true", "false", "yes", "no"} else value)
        for key, value in settings.items()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="backend", required=True)
    graspgenx = modes.add_parser("graspgenx")
    graspgenx.add_argument("--server", default="tcp://127.0.0.1:5556")
    graspgenx.add_argument("--gripper", required=True, choices=("robotiq_2f_85", "robotiq_2f_140", "robotiq_hande"))
    graspgenx.add_argument("--timeout-ms", type=int, default=30000)
    baseline = modes.add_parser("graspnet")
    baseline.add_argument("--repo", required=True, type=Path)
    baseline.add_argument("--device", default="cuda:0")
    anygrasp = modes.add_parser("anygrasp")
    anygrasp.add_argument("--max-gripper-width", type=float, required=True)
    anygrasp.add_argument("--gripper-height", type=float, default=0.03)
    cloth = modes.add_parser("cedirnet")
    cloth.add_argument("--repo", type=Path, required=True)
    cloth.add_argument("--config", type=Path, required=True)
    cloth.add_argument("--checkpoint", type=Path, required=True)
    cloth.add_argument("--localizer", type=Path)
    cloth.add_argument("--angle-offset-deg", type=float, required=True)
    cloth.add_argument("--cuda", action="store_true")
    grconvnet = modes.add_parser("grconvnet")
    grconvnet.add_argument("--repo", required=True, type=Path)
    grconvnet.add_argument("--checkpoint", required=True, type=Path, help="Converted weights-only state dictionary")
    grconvnet.add_argument("--channel-size", type=int, choices=(16, 32), default=16)
    grconvnet.add_argument("--threads", type=int, default=4)
    for mode in (baseline, anygrasp):
        mode.add_argument("--checkpoint", type=Path, required=True)
    for mode in (graspgenx, baseline, anygrasp):
        mode.add_argument("--tcp-offset-m", type=float, required=True)
    for mode in (graspgenx, baseline, anygrasp, cloth, grconvnet):
        mode.add_argument("--limit", type=int, default=40)
        mode.add_argument("--min-depth-m", type=float, default=0.045)
        mode.add_argument("--max-depth-m", type=float, default=0.60)
        mode.add_argument("scene", type=Path)
        mode.add_argument("output", type=Path)

    args = parser.parse_args()
    if not 0 < args.min_depth_m < args.max_depth_m or not 0 < args.limit <= 100:
        parser.error("Invalid depth range or candidate limit")
    if args.backend in {"graspgenx", "graspnet", "anygrasp"} and not math.isfinite(args.tcp_offset_m):
        parser.error("TCP offset must be finite")
    if args.backend == "anygrasp" and not 0 < args.max_gripper_width <= 0.10:
        parser.error("AnyGrasp SDK expects gripper widths in (0, 0.10] m")
    if args.backend == "graspgenx" and args.timeout_ms <= 0:
        parser.error("Server timeout must be positive")

    if args.backend == "grconvnet":
        if not 1 <= args.threads <= 16:
            parser.error("GR-ConvNet CPU threads must be in [1, 16]")
        with contextlib.redirect_stdout(sys.stderr):
            rows = grconvnet_predictions(args)
    elif args.backend == "cedirnet":
        if not math.isfinite(args.angle_offset_deg):
            parser.error("Orientation offset must be finite")
        with contextlib.redirect_stdout(sys.stderr):
            rows = cloth_predictions(args)
    else:
        points, object_points = load_scene(args.scene, args.min_depth_m, args.max_depth_m)
        runners = {
            "graspgenx": graspgenx_predictions,
            "graspnet": graspnet_predictions,
            "anygrasp": anygrasp_predictions,
        }
        with contextlib.redirect_stdout(sys.stderr):
            rows = runners[args.backend](args, points, object_points) if len(points) else []
    args.output.write_text(json.dumps(rows, allow_nan=False))


if __name__ == "__main__":
    main()
