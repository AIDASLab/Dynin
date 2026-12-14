# Optional perception and grasp models

The geometric pickup operator can run without these dependencies. Named pickup
uses Grounding DINO + SAM 2, and the grasp backends supply distinct proposals
for the same collision and motion planner.

## Model comparison for this station

| Model | Published evidence | Fit for the UR7e and Robotiq 2F-85 |
| --- | --- | --- |
| [GraspGen-X](https://graspgenx.github.io/) (CVPR 2026) | Cross-gripper 6-DoF grasp generation, including real zero-shot transfer to novel grippers | Default deployed learned proposal worker. The [released server](https://github.com/NVlabs/GraspGenX/tree/main/client-server) includes an explicit 2F-85 profile. Evaluate rigid objects and packaging locally. |
| [GraspGen](https://github.com/NVlabs/GraspGen) (ICRA 2026) | Published FetchBench comparison for its trained tools | Useful benchmark evidence. The original release supports the 2F-140 and directs 2F-85 users to GraspGen-X. |
| [AnyGrasp](https://graspnet.net/) (T-RO 2023) and [GraspNet Baseline](https://github.com/graspnet/graspnet-baseline) | General object grasping in clutter. GraspNet-1Billion provides an established held-out benchmark | Existing adapters can provide an independent comparison. AnyGrasp requires a licensed SDK. Baseline needs its CUDA stack. |
| [FlexLoG](https://arxiv.org/abs/2403.15054) and [GraspLDP](https://openaccess.thecvf.com/content/CVPR2026/html/Xiang_GraspLDP_Towards_Generalizable_Grasping_Policy_via_Latent_Diffusion_CVPR_2026_paper.html) | Strong results on distinct target-oriented and closed-loop protocols | Research comparisons. Their published numbers do not measure this calibrated tabletop or this cloth and card workload. |
| [Contact-GraspNet](https://github.com/NVlabs/contact_graspnet) (ICRA 2021) | Public reference for local 6-DoF proposals on segmented clutter | Secondary comparator with an older TensorFlow stack. |
| [CeDiRNet-3DoF](https://arxiv.org/abs/2408.14456) and [CeDiRNet-6DoF](https://vicos.si/research/vision-for-manipulation/cedirnet-6dof/) | Cloth-specialized grasp points and poses. The 6-DoF work primarily evaluates unfolding on a bimanual setup | Use the existing 3-DoF adapter for visible folds and normally fall back to general and geometric proposals. Evaluate 6-DoF separately before adapting it to a single-arm tabletop pickup. |

Published metrics cover different datasets, tools, and tasks. A shared physical
test should record target identification, first-attempt lift, lift after retries,
and verified placement for rigid items, packaging, deformable folds, and thin items.
Keep naturally raised thin edges and flush cards as distinct physical test cases.
In [thin-object reorientation research](https://www.mdpi.com/1424-8220/25/20/6496),
table contact and object reorientation are separate manipulation steps. This
station's thin-object path finds visible raised contact regions and uses the
commissioned top-down checks. Flush-card pickup remains a hardware validation
task for the current gripper.

## Grounded object masks on CPU

Install CPU PyTorch and TorchVision for your platform, plus
`transformers==4.57.6` and NumPy. Populate the cache once from the upstream
model repositories. Run the following from this directory in that environment.

```bash
python -c 'from models import GroundedSam; GroundedSam(local_files_only=False)'
```

On the robot desktop, the CPU environment already lives at
`~/tabletop-cap-models/.venv/bin/python`. Set `HF_HUB_OFFLINE=1` to enforce
offline model loading. The runtime uses `GroundedSam(local_files_only=True)`
by default. Pass the RGB
image array and referring phrase to `segment`. It returns one mask per
hypothesis, with a detector score and bounding box. Overlapping duplicate masks are suppressed. Resolve ambiguous instances in the
caller before executing a grasp. Grounded DINO
and SAM 2 run on the local CPU with no GPT calls.

[Grounding DINO](https://github.com/IDEA-Research/GroundingDINO)
and [SAM 2](https://github.com/facebookresearch/sam2) publish model weights.

## Learned grasp proposals

`models.run_grasp_backend` runs a configured argument vector and appends input
NPZ and output JSON file paths. The NPZ contains RGB uint8, aligned optical-axis
depth in metres, a 3×3 intrinsics matrix, and a boolean object mask. For
distorted cameras, pass deprojected optical XYZ in metres via
`points_camera_m`. The worker accepts only a calibrated pinhole image when
these points are omitted.

Choose a configured startup command below and provide it as that argument
vector. Example paths and endpoint addresses are placeholders.

- **GraspGenX.** Start the upstream GraspGenX ZMQ server on your NVIDIA
  workstation with the released checkpoint and gripper assets. On the robot
  PC install `pyzmq`, `msgpack`, and `msgpack-numpy` in the worker's Python
  environment. Connect through a trusted local network or private tunnel.
  `python grasp_backend.py graspgenx --server tcp://127.0.0.1:5556 --gripper robotiq_2f_85 --tcp-offset-m MEASURED_OFFSET`
  [Official server setup](https://github.com/NVlabs/GraspGenX/tree/main/client-server)
- **GraspNet Baseline.** Set up the upstream CUDA environment and download the
  RealSense checkpoint. Use that environment's Python to run
  `grasp_backend.py graspnet --repo /absolute/graspnet-baseline --checkpoint /absolute/checkpoint-rs.tar --tcp-offset-m MEASURED_OFFSET`.
  This backend scores the full scene then retains candidates on the intended
  object and applies the upstream point-cloud collision filter.
  [GraspNet baseline](https://github.com/graspnet/graspnet-baseline)
- **AnyGrasp.** Use the licensed SDK environment with the current `gsnet` API.
  Run `grasp_backend.py anygrasp --checkpoint /absolute/checkpoint --max-gripper-width 0.085 --tcp-offset-m MEASURED_OFFSET`
  for an 85 mm tool. The SDK must be licensed for the machine running inference.
  [AnyGrasp SDK](https://github.com/graspnet/anygrasp_sdk)
- **CeDiRNet-3DoF.** Install the upstream inference environment with an RGB
  configuration and checkpoint. Use that environment's Python to run
  `grasp_backend.py cedirnet --repo /absolute/CeDiRNet-3DoF --config /absolute/ConvNext-L-RGB.json --checkpoint /absolute/ConvNext-L-RGB.pth --angle-offset-deg MEASURED_OFFSET`.
  Provide the camera-frame tabletop approach axis through `approach_camera`.
  The worker lifts cloth hypotheses with local depth and restricts them to the
  target mask. Verify the learned image orientation against the gripper before
  using it for motion.
  [CeDiRNet project and checkpoints](https://github.com/vicoslab/CeDiRNet-3DoF)

Use `cap.py --cloth-backend '<worker argv>'` to enable the cloth worker for
cloth and paper targets. The desktop UI reads the same command from
`CAP_CLOTH_BACKEND` in its environment. Set a measured orientation offset in
the worker's arguments before live use. A worker miss or failure falls back
to the regular grasp path.

Returned rotations use camera optical coordinates with right-handed
`+X` closing and `+Z` approaching the object. The 6-DoF backends require a measured offset along
the approach axis to express positions at the physical grasp reference.
GraspGenX has no per-candidate opening width, so check opening against the
scene before execution.
All proposals still need the robot's approach/retract collision checks and IK.
