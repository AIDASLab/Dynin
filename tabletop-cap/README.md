# Tabletop CaP

A desktop process acquires station observations, picks one target, and transfers
it to the tray. The policy uses local vision and robot telemetry. It starts
from a configured, calibrated station and leaves an image and observation
archive for each run.

On the robot desktop, open **Robot Pick & Place** and press **Start CaP**.
The scan uses the fixed overhead camera while the arm stays stationary. Astra
gets one masked tabletop image and proposes Korean names and image boxes while
Grounding DINO prepares the initial rows. Astra names update the same rows
as they arrive. New rows need an independently grounded box. The local box,
wrist depth, and controller checks determine where the robot can move.
If the scene request fails, the existing local discovery and crop naming path
can still populate the list. Use **Rescan** after changing the tabletop.

Choose an object to run wrist inspection, generate grasps and transfer it to
the tray. The grasp and transfer path runs on the station and lab GPU worker.
A shallow object is checked against its visible contour and measured relief.
A physically flat object can still require an exposed edge or a commissioned
contact maneuver to be graspable.

Run from the robot desktop with the camera monitor service active. Each run
writes to a new directory. Use the desktop's existing isolated Python for the
local detector, and keep Hugging Face offline during operation.

## Update an existing station

Keep the station's existing `station.json`, camera monitor, model environments
and `~/.config/tabletop-cap/openai-api-key` on the robot desktop. The key file
uses mode `0600`. The GitHub checkout contains the pipeline source.
After fetching the desired Git revision, end the active CaP session from the
desktop UI while the arm is idle. Back up the current Python files and copy the
updated Python files into the deployed directory. For example, run from
`tabletop-cap` in the checkout.

```bash
station_dir="$HOME/tabletop-cap"
backup=$(mktemp -d "$HOME/tabletop-cap-backup.XXXXXX")
cp "$station_dir"/*.py "$backup/"
cp ./*.py "$station_dir/"
"$HOME/tabletop-cap-models/.venv/bin/python" -m py_compile "$station_dir"/*.py
systemctl --user restart robot-pick-place
```

Check that the initial list appears without arm motion and that the Korean
names update without moving the toggles to other objects. For a transfer
smoke test, use an isolated rigid object first, followed by a raised fabric
fold and a thin object with a clearly visible grip edge. Confirm the lift and
tray placement in the run log. The checked-in code does not include live
calibration, camera images, or credentials.

## Local commands

```bash
cd ~/tabletop-cap
export PYTHONPATH="$HOME/camera-monitor/depth-libs"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python3 cap.py --preview --output "runs/preview-$(date +%s)"
python3 cap.py --survey --output "runs/survey-$(date +%s)"
python3 cap.py --execute --output "runs/pick-$(date +%s)"
python3 cap.py --execute --count 2 --output "runs/batch-$(date +%s)"
~/tabletop-cap-models/.venv/bin/python cap.py \
  "pick up the banana" --execute --output "runs/named-$(date +%s)"
```

The empty-table workflow records observations at the configured scan poses.
Clear the pick area before enrollment, then place the new item in that area.
Keep the station layout and tray in their calibrated locations.

```bash
python3 cap.py --record-empty --output empty-table
python3 cap.py --execute --empty-table empty-table --output "runs/new-$(date +%s)"
```

An archived observation can be replayed without a robot connection. Keep its
JPEG and NPZ beside one another.

```bash
python3 cap.py --replay runs/example/scan-1.npz --output "runs/replay-$(date +%s)"
```

The survey merges observations from three wrist views and reports detections
with and without feasible grasp candidates.

A run succeeds only after the gripper reports a hold during transport and the
tray observation shows a new raised object near the release point. An unknown
motion outcome, unexpected arm state, apparently displaced tray, or ambiguous
description stops the run. The operator should supervise all robot motion at
the station. Keep the workspace clear and use the installed safety controls.

The station file applies to the D405 mounting, active TCP, physical table,
tray position, and workspace used during this development session. Revalidate
those measurements before using a changed station. The default motion uses
vertical approaches and fixed-height transfers. See [MODELS.md](MODELS.md)
for optional learned proposal workers and their dependencies.
