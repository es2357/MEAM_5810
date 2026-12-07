# FPVDrone

MAE 5810 midterm: a keyboard-controlled quadrotor with an RGB camera and a
stationary marked target, used to validate camera projection and visibility.

## Setup

Use Python 3.10 and a graphical Linux session, such as WSLg. Run all commands
from the **repository root**:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r fpv_drone/requirements.txt
```

Activate `.venv` in each new terminal; this also makes `xacro` available.

## Run

```bash
python fpv_drone/FPVDroneDrake.py --obstacle off --frames 0
```

Meshcat opens in a browser. If needed, open the URL printed in the terminal.
Click the separate **Drone camera** window to use the controls:

- **W/S:** forward/back; **A/D:** left/right; **R/F:** up/down.
- **Q/E:** turn; **Space:** hold position; **Esc:** finish.

Yellow points are model predictions; white rings are RGB detections.
This command saves no data. `--frames 0` hides coordinate axes.

## Record a flight

```bash
python fpv_drone/FPVDroneDrake.py --record --obstacle off --frames 0 --output teleop/trial_01
```

Press **Esc** and wait for saving to finish. Choose a **new output directory** for
each flight. Omit `--output` to create a timestamped folder under `teleop/`.
Add `--duration 30` to stop after 30 simulation seconds, or `--video 0` to skip
video recording.

| Saved output | Contents |
| --- | --- |
| `model_data.npz` | Poses, pixels, visibility, calibration, and settings |
| `measurements.csv` | Per-marker measurements and errors for each frame |
| `summary.json` | Error statistics and visibility agreement |
| `fpv_camera.avi` | Annotated camera video |
| `images/` | Raw camera frames before overlays |
| `figures/` | Validation plots |

## Collect the experiments

Add these settings to the recording command and use a different output folder
for each manually flown trial:

| Experiment | Settings and motion |
| --- | --- |
| Distance | `--obstacle off`; approach/retreat with W/S and pause at several distances. |
| Yaw / FOV | `--obstacle off`; turn with Q/E until markers leave the image, then turn back. |
| Mounting tilt | `--obstacle off --start-position 1 0 0.7`; hover in separate flights with `--camera-tilt -10`, `0`, and `10`. |
| Occlusion | Replace `--obstacle off` with `--obstacle partial`; move sideways with A/D to block and reveal markers. |

The simplified distance and tilt comparisons require settled, aligned samples.
Check eligible-sample counts in `summary.json` if those plots have no data.

## Plot a recorded flight

Plots are generated automatically when recording. To regenerate them:

```bash
python fpv_drone/plot_flight_data.py teleop/trial_01
```

The input can also be a `model_data.npz` file. Use `--part pixels accuracy` to
select plots, or `--output PATH` to save analysis elsewhere. Existing midterm
recordings are in `teleop_exp/`, for example:

```bash
python fpv_drone/plot_flight_data.py teleop_exp/distance_01 --output analysis/distance_example
```

Use `--help` with either script for all options.
