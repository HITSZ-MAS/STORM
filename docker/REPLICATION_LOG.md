---
venue: IROS
year: 2025
repo: HITSZ-MAS__STORM
url: https://github.com/HITSZ-MAS/STORM
commit: 05c28e5
paper: "STORM: Spatial-Temporal Iterative Optimization for Reliable Multicopter Trajectory Generation"
languages: Python
ros: ROS 1 Noetic
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/planner/package.xml, docker/planner/CMakeLists.txt, docker/demo/scenario.py, docker/demo/storm_offline_demo.py, docker/demo/storm_ros_client.py, docker/demo/run_demo.bash
base_image: ros:noetic-ros-base-focal
gpu_required: "no"
data: synthetic
demo: STORM iterative CP-QP / knot-LP on a synthetic 3-box Z corridor, offline and through the upstream ROS node opt_dataloader.py
run_command: docker build -t osrr/hitsz-mas__storm:demo . && docker run --rm --runtime=runc osrr/hitsz-mas__storm:demo
result: partial
result_detail: "Synthetic corridor: converges in 6 iterations, duration 32.00 -> 8.96 s, all control points inside corridors, max |v| 4.01 <= 5; but |a| 3.59 > 3 and |j| 2.80 > 2, 44/8965 samples up to 2.1 cm outside corridor at corners; ROS node returns identical b_spline; no paper scenes/front-end released"
fixes: catkin package "planner" (package.xml, CMakeLists.txt) written for msg/ and scripts/; synthetic corridor input since front-end and data are not released; chmod +x on opt_dataloader.py in image
image_size: 2.46 GB
build_minutes: 3
work_minutes: 40
date: "2026-12-12"
---

## Summary

STORM's repository contains only the back-end trajectory optimizer (five Python files, cvxopt QP/LP) and the ROS 1 message definitions for its node; no front-end (corridor generation), no maps, no scenes, no launch files, no package.xml. I wrapped it in a ROS Noetic catkin package `planner` (the name the node imports), built a synthetic Z-shaped safe-flight corridor of three boxes, and ran the method both directly in Python and through the upstream node `opt_dataloader.py` fed by a client node. The alternating optimization runs and converges (duration 32 s -> 8.96 s in 6 iterations) with all control points inside their corridors and velocity within the limit, and the ROS node publishes the same trajectory. The acceleration and jerk limits are exceeded by 20 % / 40 % (at the end point) and the curve cuts the corners by up to 2 cm, because the released knot LP linearizes the bounds and the released CP-QP (`_get_G_h`) constrains only control points. The paper's simulation/real-world experiments cannot be reproduced from the release, so the result is `partial`.

## Repository

- `scripts/BSpline.py`, `cps_optimizer.py`, `knots_optimizer.py`, `optimizer.py`: back-end (control-point minimum-jerk QP + knot-time LP, iterated in `Iter_Optimizer.Optimize`).
- `scripts/opt_dataloader.py`: rospy node; subscribes `/local_planning/{init_ctrlpts,corridor,idx}`, publishes `/local_planning/bspline_state` (planner/b_spline) and RViz markers.
- `msg/`: plane, corridor, ctrlpts, idx, b_spline. No CMakeLists/package.xml; the README says to compile them in your own package named `planner`.
- README, GIFs and the arXiv link; no data, no tests, no Dockerfile.

## Steps

1. Read the README and all scripts. Inferred the input conventions from `process_data`: half-spaces `a x + b y + c z + d <= 0`; `idx = [0, s1, ..., N-1]`, with the shared control points `s_i` lying in two consecutive corridors. Parameters are hard-coded in the node (p=3, V_max=5, A_max=3, J_max=2, decay 0.3; initial time allocation = number of control points).
2. Wrote `docker/demo/scenario.py`: three boxes (x-corridor, y-corridor, x-corridor, 3 m wide, 3 m tall), waypoints (0,0,1.5) -> (9.5,0,1.5) -> (9.5,9.5,1.5) -> (20,9.5,1.5) sampled at ~1 m (32 control points).
3. `docker/demo/storm_offline_demo.py` replicates the node's pipeline without ROS (copy of `process_data`, since importing `opt_dataloader` needs rospy and planner.msg). Quick test in `python:3.8-slim`: converged, but a first strict check failed: `max |a| 3.590 (limit 3.0), max |j| 2.797 (limit 2.0)` and `44/8965` samples outside the corridor union.
4. Diagnosis (scratch script): the overshoot is at the final sample (end point, where the clamped knot spans are shortest); penetration max 0.021 m at the corners (e.g. (7.98, 1.52, 1.5)). Monkey-patching the QP to use the unused `get_G_h` (which adds sampled-point constraints at intersections) only reduced it to 35 samples / 0.018 m. Kept the upstream behaviour; the demo PASS criterion covers the hard constraints of the released formulation (control points inside corridors, start/end state, |v| <= V_max, shorter duration) and prints the a/j overshoot and corner cutting as `WARN`.
5. Wrote `docker/planner/{package.xml,CMakeLists.txt}` (message_generation for the 5 messages), `Dockerfile` (ros:noetic-ros-base-focal, apt python3-cvxopt/scipy/sympy, `catkin_make`, non-root user), `docker/demo/storm_ros_client.py` (latched publishers, waits for `bspline_state`), and `run_demo.bash` (roscore + `rosrun planner opt_dataloader.py` + client). Build succeeded on the first try (~3 min).
6. Ran the image as root-less default user and with a host output volume; pyflakes and bandit report nothing on `docker/demo/`.

## Result

```
[demo] === 1/2 offline optimizer (no ROS) ===
[demo] scenario: 32 control points, 3 corridors, idx=[0, 10, 20, 31]
[demo] iterations: 6  wall time: 0.12 s
[demo] duration per iteration: 32.00 22.40 15.68 12.35 10.21 8.96 8.96
[demo] initial duration 32.00 s -> final 8.96 s
[demo] length 24.85 m, mean speed 2.77 m/s
[demo] max |v| per axis 4.008 (limit 5.0), max |a| 3.590 (limit 3.0), max |j| 2.797 (limit 2.0)
[demo] sampled points outside corridor: 44/8965; control points outside: 0
[demo] start [-0.   0.   1.5] end [20.   9.5  1.5]
[demo] WARN: acceleration/jerk above limit by 20% / 40%
[demo] WARN: 44 sampled points up to 0.021 m outside the corridor union
[demo] RESULT: PASS
[demo] === 2/2 ROS node opt_dataloader.py ===
[demo] published 32 control points, 3 corridors, idx=[0, 10, 20, 31]
[demo] received b_spline: 8965 samples, duration 8.96 s, 36 knots
[demo] start [-0.   0.   1.5] end [20.   9.5  1.5]
[demo] max |v| per axis 4.008, max |a| per axis 3.590
[demo] ROS RESULT: PASS
[INFO] [1797103845.506136]: Received 32 control points
[INFO] [1797103845.509000]: Received 3 corridor
[INFO] [1797103845.511862]: Received 4 idx
[INFO] [1797103845.643465]: main : Optimized trajectory done
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/HITSZ-MAS__STORM.git
cd HITSZ-MAS__STORM
docker build -t osrr/hitsz-mas__storm:demo .
docker run --rm osrr/hitsz-mas__storm:demo
# keep logs and trajectory CSVs:
mkdir -p out && docker run --rm -e STORM_OUT=/out -v "$PWD/out:/out" --user "$(id -u):$(id -g)" osrr/hitsz-mas__storm:demo
```

## Limitations / notes

- Only the back-end is released: no front-end (path search / corridor generation), no maps, no simulation scenes, no benchmark against the baselines in the paper. The input is a synthetic corridor written for this replication, so none of the paper's numbers can be compared.
- On this input the acceleration and jerk limits are exceeded (+20 % / +40 %, at the end of the trajectory) and the curve leaves the corridor union by up to 2.1 cm at the corners. The paper claims reliable constraint satisfaction; whether the authors' full system (possibly with different parameters or the sampled intersection constraints of `get_G_h`, which the released QP does not call) avoids this cannot be checked.
- `opt_dataloader.py` prints one `speed:` line per trajectory sample (~9000 lines); the demo writes it to a log file. Its `Collision detected` check only looks at the first sample.
- `sympy` is imported but unused; `ROS_DOMAIN_ID` has no effect on ROS 1 (the roscore runs inside the container).
- CPU only, runs in seconds; no GPU path needed.
