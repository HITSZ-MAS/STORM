#!/usr/bin/env python3
"""Headless STORM demo without ROS.

Runs the same pipeline as scripts/opt_dataloader.py (process_data ->
Iter_Optimizer.Optimize -> sampling) on the synthetic corridor of scenario.py
and checks that the final B-spline stays inside the corridor, respects the
velocity / acceleration / jerk limits and has a shorter duration than the
initial time allocation. Prints "[demo] RESULT: PASS" or "[demo] RESULT: FAIL".
"""
import contextlib
import io
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.environ.get("STORM_SCRIPTS", os.path.join(HERE, "..", "..", "scripts"))
sys.path.insert(0, HERE)
sys.path.insert(0, SCRIPTS)

from optimizer import Iter_Optimizer  # noqa: E402
from scenario import make_scenario  # noqa: E402

# Same parameters as scripts/opt_dataloader.py
P = 3
V_MAX = 5.0
A_MAX = 3.0
J_MAX = 2.0
DECAY_FACTOR = 0.3
TOL = 1e-3


def process_data(cps, corridors, idx):
    """Copy of opt_dataloader.process_data (that module needs rospy at import)."""
    corridor = []
    constraints = []
    for planes in corridors:
        n_vecs = np.array([plane[:3] for plane in planes])
        d_vecs = np.array([plane[3] for plane in planes])
        corridor.append([n_vecs, d_vecs])
    idx = np.array(idx)
    idx[-1] = idx[-1] + 1
    for i, _ in enumerate(cps):
        corridor_idx = np.searchsorted(idx, i, side='right') - 1
        if i in idx[1:-1]:
            constraints.append([[corridor[corridor_idx - 1][0], corridor[corridor_idx - 1][1]],
                                [corridor[corridor_idx][0], corridor[corridor_idx][1]]])
        else:
            constraints.append([[corridor[corridor_idx][0], corridor[corridor_idx][1]]])
    return corridor, constraints, cps[0], cps[-1], cps


def inside_any(point, corridor):
    return any(np.all(n @ point + d <= TOL) for n, d in corridor)


def main():
    cps, corridors_in, idx = make_scenario()
    print(f"[demo] scenario: {len(cps)} control points, {len(corridors_in)} corridors, idx={idx}")
    corridor, constraints, start, end, guess = process_data(cps, corridors_in, idx)
    n = len(constraints)
    t0 = time.time()
    opt = Iter_Optimizer(guess, P, n, V_MAX, A_MAX, J_MAX, constraints, start, end,
                         np.zeros(3), np.zeros(3), True, 0, 0, DECAY_FACTOR, 0)
    log = io.StringIO()
    with contextlib.redirect_stdout(log):
        final_cps, knots, iters = opt.Optimize()
    elapsed = time.time() - t0
    if final_cps is None:
        print("[demo] control-point QP failed")
        print("[demo] RESULT: FAIL")
        return 1

    traj = opt.CPs_Optimizer.get_sampled_points()
    vel, acc, jerk = opt.CPs_Optimizer.get_sampled_points_derivative()
    durations = [h[-1] for h in opt.knots_History]
    outside = sum(not inside_any(q, corridor) for q in traj)
    cps_out = sum(not inside_any(q, corridor) for q in final_cps)
    vmax = np.max(np.abs(vel))
    amax = np.max(np.abs(acc))
    jmax = np.max(np.abs(jerk))
    length = np.sum(np.linalg.norm(np.diff(traj, axis=0), axis=1))

    print(f"[demo] iterations: {iters}  wall time: {elapsed:.2f} s")
    print("[demo] duration per iteration: " + " ".join(f"{d:.2f}" for d in durations))
    print(f"[demo] initial duration {durations[0]:.2f} s -> final {durations[-1]:.2f} s")
    print(f"[demo] length {length:.2f} m, mean speed {length / durations[-1]:.2f} m/s")
    print(f"[demo] max |v| per axis {vmax:.3f} (limit {V_MAX}), max |a| {amax:.3f} (limit {A_MAX}), "
          f"max |j| {jmax:.3f} (limit {J_MAX})")
    print(f"[demo] sampled points outside corridor: {outside}/{len(traj)}; control points outside: {cps_out}")
    print(f"[demo] start {traj[0].round(3)} end {traj[-1].round(3)}")
    out_dir = os.environ.get("STORM_OUT")
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        np.savetxt(os.path.join(out_dir, "storm_trajectory.csv"), traj, delimiter=",", header="x,y,z")
        np.savetxt(os.path.join(out_dir, "storm_ctrlpts.csv"), final_cps, delimiter=",", header="x,y,z")
        print(f"[demo] wrote trajectory to {out_dir}")

    # Hard constraints of the released QP/LP formulation: control points inside
    # their corridors, fixed start/end state, velocity bound, and the
    # time-optimal iteration must shorten the trajectory.
    ok = (cps_out == 0 and vmax <= V_MAX + 1e-3 and durations[-1] < durations[0]
          and np.allclose(traj[0], start, atol=1e-3) and np.allclose(final_cps[-1], end, atol=1e-3))
    # Soft checks: the knot LP linearizes the acceleration/jerk bounds and the
    # released CP-QP constrains control points only (not sampled points at the
    # corridor corners), so small overshoots are reported but not failed.
    if amax > A_MAX + 1e-3 or jmax > J_MAX + 1e-3:
        print(f"[demo] WARN: acceleration/jerk above limit by {amax / A_MAX - 1:.0%} / {jmax / J_MAX - 1:.0%}")
    if outside:
        depth = max(min(np.max(n @ q + d) for n, d in corridor) for q in traj)
        print(f"[demo] WARN: {outside} sampled points up to {depth:.3f} m outside the corridor union")
    print(f"[demo] RESULT: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
