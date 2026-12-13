"""Synthetic safe-flight-corridor scenario for the STORM back-end.

The released STORM code is only the back-end optimizer: it expects an initial
control-point path, a chain of convex corridors (half-spaces a*x+b*y+c*z+d <= 0)
and the indices where the path enters each corridor, which the authors' (not
released) front-end produces. This module builds the same three inputs for a
Z-shaped corridor of three axis-aligned boxes, in the exact format published on
/local_planning/init_ctrlpts, /local_planning/corridor and /local_planning/idx.
"""
import numpy as np

# Boxes: (xmin, xmax, ymin, ymax, zmin, zmax)
BOXES = [
    (-1.0, 11.0, -1.5, 1.5, 0.0, 3.0),
    (8.0, 11.0, -1.5, 11.0, 0.0, 3.0),
    (8.0, 21.0, 8.0, 11.0, 0.0, 3.0),
]
# Waypoints of the initial (front-end) path; the inner ones lie in the
# intersection of two consecutive boxes.
WAYPOINTS = [(0.0, 0.0, 1.5), (9.5, 0.0, 1.5), (9.5, 9.5, 1.5), (20.0, 9.5, 1.5)]
SPACING = 1.0  # metres between initial control points


def box_planes(box):
    """Six half-spaces [a, b, c, d] with a*x + b*y + c*z + d <= 0 inside."""
    xmin, xmax, ymin, ymax, zmin, zmax = box
    return [
        [1.0, 0.0, 0.0, -xmax], [-1.0, 0.0, 0.0, xmin],
        [0.0, 1.0, 0.0, -ymax], [0.0, -1.0, 0.0, ymin],
        [0.0, 0.0, 1.0, -zmax], [0.0, 0.0, -1.0, zmin],
    ]


def make_scenario():
    """Return (ctrlpts N*3, corridors [M][6][4], idx [M+1])."""
    pts = [np.array(WAYPOINTS[0])]
    idx = [0]
    for a, b in zip(WAYPOINTS[:-1], WAYPOINTS[1:]):
        a, b = np.array(a), np.array(b)
        k = max(2, int(np.ceil(np.linalg.norm(b - a) / SPACING)))
        for s in range(1, k + 1):
            pts.append(a + (b - a) * s / k)
        idx.append(len(pts) - 1)
    corridors = [box_planes(b) for b in BOXES]
    return np.array(pts), corridors, idx
