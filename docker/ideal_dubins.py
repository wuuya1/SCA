"""Ideal (collision-free) 3D Dubins length for the paper's four simulations, minus the straight distance."""
import contextlib
import io
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sca_runner import scenario  # noqa: E402
from mamp.policies.sca.dubinsmaneuver3d import dubinsmaneuver3d  # noqa: E402


def length(start, goal):
    """Length of the authors' 3D Dubins path (turning radius 1.5 m, pitch limits +-45 deg)."""
    return dubinsmaneuver3d(np.array(start, float), np.array(goal, float), 1.5, [-np.pi / 4, np.pi / 4]).length


for name, num, paper in (("patrol", 14, 8.8), ("takeoff", 16, 5.6), ("search", 16, 4.4)):
    with contextlib.redirect_stdout(io.StringIO()):
        pos, goal, _, back = scenario(name, num)
        one = [length(p, g) for p, g in zip(pos, goal)]
        two = [length(g, p) for p, g in zip(pos, goal)] if back else [0.0] * num
    straight = np.linalg.norm(np.array(pos)[:, :3] - np.array(goal)[:, :3], axis=1)
    print(f"{name}: straight {straight.mean():.3f} m, Dubins {np.mean(one):.3f} m, back {np.mean(two):.3f} m, "
          f"one-way extra {np.mean(one) - straight.mean():.2f} m, "
          f"total extra {np.mean(one) + np.mean(two) - (2 if back else 1) * straight.mean():.2f} m (paper ideal {paper})")
