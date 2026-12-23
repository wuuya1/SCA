"""Replay saved trajectories (sca_runner.py --out DIR) with the collision test in the order of MACAEnv._take_action.

The environment moves agent i and tests it at once, so i (new position) is compared with
agents j > i that have not moved yet in this step. This script repeats that test and
compares it with a test after all agents moved.
"""
import glob
import json
import os
import sys

import numpy as np


def flags(traj, stopped_at_goal, in_order):
    """Agents in contact (centre distance <= 1 m) while not at their goal."""
    hit = set()
    for old, new, goal in zip(traj[:-1], traj[1:], stopped_at_goal[:-1]):
        for i in range(traj.shape[1]):
            now = new.copy()
            if in_order:
                now[i + 1:] = old[i + 1:]
            gap = np.linalg.norm(now - new[i], axis=1)
            gap[i] = np.inf
            near = np.flatnonzero(np.round(gap, 5) <= 1.0)
            if near.size:
                hit |= {k for k in [i, *near.tolist()] if not goal[k]}
    return hit


def main():
    """Print one line per saved run without obstacles."""
    for path in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
        with open(path, encoding="utf-8") as handle:
            res = json.load(handle)
        if res["obstacles"] or res["scenario"] == "patrol":
            continue
        with np.load(path[:-5] + ".npz") as data:
            traj = data["traj"]
        # an agent is at its goal from the step in which it stops for good, unless it collided
        moving = np.linalg.norm(np.diff(traj, axis=0), axis=2) > 0
        last = np.array([np.flatnonzero(m).max(initial=-1) + 1 for m in moving.T])
        final = np.array([k not in res["collided"] for k in range(traj.shape[1])])
        at_goal = (np.arange(len(traj))[:, None] >= last[None]) & final[None]
        a, b = flags(traj, at_goal, True), flags(traj, at_goal, False)
        print(f"{os.path.basename(path)[:-5]}: authors' flags {len(res['collided'])}, same order {len(a)} "
              f"(identical: {a == set(res['collided'])}), after the step {len(b)}", flush=True)


if __name__ == "__main__":
    main()
