"""Run one scenario of the paper with one method of this repository, headless.

The scenario functions, agents, environment and policies are the authors' code;
this file only selects them, repeats the metric formulas of run_example/*.py and
adds an independent check of the recorded trajectories.
"""
import argparse
import contextlib
import gzip
import importlib
import json
import os
import random
import sys
import time

import numpy as np

ROOT = os.environ.get("SCA_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT, os.path.join(ROOT, "run_example")]

from mamp.agents.agent import Agent  # noqa: E402
from mamp.agents.obstacle import Obstacle  # noqa: E402
from mamp.configs.config import DT  # noqa: E402
from mamp.envs.mampenv import MACAEnv  # noqa: E402
from mamp.read_map import read_obstacle  # noqa: E402

METHODS = {
    "rvo3d": ("mamp.policies.rvo3dPolicy", "RVO3DPolicy"),
    "orca3d": ("mamp.policies.orca3dPolicy", "ORCA3DPolicy"),
    "orca3d_lp": ("mamp.policies.orca3dPolicyOfficial", "ORCA3DPolicy"),
    "srvo3d": ("mamp.policies.srvo3dPolicy", "SRVO3DPolicy"),
    "sca": ("mamp.policies.sca.scaPolicy", "SCAPolicy"),
    "rvo3d_dubins": ("mamp.policies.sca.rvo3dDubinsPolicy", "RVO3dDubinsPolicy"),
}
SCENARIOS = ("circle18", "ball25", "random30", "circle40", "random80", "circle10",
             "patrol", "takeoff", "takeoff_obs", "search", "search_inward")


def random80(num):
    """Random poses in the 80 x 80 x 10 m space of Fig. 6 (no function for it in the repository)."""
    def pose():
        return np.array([random.uniform(-40, 40), random.uniform(-40, 40), 30 + random.uniform(-5, 5),
                         random.uniform(0.0, 2 * np.pi), 0.0, 0.0])
    return [pose() for _ in range(num)], [pose() for _ in range(num)]


def scenario(name, num):
    """Return start poses, goal poses, obstacles and the return-to-start flag."""
    sca = importlib.import_module("run_sca")
    table = importlib.import_module("run_srvo")
    obstacles = []
    if name == "circle18":
        pos, goal, _ = table.set_circle_pos(num)
    elif name == "ball25":
        pos, goal, _ = table.set_sphere(num)
    elif name == "random30":
        pos, goal, _ = table.set_random_pos(num)
    elif name == "random80":
        pos, goal = random80(num)
    elif name in ("circle40", "circle10", "patrol"):
        pos, goal = sca.set_circle_pos((0, 0), 40.0 if name == "circle40" else 10.0, num)
    elif name in ("takeoff", "takeoff_obs"):
        pos, goal = sca.set_takeoff_landing_pos(num)
        if name == "takeoff_obs":
            for j in range(8):
                centre = [round(4 * np.cos(j * np.pi / 4), 2), round(4 * np.sin(j * np.pi / 4), 2), 5.0]
                obstacles.append(Obstacle(pos=centre, shape_dict={"shape": "sphere", "feature": 1.0}, id=j))
    else:
        pos, goal = sca.spawn_n_drones((35, 30), 10.0, num, "exp3")
        if name == "search_inward":  # headings towards the centre, as in the circle scenario
            pos, goal = sca.set_circle_pos((35, 30), 10.0, num)
            for pose in pos:  # the goals are the same lists
                pose[2] = 2.0
        obstacles = read_obstacle((35, 30), "exp3", os.path.join(ROOT, "visualization/map/map.binvox"))
    return pos, goal, obstacles, name == "patrol"


def summarise(agents, steps):
    """The formulas of run_example/*.py, over the successful agents."""
    good = [a for a in agents if not a.is_collision and not a.is_out_of_max_time]
    count = max(len(good), 1)
    dist = sum(a.total_dist for a in good)
    nstep = max(sum(a.step_num for a in good), 1)
    return {
        "agents": len(agents), "steps": steps,
        "collided": [a.id for a in agents if a.is_collision],
        "out_of_range": [a.id for a in agents if a.is_out_of_max_time],
        "success_rate": len(good) / len(agents),
        "extra_time_s": (nstep - sum(a.desire_steps for a in good)) * DT / count,
        "extra_distance_m": (dist - sum(a.straight_path_length for a in good)) / count,
        "average_speed": dist / nstep / DT,
        "cost_ms": 1000 * sum(a.total_time for a in good) / nstep,
    }


def verify(traj, start, agents, obstacles):
    """Independent check from positions only: separations, arrivals, turn per step, flight-path angle."""
    full = np.concatenate([start[None], traj])
    hit, least, least_ob = set(), np.inf, np.inf
    radius = agents[0].radius
    active = np.concatenate([np.linalg.norm(np.diff(full, axis=0), axis=2) > 0,
                             np.zeros((1, len(agents)), bool)])
    for k in range(1, len(full)):
        gap = np.linalg.norm(full[k][:, None] - full[k][None], axis=2)
        np.fill_diagonal(gap, np.inf)
        least = min(least, gap.min())
        # an agent which already stopped at its goal is an obstacle and is not flagged itself
        hit |= set(np.flatnonzero((gap.min(axis=1) <= 2 * radius) & active[k - 1]).tolist())
        if obstacles:
            centres = np.array([o.pos_global_frame for o in obstacles])
            rad = np.array([o.radius for o in obstacles])
            clear = np.linalg.norm(full[k][:, None] - centres[None], axis=2) - rad - radius
            least_ob = min(least_ob, clear.min())
            hit |= set(np.flatnonzero((clear.min(axis=1) <= 0) & active[k - 1]).tolist())
    goals = np.array([a.goal_global_frame for a in agents])
    arrived = np.linalg.norm(full[-1] - goals, axis=1) <= 0.5 + 1e-5
    turn, yaw, pitch_rate, pitch, curv = [], [], [], [], []
    for i in range(len(agents)):
        seg = np.diff(full[:, i], axis=0)
        size = np.linalg.norm(seg, axis=1)
        seg, size = seg[size > 1e-9], size[size > 1e-9]
        if len(seg) < 3:
            continue
        unit = seg / size[:, None]
        ang = np.arccos(np.clip((unit[1:] * unit[:-1]).sum(1), -1, 1))
        turn.append(ang)
        curv.append(ang / (0.5 * (size[1:] + size[:-1])))
        head = np.arctan2(seg[:, 1], seg[:, 0])
        gam = np.arcsin(np.clip(unit[:, 2], -1, 1))
        yaw.append(np.abs((np.diff(head) + np.pi) % (2 * np.pi) - np.pi))
        pitch_rate.append(np.abs(np.diff(gam)))
        pitch.append(np.abs(gam))
    turn, yaw, pitch_rate, pitch, curv = map(np.concatenate, (turn, yaw, pitch_rate, pitch, curv))
    speed = np.linalg.norm(np.diff(full, axis=0), axis=2) / DT
    gap0 = np.linalg.norm(start[:, None] - start[None], axis=2)
    np.fill_diagonal(gap0, np.inf)
    gapg = np.linalg.norm(goals[:, None] - goals[None], axis=2)
    np.fill_diagonal(gapg, np.inf)
    return {
        "collided": sorted(hit), "arrived": int(arrived.sum()),
        "min_separation_m": float(least), "sum_of_radii_m": 2 * radius,
        "min_obstacle_clearance_m": None if np.isinf(least_ob) else float(least_ob),
        "start_overlap": np.flatnonzero(gap0.min(1) <= 2 * radius).tolist(),
        "goal_overlap": np.flatnonzero(gapg.min(1) <= 2 * radius).tolist(),
        "max_speed": float(speed.max()),
        "max_turn_per_step_rad": float(turn.max()), "max_yaw_per_step_rad": float(yaw.max()),
        "max_pitch_change_per_step_rad": float(pitch_rate.max()),
        "max_flight_path_angle_deg": float(np.degrees(pitch.max())),
        "share_steps_flight_path_over_45deg": float((pitch > np.pi / 4 + 1e-3).mean()),
        "share_steps_radius_below_1p5m": float((curv > 1 / 1.5 * 1.05).mean()),
    }


def run(method, name, num, seed=0, max_steps=100000, log=None, neighbours=None):
    """Simulate and return (metrics, trajectories)."""
    random.seed(seed)
    module, cls = METHODS[method]
    policy = getattr(importlib.import_module(module), cls)
    sink = gzip.open(log, "wt", encoding="utf-8") if log else open(os.devnull, "w", encoding="utf-8")
    begin = time.time()
    with sink, contextlib.redirect_stdout(sink):
        pos, goal, obstacles, back = scenario(name, num)
        agents = [Agent(start_pos=p, goal_pos=g, vel=[0.0, 0.0, 0.0], radius=0.5, pref_speed=1.0,
                        policy=policy, id=i, dt=DT) for i, (p, g) in enumerate(zip(pos, goal))]
        for agent in agents:
            agent.is_back2start = back
            agent.maxNeighbors = neighbours or agent.maxNeighbors
        env = MACAEnv()
        env.set_agents(agents, obstacles=obstacles)
        step = 0
        while step < max_steps and not env.step({}):
            step += 1
    traj = np.stack([a.history_info[["pos_x", "pos_y", "pos_z"]].to_numpy(float) for a in agents], axis=1)
    start = np.array([a.initial_pos[:3] for a in agents])
    result = {"method": method, "scenario": name, "seed": seed, "finished": step < max_steps,
              "wall_s": time.time() - begin, "load": os.getloadavg()[0], "obstacles": len(obstacles)}
    result.update(summarise(agents, step))
    result["neighbour_limit"] = agents[0].maxNeighbors
    if back:  # the formulas count the straight way once; count the way back too
        for agent in agents:
            agent.straight_path_length *= 2
            agent.desire_steps *= 2
        both = summarise(agents, step)
        result["return_extra_time_s"] = both["extra_time_s"]
        result["return_extra_distance_m"] = both["extra_distance_m"]
    result["check"] = verify(traj, start, agents, obstacles)
    result["check"]["agrees_with_flags"] = result["check"]["collided"] == result["collided"]
    return result, np.concatenate([start[None], traj])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("scenario", choices=SCENARIOS)
    parser.add_argument("num", type=int)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=100000)
    parser.add_argument("--neighbours", type=int, help="neighbour limit (code 16, paper 15)")
    parser.add_argument("--out", default=os.environ.get("SCA_OUT", ""))
    args = parser.parse_args()
    tag = f"{args.method}_{args.scenario}_{args.num}_s{args.seed}" + (f"_nb{args.neighbours}" if args.neighbours else "")
    log = os.path.join(args.out, tag + ".log.gz") if args.out else None
    result, traj = run(args.method, args.scenario, args.num, args.seed, args.max_steps, log, args.neighbours)
    if args.out:
        np.savez_compressed(os.path.join(args.out, tag + ".npz"), traj=traj)
        with open(os.path.join(args.out, tag + ".json"), "w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=1)
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
