"""Computation time per UAV and step on Table I "Circle" (100 UAVs), first 30 steps, methods in turn, three rounds."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sca_runner import run  # noqa: E402

NAMES = ("rvo3d", "orca3d", "orca3d_lp", "srvo3d")
for turn in range(3):
    cost = {name: run(name, "circle18", 100, max_steps=30)[0]["cost_ms"] for name in NAMES}
    print(f"round {turn + 1}, load {os.getloadavg()[0]:.1f}: "
          + ", ".join(f"{n} {c:.2f} ms ({c / cost['srvo3d']:.2f})" for n, c in cost.items()), flush=True)
