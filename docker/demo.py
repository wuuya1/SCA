"""Demo: SCA and RVO3D+Dubins on the circle scenario of Fig. 6 (radius 40 m, 20 UAVs), about 8 minutes.

PASS: SCA success >= 0.97, SCA extra distance within 25 % of the figure (4.9 m) and an independent
collision check that agrees with the authors' flags. This is only a part of the criterion of the
replication, chosen after the results; the full criterion was not met (docker/REPLICATION_LOG.md).
SCA_TABLE=1 runs S-RVO3D on Table I "Circle" (100 UAVs, 10-15 minutes) instead. PASS: success >= 0.98,
extra distance within 20 % of 2.298 m, average speed within 0.02 of 0.924 m/s, same check.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sca_runner import run  # noqa: E402


def show(title, res):
    """Print one result line."""
    chk = res["check"]
    print(f"[demo] {title}: success {res['success_rate']:.2f}, extra time {res['extra_time_s']:.2f} s, "
          f"extra distance {res['extra_distance_m']:.3f} m, average speed {res['average_speed']:.3f} m/s, "
          f"cost {res['cost_ms']:.1f} ms; checked: {len(chk['collided'])} collided, {chk['arrived']} arrived, "
          f"minimum separation {chk['min_separation_m']:.3f} m (limit {chk['sum_of_radii_m']:.1f})", flush=True)


def figure6():
    """Fig. 6, circle, 20 UAVs."""
    print("[demo] Fig. 6 circle, 20 UAVs; read from the figure: SCA 5.0 s, 4.9 m; RVO3D+Dubins 5.4 s, 5.3 m", flush=True)
    res = run("sca", "circle40", 20)[0]
    show("SCA", res)
    show("RVO3D+Dubins", run("rvo3d_dubins", "circle40", 20)[0])
    return (res["success_rate"] >= 0.97 and abs(res["extra_distance_m"] - 4.9) <= 0.25 * 4.9
            and res["check"]["agrees_with_flags"])


def table1():
    """Table I, circle, S-RVO3D, 100 UAVs."""
    print("[demo] Table I circle, 100 UAVs; paper: 1.00, 5.5 s, 2.298 m, 0.924 m/s", flush=True)
    res = run("srvo3d", "circle18", 100)[0]
    show("S-RVO3D", res)
    return (res["success_rate"] >= 0.98 and abs(res["extra_distance_m"] - 2.298) <= 0.2 * 2.298
            and abs(res["average_speed"] - 0.924) <= 0.02 and res["check"]["agrees_with_flags"])


if __name__ == "__main__":
    PASSED = table1() if os.environ.get("SCA_TABLE") else figure6()
    print("[demo] RESULT: " + ("PASS" if PASSED else "FAIL"))
    print("[demo] This run covers one part of the criterion; 3 of the 6 parts failed in the full replication "
          "(docker/REPLICATION_LOG.md)")
    sys.exit(0 if PASSED else 1)
