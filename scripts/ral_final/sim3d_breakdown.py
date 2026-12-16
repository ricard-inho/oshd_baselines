"""Task 1.1: sim_3d (orbital) results by target kind and illumination background.

Reads the committed per_sample_*.parquet (written by `oshd-bench sim-eval`) and aggregates them
with `oshd_bench.sim.summary`. The background (Earth in view or black sky) comes from the
benchmark_v3 sim_manifest.json `scenario` string, `orbital/<target>/<earth|black>`.

    uv run --project bench python scripts/ral_final/sim3d_breakdown.py <sim_manifest_v3.json> <out.md>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from oshd_bench.sim import summary

sm = json.loads(Path(sys.argv[1]).read_text())["trajectories"]
out = Path(sys.argv[2])
B = Path("baselines")
RUNS = {
    "FoundationPose RGB-D single-frame, approach (ORACLE_MASK)":
        B / "foundationpose/results/sim_3d_approach_test_v3/per_sample_ORACLE_MASK.parquet",
    "FoundationPose RGB-D tracking, orbit (TRACK_ORACLE_INIT)":
        B / "foundationpose/results/sim_3d_orbit_test_v3/per_sample_TRACK_ORACLE_INIT.parquet",
    "LiDAR ICP, approach (ORACLE_SEG)":
        B / "lidar_registration/results/sim_3d_approach_test_v3_lidar/per_sample_ORACLE_SEG.parquet",
}


def load(p):
    d = pd.read_parquet(p)
    d["T_pred"] = np.where(d["e_t"].notna(), 1.0, np.nan)  # summary() only tests notna
    d["background"] = d["trajectory"].map(lambda t: sm[t]["scenario"].rsplit("/", 1)[-1])
    return d


def row(k, s):
    return (f"| {k} | {s['n_samples']} | {s['n_trajectories']} | {s['coverage']:.3f} | {s['e_t_cm_mean']:.2f} | "
            f"{s['e_t_cm_median']:.2f} | {s['e_q_sym_deg_mean']:.1f} | {s['e_q_sym_deg_median']:.1f} | "
            f"{s['speed_sym_mean']:.3f} | {s['adds_0.1d']:.3f} | {s['within_5cm_5deg_sym']:.3f} |")


H = ("| group | samples | traj. | coverage | e_t mean (cm) | e_t med (cm) | e_q mean (°) | e_q med (°) | S | ADD-S<0.1d | 5cm/5° |\n"
     "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
L = ["# Task 1.1: sim_3d orbital benchmark by target kind and illumination", "",
     "benchmark_v3 sim_3d test split. Means over predicted samples; e_q / S / 5cm/5° use the "
     "symmetry-aware (`_sym`) columns; ADD-S<0.1d and 5cm/5° are fractions of all samples (a missing "
     "prediction counts as a failure). Background = Earth in the field of view (`earth`) or black sky "
     "(`black`), from the sim_manifest `scenario`. Aggregated with `oshd_bench.sim.summary`.", ""]
dd = {k: load(p) for k, p in RUNS.items() if p.exists()}
L += ["## S (SPEED, sym) by target kind × background", ""]
kinds = sorted(set().union(*[set(d["kind"]) for d in dd.values()]))
cols = [f"{k} / {b}" for k in kinds for b in ("black", "earth")]
L.append("| method | all | black | earth | " + " | ".join(cols) + " |")
L.append("|---|" + "---:|" * (3 + len(cols)))
for m, d in dd.items():
    vals = [f"{summary(d)['speed_sym_mean']:.3f}"]
    for sel in [d["background"] == "black", d["background"] == "earth"] + \
               [(d["kind"] == k) & (d["background"] == b) for k in kinds for b in ("black", "earth")]:
        g = d[sel]
        vals.append(f"{summary(g)['speed_sym_mean']:.3f}" if len(g) and g["e_t"].notna().any() else "–")
    L.append(f"| {m} | " + " | ".join(vals) + " |")
L.append("")
for m, d in dd.items():
    L += [f"## {m}", "", f"`{RUNS[m]}`", "", H, row("all", summary(d))]
    for col, lab in (("background", "bg"), ("kind", "kind"), ("range_bin", "range")):
        for k, g in d.groupby(col, observed=True, sort=True):
            L.append(row(f"{lab}={k}", summary(g)))
    for (k, b), g in d.groupby(["kind", "background"], sort=True):
        L.append(row(f"{k} / {b}", summary(g)))
    L.append("")
out.write_text("\n".join(L))
print("\n".join(L))
