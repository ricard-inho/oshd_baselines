"""Task 0.2: real test errors grouped by lighting setting, trajectory, target angular rate and range.

Reads the committed per_sample_*.parquet (written by `oshd-bench sim-eval`) and aggregates them
with `oshd_bench.sim.summary`, so the numbers are the evaluator's. Lighting comes from the v3
manifest.json (`light`), since the `illumination` column of the real lists is a placeholder.

    uv run --project bench python scripts/ral_final/real_breakdown.py <manifest_v3.json> <out.md>
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from oshd_bench.sim import summary

light = json.loads(Path(sys.argv[1]).read_text())["light"]
out = Path(sys.argv[2])
B = Path("baselines")
RUNS = {
    "SPNv2 RGB real→real (REAL)": B / "spnv2/results/real_realsense_color_test_v3/per_sample_REAL.parquet",
    "SPNv2 RGB twin→real (TWIN)": B / "spnv2/results/real_realsense_color_test_v3/per_sample_TWIN.parquet",
    "SPNv2 RGB twin-rand→real (TWIN_RAND)": B / "spnv2/results/real_realsense_color_test_v3/per_sample_TWIN_RAND.parquet",
    "SPNv2 RGB twin-cal→real (TWIN_CAL)": B / "spnv2/results/real_realsense_color_test_v3/per_sample_TWIN_CAL.parquet",
    "SPNv2 Ev real→real (REAL_EVENTS)": B / "spnv2/results/real_events_test_v3/per_sample_REAL_EVENTS.parquet",
    "SPNv2 Ev twin→real (TWIN_EVENTS)": B / "spnv2/results/real_events_test_v3/per_sample_TWIN_EVENTS.parquet",
    "SPNv2 Ev twin-rand→real (TWIN_EVENTS_RAND)": B / "spnv2/results/real_events_test_v3/per_sample_TWIN_EVENTS_RAND.parquet",
    "FoundationPose RGB-D (ORACLE_FULLCAD)": B / "foundationpose/results/real_realsense_color_test_v3/per_sample_ORACLE_FULLCAD.parquet",
}
RANGE = [0, 0.5, 1.0, 2.0, np.inf]
RANGE_L = ["<0.5 m", "0.5–1.0 m", "1.0–2.0 m", ">2.0 m"]
ANG = [0, 3, 10, 30, 100, np.inf]
ANG_L = ["<3 °/s", "3–10 °/s", "10–30 °/s", "30–100 °/s", ">100 °/s"]


def load(p):
    d = pd.read_parquet(p)
    d["T_pred"] = np.where(d["e_t"].notna(), 1.0, np.nan)  # summary() only tests notna
    d["ct_k"] = d["trajectory"].map(lambda t: light.get(t, {}).get("color_temperature_k"))
    d["int_pct"] = d["trajectory"].map(lambda t: light.get(t, {}).get("intensity"))
    d["light"] = d.apply(lambda r: f"{r.ct_k} K / {r.int_pct:g} %", axis=1)
    d["range_grp"] = pd.cut(d["range_m"], RANGE, right=False, labels=RANGE_L)
    d["ang_grp"] = pd.cut(d["ang_rate_dps"], ANG, right=False, labels=ANG_L).astype(object).fillna("n/a (no rate)")
    return d


def row(k, s):
    return (f"| {k} | {s['n_samples']} | {s['coverage']:.3f} | {s['e_t_cm_mean']:.2f} | {s['e_t_cm_median']:.2f} | "
            f"{s['e_q_sym_deg_mean']:.1f} | {s['e_q_sym_deg_median']:.1f} | {s['speed_sym_mean']:.3f} | "
            f"{s['within_5cm_5deg_sym']:.3f} |")


H = ("| group | samples | coverage | e_t mean (cm) | e_t med (cm) | e_q mean (°) | e_q med (°) | S | 5cm/5° |\n"
     "|---|---:|---:|---:|---:|---:|---:|---:|---:|")
L = ["# Task 0.2: real test breakdown by lighting, angular rate and range", "",
     "Means over predicted samples; e_q / S / 5cm/5° use the symmetry-aware (`_sym`) columns "
     "(both mockups have no measured symmetries, so they equal the strict ones). Aggregated with "
     "`oshd_bench.sim.summary` from the committed `per_sample_*.parquet`. Lighting = "
     "`manifest.json` `light` of benchmark_v3 (colour temperature, lamp intensity). "
     "Angular rate = `ang_rate_dps` of the GT list (target relative angular rate; NaN on the first frame).", ""]

# compact cross-method tables first
dd = {k: load(p) for k, p in RUNS.items() if p.exists()}
for col, title, order in (("light", "lighting setting", None), ("range_grp", "range", RANGE_L), ("ang_grp", "angular rate", ANG_L + ["n/a (no rate)"])):
    L += [f"## S (SPEED, sym) by {title}, all methods", ""]
    keys = order or sorted(set().union(*[set(d[col].astype(str)) for d in dd.values()]),
                           key=lambda s: (int(s.split()[0]), float(s.split()[3])))
    L.append("| method | " + " | ".join(keys) + " |")
    L.append("|---|" + "---:|" * len(keys))
    for m, d in dd.items():
        vals = []
        for k in keys:
            g = d[d[col].astype(str) == k]
            vals.append(f"{summary(g)['speed_sym_mean']:.3f}" if len(g) and g['e_t'].notna().any() else "–")
        L.append(f"| {m} | " + " | ".join(vals) + " |")
    L.append("")
    L.append("e_t mean [cm] / e_q mean [°]:\n")
    L.append("| method | " + " | ".join(keys) + " |")
    L.append("|---|" + "---:|" * len(keys))
    for m, d in dd.items():
        vals = []
        for k in keys:
            g = d[d[col].astype(str) == k]
            if len(g) and g['e_t'].notna().any():
                s = summary(g); vals.append(f"{s['e_t_cm_mean']:.1f} / {s['e_q_sym_deg_mean']:.1f}")
            else:
                vals.append("–")
        L.append(f"| {m} | " + " | ".join(vals) + " |")
    L.append("")

# sample counts per group
d0 = next(iter(dd.values()))
L += ["## Lighting settings of the real RGB test split", "",
      "| trajectory | mockup | colour temp. [K] | intensity [%] | samples |", "|---|---|---:|---:|---:|"]
for t, g in d0.groupby("trajectory"):
    L.append(f"| {t} | {g.kind.iloc[0]} | {g.ct_k.iloc[0]} | {g.int_pct.iloc[0]} | {len(g)} |")
L.append("")

# full per-method tables
for m, d in dd.items():
    L += [f"## {m}", "", f"`{RUNS[m]}`", "", H, row("all", summary(d))]
    for col, lab in (("light", "light"), ("trajectory", "traj"), ("range_grp", "range"), ("ang_grp", "ang_rate")):
        for k, g in d.groupby(col, observed=True, sort=True):
            if len(g):
                L.append(row(f"{lab}={k}", summary(g)))
    L.append("")
out.write_text("\n".join(L))
print("\n".join(L[:80]))
