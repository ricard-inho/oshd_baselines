"""Task 0.1: global dataset statistics of benchmark_v3 (real + sim) from the Hub manifests
and the Parquet metadata of the local cache.

    uv run --project ../osh-dataset python scripts/ral_final/dataset_stats.py <manifest_dir> <out.md>
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from oshd import OshDataset
from oshd.splits import load_benchmark

man_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
m = json.loads((man_dir / "manifest_v3.json").read_text())
sm = json.loads((man_dir / "sim_manifest_v3.json").read_text())["trajectories"]
b = load_benchmark("v3")
split_of = {t: "train" for t in b["train"]} | {t: "test" for t in b["test"]}
real = sorted(t for t in split_of if t in m["trajectories"])
ds = OshDataset()

rows = []
for t in real:
    tr = ds[t]
    c = m["trajectories"][t]
    spans = {}
    for mod in ("mocap", "realsense_color", "realsense_depth", "events", "lidar"):
        try:
            spans[mod] = tr.time_range(mod)
        except Exception:
            pass
    # recording duration: the span covered by the sensors (mocap is recorded throughout)
    lo = min(s[0] for s in spans.values()); hi = max(s[1] for s in spans.values())
    dur_mocap = (spans["mocap"][1] - spans["mocap"][0]) / 1e9 if "mocap" in spans else float("nan")
    light = m["light"].get(t, {})
    rows.append(dict(traj=t, split=split_of[t], mockup=m["mockups"].get(t, "cubesat"),
                     ct=light.get("color_temperature_k"), inten=light.get("intensity"),
                     dur=(hi - lo) / 1e9, dur_mocap=dur_mocap,
                     rgb=c.get("realsense_color", 0), depth=c.get("realsense_depth", 0),
                     firefly=c.get("firefly", 0), events=c.get("events", 0), lidar=c.get("lidar", 0),
                     imu=c.get("imu", 0), local_mods=",".join(sorted(spans))))

L = []
P = L.append
P("# Task 0.1: dataset statistics (benchmark_v3, Hub c8e5ca0)\n")
P(f"Real trajectories in benchmark_v3: {len(real)}\n")
P("Duration = span of all locally available sensor streams (mocap, RealSense colour/depth, EVK4, LiDAR) "
  "of each recording; `mocap` column = mocap span only. Counts are from `manifest.json`.\n")


def block(name, sel):
    n = len(sel)
    d = sum(r["dur"] for r in sel); dm = sum(r["dur_mocap"] for r in sel if r["dur_mocap"] == r["dur_mocap"])
    return (f"| {name} | {n} | {d/60:.1f} min ({d:.0f} s) | {dm/60:.1f} min | {sum(r['rgb'] for r in sel):,} | "
            f"{sum(r['depth'] for r in sel):,} | {sum(r['firefly'] for r in sel):,} | {sum(r['events'] for r in sel):,} | "
            f"{sum(r['lidar'] for r in sel):,} |")


P("| group | traj. | duration | mocap span | RealSense RGB | RealSense depth | Blackfly/Firefly | EVK4 events | LiDAR scans |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
num = lambda r: int(r["traj"].split("_")[1])
P(block("all real (v3)", rows))
P(block("007–009 (cubesat)", [r for r in rows if num(r) <= 9]))
P(block("010–039 (antena)", [r for r in rows if 10 <= num(r) <= 39]))
P(block("040–098 (antena_1_solar)", [r for r in rows if num(r) >= 40]))
for s in ("train", "test"):
    P(block(f"split {s}", [r for r in rows if r["split"] == s]))
P("")

P("## Real lighting settings\n")
P("| target | colour temp. [K] | intensity [%] | split | traj. | duration [s] | trajectories |")
P("|---|---:|---:|---|---:|---:|---|")
g = defaultdict(list)
for r in rows:
    g[(r["mockup"], r["ct"], r["inten"], r["split"])].append(r)
for k in sorted(g, key=lambda k: (k[0], k[1] or 0, k[2] or 0, k[3])):
    sel = g[k]
    P(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(sel)} | {sum(r['dur'] for r in sel):.0f} | "
      f"{', '.join(r['traj'].split('_')[1] for r in sel)} |")
P("")
P("Distinct lighting settings (colour temp., intensity) per mockup:\n")
gs = defaultdict(set)
for r in rows:
    gs[r["mockup"]].add((r["ct"], r["inten"]))
for k, v in sorted(gs.items()):
    P(f"- {k}: {len(v)} settings: {sorted(v, key=lambda x: (x[0] or 0, x[1] or 0))}")
P("")

P("## Simulated trajectories (sim_manifest.json, benchmark_v3)\n")
sim = [t for t in split_of if t in sm]
P(f"Simulated trajectories in benchmark_v3: {len(sim)}\n")
P("| group | traj. | duration [h] | rgb frames | depth | semantic | events | LiDAR scans | IMU | mocap | policy steps |")
P("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
def sblock(name, sel):
    tot = defaultdict(int)
    for t in sel:
        for k, v in sm[t]["counts"].items():
            tot[k] += v
    d = sum(sm[t]["duration_s"] for t in sel)
    return (f"| {name} | {len(sel)} | {d/3600:.2f} | {tot['rgb']:,} | {tot['depth']:,} | {tot['semantic']:,} | "
            f"{tot['events']:,} | {tot['lidar']:,} | {tot['imu']:,} | {tot['mocap']:,} | {tot['steps']:,} |")
P(sblock("all sim", sim))
for grp in ("sim_3d", "sim_zerog"):
    P(sblock(grp, [t for t in sim if sm[t]["group"] == grp]))
P(sblock("sim_zerog twins", [t for t in sim if "/real_" in sm[t]["scenario"]]))
P("")
P("<details><summary>Per real trajectory</summary>\n")
P("| traj | split | mockup | K | % | duration [s] | mocap [s] | rgb | depth | events | lidar | local modalities |")
P("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
for r in rows:
    P(f"| {r['traj']} | {r['split']} | {r['mockup']} | {r['ct']} | {r['inten']} | {r['dur']:.1f} | {r['dur_mocap']:.1f} | "
      f"{r['rgb']} | {r['depth']} | {r['events']:,} | {r['lidar']} | {r['local_mods']} |")
P("\n</details>\n")
out.write_text("\n".join(L))
print("\n".join(L[:60]))
