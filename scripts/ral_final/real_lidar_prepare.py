"""Task 2.3: shared sample list of the real LiDAR (Livox Mid-360) on the 16 real test trajectories,
from benchmark_v4's ``isolated`` variant (the returns within 5 cm of the posed target CAD: an oracle
segmentation, like the simulator labels of ``sim-prepare --sensor lidar``).

    osh_dataset_pipeline/real/isolate/.venv/bin/python scripts/ral_final/real_lidar_prepare.py \\
        ~/.cache/oshd/OSHDataset--oshd/isolated results/real/real_lidar_test_v4iso

Ground truth (``gt.parquet``: ``T`` = ``T_lidar_model``, row-major): the refined lidar pose of
``oshd_isolate`` (``corrections.lidar``: the Mid-360 in the SensorStack mocap body, with its time
offset) and the fitted static target pose, at the median timestamp of the scan's target returns.
The returns are not deskewed (the platform moves < 0.3 m/s; a Livox scan spans 100 ms).
The list has the columns of ``sim-prepare --sensor lidar`` so ``lidar-sim-icp`` and ``oshd-bench
sim-eval`` run on it unchanged.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from oshd import OshDataset
from oshd.splits import load_benchmark
from oshd_isolate.corrections import Corrections
from oshd_isolate.geometry import rigid_inverse
from oshd_isolate.model import TrajectoryGeometry
from oshd_isolate.process import target_object

root, out = Path(sys.argv[1]).expanduser(), Path(sys.argv[2])
min_points = int(sys.argv[3]) if len(sys.argv) > 3 else 20
ds = OshDataset(root)
corr = Corrections.load(root / "isolate" / "corrections.json")
src = Path("results/real/real_realsense_color_test_v3")
objects = json.loads((src / "objects.json").read_text())
test = [t for t in load_benchmark("v4")["test"] if t in json.loads((root / "manifest.json").read_text())["trajectories"]]
rows = []
for t in sorted(test):
    tr = ds[t]
    if not tr.has("lidar") or t not in corr.targets:
        print(f"{t}: no lidar / target pose, skipped")
        continue
    obj = target_object(ds, t)
    geom = TrajectoryGeometry(tr, obj, corr)
    n = 0
    for k in range(tr.num_rows("lidar")):
        s = tr.lidar_scan(k)
        if len(s["x"]) < min_points:
            continue
        ts = np.asarray(s["timestamp"], np.int64) if "timestamp" in s else np.full(len(s["x"]), s["timestamp_ns"])
        t_ref = int(np.median(ts))
        T_wl, ok = geom.T_world_lidar(np.array([t_ref]))
        if not ok[0]:
            continue
        T = rigid_inverse(T_wl[0]) @ geom.T_world_model
        name = obj.name if obj.name in objects else {"antenna": "antena"}.get(obj.name, obj.name)
        rows.append({"trajectory": t, "index": k, "t_ns": t_ref, "object": name, "scale": 1.0, "mask_px": -1,
                     "mount": "real", "target_points": np.arange(len(s["x"]), dtype=np.int32),
                     "n_points": len(s["x"]), "T": T.reshape(-1), "range_m": float(np.linalg.norm(T[:3, 3]))})
        n += 1
    print(f"{t} ({obj.name}): {n} scans with >= {min_points} target returns")
df = pd.DataFrame(rows)
out.mkdir(parents=True, exist_ok=True)
df.drop(columns=["T", "range_m"]).to_parquet(out / "samples.parquet", index=False)
df.to_parquet(out / "gt.parquet", index=False)
(out / "objects.json").write_text(json.dumps({k: v for k, v in objects.items() if k in set(df["object"])}, indent=2))
b = load_benchmark("v4")
(out / "prepare.json").write_text(json.dumps({
    "benchmark": "v4", "revision": b["revision"], "variant": "isolated", "domain": "real", "task": None,
    "split": "test", "sensor": "lidar", "stride": 1, "min_points": min_points,
    "n_trajectories": int(df["trajectory"].nunique()), "n_samples": len(df),
    "objects": df["object"].value_counts().to_dict(),
    "gt": "T_lidar_model from oshd_isolate corrections (lidar extrinsic + time offset, fitted target pose) at the "
          "median time of the scan's target returns; returns not deskewed",
    "segmentation": "isolated variant: returns within lidar_tol_m (5 cm) of the posed target CAD (oracle)"}, indent=1))
print(f"{len(df)} samples from {df['trajectory'].nunique()} trajectories -> {out}")
