"""Task 0.4: publication figures of the OSHD paper (IEEE widths), from the cached dataset and the
committed results.

    uv run --project bench --with matplotlib python scripts/ral_final/make_paper_figures.py \\
        --out ../-RAL-2026-OSH-Dataset/figures [--only overview lighting range_drift docking]

Writes ``fig_<name>.pdf`` (vector, images embedded at full resolution) and ``fig_<name>.png``
(300 dpi). Needs (besides the benchmark_v3 cache): the v4 ``isolated`` variant of the real test
split (refined LiDAR extrinsic, target mask), ``lidar`` of trajectory_057 and the events of
trajectory_hera_000937, and the closed-loop episode logs in ``work/policies/docking_test_v3``.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

REPO = Path(__file__).resolve().parents[2]
ISO = Path(os.path.expanduser("~/.cache/oshd/OSHDataset--oshd/isolated"))
W1, W2 = 3.5, 7.16                    # IEEE single / double column (in)
# categorical palette (reference instance, light mode), fixed order
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dddcd7"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.5,
    "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42,
})
DEPTH_CMAP = "cividis"


def save(fig, out: Path, name: str):
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out / f"fig_{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(f"wrote {out / f'fig_{name}.pdf'}")


# --------------------------------------------------------------------------- image helpers


def event_image(ev, h, w, bg=255):
    """Polarity image: ON blue, OFF orange on white (last event per pixel wins)."""
    img = np.full((h, w, 3), bg, np.uint8)
    on, off = np.array([42, 120, 214], np.uint8), np.array([235, 104, 52], np.uint8)
    x, y, p = np.asarray(ev.x, int), np.asarray(ev.y, int), np.asarray(ev.p, bool)
    ok = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    img[y[ok & p], x[ok & p]] = on
    img[y[ok & ~p], x[ok & ~p]] = off
    return img


def depth_image(d, vmin=None, vmax=None):
    d = np.asarray(d, float).copy()
    valid = np.isfinite(d) & (d > 0)
    if not valid.any():
        return np.full(d.shape + (3,), 255, np.uint8)
    lo = vmin if vmin is not None else np.percentile(d[valid], 2)
    hi = vmax if vmax is not None else np.percentile(d[valid], 98)
    rgb = plt.get_cmap(DEPTH_CMAP)(np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1))[..., :3]
    rgb[~valid] = 1.0
    return (rgb * 255).astype(np.uint8)


def mask_overlay(rgb, mask, color=(42, 120, 214), alpha=0.55):
    out = (rgb.astype(float) * 0.45 + 255 * 0.55 * 0.25)          # dimmed frame
    c = np.array(color, float)
    out[mask] = out[mask] * (1 - alpha) + c * alpha
    edge = mask ^ np.pad(mask, 1)[2:, 1:-1] | mask ^ np.pad(mask, 1)[:-2, 1:-1] | \
        mask ^ np.pad(mask, 1)[1:-1, 2:] | mask ^ np.pad(mask, 1)[1:-1, :-2]
    out[edge & mask] = c
    return out.clip(0, 255).astype(np.uint8)


def lidar_overlay(ax, rgb, P_cam, K, dist=None, size=1.2):
    """LiDAR returns projected into a camera (optical frame points ``P_cam``), coloured by range."""
    h, w = rgb.shape[:2]
    ax.imshow((rgb.astype(float) * 0.35 + 255 * 0.65).astype(np.uint8))
    z = P_cam[:, 2]
    ok = z > 0.05
    u = K[0, 0] * P_cam[ok, 0] / z[ok] + K[0, 2]
    v = K[1, 1] * P_cam[ok, 1] / z[ok] + K[1, 2]
    r = np.linalg.norm(P_cam[ok], axis=1)
    inb = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    o = np.argsort(-r[inb])
    lo, hi = np.percentile(r[inb], [2, 98]) if inb.sum() > 10 else (r.min(), r.max())
    ax.scatter(u[inb][o], v[inb][o], c=r[inb][o], s=size, cmap=DEPTH_CMAP, vmin=lo, vmax=hi, linewidths=0)
    ax.set_xlim(0, w); ax.set_ylim(h, 0)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)


# ------------------------------------------------------------------------------- overview


def fig_overview(out: Path):
    from oshd import OshDataset
    from oshd_bench.sensors import depth_in_camera, events_window

    ds = OshDataset()
    iso = OshDataset(ISO)
    cols = ["RGB", "Depth", "Events (50 ms)", "LiDAR (projected)", "Mask"]
    fig, axs = plt.subplots(3, 5, figsize=(W2, 3.45), gridspec_kw={"wspace": 0.03, "hspace": 0.06})

    # --- real: trajectory_057 (antena_1_solar), RealSense colour / depth, EVK4, Mid-360
    t = "trajectory_057"
    tr, ti = ds[t], iso[t]
    gt = pd.read_parquet(REPO / "results/real/real_realsense_color_test_v3/gt.parquet")
    r = gt[gt.trajectory == t].iloc[len(gt[gt.trajectory == t]) // 3]
    rgb = tr.frame("realsense_color", int(r["index"]))
    axs[0, 0].imshow(rgb)
    axs[0, 1].imshow(depth_image(depth_in_camera(tr, "realsense_color", int(r.t_ns))))
    ev = events_window(tr, int(r.t_ns), 50)
    ew, eh = tr.calibration.intrinsics("events").size
    axs[0, 2].imshow(event_image(ev, eh, ew))
    # lidar: refined extrinsic of oshd-isolate (Mid-360 in the SensorStack body) -> RealSense colour
    corr = json.loads((ISO / "isolate/corrections.json").read_text())
    from scipy.spatial.transform import Rotation as R

    def dec(d):
        T = np.eye(4); T[:3, :3] = R.from_quat(d["rotation_xyzw"]).as_matrix(); T[:3, 3] = d["translation"]
        return T
    T_body_cam = dec(corr["body"]) @ tr.calibration.T_body_cam("realsense_color") @ \
        dec(corr["trajectory_cameras"][t]["realsense_color"])
    T_cam_lidar = np.linalg.inv(T_body_cam) @ dec(corr["lidar"])
    lt = tr.timestamps("lidar")
    k = int(np.argmin(np.abs(lt - r.t_ns)))
    pts = np.concatenate([np.stack([s["x"], s["y"], s["z"]], 1) for s in
                          (tr.lidar_scan(j) for j in range(max(0, k - 2), k + 3))]).astype(float)
    pts = pts[np.linalg.norm(pts, axis=1) > 0.2]
    P = pts @ T_cam_lidar[:3, :3].T + T_cam_lidar[:3, 3]
    K = np.asarray(tr.calibration.intrinsics("realsense_color").K, float).reshape(3, 3)
    lidar_overlay(axs[0, 3], rgb, P, K, size=0.6)
    sem = ti.frame("realsense_color_semantic", int(r["index"]))
    sem = sem[..., 0] if sem.ndim == 3 else sem
    axs[0, 4].imshow(mask_overlay(rgb, sem == 2))

    # --- lab twin and orbital (sim cameras are pixel-aligned: rgb = depth = semantic = events)
    for row, t in ((1, "trajectory_twin_000005"), (2, "trajectory_hera_000937")):
        tr = ds[t]
        lst = "twin_test_v3" if row == 1 else "sim_3d_approach_test_v3"
        g = pd.read_parquet(REPO / f"results/sim/{lst}/gt.parquet")
        g = g[g.trajectory == t]
        r = g.loc[g["mask_px"].idxmax()] if row == 2 else g.iloc[len(g) // 2]
        i = int(r["index"])
        rgb = tr.frame("rgb", i)
        axs[row, 0].imshow(rgb)
        axs[row, 1].imshow(depth_image(tr.depth(i)))
        ev = events_window(tr, int(r.t_ns), 50)
        axs[row, 2].imshow(event_image(ev, *rgb.shape[:2]))
        lt = tr.timestamps("lidar")
        k = int(np.argmin(np.abs(lt - r.t_ns)))
        s = tr.lidar_scan(k)
        pts = np.stack([s["x"], s["y"], s["z"]], 1).astype(float)
        T = tr.calibration.T_cam_cam("rgb", "lidar")
        P = pts @ T[:3, :3].T + T[:3, 3]
        K = np.asarray(tr.calibration.intrinsics("rgb").K, float).reshape(3, 3)
        lidar_overlay(axs[row, 3], rgb, P, K, size=1.6)
        m = tr.frame("semantic", i) == tr.semantic_classes["target"]
        axs[row, 4].imshow(mask_overlay(rgb, m))
    for a in axs.flat:
        clean(a)
        a.set_aspect("auto")
    for j, c in enumerate(cols):
        axs[0, j].set_title(c, pad=2)
    for i, lab in enumerate(["Real (lab)", "Lab twin", "Orbital (sim_3d)"]):
        axs[i, 0].set_ylabel(lab, labelpad=3)
    save(fig, out, "overview")


# ------------------------------------------------------------------------------- lighting


LIGHT_SET = {  # benign -> severe glare (lamp intensity); a test or train recording each
    "antena": ["trajectory_030", "trajectory_023", "trajectory_010", "trajectory_026"],
    "antena_1_solar": ["trajectory_054", "trajectory_057", "trajectory_046", "trajectory_050"],
}


def centred_frame(t: str) -> tuple[int, int]:
    """(RealSense colour index, t_ns) of the frame whose target is closest to the optical axis,
    in the middle 60% of the recording (GT of the real train / test lists)."""
    for split in ("test", "train"):
        g = pd.read_parquet(REPO / f"results/real/real_realsense_color_{split}_v3/gt.parquet")
        g = g[g.trajectory == t]
        if len(g):
            break
    g = g.iloc[int(0.2 * len(g)):int(0.8 * len(g))]
    T = np.stack(g["T"].map(lambda x: np.asarray(x, float).reshape(4, 4)[:3, 3]).to_numpy())
    off = np.hypot(T[:, 0] / T[:, 2], T[:, 1] / T[:, 2])
    r = g.iloc[int(np.argmin(off))]
    return int(r["index"]), int(r.t_ns)


def fig_lighting(out: Path):
    from oshd import OshDataset
    from oshd_bench.sensors import events_window

    ds = OshDataset()
    light = json.loads((REPO / "results/ral_final/manifest_v3.json").read_text())["light"]
    fig, axs = plt.subplots(5, 4, figsize=(W2, 4.45), gridspec_kw={"wspace": 0.03, "hspace": 0.04,
                                                                  "height_ratios": [1, 1, 0.12, 1, 1]})
    for a in axs[2]:
        a.axis("off")
    axs = np.delete(axs, 2, axis=0)
    for b, (mock, trajs) in enumerate(LIGHT_SET.items()):
        for j, t in enumerate(trajs):
            tr = ds[t]
            i, t_ns = centred_frame(t)
            axs[2 * b, j].imshow(tr.frame("realsense_color", i))
            ev = events_window(tr, t_ns, 50)
            ew, eh = tr.calibration.intrinsics("events").size
            axs[2 * b + 1, j].imshow(event_image(ev, eh, ew))
            li = light.get(t, {})
            axs[2 * b, j].set_title(f"{li.get('color_temperature_k')} K, {li.get('intensity'):g} %  ({t[-3:]})",
                                    pad=2, color=INK)
    for a in axs.flat:
        clean(a)
        a.set_aspect("auto")
    for b, mock in enumerate(LIGHT_SET):
        axs[2 * b, 0].set_ylabel(f"{mock}\nRGB", labelpad=3)
        axs[2 * b + 1, 0].set_ylabel("events", labelpad=3)
    save(fig, out, "lighting")


# ---------------------------------------------------------------------------- range / drift


def fig_range_drift(out: Path):
    B = REPO / "baselines"
    runs = {  # Table I rows on the satellite-mockup subset of the docking test split
        "SPNv2 RGB": B / "spnv2/results/sim_zerog_docking_test_v2/per_sample_SIM_mockup.parquet",
        "SPNv2 events": B / "spnv2_events/results/sim_zerog_docking_test_v2/per_sample_TS_mockup.parquet",
        "LiDAR ICP": B / "lidar_registration/results/sim_zerog_docking_test_v3_lidar/per_sample_ORACLE_SEG.parquet",
        "FoundationPose RGB-D": B / "foundationpose/results/sim_zerog_docking_test_v2/per_sample_ORACLE_MASK_mockup.parquet",
    }
    bins = [0.0, 0.3, 0.5, 1.0, 2.0, np.inf]
    labels = ["<0.3", "0.3–0.5", "0.5–1", "1–2", ">2"]
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.0), gridspec_kw={"wspace": 0.32, "width_ratios": [1, 1, 1.35]})
    x = np.arange(len(labels))
    markers = ["o", "s", "^", "D"]
    for k, (name, p) in enumerate(runs.items()):
        d = pd.read_parquet(p)
        d = d[(d.object == "satellite_mockup") & d.e_t.notna()]
        d["b"] = pd.cut(d.range_m, bins, right=False, labels=labels)
        g = d.groupby("b", observed=False).agg(et=("e_t", "mean"), eq=("e_q_sym", "mean"), n=("e_t", "size"))
        g.loc[g.n < 20, ["et", "eq"]] = np.nan
        for ax, col, sc in ((axs[0], "et", 100), (axs[1], "eq", 1)):
            ax.plot(x, g[col] * sc, color=C[k], marker=markers[k], ms=4, mec="white", mew=0.6, label=name)
    axs[0].set_ylabel(r"$e_t$ mean [cm]"); axs[1].set_ylabel(r"$e_q$ mean [°]")
    for ax, t in zip(axs[:2], ("(a)", "(b)")):
        ax.set_xticks(x, labels); ax.set_xlabel("range [m]"); ax.set_yscale("log")
        ax.set_title(f"{t} satellite mockup, docking test", loc="left", pad=3)
    fig.legend(*axs[0].get_legend_handles_labels(), loc="lower left", bbox_to_anchor=(0.06, 0.99), ncol=4,
               handlelength=1.8, columnspacing=1.2)

    # (c) FoundationPose tracking error vs time since registration (inspection test, benchmark_v3)
    fp = B / "foundationpose/results/sim_zerog_inspection_test_v3"
    pred = pd.read_parquet(fp / "predictions_TRACK_ORACLE_INIT.parquet").sort_values(["trajectory", "t_ns"])
    per = pd.read_parquet(fp / "per_sample_TRACK_ORACLE_INIT.parquet")
    reg = pred["t_ns"].where(np.isfinite(pred["score"].astype(float)))
    pred["t_reg"] = reg.groupby(pred["trajectory"]).ffill()
    df = per.merge(pred[["trajectory", "t_ns", "t_reg"]], on=["trajectory", "t_ns"], how="left")
    df["age"] = (df.t_ns - df.t_reg) / 1e9
    df = df[df.age.notna() & df.e_t.notna() & (df.age < 60)]
    edges = np.arange(0, 61, 2.0)
    df["b"] = pd.cut(df.age, edges, right=False)
    xc = (edges[:-1] + edges[1:]) / 2
    g = df.groupby("b", observed=False)["e_t"]
    med, q1, q3, mean = (g.median() * 100, g.quantile(0.25) * 100, g.quantile(0.75) * 100, g.mean() * 100)
    mean_x = df[df.trajectory != "trajectory_twin_000122"].groupby("b", observed=False)["e_t"].mean() * 100
    n = g.size().to_numpy()
    keep = (n >= 200) & (xc < 37)   # the inspection runs last 40 s: the last bins are only run ends
    ax = axs[2]
    ax.fill_between(xc[keep], q1[keep], q3[keep], color=C[0], alpha=0.18, lw=0, label="IQR")
    ax.plot(xc[keep], med[keep], color=C[0], label="median")
    ax.plot(xc[keep], mean[keep], color=C[1], ls="--", label="mean")
    ax.plot(xc[keep], mean_x[keep], color=C[2], ls=":", label="mean w/o twin_000122")
    ax.set_yscale("log"); ax.set_xlim(0, 40)
    ax.set_xlabel("time since registration [s]"); ax.set_ylabel(r"$e_t$ [cm]")
    ax.set_title("(c) FoundationPose tracking, inspection test", loc="left", pad=3)
    ax.legend(loc="center left", bbox_to_anchor=(0.0, 0.42), ncol=2, handlelength=1.6, columnspacing=0.8,
              borderaxespad=0.2)
    save(fig, out, "range_drift")


# --------------------------------------------------------------------------------- docking


DOCK = {"teacher_face": "PPO teacher (privileged)", "fp_ppo": "FoundationPose → PPO",
        "est_depth": "depth est.", "est_fused": "fused est.", "est_lidar": "LiDAR est.",
        "est_rgb": "RGB est.", "est_events": "events est."}


def pick_episodes(root: Path) -> dict[str, str]:
    """A representative arm-held and floating episode: the teacher docks, and the estimators split."""
    eps = {m: pd.read_parquet(root / m / "episodes.parquet").set_index("episode") for m in DOCK}
    t = eps["teacher_face"]
    succ = pd.DataFrame({m: e["success"] for m, e in eps.items()}).astype(float)
    out = {}
    for mount, sel in (("arm-held", t.target_mount.str.startswith("arm")), ("floating", t.target_mount == "floating")):
        cand = succ[sel & t.success & t.target_kind.eq("satellite_mockup").reindex(succ.index, fill_value=False)]
        if cand.empty:
            cand = succ[sel & t.success]
        n_ok = cand.drop(columns="teacher_face").sum(1)
        out[mount] = (n_ok - 3).abs().sort_values(kind="stable").index[0]   # about half the methods dock
    return out


def fig_docking(out: Path):
    root = REPO / "work/policies/docking_test_v3"
    if not (root / "teacher_face/episodes").exists():
        root = REPO / "results/policies/docking_test_v3"
    eps = pick_episodes(REPO / "results/policies/docking_test_v3")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 3.6), gridspec_kw={"wspace": 0.22, "hspace": 0.42,
                                                                  "width_ratios": [1, 1.6]})
    styles = ["-", "-", "--", "-.", ":", "--", "-."]
    for row, (mount, ep) in enumerate(eps.items()):
        for k, m in enumerate(DOCK):
            f = root / m / "episodes" / f"{ep}.npz"
            if not f.exists():
                continue
            z = np.load(f, allow_pickle=True)
            rp, tc = z["robot_pose"], z["target_center"]
            t = np.arange(len(rp)) * 0.1
            lab = DOCK[m]
            axs[row, 0].plot(rp[:, 0] - tc[0, 0], rp[:, 1] - tc[0, 1], color=C[k], ls=styles[k], lw=1.1, label=lab)
            d = np.linalg.norm(rp[:, :2] - tc[:, :2], axis=1)
            axs[row, 1].plot(t, d, color=C[k], ls=styles[k], lw=1.1, label=lab)
            if k == 0:
                axs[row, 1].axhline(float(z["dock_standoff"][-1]), color=INK2, lw=0.7, ls=(0, (1, 2)))
                axs[row, 1].text(0.5, float(z["dock_standoff"][-1]) - 0.03, "commanded standoff", ha="left",
                                 va="top", fontsize=6.5, color=INK2)
                axs[row, 0].plot(rp[0, 0] - tc[0, 0], rp[0, 1] - tc[0, 1], "o", color=INK2, ms=4, zorder=5)
        axs[row, 0].plot(0, 0, marker="*", color=INK, ms=9, zorder=6, mec="white", mew=0.5)
        axs[row, 0].set_aspect("equal", adjustable="datalim")
        axs[row, 0].set_xlabel("x − target [m]"); axs[row, 0].set_ylabel("y − target [m]")
        axs[row, 0].set_title(f"({'ab'[row]}) {mount} target: top-down path", loc="left", pad=3)
        axs[row, 1].set_xlabel("time [s]"); axs[row, 1].set_ylabel("distance to target centre [m]")
        axs[row, 1].set_xlim(0, 40)
        fails = [DOCK[m] for m in DOCK if not bool(pd.read_parquet(
            REPO / "results/policies/docking_test_v3" / m / "episodes.parquet").set_index("episode").loc[ep, "success"])]
        axs[row, 1].set_title(f"({'cd'[row]}) {mount} target: planar distance (episode {ep.split('_env')[0][-6:]})",
                              loc="left", pad=3)
        axs[row, 1].text(0.99, 0.97, "not docked: " + (", ".join(fails) if fails else "none"),
                         transform=axs[row, 1].transAxes, ha="right", va="top", fontsize=6.5, color=INK2)
    h, lab = axs[0, 1].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", bbox_to_anchor=(0.5, 0.94), ncol=4, handlelength=2.2, columnspacing=1.2)
    save(fig, out, "docking")
    return eps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO.parent / "-RAL-2026-OSH-Dataset" / "figures"))
    ap.add_argument("--only", nargs="*", default=["overview", "lighting", "range_drift", "docking"])
    a = ap.parse_args()
    out = Path(a.out)
    for n in a.only:
        r = globals()[f"fig_{n}"](out)
        if r:
            print(n, r)


if __name__ == "__main__":
    main()
