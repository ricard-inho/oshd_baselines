"""Mask R-CNN target detector on the shared sample lists (``results/sim/*``, ``results/real/*``).

Feeds FoundationPose a *detected* mask instead of the oracle one (paper Tables I-II, "Detector ->
FoundationPose"). One class-agnostic ``target`` class: every list has one target per frame and
FoundationPose takes the CAD of the sample's object, so the detector only has to find it.

    uv run python -m detector.lists train --out weights/lists/SIM_TWIN_REAL.pt \\
        --list ../../results/sim/sim_zerog_docking_train_v3:4 --list ../../results/sim/twin_train_v3:2 \\
        --list ../../results/real/real_realsense_color_train_v3:5
    uv run python -m detector.lists predict --ckpt weights/lists/SIM_TWIN_REAL.pt \\
        --run-dir ../../results/sim/twin_test_v3            # -> results/<run>/detections_<SETTING>.parquet
    uv run python -m detector.lists eval --run-dir ../../results/sim/twin_test_v3 \\
        --det results/twin_test_v3/detections_SIM_TWIN_REAL.parquet

Labels (training lists only; ``eval`` reads a test list's ``gt.parquet``, inference never does):
the simulator's semantic mask of class ``target`` for the sim and twin lists, the CAD silhouette
rendered at the GT pose through the distorted intrinsics (``oshd.labels.render_mask``, as
``oshd-bench oracle-detections``) for the real RealSense lists. ``--list <run dir>:<stride>``
takes every stride-th sample of a list; the sources are sampled with equal probability.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from .common import HERE, coco_init_weights
from .train import augment, collate

CLASSES = ["target"]
MIN_SIZE, MAX_SIZE = 480, 640     # sim rgb 320x240 -> 2x, RealSense 640x480 native


def build(coco_init: bool = True):
    from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    m = maskrcnn_resnet50_fpn_v2(weights=MaskRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if coco_init else None,
                                 min_size=MIN_SIZE, max_size=MAX_SIZE)
    m.roi_heads.box_predictor = FastRCNNPredictor(m.roi_heads.box_predictor.cls_score.in_features, 2)
    m.roi_heads.mask_predictor = MaskRCNNPredictor(256, 256, 2)
    return m


def load(ckpt: Path, device):
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    m = build(coco_init=False)
    m.load_state_dict(ck["model"])
    return m.to(device).eval(), ck


# ------------------------------------------------------------------------- data


def _ds():
    from oshd_bench import open_dataset

    return open_dataset()


def read_list(run: Path, stride: int, labels: bool) -> tuple[pd.DataFrame, dict]:
    prep = json.loads((run / "prepare.json").read_text())
    df = pd.read_parquet(run / ("gt.parquet" if labels else "samples.parquet"))
    df = df.iloc[::stride].reset_index(drop=True)
    df["sensor"] = prep["sensor"]
    df["domain"] = prep["domain"]
    return df, prep


def traj(ds, name: str, keep: int = 2):
    """``ds[name]``, closing all but the ``keep`` most recent trajectories: OshDataset caches every
    trajectory it opened with its decoded row groups, which grows to tens of GB per worker over the
    ~1200 trajectories of the training lists."""
    t = ds[name]
    cache = ds._trajectories
    cache[name] = cache.pop(name)
    while len(cache) > keep:
        cache.pop(next(iter(cache)))
    return t


def frame(ds, r) -> np.ndarray:
    return traj(ds, r.trajectory).frame(r.sensor, int(r.index))


def gt_mask(ds, r) -> np.ndarray:
    """The target's mask in the sample's frame (labels: train lists, or eval)."""
    tr = traj(ds, r.trajectory)
    if r.domain == "real":
        from oshd.labels import render_mask

        return render_mask(ds.objects[r.object], np.asarray(r.T, float).reshape(4, 4),
                           tr.calibration.intrinsics(r.sensor))
    return tr.frame("semantic", int(r.index)) == tr.semantic_classes["target"]


class ListSet(Dataset):
    def __init__(self, df: pd.DataFrame, min_px: int = 20, augment: bool = True):
        self.df, self.min_px, self.augment = df, min_px, augment
        self.ds = None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        if self.ds is None:
            self.ds = _ds()
        r = next(self.df.iloc[i:i + 1].itertuples())
        img = frame(self.ds, r)
        m = gt_mask(self.ds, r)
        h, w = img.shape[:2]
        boxes, masks = [], []
        if m.sum() >= self.min_px:
            ys, xs = np.nonzero(m)
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(m)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255)
        t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
             "labels": torch.ones(len(boxes), dtype=torch.int64),
             "masks": torch.from_numpy(np.array(masks, np.uint8).reshape(-1, h, w))}
        if self.augment:
            x, t = augment(x, t, gray=False)
        return x, t


# ------------------------------------------------------------------------ train


def train(a) -> int:
    torch.manual_seed(a.seed); random.seed(a.seed); np.random.seed(a.seed)
    parts, srcs = [], []
    for spec in a.list:
        p, _, s = spec.rpartition(":")
        p, s = (spec, 1) if not p or not s.isdigit() else (p, int(s))
        df, prep = read_list(Path(p), s, labels=True)
        if prep["split"] != "train":
            raise SystemExit(f"{p}: training reads train lists only")
        df["source"] = Path(p).name
        parts.append(df)
        srcs.append({"list": Path(p).name, "stride": s, "samples": len(df), "trajectories": int(df.trajectory.nunique())})
        print(f"{Path(p).name}: {len(df)} samples (stride {s})", flush=True)
    df = pd.concat(parts, ignore_index=True)
    w = 1.0 / df["source"].map(df["source"].value_counts()).to_numpy()
    total = a.iters
    device = torch.device("cuda")
    coco_init_weights()
    model = build().to(device).train()
    data = ListSet(df, a.min_px)
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), total * a.batch_size, replacement=True,
                                    generator=torch.Generator().manual_seed(a.seed))
    dl = DataLoader(data, batch_size=a.batch_size, sampler=sampler, num_workers=a.workers, collate_fn=collate,
                    persistent_workers=a.workers > 0, prefetch_factor=4 if a.workers else None,
                    worker_init_fn=lambda _: torch.set_num_threads(1))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=a.lr, momentum=0.9, weight_decay=1e-4)
    warm = min(500, max(1, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda it: min(1.0, (it + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(it, total) / total)))
    scaler = torch.amp.GradScaler("cuda")
    print(f"{len(df)} images from {len(parts)} lists, {total} iterations x {a.batch_size}, lr {a.lr}", flush=True)
    it, t0, log = 0, time.time(), []
    for imgs, tgts in dl:
        imgs = [x.to(device, non_blocking=True) for x in imgs]
        tgts = [{k: v.to(device, non_blocking=True) for k, v in t.items()} for t in tgts]
        with torch.autocast("cuda", dtype=torch.float16):
            losses = model(imgs, tgts)
        loss = sum(losses.values())
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 10.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        it += 1
        if it % 50 == 0 or it == total or it == 1:
            rec = {"iter": it, "loss": float(loss), **{k: float(v) for k, v in losses.items()},
                   "lr": opt.param_groups[0]["lr"], "elapsed_s": round(time.time() - t0)}
            log.append(rec)
            print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)
        if it % a.save_every == 0 or it >= total:
            save_ckpt(a, model, srcs, it, t0, log)
        if it >= total:
            break
    print(f"saved {a.out}", flush=True)
    return 0


def save_ckpt(a, model, srcs, it, t0, log):
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta = {"classes": CLASSES, "lists": srcs, "iters": it, "batch_size": a.batch_size, "lr": a.lr,
            "min_size": MIN_SIZE, "max_size": MAX_SIZE, "total_iters": a.iters, "init": "torchvision COCO (MaskRCNN_ResNet50_FPN_V2 COCO_V1)",
            "sampling": "sources with equal probability", "wall_s": round(time.time() - t0),
            "gpu": torch.cuda.get_device_name(0)}
    torch.save({"model": model.state_dict(), "classes": CLASSES, "meta": meta}, out)
    out.with_suffix(".json").write_text(json.dumps({**meta, "log": log}, indent=1))


# ---------------------------------------------------------------------- predict


def predict(a) -> int:
    from oshd_bench import DetectionWriter

    run = Path(a.run_dir)
    df, prep = read_list(run, a.stride, labels=False)
    if a.limit:
        df = df.iloc[:a.limit]
    device = torch.device("cuda")
    model, ck = load(Path(a.ckpt), device)
    setting = a.setting or Path(a.ckpt).stem
    out = Path(a.out or HERE / "results" / run.name / f"detections_{setting}.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    w = DetectionWriter(out, {"detector": "maskrcnn", "setting": setting, "checkpoint": str(a.ckpt),
                              "train": ck["meta"], "run_dir": str(run), "prepare": prep, "stride": a.stride,
                              "limit": a.limit, "top_k": 1, "min_score": a.min_score,
                              "runtime": "network + mask paste (decode excluded)"})
    ds = _ds()
    from tqdm import tqdm

    n_none = 0
    for r in tqdm(df.itertuples(), total=len(df), desc=f"detect {run.name}", mininterval=30):
        img = frame(ds, r)
        x = torch.from_numpy(np.ascontiguousarray(img)).permute(2, 0, 1).float().div_(255).to(device)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            o = model([x])[0]
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 1000
        keep = o["scores"] >= a.min_score
        if not keep.any():
            n_none += 1
            continue
        k = int(torch.argmax(torch.where(keep, o["scores"], -1)))
        mask = (o["masks"][k, 0] > 0.5).cpu().numpy()
        w.add(r.trajectory, r.sensor, r.t_ns, r.object, o["boxes"][k].float().cpu().numpy(), float(o["scores"][k]),
              mask, ms)
    w.meta.update({"n_samples": len(df), "n_detected": len(w), "n_no_detection": n_none})
    p = w.save()
    print(f"{p}: {len(w)} detections for {len(df)} samples", flush=True)
    return 0


# ------------------------------------------------------------------------- eval


def box_iou(a, b) -> float:
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def ap(scores: np.ndarray, tp: np.ndarray, n_pos: int) -> float:
    """VOC-style all-point AP of top-1 detections (one target per frame)."""
    if n_pos == 0:
        return float("nan")
    o = np.argsort(-scores)
    tp = tp[o].astype(float)
    ctp, cfp = np.cumsum(tp), np.cumsum(1 - tp)
    rec, prec = ctp / n_pos, ctp / np.maximum(ctp + cfp, 1e-9)
    mrec = np.concatenate([[0], rec, [1]]); mpre = np.concatenate([[1], prec, [0]])
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.nonzero(mrec[1:] != mrec[:-1])[0]
    return float(((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]).sum())


def summarize(g: pd.DataFrame) -> dict:
    pos = g["gt_px"] >= 20
    has = g["score"].notna()
    out = {"samples": len(g), "positives": int(pos.sum()), "detected": float(has.mean()),
           "mask_iou_mean": float(g.loc[pos, "mask_iou"].fillna(0).mean()),
           "mask_iou_median_det": float(g.loc[pos & has, "mask_iou"].median()),
           "recall_box50": float(((g["box_iou"] >= 0.5) & pos).sum() / max(pos.sum(), 1))}
    d = g[has]
    for thr in (0.5, 0.75):
        out[f"AP_box{int(thr * 100)}"] = ap(d["score"].to_numpy(), ((d["box_iou"] >= thr) & (d["gt_px"] >= 20)).to_numpy(),
                                             int(pos.sum()))
        out[f"AP_mask{int(thr * 100)}"] = ap(d["score"].to_numpy(), ((d["mask_iou"] >= thr) & (d["gt_px"] >= 20)).to_numpy(),
                                              int(pos.sum()))
    thrs = np.arange(0.5, 0.96, 0.05)
    out["AP_mask50_95"] = float(np.mean([ap(d["score"].to_numpy(), ((d["mask_iou"] >= t) & (d["gt_px"] >= 20)).to_numpy(),
                                             int(pos.sum())) for t in thrs]))
    return out


def evaluate(a) -> int:
    from oshd_bench.predictions import rle_to_mask
    from tqdm import tqdm

    run, det_p = Path(a.run_dir), Path(a.det)
    meta = json.loads(det_p.with_suffix(".json").read_text())
    gt, prep = read_list(run, meta.get("stride") or 1, labels=True)
    if meta.get("limit"):
        gt = gt.iloc[:meta["limit"]]
    det = pd.read_parquet(det_p)
    det = {(r.trajectory, int(r.t_ns)): r for r in det.itertuples()}
    ds = _ds()
    rows = []
    for r in tqdm(gt.itertuples(), total=len(gt), desc=f"eval {run.name}", mininterval=30):
        m = gt_mask(ds, r)
        ys, xs = np.nonzero(m)
        gbox = [xs.min(), ys.min(), xs.max() + 1, ys.max() + 1] if len(xs) else None
        d = det.get((r.trajectory, int(r.t_ns)))
        rec = {"trajectory": r.trajectory, "t_ns": int(r.t_ns), "object": r.object, "range_m": r.range_m,
               "gt_px": int(m.sum()), "score": np.nan, "box_iou": 0.0, "mask_iou": np.nan}
        if d is not None:
            pm = rle_to_mask(d.mask_rle)
            u = (pm | m).sum()
            rec.update(score=float(d.score), mask_iou=float((pm & m).sum() / u) if u else 0.0,
                       box_iou=box_iou(list(d.box), gbox) if gbox else 0.0)
        rows.append(rec)
    res = pd.DataFrame(rows)
    stem = det_p.stem.removeprefix("detections_")
    res.to_parquet(det_p.parent / f"det_eval_{stem}.parquet", index=False)
    groups = {"all": summarize(res)}
    res["range_bin"] = pd.cut(res["range_m"], [0, 0.5, 1, 2, 5, 20, np.inf], right=False).astype(str)
    if prep["domain"] == "real":
        light = json.loads((Path(a.manifest)).read_text())["light"] if a.manifest else {}
        res["light"] = res["trajectory"].map(lambda t: "{} K / {} %".format(light.get(t, {}).get("color_temperature_k"),
                                                                           light.get(t, {}).get("intensity")))
    for col in ("object", "range_bin", "light"):
        if col in res:
            for k, g in res.groupby(col):
                groups[f"{col}={k}"] = summarize(g)
    (det_p.parent / f"det_metrics_{stem}.json").write_text(json.dumps({"run_dir": str(run), "detections": det_p.name,
                                                                        "groups": groups}, indent=1))
    keys = ["samples", "positives", "detected", "recall_box50", "AP_box50", "AP_mask50", "AP_mask75", "AP_mask50_95",
            "mask_iou_mean", "mask_iou_median_det"]
    lines = [f"# Detector {stem} on {run.name}", "", "mask IoU mean counts a missed positive as 0; AP = top-1 "
             "detection per frame, VOC all-point; positives = frames whose GT mask has >= 20 px.", "",
             "| group | " + " | ".join(keys) + " |", "|---|" + "---:|" * len(keys)]
    for k, s in groups.items():
        lines.append(f"| {k} | " + " | ".join(f"{s[c]:.3f}" if isinstance(s[c], float) else str(s[c]) for c in keys) + " |")
    (det_p.parent / f"DET_RESULTS_{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines[:8]))
    return 0


def main(argv=None) -> int:
    ap_ = argparse.ArgumentParser(prog="detector.lists", description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap_.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--list", action="append", required=True, help="<train run dir>[:stride], repeatable")
    t.add_argument("--out", required=True)
    t.add_argument("--iters", type=int, default=20000)
    t.add_argument("--batch-size", type=int, default=4)
    t.add_argument("--lr", type=float, default=0.02)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--min-px", type=int, default=20)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--save-every", type=int, default=2000, help="checkpoint (overwritten) every N iterations")
    p = sub.add_parser("predict")
    p.add_argument("--ckpt", required=True)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--setting", default=None, help="output name (default: the checkpoint's stem)")
    p.add_argument("--out", default=None)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--min-score", type=float, default=0.05)
    e = sub.add_parser("eval")
    e.add_argument("--run-dir", required=True)
    e.add_argument("--det", required=True)
    e.add_argument("--manifest", default=None, help="manifest.json (real: lighting groups)")
    a = ap_.parse_args(argv)
    os.environ.setdefault("TORCH_HOME", str(HERE / "weights" / "torch"))
    return {"train": train, "predict": predict, "eval": evaluate}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
