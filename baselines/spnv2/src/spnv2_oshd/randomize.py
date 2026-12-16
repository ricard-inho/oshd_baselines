"""Online appearance randomisation for twin -> real training (``randomize: rgb|events`` in
``configs/experiments.yaml``). Pixel-level only, so labels, boxes and masks are unchanged; applied
before upstream's augmentations (``build_transforms``), on the uint8 network image.

* ``rgb`` (grayscale x3 frames): exposure gain down to 0.2x (the real RealSense frames are ~0.35x
  the twin's: mean grey 8 vs 29, 99th percentile 108 vs 230), gamma, tone curve, RandConv-style random-filter texture (Xu et al.,
  ICLR 2021) blended with the image, down-scaling and JPEG artefacts.
* ``events`` (time surfaces: [neg, pos, log count]): decay exponent (an effective tau change),
  polarity swap, event drop-out, background-activity noise and thickened / thinned edges.

``preview(kind, images)`` renders a grid of randomised samples to check the ranges.
"""

from __future__ import annotations

import cv2
import numpy as np

try:
    from albumentations.core.transforms_interface import ImageOnlyTransform
except ImportError:  # pragma: no cover
    ImageOnlyTransform = object


class Exposure(ImageOnlyTransform):
    """Gain exp(U(log lo, log hi)) and gamma U(g_lo, g_hi) on [0, 1]."""

    def __init__(self, gain=(0.2, 1.5), gamma=(0.7, 1.4), always_apply=False, p=0.8):
        super().__init__(always_apply, p)
        self.gain, self.gamma = gain, gamma

    def apply(self, img, **params):
        x = img.astype(np.float32) / 255.0
        x = np.clip(x * np.exp(np.random.uniform(*np.log(self.gain))), 0, 1) ** np.random.uniform(*self.gamma)
        return (x * 255.0 + 0.5).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ("gain", "gamma")


class RandConv(ImageOnlyTransform):
    """Random k x k filter (k in {3, 5, 7}, Gaussian weights), output rescaled to the input's mean
    and spread, blended with the input by alpha ~ U(0, 1). Same filter on all channels, so a
    grayscale x3 image stays grayscale."""

    def __init__(self, always_apply=False, p=0.5):
        super().__init__(always_apply, p)

    def apply(self, img, **params):
        k = int(np.random.choice([3, 5, 7]))
        w = np.random.normal(0, 1.0 / k, (k, k)).astype(np.float32)
        x = img.astype(np.float32)
        y = cv2.filter2D(x, -1, w, borderType=cv2.BORDER_REFLECT)
        y = (y - y.mean()) / (y.std() + 1e-6) * (x.std() + 1e-6) + x.mean()
        a = np.random.uniform()
        return np.clip(a * y + (1 - a) * x, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ()


class EventRandomize(ImageOnlyTransform):
    """Time-surface randomisation. Channels: 0 negative, 1 positive time surface, 2 log count."""

    def __init__(self, always_apply=False, p=1.0):
        super().__init__(always_apply, p)

    def apply(self, img, **params):
        x = img.astype(np.float32) / 255.0
        on = x[..., 2] > 0
        if np.random.rand() < 0.5:  # polarity convention / contrast sign differ between sensors
            x = x[..., [1, 0, 2]]
        if np.random.rand() < 0.8:  # decay exponent: s^k is the surface with tau / k
            k = np.exp(np.random.uniform(np.log(0.5), np.log(2.0)))
            x[..., :2] = x[..., :2] ** k
        if np.random.rand() < 0.5:  # event drop-out (threshold / refractory differences)
            keep = np.random.rand(*on.shape) < np.random.uniform(0.4, 1.0)
            x[~keep] = 0
        if np.random.rand() < 0.5:  # thick or thin edges (resolution / blur differences)
            ker = np.ones((3, 3), np.uint8)
            x = cv2.dilate(x, ker) if np.random.rand() < 0.5 else cv2.erode(x, ker)
        if np.random.rand() < 0.7:  # background activity: sparse events anywhere
            d = np.random.uniform(0.0, 0.05)
            for c in (0, 1):
                m = np.random.rand(*on.shape) < d / 2
                x[m, c] = np.maximum(x[m, c], np.random.uniform(0.1, 1.0, m.sum()))
                x[m, 2] = np.maximum(x[m, 2], np.log1p(1) / np.log1p(16))
        if np.random.rand() < 0.5:  # count gain
            x[..., 2] = np.clip(x[..., 2] * np.random.uniform(0.5, 1.5), 0, 1)
        return np.clip(x * 255.0 + 0.5, 0, 255).astype(np.uint8)

    def get_transform_init_args_names(self):
        return ()


def transforms(kind: str) -> list:
    import albumentations as A

    if kind == "rgb":
        return [Exposure(p=0.8), A.RandomToneCurve(scale=0.2, p=0.3), RandConv(p=0.5),
                A.Downscale(scale_min=0.4, scale_max=0.9, p=0.3), A.ImageCompression(40, 95, p=0.3)]
    if kind == "events":
        return [EventRandomize(p=0.9)]
    raise SystemExit(f"randomize: {kind!r}, expected rgb or events")


def wrap(compose, kind: str | None):
    """``compose`` (upstream's A.Compose) with the ``kind`` randomisation in front."""
    if not kind:
        return compose
    import albumentations as A

    return A.Compose(transforms(kind) + list(compose.transforms),
                     bbox_params=compose.processors["bboxes"].params if "bboxes" in compose.processors else None)


def preview(kind: str, images: list[np.ndarray], per: int = 3) -> np.ndarray:
    """Rows: an input image and ``per`` randomised versions of it."""
    import albumentations as A

    t = A.Compose(transforms(kind))
    rows = [np.hstack([im] + [t(image=im)["image"] for _ in range(per)]) for im in images]
    return np.vstack(rows)
