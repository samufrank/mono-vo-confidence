#!/usr/bin/env python3
"""Probe SuperPoint + LightGlue API on a real TartanAir pair.

Goals:
  1. Dump every field of extractor and matcher outputs (names, shapes, dtypes, ranges)
  2. Confirm coords are in pixel space (0..640 x 0..480), not normalized
  3. Confirm score/stop/prune signal fields exist and their types
  4. Check which adaptive-depth/width config flags are live on the matcher

Run: python scripts/probe_lightglue.py
"""

import cv2
import numpy as np
import torch
from pathlib import Path
from pprint import pprint
from lightglue import LightGlue, SuperPoint
from lightglue.utils import rbd


def describe(x):
    """One-line description of a value: shape, dtype, range where applicable."""
    if isinstance(x, torch.Tensor):
        if x.numel() == 0:
            return f"Tensor shape={tuple(x.shape)} dtype={x.dtype} [empty]"
        try:
            lo = x.float().min().item()
            hi = x.float().max().item()
            return f"Tensor shape={tuple(x.shape)} dtype={x.dtype} range=[{lo:.4g}, {hi:.4g}]"
        except Exception:
            return f"Tensor shape={tuple(x.shape)} dtype={x.dtype}"
    if isinstance(x, np.ndarray):
        return f"ndarray shape={x.shape} dtype={x.dtype}"
    if isinstance(x, (list, tuple)):
        inner = describe(x[0]) if x else "empty"
        return f"{type(x).__name__}(len={len(x)}, first={inner})"
    if isinstance(x, (int, float, bool)):
        return f"{type(x).__name__}={x}"
    return f"{type(x).__name__}: {x!r}"


def dump_dict(d, indent=0):
    pad = "  " * indent
    for k, v in d.items():
        if isinstance(v, dict):
            print(f"{pad}{k}:")
            dump_dict(v, indent + 1)
        else:
            print(f"{pad}{k}: {describe(v)}")


def find_image_dir():
    for root in [
        Path("data/tartanair/hospital/Easy/P000/image_left"),
        Path("data/tartanair/hospital/hospital/Easy/P000/image_left"),
    ]:
        if root.exists():
            return root
    raise FileNotFoundError(
        "hospital Easy P000 image_left not found under data/tartanair"
    )


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"device: {device}  torch: {torch.__version__}  cuda: {torch.version.cuda}")

    img_dir = find_image_dir()
    imgs = sorted(img_dir.glob("*.png"))
    assert len(imgs) >= 102, f"need at least 102 images, got {len(imgs)} in {img_dir}"
    p0, p1 = imgs[100], imgs[101]
    print(f"pair: {p0.name} -> {p1.name}")

    img0 = cv2.imread(str(p0), cv2.IMREAD_GRAYSCALE)
    img1 = cv2.imread(str(p1), cv2.IMREAD_GRAYSCALE)
    print(f"image: shape={img0.shape} dtype={img0.dtype}")

    def to_tensor(u8):
        return (torch.from_numpy(u8).float().unsqueeze(0) / 255.0).to(device)
    t0, t1 = to_tensor(img0), to_tensor(img1)

    extractor = SuperPoint(max_num_keypoints=2048).eval().to(device)
    matcher = LightGlue(features='superpoint').eval().to(device)

    # Matcher config — try several storage idioms
    print("\n=== matcher config ===")
    conf = getattr(matcher, 'conf', None)
    if conf is not None:
        try:
            pprint(vars(conf))
        except TypeError:
            for a in dir(conf):
                if not a.startswith('_'):
                    print(f"  {a} = {getattr(conf, a, None)!r}")
    for attr in ('depth_confidence', 'width_confidence', 'n_layers',
                 'filter_threshold', 'flash', 'mp'):
        if hasattr(matcher, attr):
            print(f"  matcher.{attr} = {getattr(matcher, attr)!r}")

    with torch.inference_mode():
        f0 = extractor.extract(t0)
        f1 = extractor.extract(t1)

    print("\n=== extractor output (f0, with batch dim) ===")
    dump_dict(f0)

    with torch.inference_mode():
        out = matcher({'image0': f0, 'image1': f1})

    print("\n=== matcher output (raw, with batch dim) ===")
    dump_dict(out)

    f0r, f1r, outr = [rbd(x) for x in (f0, f1, out)]
    print("\n=== matcher output (after rbd, batch dim removed) ===")
    dump_dict(outr)

    # Candidate-field presence check — just for a quick at-a-glance summary
    print("\n=== signal field presence ===")
    candidates = [
        'matches', 'matches0', 'matches1',
        'scores', 'matching_scores0', 'matching_scores1',
        'matchability0', 'matchability1',
        'stop', 'stop_layer', 'stopped_at',
        'prune0', 'prune1',
        'log_assignment', 'assignment',
    ]
    for k in candidates:
        mark = "PRESENT" if k in outr else "-"
        print(f"  {k:24s} {mark}")

    # Coord sanity check — must be pixel coords, not normalized
    matches = outr.get('matches')
    if isinstance(matches, torch.Tensor) and matches.numel():
        kp0 = f0r['keypoints'][matches[..., 0]]
        kp1 = f1r['keypoints'][matches[..., 1]]
        print(f"\nn_matches = {matches.shape[0]}")
        print(f"matched kp0 x=[{kp0[:,0].min().item():.1f}, {kp0[:,0].max().item():.1f}]  "
              f"y=[{kp0[:,1].min().item():.1f}, {kp0[:,1].max().item():.1f}]")
        print(f"matched kp1 x=[{kp1[:,0].min().item():.1f}, {kp1[:,0].max().item():.1f}]  "
              f"y=[{kp1[:,1].min().item():.1f}, {kp1[:,1].max().item():.1f}]")
        print("  (expect x in [0, 640], y in [0, 480] for TartanAir)")

    scores = outr.get('scores')
    if isinstance(scores, torch.Tensor) and scores.numel():
        s = scores.float()
        print(f"\nscore stats: mean={s.mean().item():.4f} median={s.median().item():.4f} "
              f"min={s.min().item():.4f} max={s.max().item():.4f}")

    for k in ('stop', 'stop_layer', 'stopped_at'):
        if k in outr:
            v = outr[k]
            val = v.item() if isinstance(v, torch.Tensor) and v.numel() == 1 else v
            print(f"\n{k} = {val}")

    for k in ('prune0', 'prune1'):
        if k in outr:
            v = outr[k]
            if isinstance(v, torch.Tensor) and v.numel():
                vi = v.long()
                u, c = torch.unique(vi, return_counts=True)
                hist = dict(zip(u.tolist(), c.tolist()))
                print(f"\n{k} hist (layer -> n_keypoints pruned-or-kept-from-that-layer): {hist}")


if __name__ == "__main__":
    main()
