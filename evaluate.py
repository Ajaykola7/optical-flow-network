"""Score the trained networks and two classical methods on new synthetic scenes and on real driving.

    python3 evaluate.py

Synthetic: 500 scenes from photos never used in training, and 500 with everything moving twice as far.
Real: 150 frame pairs of a KITTI drive at 416 x 128, scored where LiDAR and the car's own motion give the true flow.
The networks never saw a real image pair. Writes results/evaluation.json.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import cv2
import numpy as np
import torch

from flow import kitti, scenes
from flow.model import load
from train import DATA, HELD_OUT, pick_device

ROOT = pathlib.Path(__file__).resolve().parent
KITTI = ROOT.parent / "datasets"
MODELS = {"refiner": "Refiner (correlation pyramid)", "refiner-one-level": "Refiner, one correlation level", "direct": "Direct (one pass)"}
BINS = ((0, 5), (5, 15), (15, 1e9))


def measure(found, truth, known, occluded=None):
    """Errors over the pixels where the truth is known. found, truth (n, h, w, 2); known, occluded (n, h, w)."""
    error = np.linalg.norm(found - truth, axis=-1)
    speed = np.linalg.norm(truth, axis=-1)
    out = {"error": float(error[known].mean()), "median": float(np.median(error[known])),
           "off_by_3": float(((error > 3) & (error > 0.05 * speed))[known].mean())}
    for low, high in BINS:
        pick = known & (speed >= low) & (speed < high)
        out[f"error_{low}_to_{'more' if high > 1e8 else high}"] = float(error[pick].mean()) if pick.any() else None
    if occluded is not None:
        out["error_visible"], out["error_occluded"] = float(error[known & ~occluded].mean()), float(error[known & occluded].mean())
    return out


def grey(image):
    return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)


def farneback(image1, image2):
    return cv2.calcOpticalFlowFarneback(grey(image1), grey(image2), None, 0.5, 4, 15, 3, 5, 1.2, 0)


_dis = None


def dense_inverse_search(image1, image2):
    global _dis
    _dis = _dis or cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
    return _dis.calc(grey(image1), grey(image2), None)


CLASSICAL = {"Farneback (OpenCV)": farneback, "Dense inverse search (OpenCV DIS)": dense_inverse_search}


@torch.no_grad()
def network_flow(model, images1, images2, device, iterations=8, batch=25):
    """uint8 images (n, h, w, 3) to flow (n, h, w, 2), in batches. Height and width must be multiples of 8."""
    out = []
    for start in range(0, len(images1), batch):
        a, b = (torch.from_numpy(x[start:start + batch]).to(device).permute(0, 3, 1, 2).float() / 255 for x in (images1, images2))
        out.append(model(a, b, iterations)[-1].permute(0, 2, 3, 1).cpu().numpy())
    return np.concatenate(out)


def to_bytes(image):
    return (image.permute(0, 2, 3, 1).numpy() * 255).round().astype(np.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--kitti", type=pathlib.Path, default=KITTI)
    parser.add_argument("--scenes", type=int, default=500)
    arguments = parser.parse_args()
    device = pick_device()
    images, masks = scenes.load_pets(arguments.data)
    images, masks = images[-HELD_OUT:], masks[-HELD_OUT:]
    tests = {}
    for name, motion in (("New scenes", 1.0), ("Twice the motion", 2.0)):
        a, b, flow, occluded = scenes.make(images, masks, arguments.scenes, torch.Generator().manual_seed(1), motion)
        tests[name] = (to_bytes(a), to_bytes(b), flow.permute(0, 2, 3, 1).numpy(), np.ones(occluded.shape, bool), occluded.numpy())
    drive_folder = arguments.kitti / "kitti-raw/2011_09_30/2011_09_30_drive_0027_sync"
    if drive_folder.exists():
        drive = kitti.Drive(drive_folder, arguments.kitti / "kitti-raw-calib/2011_09_30", arguments.kitti / "kitti-poses/dataset/poses/07.txt")
        a, b, flow, known = (np.stack(x) for x in zip(*(drive.pair(i) for i in range(100, 1000, 6))))
        tests["Real driving (static scene)"] = (a, b, flow, known, None)
    models = {label: load(ROOT / f"weights/{name}.pt", device)[0] for name, label in MODELS.items() if (ROOT / f"weights/{name}.pt").exists()}
    results = {}
    for test, (a, b, truth, known, occluded) in tests.items():
        rows = results[test] = {"pairs": len(a), "mean_motion": float(np.linalg.norm(truth, axis=-1)[known].mean())}
        rows["No motion"] = measure(np.zeros_like(truth), truth, known, occluded)
        for label, method in CLASSICAL.items():
            begin = time.perf_counter()
            found = np.stack([method(x, y) for x, y in zip(a, b)])
            rows[label] = {**measure(found, truth, known, occluded), "milliseconds": 1e3 * (time.perf_counter() - begin) / len(a)}
        for label, model in models.items():
            rows[label] = measure(network_flow(model, a, b, device), truth, known, occluded)
            if label == MODELS["refiner"]:
                rows["iterations"] = {str(k): measure(network_flow(model, a, b, device, k), truth, known, occluded)["error"] for k in (1, 2, 4, 8, 16, 32)}
        print(f"-- {test} ({rows['pairs']} pairs, mean motion {rows['mean_motion']:.2f} px)")
        for label, r in rows.items():
            if isinstance(r, dict) and "error" in r:
                print(f"   {label}: error {r['error']:.3f} px (median {r['median']:.3f}), off by more than 3 px {100 * r['off_by_3']:.1f}%"
                      + (f", visible {r['error_visible']:.3f}, hidden {r['error_occluded']:.3f}" if "error_visible" in r else ""), flush=True)
        if "iterations" in rows:
            print("   refiner by iterations:", {k: round(v, 3) for k, v in rows["iterations"].items()}, flush=True)
    speed = {}
    for label, model in models.items():                                             # one 128 x 128 pair at a time
        a, b = (torch.rand(1, 3, 128, 128, device=device) for _ in range(2))
        with torch.no_grad():
            model(a, b)
            begin = time.perf_counter()
            for _ in range(20):
                model(a, b)[-1].cpu()
        speed[label] = 1e3 * (time.perf_counter() - begin) / 20
    results["milliseconds_per_pair"] = speed
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results/evaluation.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
