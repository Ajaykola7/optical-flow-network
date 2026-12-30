"""The figures in the README.

    python3 scripts/plot.py        (after evaluate.py)

docs/overview.png: errors from results/evaluation.json.
docs/examples.png: the true motion and each method's answer on four test scenes, drawn as colours
(direction is the hue, speed the strength). Needs the trained weights and the pet photos.
"""

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

METHODS = {"Farneback (OpenCV)": "#f28b82", "Dense inverse search (OpenCV DIS)": "#d93025", "Direct (one pass)": "#9aa0a6",
           "Refiner, one correlation level": "#8ab4f8", "Refiner (correlation pyramid)": "#1a73e8"}
SHORT = {"Farneback (OpenCV)": "Farneback", "Dense inverse search (OpenCV DIS)": "DIS", "Direct (one pass)": "Direct network",
         "Refiner, one correlation level": "Refiner, one level", "Refiner (correlation pyramid)": "Refiner"}


def colours(flow, top):
    """Flow (h, w, 2) to an RGB picture: hue for direction, saturation for speed up to `top` pixels."""
    import matplotlib.colors
    speed, angle = np.linalg.norm(flow, axis=-1), np.arctan2(flow[..., 1], flow[..., 0])
    hsv = np.stack([(angle + np.pi) / (2 * np.pi), np.clip(speed / top, 0, 1), np.ones_like(speed)], -1)
    return matplotlib.colors.hsv_to_rgb(hsv)


def overview(results, out):
    tests = [k for k in results if k != "milliseconds_per_pair"]
    present = [m for m in METHODS if m in results[tests[0]]]
    figure, (bars, steps, sizes) = plt.subplots(1, 3, figsize=(16.5, 5.0), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    width = 0.8 / len(present)
    for i, method in enumerate(present):
        values = [results[t][method]["error"] for t in tests]
        at = np.arange(len(tests)) + (i - (len(present) - 1) / 2) * width
        bars.bar(at, values, width * 0.92, color=METHODS[method], label=SHORT[method])
        for x, v in zip(at, values):
            bars.text(x, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    bars.set_xticks(np.arange(len(tests)))
    bars.set_xticklabels([f"{t}\n(mean motion {results[t]['mean_motion']:.1f} px)" for t in tests], fontsize=9)
    bars.set_ylabel("mean end-point error (pixels)")
    bars.set_title("Error on scenes never seen in training")
    bars.set_ylim(0, 1.15 * bars.get_ylim()[1])                                   # room for the numbers above the tallest bars
    bars.legend(frameon=False, fontsize=9, loc="upper left")
    for test, colour in zip(tests, ("#1a73e8", "#f29900", "#188038")):
        if "iterations" in results[test]:
            found = results[test]["iterations"]
            steps.plot([int(k) for k in found], list(found.values()), "o-", color=colour, lw=2, ms=5, label=test)
    steps.axvline(8, color="#5f6368", lw=0.8, ls=":")
    steps.set_xscale("log", base=2)
    steps.set_xlabel("refinement steps at test time (dotted: the 8 used in training)")
    steps.set_ylabel("mean end-point error (pixels)")
    steps.set_title("The refiner improves its answer step by step")
    steps.legend(frameon=False, fontsize=9)
    bins = [k for k in results[tests[0]]["No motion"] if k.startswith("error_") and k[6].isdigit()]
    names = [b[6:].replace("_to_", " to ").replace("to more", "and more") + " px" for b in bins]
    for i, method in enumerate(present):
        values = [results[tests[0]][method][b] or 0 for b in bins]
        sizes.bar(np.arange(len(bins)) + (i - (len(present) - 1) / 2) * width, values, width * 0.92, color=METHODS[method])
    sizes.set_xticks(np.arange(len(bins)))
    sizes.set_xticklabels(names)
    sizes.set_xlabel(f"true motion of the pixel ({tests[0].lower()})")
    sizes.set_ylabel("mean end-point error (pixels)")
    sizes.set_title("Error by how far the pixel moved")
    for axis in (bars, steps, sizes):
        axis.grid(alpha=0.25, axis="y")
        axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(out, dpi=130, metadata={"Software": None})


def examples(data, out, count=4):
    import torch
    import evaluate
    from flow import scenes
    from flow.model import load
    from train import HELD_OUT
    images, masks = scenes.load_pets(data)
    a, b, truth, hidden = scenes.make(images[-HELD_OUT:], masks[-HELD_OUT:], count, torch.Generator().manual_seed(7))
    a, b, truth = evaluate.to_bytes(a), evaluate.to_bytes(b), truth.permute(0, 2, 3, 1).numpy()
    columns = {"True motion": truth, "Farneback": np.stack([evaluate.farneback(x, y) for x, y in zip(a, b)]),
               "DIS": np.stack([evaluate.dense_inverse_search(x, y) for x, y in zip(a, b)])}
    for name, label in (("direct", "Direct network"), ("refiner", "Refiner")):
        if (ROOT / f"weights/{name}.pt").exists():
            columns[label] = evaluate.network_flow(load(ROOT / f"weights/{name}.pt")[0], a, b, "cpu")
    figure, axes = plt.subplots(count, len(columns), figsize=(2.3 * len(columns), 2.3 * count + 0.3))
    for row in range(count):
        top = np.percentile(np.linalg.norm(truth[row], axis=-1), 99)
        for axis, (label, flows) in zip(axes[row], columns.items()):
            axis.imshow(colours(flows[row], top))
            axis.set_xticks([])
            axis.set_yticks([])
            if row == 0:
                axis.set_title(label, fontsize=10)
            if label != "True motion":
                error = np.linalg.norm(flows[row] - truth[row], axis=-1).mean()
                axis.set_xlabel(f"error {error:.2f} px", fontsize=8)
    figure.tight_layout()
    figure.savefig(out, dpi=130, metadata={"Software": None})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=pathlib.Path, default=ROOT / "results/evaluation.json")
    parser.add_argument("--data", type=pathlib.Path, default=ROOT.parent / "datasets/oxford-pets")
    parser.add_argument("--out", type=pathlib.Path, default=ROOT / "docs")
    arguments = parser.parse_args()
    arguments.out.mkdir(exist_ok=True)
    overview(json.loads(arguments.results.read_text()), arguments.out / "overview.png")
    if arguments.data.exists():
        examples(arguments.data, arguments.out / "examples.png")


if __name__ == "__main__":
    main()
