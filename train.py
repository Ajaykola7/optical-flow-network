"""Train a flow network on synthetic scenes made as it goes: no scene is ever seen twice.

    python3 train.py --model refiner            also: refiner-one-level, direct
"""

from __future__ import annotations

import argparse
import json
import pathlib
import time

import torch

from flow import model as networks
from flow import scenes

ROOT = pathlib.Path(__file__).resolve().parent
DATA = ROOT.parent / "datasets/oxford-pets"
HELD_OUT = 700                      # photos kept for the test scenes


def pick_device():
    return "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", choices=("refiner", "refiner-one-level", "direct"), default="refiner")
    parser.add_argument("--data", type=pathlib.Path, default=DATA)
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--batch", type=int, default=16)
    arguments = parser.parse_args()
    device = pick_device()
    images, masks = scenes.load_pets(arguments.data)
    images, masks = images[:-HELD_OUT], masks[:-HELD_OUT]
    torch.manual_seed(0)
    generator = torch.Generator().manual_seed(0)
    model = networks.build(arguments.model).to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), 4e-4, weight_decay=1e-5)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 4e-4, total_steps=arguments.steps, pct_start=0.05, anneal_strategy="linear")
    history, running, begin = [], None, time.time()
    for step in range(arguments.steps):
        image1, image2, truth, _ = (x.to(device) for x in scenes.make(images, masks, arguments.batch, generator))
        flows = model(image1, image2)
        loss = networks.sequence_loss(flows, truth)
        optimiser.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        schedule.step()
        error = (flows[-1].detach() - truth).norm(dim=1).mean().item()
        running = error if running is None else 0.98 * running + 0.02 * error
        if (step + 1) % 250 == 0:
            if running != running:
                raise RuntimeError(f"the loss is not a number at step {step + 1}")
            history.append({"step": step + 1, "end_point_error": running, "minutes": (time.time() - begin) / 60})
            print(f"{step + 1:6d}  error {running:.3f} px  {history[-1]['minutes']:.1f} min", flush=True)
    for folder in ("weights", "results"):
        (ROOT / folder).mkdir(exist_ok=True)
    networks.save(model, ROOT / f"weights/{arguments.model}.pt", arguments.model, steps=arguments.steps)
    (ROOT / f"results/training_{arguments.model}.json").write_text(json.dumps(history, indent=1) + "\n")


if __name__ == "__main__":
    main()
