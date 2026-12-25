"""Synthetic training data with exact ground truth: pet cut-outs flying over a moving photograph.

Every scene has a background photo and one to three animals cut out of other photos by their hand-drawn outlines
(Oxford-IIIT Pet). Each layer is placed with its own scale, rotation and shift in the first frame and moved a little
for the second, so the true motion of every pixel, and whether it is hidden in the second frame, is known exactly.
The idea is that of FlyingChairs (Dosovitskiy et al., 2015).
"""

from __future__ import annotations

import pathlib

import cv2
import numpy as np
import torch
from torch.nn import functional as F

SIZE = 128
LAYERS = 3                         # most cut-outs in one scene


def load_pets(root):
    """(images uint8 (n, 128, 128, 3) RGB, masks bool (n, 128, 128)). Cached next to the data."""
    root = pathlib.Path(root)
    cache = root / f"flow_pets_{SIZE}.npz"
    if cache.exists():
        stored = np.load(cache)
        return stored["images"], stored["masks"]
    images, masks = [], []
    for path in sorted((root / "images").glob("*.jpg")):
        picture, trimap = cv2.imread(str(path)), cv2.imread(str(root / "annotations/trimaps" / f"{path.stem}.png"), cv2.IMREAD_GRAYSCALE)
        if picture is None or trimap is None or picture.shape[:2] != trimap.shape or not np.any(trimap == 1):
            continue
        images.append(cv2.cvtColor(cv2.resize(picture, (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        masks.append(cv2.resize(trimap, (SIZE, SIZE), interpolation=cv2.INTER_NEAREST) == 1)
    images, masks = np.stack(images), np.stack(masks)
    np.savez(cache, images=images, masks=masks)
    return images, masks


def placement(scale, angle, shift):
    """(n, 3, 3): where a texture point lands in the frame, both in coordinates from -1 to 1."""
    c, s = torch.cos(angle) * scale, torch.sin(angle) * scale
    P = torch.zeros(len(scale), 3, 3)
    P[:, 0, 0], P[:, 0, 1], P[:, 1, 0], P[:, 1, 1] = c, -s, s, c
    P[:, :2, 2], P[:, 2, 2] = shift, 1.0
    return P


def render(texture, P, padding):
    grid = F.affine_grid(torch.linalg.inv(P)[:, :2], texture.shape, align_corners=False)
    return F.grid_sample(texture, grid, padding_mode=padding, align_corners=False)


def pixel_grid(size):
    centre = (torch.arange(size) + 0.5) * 2 / size - 1
    y, x = torch.meshgrid(centre, centre, indexing="ij")
    return torch.stack([x, y], -1)                                    # (size, size, 2), x first


def make(images, masks, count, generator, motion=1.0, photometric=True):
    """`count` scenes from the given photos. Returns image1, image2 (count, 3, S, S) in 0 to 1, flow (count, 2, S, S)
    in pixels (x then y; frame 1 pixel p is at p + flow in frame 2) and occluded (count, S, S): pixels of frame 1 that
    are covered or outside in frame 2. motion scales how far everything moves between the frames."""
    def uniform(low, high, *shape):
        return low + (high - low) * torch.rand(*shape, generator=generator)

    size = images.shape[1]
    pick = torch.randint(0, len(images), (count, 1 + LAYERS), generator=generator)
    photos = torch.from_numpy(images[pick.numpy()]).permute(0, 1, 4, 2, 3).float() / 255         # (count, 1 + L, 3, S, S)
    shapes = torch.from_numpy(masks[pick.numpy()]).float()[:, :, None]
    present = torch.arange(1, LAYERS + 1)[None] <= torch.randint(1, LAYERS + 1, (count, 1), generator=generator)
    grid = pixel_grid(size)
    frames, alphas, flows = [None, None], [[], []], []
    for layer in range(1 + LAYERS):
        back = layer == 0
        scale = uniform(1.15, 1.4, count) if back else uniform(0.35, 0.75, count)
        angle = uniform(-0.2, 0.2, count) if back else uniform(-0.5, 0.5, count)
        shift = uniform(-0.05, 0.05, count, 2) if back else uniform(-0.6, 0.6, count, 2)
        move = motion * (uniform(-0.08, 0.08, count, 2) if back else uniform(-0.3, 0.3, count, 2))
        turn = motion * (uniform(-0.05, 0.05, count) if back else uniform(-0.25, 0.25, count))
        grow = 1 + motion * (uniform(-0.03, 0.03, count) if back else uniform(-0.1, 0.1, count))
        P = [placement(scale, angle, shift), placement(scale * grow, angle + turn, shift + move)]
        between = P[1] @ torch.linalg.inv(P[0])                                                 # frame 1 position to frame 2 position
        moved = torch.einsum("nij,hwj->nhwi", between[:, :2, :2], grid) + between[:, None, None, :2, 2]
        flows.append(((moved - grid) * size / 2).permute(0, 3, 1, 2))
        for f in range(2):
            colour = render(photos[:, layer], P[f], "border" if back else "zeros")
            if back:
                frames[f] = colour
            else:
                alpha = render(shapes[:, layer], P[f], "zeros") * present[:, layer - 1, None, None, None]
                frames[f] = frames[f] * (1 - alpha) + colour * alpha
                alphas[f].append(alpha[:, 0])
    owner = torch.zeros(count, size, size, dtype=torch.long)                                    # the layer seen at each frame 1 pixel
    flow = flows[0].clone()
    for layer in range(1, 1 + LAYERS):
        on = alphas[0][layer - 1] > 0.5
        owner[on] = layer
        flow = torch.where(on[:, None], flows[layer], flow)
    landing = grid + flow.permute(0, 2, 3, 1) * 2 / size                                        # where each pixel is in frame 2
    occluded = (landing.abs() > 1).any(-1)
    for layer in range(1, 1 + LAYERS):
        there = F.grid_sample(alphas[1][layer - 1][:, None], landing, align_corners=False)[:, 0] > 0.5
        occluded |= there & (owner < layer)
    image1, image2 = frames
    if photometric:
        gain = uniform(0.85, 1.15, count, 1, 1, 1)
        image1 = (image1 * gain).clamp(0, 1) ** uniform(0.8, 1.25, count, 1, 1, 1)
        image2 = (image2 * gain * uniform(0.95, 1.05, count, 1, 1, 1)).clamp(0, 1) ** uniform(0.8, 1.25, count, 1, 1, 1)
        image1 = (image1 + 0.01 * torch.randn(image1.shape, generator=generator)).clamp(0, 1)
        image2 = (image2 + 0.01 * torch.randn(image2.shape, generator=generator)).clamp(0, 1)
    return image1, image2, flow, occluded


def warp(image, flow):
    """Fetch for every pixel p the colour of `image` at p + flow (bilinear)."""
    size_y, size_x = image.shape[-2:]
    grid = pixel_grid(size_y).to(flow.device) if size_x == size_y else None
    if grid is None:
        y, x = torch.meshgrid((torch.arange(size_y) + 0.5) * 2 / size_y - 1, (torch.arange(size_x) + 0.5) * 2 / size_x - 1, indexing="ij")
        grid = torch.stack([x, y], -1).to(flow.device)
    step = flow.permute(0, 2, 3, 1) * torch.tensor([2 / size_x, 2 / size_y], device=flow.device)
    return F.grid_sample(image, grid + step, padding_mode="border", align_corners=False)
