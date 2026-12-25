"""Two flow networks.

Refiner: the RAFT design (Teed and Deng, 2020) at small scale. Features of both frames at quarter resolution; the
similarity of every pixel of frame 1 to every pixel of frame 2 (the correlation volume), pooled into a pyramid; then a
recurrent unit that looks up the similarities around where each pixel currently lands and improves the flow, again
and again with the same weights; and a learned upsampling to full resolution.

Direct: both frames stacked into one encoder-decoder that outputs the flow in a single pass (the FlowNetS idea,
Dosovitskiy et al., 2015), at a similar size, as the baseline.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def conv(inside, outside, kernel=3, stride=1, norm=True):
    layers = [nn.Conv2d(inside, outside, kernel, stride, kernel // 2, bias=not norm)]
    if norm:
        layers.append(nn.BatchNorm2d(outside))
    return nn.Sequential(*layers, nn.ReLU())


class Residual(nn.Module):
    def __init__(self, inside, outside, stride, norm):
        super().__init__()
        self.body = nn.Sequential(conv(inside, outside, 3, stride, norm), conv(outside, outside, 3, 1, norm))
        self.skip = None if (stride == 1 and inside == outside) else nn.Conv2d(inside, outside, 1, stride)

    def forward(self, x):
        return self.body(x) + (x if self.skip is None else self.skip(x))


class Encoder(nn.Module):
    """An image to features at a quarter of its resolution."""

    def __init__(self, outside, norm):
        super().__init__()
        self.layers = nn.Sequential(conv(3, 32, 7, 2, norm), Residual(32, 32, 1, norm), Residual(32, 64, 2, norm), Residual(64, 96, 1, norm), nn.Conv2d(96, outside, 1))

    def forward(self, x):
        return self.layers(x)


def coordinates(batch, height, width, device):
    y, x = torch.meshgrid(torch.arange(height, device=device, dtype=torch.float32), torch.arange(width, device=device, dtype=torch.float32), indexing="ij")
    return torch.stack([x, y])[None].expand(batch, -1, -1, -1)


def sample(volume, x, y):
    """Bilinear lookup written with gather (PyTorch's own sampler has no gradient on Apple GPUs). volume (n, h, w);
    x, y (n, k) in pixel units; anything outside the volume counts as zero. Returns (n, k)."""
    n, h, w = volume.shape
    x0, y0 = torch.floor(x), torch.floor(y)
    out = 0
    flat = volume.reshape(n, h * w)
    for dx in (0, 1):
        for dy in (0, 1):
            xi, yi = x0 + dx, y0 + dy
            weight = (1 - (x - xi).abs()) * (1 - (y - yi).abs())
            inside = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
            index = (yi.clamp(0, h - 1) * w + xi.clamp(0, w - 1)).long()
            out = out + flat.gather(1, index) * weight * inside
    return out


class Correlation:
    """Similarity of every frame 1 pixel to every frame 2 pixel, at `levels` resolutions of frame 2."""

    def __init__(self, f1, f2, levels=3, radius=3):
        b, c, h, w = f1.shape
        volume = (f1.reshape(b, c, h * w).transpose(1, 2) @ f2.reshape(b, c, h * w)) / c ** 0.5       # (b, hw, hw)
        volume = volume.reshape(b * h * w, 1, h, w)
        self.pyramid = [volume[:, 0]]
        for _ in range(levels - 1):
            volume = F.avg_pool2d(volume, 2)
            self.pyramid.append(volume[:, 0])
        r = torch.arange(-radius, radius + 1, device=f1.device, dtype=torch.float32)
        dy, dx = torch.meshgrid(r, r, indexing="ij")
        self.dx, self.dy, self.shape = dx.reshape(1, -1), dy.reshape(1, -1), (b, h, w)

    def lookup(self, coords):
        """coords (b, 2, h, w): where each frame 1 pixel currently lands in frame 2. Returns the similarities in a
        (2r + 1)^2 window around that point at every level: (b, levels (2r + 1)^2, h, w)."""
        b, h, w = self.shape
        x, y = coords[:, 0].reshape(-1, 1), coords[:, 1].reshape(-1, 1)
        found = [sample(level, x / 2 ** i + self.dx, y / 2 ** i + self.dy) for i, level in enumerate(self.pyramid)]
        return torch.cat(found, 1).reshape(b, h, w, -1).permute(0, 3, 1, 2)


class Update(nn.Module):
    def __init__(self, looked_up, hidden=64, context=64):
        super().__init__()
        self.similar = nn.Sequential(nn.Conv2d(looked_up, 96, 1), nn.ReLU())
        self.motion = nn.Sequential(nn.Conv2d(2, 64, 7, padding=3), nn.ReLU(), nn.Conv2d(64, 32, 3, padding=1), nn.ReLU())
        self.merge = nn.Sequential(nn.Conv2d(128, 78, 3, padding=1), nn.ReLU())
        size = hidden + context + 80
        self.z, self.r, self.q = (nn.Conv2d(size, hidden, 3, padding=1) for _ in range(3))
        self.flow = nn.Sequential(nn.Conv2d(hidden, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 2, 3, padding=1))
        self.mask = nn.Sequential(nn.Conv2d(hidden, 128, 3, padding=1), nn.ReLU(), nn.Conv2d(128, 16 * 9, 1))

    def forward(self, hidden, context, looked_up, flow):
        motion = torch.cat([self.merge(torch.cat([self.similar(looked_up), self.motion(flow)], 1)), flow], 1)
        x = torch.cat([context, motion], 1)
        hx = torch.cat([hidden, x], 1)
        z, r = torch.sigmoid(self.z(hx)), torch.sigmoid(self.r(hx))
        hidden = (1 - z) * hidden + z * torch.tanh(self.q(torch.cat([r * hidden, x], 1)))             # a convolutional GRU
        return hidden, self.flow(hidden), 0.25 * self.mask(hidden)


def upsample(flow, mask):
    """Quarter-resolution flow to full resolution: each fine pixel is a learned weighted average (weights sum to one)
    of the 3 x 3 coarse flows around it."""
    b, _, h, w = flow.shape
    mask = mask.view(b, 1, 9, 4, 4, h, w).softmax(2)
    around = F.unfold(4 * flow, 3, padding=1).view(b, 2, 9, 1, 1, h, w)
    return (mask * around).sum(2).permute(0, 1, 4, 2, 5, 3).reshape(b, 2, 4 * h, 4 * w)


class Refiner(nn.Module):
    def __init__(self, levels=3, radius=3):
        super().__init__()
        self.levels, self.radius = levels, radius
        self.features, self.context = Encoder(128, True), Encoder(128, False)
        self.update = Update(levels * (2 * radius + 1) ** 2)

    def forward(self, image1, image2, iterations=8):
        """Images (b, 3, h, w) in 0 to 1, h and w multiples of 8. Returns the flow after every iteration, full size."""
        image1, image2 = 2 * image1 - 1, 2 * image2 - 1
        b = len(image1)
        f1, f2 = self.features(torch.cat([image1, image2])).float().split(b)
        correlation = Correlation(f1, f2, self.levels, self.radius)
        hidden, context = self.context(image1).split(64, 1)
        hidden, context = torch.tanh(hidden), torch.relu(context)
        start = coordinates(b, *f1.shape[-2:], image1.device)
        flow, out = torch.zeros_like(start), []
        for _ in range(iterations):
            flow = flow.detach()                                                       # each step learns from its own output only
            hidden, change, mask = self.update(hidden, context, correlation.lookup(start + flow), flow)
            flow = flow + change
            out.append(upsample(flow, mask))
        return out


class Direct(nn.Module):
    def __init__(self):
        super().__init__()
        widths = (32, 64, 128, 176)
        self.down = nn.ModuleList([conv(6, widths[0], 7, 2)] + [Residual(a, b, 2, True) for a, b in zip(widths, widths[1:])])
        self.up = nn.ModuleList(conv(a + b, b) for a, b in zip(widths[:0:-1], widths[-2::-1]))
        self.end = nn.Sequential(conv(widths[0], 32), nn.Conv2d(32, 2, 3, padding=1))

    def forward(self, image1, image2, iterations=None):
        x, kept = torch.cat([2 * image1 - 1, 2 * image2 - 1], 1), []
        for layer in self.down:
            x = layer(x)
            kept.append(x)
        kept.pop()
        for layer in self.up:
            x = layer(torch.cat([F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False), kept.pop()], 1))
        return [F.interpolate(self.end(x), scale_factor=2, mode="bilinear", align_corners=False) * 8]


def sequence_loss(flows, truth, decay=0.8):
    """Mean absolute error of every iteration's flow, the later ones weighing more."""
    n = len(flows)
    return sum(decay ** (n - 1 - i) * (f - truth).abs().mean() for i, f in enumerate(flows))


def build(kind):
    return {"refiner": Refiner, "refiner-one-level": lambda: Refiner(levels=1), "direct": Direct}[kind]()


def save(model, path, kind, **extra):
    torch.save({"kind": kind, "state": {k: v.detach().cpu() for k, v in model.state_dict().items()}, **extra}, path)


def load(path, device="cpu"):
    stored = torch.load(path, map_location="cpu", weights_only=True)
    model = build(stored["kind"])
    model.load_state_dict(stored["state"])
    return model.to(device).eval(), stored
