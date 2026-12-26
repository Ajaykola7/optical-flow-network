import pathlib
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

import evaluate
from flow import kitti, scenes
from flow import model as networks

RNG = np.random.default_rng(0)
PHOTOS = RNG.integers(0, 255, (12, 8, 8, 3)).astype(np.uint8).repeat(16, 1).repeat(16, 2)          # blocky textures, 128 x 128
PHOTOS = (PHOTOS + RNG.integers(0, 40, (12, 128, 128, 3))).clip(0, 255).astype(np.uint8)
SHAPES = np.zeros((12, 128, 128), bool)
SHAPES[:, 30:100, 40:90] = True


def textured(n, size, seed=0):
    g = torch.Generator().manual_seed(seed)
    return F.interpolate(torch.rand(n, 3, size // 4, size // 4, generator=g), scale_factor=4, mode="bilinear", align_corners=False)


class Scenes(unittest.TestCase):
    def test_placement(self):
        P = scenes.placement(torch.tensor([2.0]), torch.tensor([np.pi / 2]), torch.tensor([[0.1, -0.2]]))[0]
        torch.testing.assert_close(P @ torch.tensor([1.0, 0.0, 1.0]), torch.tensor([0.1, 1.8, 1.0]), atol=1e-6, rtol=0)

    def test_the_true_flow_explains_the_second_frame(self):
        a, b, flow, hidden = scenes.make(PHOTOS, SHAPES, 24, torch.Generator().manual_seed(0), photometric=False)
        error = (scenes.warp(b, flow) - a).abs().mean(1)
        still = (b - a).abs().mean(1)
        self.assertLess(error[~hidden].mean(), 0.2 * still[~hidden].mean())
        self.assertGreater(error[hidden].mean(), 3 * error[~hidden].mean())
        self.assertTrue(0.02 < hidden.float().mean() < 0.4)
        self.assertEqual((a.shape, flow.shape, hidden.shape), ((24, 3, 128, 128), (24, 2, 128, 128), (24, 128, 128)))

    def test_no_motion(self):
        a, b, flow, hidden = scenes.make(PHOTOS, SHAPES, 4, torch.Generator().manual_seed(0), motion=0.0, photometric=False)
        self.assertLess(flow.abs().max(), 1e-3)
        torch.testing.assert_close(a, b, atol=1e-4, rtol=0)
        self.assertFalse(hidden.any())

    def test_more_motion_and_seeds(self):
        one = scenes.make(PHOTOS, SHAPES, 8, torch.Generator().manual_seed(3))
        two = scenes.make(PHOTOS, SHAPES, 8, torch.Generator().manual_seed(3), motion=2.0)
        again = scenes.make(PHOTOS, SHAPES, 8, torch.Generator().manual_seed(3))
        apart = (two[2] - 2 * one[2]).abs()                                          # twice as far, but for rotation not being linear
        self.assertTrue(apart.mean() < 0.2 and apart.max() < 3.0 and two[2].abs().max() > 20)
        self.assertTrue(all(torch.equal(x, y) for x, y in zip(one, again)))

    def test_warp(self):
        image = textured(1, 32)
        flow = torch.zeros(1, 2, 32, 32)
        flow[:, 0] = 3                                                               # every pixel takes the colour 3 to its right
        torch.testing.assert_close(scenes.warp(image, flow)[..., :-3], image[..., 3:], atol=1e-5, rtol=0)

    def test_reading_the_photos(self):
        import cv2
        with tempfile.TemporaryDirectory() as folder:
            root = pathlib.Path(folder)
            (root / "images").mkdir()
            (root / "annotations/trimaps").mkdir(parents=True)
            cv2.imwrite(str(root / "images/a_1.jpg"), np.full((60, 90, 3), (0, 0, 255), np.uint8))
            trimap = np.full((60, 90), 2, np.uint8)
            trimap[:, :45] = 1
            cv2.imwrite(str(root / "annotations/trimaps/a_1.png"), trimap)
            for _ in range(2):                                                        # the second time from the cache
                images, masks = scenes.load_pets(root)
                self.assertEqual((images.shape, masks.shape), ((1, 128, 128, 3), (1, 128, 128)))
                self.assertGreater(images[0, 5, 5, 0], 200)
                self.assertEqual((masks[0, 64, 10], masks[0, 64, 120]), (True, False))


class Network(unittest.TestCase):
    def test_sampler_matches_pytorchs(self):
        volume = torch.randn(5, 9, 12)
        x, y = torch.rand(5, 40) * 16 - 2, torch.rand(5, 40) * 13 - 2                  # some outside
        grid = torch.stack([(2 * x + 1) / 12 - 1, (2 * y + 1) / 9 - 1], -1)[:, None]
        expected = F.grid_sample(volume[:, None], grid, padding_mode="zeros", align_corners=False)[:, 0, 0]
        torch.testing.assert_close(networks.sample(volume, x, y), expected, atol=1e-5, rtol=1e-4)

    def test_lookup_finds_a_shifted_copy(self):
        """Frame 2's features are frame 1's moved 2 right and 1 down: the best match in every window is at (+2, +1)."""
        f1 = torch.randn(2, 64, 12, 14)
        f2 = torch.roll(f1, (1, 2), (2, 3))
        correlation = networks.Correlation(f1, f2, levels=2, radius=3)
        window = correlation.lookup(networks.coordinates(2, 12, 14, "cpu"))
        self.assertEqual(window.shape, (2, 2 * 49, 12, 14))
        best = window[:, :49, 3:8, 3:9].argmax(1)                                      # interior pixels, finest level
        self.assertTrue(torch.all(best == (1 + 3) * 7 + (2 + 3)))
        whole = (f1.flatten(2).transpose(1, 2) @ f2.flatten(2)).view(2, 12, 14, 12, 14) / 8           # every pixel with every pixel
        coarse = window[:, 49 + 24]                                                    # the middle of the half-resolution window
        expected = whole[0, 4, 6, 4:6, 6:8].mean()                                     # pixel (6, 4) lands on coarse cell (3, 2): fine cells 6-7, 4-5
        self.assertAlmostEqual(coarse[0, 4, 6].item(), expected.item(), places=4)
        centre = networks.Correlation(f1, f1, 1, 3).lookup(networks.coordinates(2, 12, 14, "cpu"))[:, 24]
        torch.testing.assert_close(centre, f1.pow(2).sum(1) / 8, rtol=1e-4, atol=1e-4)      # a pixel with itself

    def test_upsampling(self):
        flow = torch.tensor([1.5, -2.0]).view(1, 2, 1, 1).expand(1, 2, 6, 5).contiguous()
        up = networks.upsample(flow[:, :, 1:-1, 1:-1].contiguous(), torch.randn(1, 144, 4, 3))
        self.assertEqual(up.shape, (1, 2, 16, 12))
        inner = up[:, :, 4:-4, 4:-4]                                                   # away from the zero padding
        torch.testing.assert_close(inner, torch.tensor([6.0, -8.0]).view(1, 2, 1, 1).expand_as(inner), atol=1e-5, rtol=0)

    def test_shapes_and_saving(self):
        a, b = textured(2, 64), textured(2, 64, 1)
        for kind, count in (("refiner", 5), ("refiner-one-level", 5), ("direct", 1)):
            torch.manual_seed(0)
            model = networks.build(kind).eval()
            with torch.no_grad():
                flows = model(a, b, 5)
            self.assertEqual((len(flows), flows[-1].shape), (count, (2, 2, 64, 64)))
            with tempfile.TemporaryDirectory() as folder:
                networks.save(model, pathlib.Path(folder) / "m.pt", kind)
                again = networks.load(pathlib.Path(folder) / "m.pt")[0]
            with torch.no_grad():
                torch.testing.assert_close(again(a, b, 5)[-1], flows[-1])

    def test_loss_weighs_later_iterations_more(self):
        truth = torch.zeros(1, 2, 4, 4)
        self.assertAlmostEqual(networks.sequence_loss([truth + 1, truth + 2], truth, 0.5).item(), 0.5 * 1 + 2)

    def test_learns_to_follow_a_shift(self):
        torch.manual_seed(0)
        model = networks.build("refiner").train()
        optimiser = torch.optim.AdamW(model.parameters(), 1e-3)
        g = torch.Generator().manual_seed(0)

        def batch(n):
            image = textured(n, 64, int(torch.randint(0, 10 ** 6, (1,), generator=g)))
            shift = torch.randint(-6, 7, (n, 2), generator=g)
            moved = torch.stack([torch.roll(im, (int(dy), int(dx)), (1, 2)) for im, (dx, dy) in zip(image, shift)])
            return image, moved, shift.float().view(n, 2, 1, 1).expand(n, 2, 64, 64)
        for _ in range(200):                                                         # by 100 steps it has only begun to learn
            a, b, truth = batch(6)
            loss = networks.sequence_loss(model(a, b, 4), truth)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
        model.eval()
        a, b, truth = batch(12)
        with torch.no_grad():
            error = (model(a, b, 6)[-1] - truth).norm(dim=1)[:, 8:-8, 8:-8].mean().item()
        self.assertLess(error, 0.5 * truth.norm(dim=1).mean().item())


class Scoring(unittest.TestCase):
    def test_measure(self):
        truth = np.zeros((1, 2, 2, 2))
        truth[0, 0, 0], truth[0, 1, 1] = (10, 0), (100, 0)
        found = truth + np.array([[[[0, 0], [4, 0]], [[1, 0], [4, 0]]]])
        known = np.array([[[True, True], [False, True]]])
        hidden = np.array([[[False, True], [False, False]]])
        out = evaluate.measure(found, truth, known, hidden)
        self.assertAlmostEqual(out["error"], 8 / 3)
        self.assertAlmostEqual(out["off_by_3"], 1 / 3)                                  # 4 px off at speed 100 is under 5%
        self.assertEqual((out["error_0_to_5"], out["error_5_to_15"], out["error_15_to_more"]), (4.0, 0.0, 4.0))
        self.assertEqual((out["error_visible"], out["error_occluded"]), (2.0, 4.0))

    def test_classical_methods_follow_a_shift(self):
        image = (textured(1, 128)[0].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        moved = np.roll(image, (2, 3), (0, 1))
        for method in evaluate.CLASSICAL.values():
            flow = method(image, moved)[16:-16, 16:-16]
            np.testing.assert_allclose(flow.reshape(-1, 2).mean(0), [3, 2], atol=0.4)

    def test_network_flow_wrapper(self):
        torch.manual_seed(0)
        images = (textured(3, 64).permute(0, 2, 3, 1).numpy() * 255).astype(np.uint8)
        self.assertEqual(evaluate.network_flow(networks.build("direct").eval(), images, images, "cpu", batch=2).shape, (3, 64, 64, 2))


class RealData(unittest.TestCase):
    def test_flow_of_a_still_point_when_the_camera_moves(self):
        K = np.array([[100.0, 0, 50], [0, 100, 40], [0, 0, 1]])
        forward = np.eye(4)
        forward[2, 3] = -1.0                                                           # the camera moves 1 m ahead: points come 1 m closer
        points = np.array([[1.0, 0.5, 10.0], [1.0, 0.5, 20.0], [0.0, 0.0, 0.2], [100.0, 0.0, 10.0]])
        flow, known = kitti.flow_from_motion(points, K, forward, (100, 80))
        self.assertEqual(known.sum(), 2)                                               # one is too near, one outside the picture
        np.testing.assert_allclose(flow[45, 60], [100 / 9 - 10, 50 / 9 - 5], atol=1e-5)
        np.testing.assert_allclose(flow[42, 55], [100 / 19 - 5, 50 / 19 - 2.5], atol=1e-3)        # (55, 42.5) rounds to row 42
        near = np.array([[1.0, 0.5, 10.0], [2.0, 1.0, 20.0]])                          # both at pixel (60, 45): the near one wins
        np.testing.assert_allclose(kitti.flow_from_motion(near, K, forward, (100, 80))[0][45, 60], [100 / 9 - 10, 50 / 9 - 5], atol=1e-5)

    def test_resized_intrinsics(self):
        K = kitti.scaled_intrinsics(np.array([[700.0, 0, 600], [0, 700, 180], [0, 0, 1]]), (1200, 360), (400, 120))
        np.testing.assert_allclose(K, [[700 / 3, 0, 600.5 / 3 - 0.5], [0, 700 / 3, 180.5 / 3 - 0.5], [0, 0, 1]])


if __name__ == "__main__":
    unittest.main()
