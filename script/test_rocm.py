"""Check the local KNN extension and differentiable sky sampling on an AMD GPU."""

import unittest

import torch

from lib.utils.sky_texture import cube_to_dir, sample_cubemap, sample_latlong


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "Requires ROCm")
class RocmTest(unittest.TestCase):
    def test_nearest_neighbors(self):
        from simple_knn._C import distCUDA2

        torch.manual_seed(123)
        points = torch.randn(2051, 3, device="cuda")
        self.assertEqual(distCUDA2(points[:0]).numel(), 0)
        dists = torch.cdist(points, points, compute_mode="donot_use_mm_for_euclid_dist")
        reference = dists.topk(4, largest=False).values[:, 1:].square().mean(1)
        torch.testing.assert_close(distCUDA2(points), reference, rtol=1e-5, atol=1e-6)

    def test_cubemap_orientation(self):
        size = 8
        coords = (torch.arange(size, device="cuda") + 0.5) * 2 / size - 1
        y, x = torch.meshgrid(coords, coords, indexing="ij")
        directions = torch.stack([cube_to_dir(i, x, y) for i in range(6)])
        texture = torch.rand(6, size, size, 3, device="cuda")
        torch.testing.assert_close(sample_cubemap(texture, directions), texture)

    def test_cubemap_seams_and_gradients(self):
        colors = torch.eye(6, device="cuda", requires_grad=True)
        texture = colors[:, None, None].expand(-1, 8, 8, -1)
        rays = colors.new_tensor([[1, 1, 0], [1, 1, 1], [-1, -1, -1], [0, 0, 0]],
                                 requires_grad=True)
        result = sample_cubemap(texture, rays)
        expected = torch.stack([colors[[0, 2]].mean(0), colors[::2].mean(0),
                                colors[1::2].mean(0), torch.zeros_like(colors[0])])
        torch.testing.assert_close(result, expected)
        result[:, 0].sum().backward()
        self.assertTrue(torch.isfinite(rays.grad).all())
        self.assertGreater(rays.grad[0].abs().sum().item(), 0.)
        torch.testing.assert_close(colors.grad[:, 0], expected.detach().sum(0))

    def test_periodic_latlong(self):
        image = torch.arange(4., device="cuda").view(2, 2, 1).requires_grad_()
        uv = image.new_tensor([[0., 0.], [1., 1.], [0.25, 0.25], [-0.25, 0.75]])
        result = sample_latlong(image, uv)
        torch.testing.assert_close(result[:, 0], image.new_tensor([1.5, 1.5, 0., 3.]))
        result.sum().backward()
        torch.testing.assert_close(image.grad.flatten(), image.new_tensor([1.5, 0.5, 0.5, 1.5]))


if __name__ == "__main__":
    if not torch.version.hip or not torch.cuda.is_available():
        raise SystemExit("No ROCm GPU available.")
    unittest.main(verbosity=2)
