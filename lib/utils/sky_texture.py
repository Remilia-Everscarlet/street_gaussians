"""Differentiable bilinear sky sampling on ROCm using only PyTorch."""

from functools import lru_cache

import torch
import torch.nn.functional as F


def cube_to_dir(s, x, y):
    if s == 0:   rx, ry, rz = torch.ones_like(x), -y, -x
    elif s == 1: rx, ry, rz = -torch.ones_like(x), -y, x
    elif s == 2: rx, ry, rz = x, torch.ones_like(x), y
    elif s == 3: rx, ry, rz = x, -torch.ones_like(x), -y
    elif s == 4: rx, ry, rz = x, -y, torch.ones_like(x)
    elif s == 5: rx, ry, rz = -x, -y, -torch.ones_like(x)
    return torch.stack((rx, ry, rz), dim=-1)


def _project(rays):
    """Project directions onto faces ordered +X, -X, +Y, -Y, +Z, -Z."""
    x, y, z = rays.unbind(-1)
    magnitude, axis = rays.abs().max(dim=-1)
    major = torch.where(axis == 0, x, torch.where(axis == 1, y, z))
    face = 2 * axis + (major < 0).long()
    scale = 0.5 / magnitude.clamp_min(torch.finfo(rays.dtype).tiny)
    s = torch.where(axis == 0, z, x)
    t = torch.where(axis == 1, z, y)
    half = torch.full_like(scale, 0.5)
    u = torch.addcmul(half, torch.where((face == 0) | (face == 5), -s, s), scale)
    v = torch.addcmul(half, torch.where(face == 2, t, -t), scale)
    return face, u, v, magnitude


@lru_cache(maxsize=2)
def _face_indices(size, device):
    # Pad each face with the adjacent face's texel indices, not its colors.
    # The mapping is independent of training updates and has no gradient.
    indices = torch.arange(6 * size * size, dtype=torch.int32, device=device)
    indices = F.pad(indices.view(6, size, size), (1, 1, 1, 1), value=-1)
    pos = (torch.arange(size, device=device) + 0.5) * (2.0 / size) - 1
    outer = torch.full_like(pos, 1 + 1 / size)
    x = torch.stack((-outer, outer, pos, pos))
    y = torch.stack((pos, pos, -outer, outer))
    rays = torch.stack([cube_to_dir(face, x, y) for face in range(6)])
    face, u, v, _ = _project(rays)
    adjacent = ((face * size + (v * size).long()) * size + (u * size).long()).int()
    indices[:, 1:-1, 0] = adjacent[:, 0]
    indices[:, 1:-1, -1] = adjacent[:, 1]
    indices[:, 0, 1:-1] = adjacent[:, 2]
    indices[:, -1, 1:-1] = adjacent[:, 3]
    return indices


def sample_cubemap(cubemap, rays):
    """Sample a [6, size, size, channels] map across face edges and corners."""
    size = cubemap.shape[1]
    indices = _face_indices(size, cubemap.device)
    face, u, v, magnitude = _project(rays)
    x, y = u * size - 0.5, v * size - 0.5
    x0, y0 = x.floor(), y.floor()
    ix, iy = x0.long() + 1, y0.long() + 1
    dx, dy = x - x0, y - y0
    taps = torch.stack((indices[face, iy, ix], indices[face, iy, ix + 1],
                        indices[face, iy + 1, ix], indices[face, iy + 1, ix + 1]), dim=-1)
    weights = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy),
                           (1 - dx) * dy, dx * dy), dim=-1)
    # At a corner the fourth tap is the mean of the three meeting faces.
    missing = torch.where(taps < 0, weights, 0.).sum(-1, keepdim=True)
    weights = torch.where(taps < 0, 0., weights + missing / 3)
    colors = cubemap.reshape(-1, cubemap.shape[-1])[taps]
    result = (colors * weights.unsqueeze(-1)).sum(-2)
    return torch.where(magnitude.unsqueeze(-1) > 0, result, 0.)


def sample_latlong(texture, uv):
    """Bilinear lookup with the default periodic texture boundary."""
    height, width = texture.shape[:2]
    u, v = uv.remainder(1).unbind(-1)
    x, y = u * width - 0.5, v * height - 0.5
    x0, y0 = x.floor(), y.floor()
    ix, iy = x0.long(), y0.long()
    ix1, iy1 = (ix + 1) % width, (iy + 1) % height
    dx, dy = (x - x0).unsqueeze(-1), (y - y0).unsqueeze(-1)
    top = torch.lerp(texture[iy, ix], texture[iy, ix1], dx)
    bottom = torch.lerp(texture[iy1, ix], texture[iy1, ix1], dx)
    return torch.lerp(top, bottom, dy)
