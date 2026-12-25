"""A test on real driving: KITTI raw frames, with the true flow of everything that stands still.

For a LiDAR point at X in the camera at frame t, and the camera's known motion to frame t + 1, the point's image moves
from K X to K (R X + T). That is exact for buildings, road and parked cars, and wrong for anything that moves itself.
"""

from __future__ import annotations

import pathlib

import cv2
import numpy as np


def read_values(path):
    values = {}
    for line in pathlib.Path(path).read_text().splitlines():
        key, _, rest = line.partition(":")
        try:
            values[key.strip()] = np.array([float(x) for x in rest.split()])
        except ValueError:
            continue
    return values


def translation(t):
    T = np.eye(4)
    T[:3, 3] = t
    return T


def scaled_intrinsics(K, from_size, to_size):
    """K for an image resized from (w, h) to (w', h'), with pixel centres at whole numbers."""
    sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    K = K.copy()
    K[0, 0], K[1, 1] = K[0, 0] * sx, K[1, 1] * sy
    K[0, 2], K[1, 2] = (K[0, 2] + 0.5) * sx - 0.5, (K[1, 2] + 0.5) * sy - 0.5
    return K


def flow_from_motion(points, K, motion, size):
    """points (n, 3) in the camera at frame t; motion (4, 4): frame t coordinates to frame t + 1 coordinates.
    Returns (flow (h, w, 2), known (h, w)): at each pixel the flow of the nearest point that projects there."""
    width, height = size
    X = points.T
    X2 = motion[:3, :3] @ X + motion[:3, 3:]
    ahead = (X[2] > 0.5) & (X2[2] > 0.5)
    X, X2 = X[:, ahead], X2[:, ahead]
    u1, u2 = K @ X, K @ X2
    u1, u2 = u1[:2] / u1[2], u2[:2] / u2[2]
    col, row = np.round(u1[0]).astype(int), np.round(u1[1]).astype(int)
    inside = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    order = np.argsort(-X[2][inside])                                             # far first, so that the nearest is written last
    col, row, move = col[inside][order], row[inside][order], (u2 - u1).T[inside][order]
    flow, known = np.zeros((height, width, 2), np.float32), np.zeros((height, width), bool)
    flow[row, col], known[row, col] = move, True
    return flow, known


class Drive:
    def __init__(self, folder, calib_folder, poses_file, size=(416, 128)):
        self.folder, self.size = pathlib.Path(folder), tuple(size)
        cam, velo = read_values(pathlib.Path(calib_folder) / "calib_cam_to_cam.txt"), read_values(pathlib.Path(calib_folder) / "calib_velo_to_cam.txt")
        P2 = cam["P_rect_02"].reshape(3, 4)
        K = P2[:, :3].copy()
        t2 = np.linalg.solve(K, P2[:, 3])
        rect, to_cam = np.eye(4), np.eye(4)
        rect[:3, :3] = cam["R_rect_00"].reshape(3, 3)
        to_cam[:3, :3], to_cam[:3, 3] = velo["R"].reshape(3, 3), velo["T"]
        self.velo_to_left = translation(t2) @ rect @ to_cam
        self.K = scaled_intrinsics(K, tuple(int(v) for v in cam["S_rect_02"]), self.size)
        rows = np.loadtxt(poses_file).reshape(-1, 3, 4)
        poses = np.tile(np.eye(4), (len(rows), 1, 1))
        poses[:, :3] = rows
        self.poses = poses @ translation(-t2)                                     # left colour camera to world

    def image(self, index):
        picture = cv2.imread(str(self.folder / "image_02" / "data" / f"{index:010d}.png"))
        return cv2.cvtColor(cv2.resize(picture, self.size, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

    def pair(self, index):
        """(frame t, frame t + 1, true flow of static things (h, w, 2), where it is known (h, w))."""
        points = np.fromfile(self.folder / "velodyne_points" / "data" / f"{index:010d}.bin", dtype=np.float32).reshape(-1, 4)[:, :3]
        points = (self.velo_to_left[:3, :3] @ points.T + self.velo_to_left[:3, 3:]).T
        motion = np.linalg.inv(self.poses[index + 1]) @ self.poses[index]
        return (self.image(index), self.image(index + 1), *flow_from_motion(points, self.K, motion, self.size))
