"""Minimal stand-in for open3d, covering only what GeoTransformer's KPConv kernel_points.py uses:
reading and writing the kernel-point .ply cache (binary little-endian float64 x, y, z).
The released open3d wheel needs libEGL, which a headless machine may lack. The kernel points read here are
model parameters and are overwritten by the checkpoint.
"""
import numpy as np


class utility:
    @staticmethod
    def Vector3dVector(points):
        return np.asarray(points, dtype=np.float64)


class geometry:
    class PointCloud:
        def __init__(self):
            self.points = np.zeros((0, 3))


class io:
    @staticmethod
    def read_point_cloud(path):
        data = open(path, "rb").read()
        end = data.index(b"end_header\n") + len(b"end_header\n")
        header = data[:end].decode()
        assert "binary_little_endian" in header and "property float64 x" in header, header
        count = int(next(l for l in header.splitlines() if l.startswith("element vertex")).split()[-1])
        pcd = geometry.PointCloud()
        pcd.points = np.frombuffer(data, dtype="<f8", count=3 * count, offset=end).reshape(count, 3)
        return pcd

    @staticmethod
    def write_point_cloud(path, pcd):
        points = np.asarray(pcd.points, dtype="<f8")
        header = ("ply\nformat binary_little_endian 1.0\nelement vertex %d\nproperty float64 x\n"
                  "property float64 y\nproperty float64 z\nend_header\n" % len(points))
        with open(path, "wb") as f:
            f.write(header.encode() + points.tobytes())
        return True
