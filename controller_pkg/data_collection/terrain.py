"""Ground height and obstacle map of the competition arena.

Used by the data collectors to drop the robot just above the real ground
instead of inside a hill (which makes the ODE physics engine blow up and
crashes Gazebo). Built from world_pkg's terrain mesh and fast_empty.sdf.
"""
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from ament_index_python.packages import get_package_share_directory

RES = 0.02                       # grid cell size, m
X0, X1, Y0, Y1 = -6.0, 6.0, -3.0, 3.0
WALL_MARGIN = 0.3                # keep this far from the outer walls
PIT_Z = -0.06                    # ground below this = the lake pit
OBSTACLE_RADIUS = {'tree_oak': 0.35, 'tree_fir': 0.35, 'tree_poly': 0.5,
                   'tunnel': 0.75, 'muscle_car': 0.45, 'wind_sock': 0.2}


def _world_dir():
    return Path(get_package_share_directory('world_pkg')) / 'world'


def _load_triangles():
    """Terrain triangles in world coordinates, shape (n, 3, 3)."""
    world = _world_dir()
    sdf = (world / 'models' / 'terrain' / 'terrain.sdf').read_text()
    scale = float(re.search(r'<scale>([\d.]+)', sdf).group(1))
    world_sdf = (world / 'fast_empty.sdf').read_text()
    pose = re.search(r'models/terrain</uri>.*?<pose>(.*?)</pose>',
                     world_sdf, re.S).group(1).split()
    yaw = float(pose[5])

    ns = {'c': 'http://www.collada.org/2005/11/COLLADASchema'}
    root = ET.parse(world / 'models' / 'terrain' / 'assets' /
                    'Terrain_2023_v2.dae').getroot()
    tris = []
    for mesh in root.iterfind('.//c:mesh', ns):
        pos = next(fa for fa in mesh.iterfind('.//c:float_array', ns)
                   if 'position' in fa.get('id'))
        verts = np.array(pos.text.split(), float).reshape(-1, 3) * scale
        c, s = math.cos(yaw), math.sin(yaw)
        verts = verts @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        for prim in list(mesh.iterfind('c:triangles', ns)) + \
                list(mesh.iterfind('c:polylist', ns)):
            stride = max(int(i.get('offset')) for i in
                         prim.iterfind('c:input', ns)) + 1
            vin = next(i for i in prim.iterfind('c:input', ns)
                       if i.get('semantic') == 'VERTEX')
            idx = np.array(prim.find('c:p', ns).text.split(), int)
            idx = idx[int(vin.get('offset'))::stride].reshape(-1, 3)
            tris.append(verts[idx])
    return np.concatenate(tris)


class ArenaMap:

    def __init__(self):
        nx = int((X1 - X0) / RES) + 1
        ny = int((Y1 - Y0) / RES) + 1
        self.height = np.full((nx, ny), np.nan)
        gx = X0 + np.arange(nx) * RES
        gy = Y0 + np.arange(ny) * RES
        for t in _load_triangles():
            (ax, ay, az), (bx, by, bz), (cx, cy, cz) = t
            i0 = max(int((min(ax, bx, cx) - X0) / RES), 0)
            i1 = min(int((max(ax, bx, cx) - X0) / RES) + 1, nx - 1)
            j0 = max(int((min(ay, by, cy) - Y0) / RES), 0)
            j1 = min(int((max(ay, by, cy) - Y0) / RES) + 1, ny - 1)
            if i1 < i0 or j1 < j0:
                continue
            px, py = np.meshgrid(gx[i0:i1 + 1], gy[j0:j1 + 1], indexing='ij')
            det = (by - cy) * (ax - cx) + (cx - bx) * (ay - cy)
            if abs(det) < 1e-12:
                continue
            l1 = ((by - cy) * (px - cx) + (cx - bx) * (py - cy)) / det
            l2 = ((cy - ay) * (px - cx) + (ax - cx) * (py - cy)) / det
            l3 = 1 - l1 - l2
            inside = (l1 >= -1e-6) & (l2 >= -1e-6) & (l3 >= -1e-6)
            z = l1 * az + l2 * bz + l3 * cz
            block = self.height[i0:i1 + 1, j0:j1 + 1]
            upd = inside & ~(block >= z)          # keep the highest surface
            block[upd] = z[upd]

        self.obstacles = []
        world_sdf = (_world_dir() / 'fast_empty.sdf').read_text()
        for inc in re.findall(r'<include>(.*?)</include>', world_sdf, re.S):
            name = re.search(r'<uri>(.*?)</uri>', inc).group(1).split('/')[-1]
            pose = re.search(r'<pose>(.*?)</pose>', inc)
            if name in OBSTACLE_RADIUS and pose:
                x, y = (float(v) for v in pose.group(1).split()[:2])
                self.obstacles.append((x, y, OBSTACLE_RADIUS[name]))

    def ground_z(self, x, y):
        """Highest terrain point within the robot footprint, or None."""
        i = int(round((x - X0) / RES))
        j = int(round((y - Y0) / RES))
        r = 6                                   # +-12 cm
        if not (r <= i < self.height.shape[0] - r and
                r <= j < self.height.shape[1] - r):
            return None
        patch = self.height[i - r:i + r + 1, j - r:j + r + 1]
        return None if np.isnan(patch).all() else float(np.nanmax(patch))

    def min_z(self, x, y, r=6):
        i = int(round((x - X0) / RES))
        j = int(round((y - Y0) / RES))
        patch = self.height[max(i - r, 0):i + r + 1, max(j - r, 0):j + r + 1]
        return float(np.nanmin(patch)) if not np.isnan(patch).all() \
            else -1.0

    def slope(self, x, y):
        """Rough terrain slope (radians) under the robot."""
        zs = [self.ground_z(x + dx, y + dy)
              for dx, dy in ((0.12, 0), (-0.12, 0), (0, 0.12), (0, -0.12))]
        if None in zs:
            return math.pi / 2
        return math.atan(max(abs(zs[0] - zs[1]), abs(zs[2] - zs[3])) / 0.24)

    def free(self, x, y, keep_out=()):
        """True if (x, y) is a safe spot to drop the robot."""
        if not (-6 + WALL_MARGIN < x < 6 - WALL_MARGIN and
                -2.75 + WALL_MARGIN < y < 2.75 - WALL_MARGIN):
            return False
        if self.min_z(x, y, r=10) < PIT_Z:      # in/at the edge of the lake
            return False
        for ox, oy, r in list(self.obstacles) + list(keep_out):
            if math.hypot(x - ox, y - oy) < r:
                return False
        return self.ground_z(x, y) is not None
