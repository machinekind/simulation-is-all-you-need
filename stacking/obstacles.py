"""Obstacle keep-out for the REAL arm: Kinect depth -> obstacle distance field -> whole-arm clearance check.

Why: on 2026-11-29 a policy drove the TCP to the simulator's y bound (-17 cm) and the wrist camera scraped the wall.
Joint tracking error stayed in the free-motion range during the scrape, so contact sensing alone cannot prevent this;
the arm must be kept away from what the Kinect sees.

  ObstacleMap.from_depth(depth_m, T_rc, q6, table_z, ..., mirror_x)   at session start, arm folded at rest
      Kinect points -> robot frame (config/rig_camera_extrinsics.yaml, scripts/diag/calib_rig.py; libfreenect2 images
      are mirrored: mirror_x); removed: points within ARM_CLEAR of the arm's own surface (current joints, CAD model
      incl. the wrist camera), the base / shoulder cylinder (BASE_R, BASE_H), points below table_z + MIN_H (blocks /
      a short tower), voxels with < MIN_COUNT points and clusters < MIN_CLUSTER voxels. Occupied 1 cm columns are
      extruded down to the table (walls, frames and posts are vertical, the camera may see only their upper part);
      a Euclidean distance field is precomputed.
  ObstacleMap.carve(depth_m)                           every control step (HardwareRobot.observe)
      free-space carving: voxels a later frame sees THROUGH (3 frames) are deleted -- the arm's cables / flying pixels
      at map time and the posts extrusion built under them. Walls are never seen through.
  ObstacleMap.clearance(q6)                            per control step, for the commanded joints
      smallest distance between the moving links' surface (mesh vertices, 5 mm grid) and any obstacle voxel.
  SelfCollision.clearance(q6)                          per policy step (HardwareRobot.act), measured + commanded
      CAD distance of the distal links to the base and the shoulder link.

Offline checks: scripts/diag/obstacle_replay.py (replays recorded trials against the map).
The frame is the render-and-compare calibration frame, i.e. the CAD model driven by measured joints -- the same
model the check uses, so calibration and check agree.
"""
from __future__ import annotations

from dataclasses import dataclass

import mujoco
import numpy as np

VOXEL = 0.01          # m
MIN_H = 0.05          # m above the table: lower points may be blocks / the tower the policy must reach
ARM_CLEAR = 0.045     # m: depth points this close to the arm's own surface are the arm (or its cables). 4.5 cm, not
                      # 3: the Kinect reads the translucent printed arm ~2-3 cm too far (rig calibration 2026-11-29)
BASE_R, BASE_H = 0.11, 0.30   # m: cylinder around the base axis: base + shoulder swept by the pan joint (r <= 9.1 cm,
                      # z <= 12.7 cm in CAD) and the upper arm's root above it, + calibration tolerance. Depth there is
                      # always the robot itself (or its cables), never an obstacle the arm could avoid; leftovers of the
                      # upper arm at z 16-23 cm were extruded into fake posts on the 2026-11-29 rig map. Self-collision
                      # with base / shoulder is SelfCollision's job.
CARVE_BEYOND = 0.03   # m: carve() deletes a voxel when the depth along its pixel lies this far behind it ...
CARVE_FRAMES = 3      # ... in this many frames
MIN_COUNT = 6         # Kinect points per voxel (a 1 cm wall voxel at 1 m gets ~30, a 5 mm cable ~20; flying pixels at
                      # depth edges and the speckled invalid table area in front of the base give a few)
MIN_CLUSTER = 3       # voxels: smaller 26-connected clusters are dropped as noise before extrusion
BOX = np.array([[-0.30, 0.60], [-0.50, 0.50], [-0.05, 0.60]])   # mapped region (robot frame)


class ArmModel:
    """Surface points of the SO-101 CAD model (simulator scene, incl. wrist camera mount/board) for given joints."""

    def __init__(self, grid=0.005):
        from .camera import CameraModel, Intrinsics, look_at
        from .scene import build
        intr = Intrinsics(367.8, 367.8, 259.5, 209.9, 512, 424)
        cam = CameraModel(intr, look_at([0.2, -0.45, 0.58], [0.185, 0, 0.03]), (0, 0, 512, 424))
        self.m, self.ids = build(cam, n_blocks=0)
        self.d = mujoco.MjData(self.m)
        self.moving, self.static = [], []
        for g in range(self.m.ngeom):
            if self.m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or self.m.geom_dataid[g] < 0:
                continue
            body = self.m.geom_bodyid[g]
            mid = self.m.geom_dataid[g]
            a, n = self.m.mesh_vertadr[mid], self.m.mesh_vertnum[mid]
            v = self.m.mesh_vert[a:a + n].astype(np.float64)
            v = v[np.unique(np.floor(v / grid).astype(np.int64), axis=0, return_index=True)[1]]
            if body == 0:                                    # robot base (fixed to the world)
                name = mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
                if not name.startswith(("table", "wall", "floor", "distractor")):
                    self.static.append((g, v))
            else:
                self.moving.append((g, v))

    def points(self, q6, include_static=False):
        self.d.qpos[self.ids.qadr_arm] = np.asarray(q6, float)[:len(self.ids.qadr_arm)]
        mujoco.mj_kinematics(self.m, self.d)
        out = []
        for g, v in self.moving + (self.static if include_static else []):
            out.append(v @ self.d.geom_xmat[g].reshape(3, 3).T + self.d.geom_xpos[g])
        return np.concatenate(out)


def _surface_samples(m, g, spacing, rng):
    """Area-weighted surface samples (mesh frame) of mesh geom g, about one per spacing^2, plus all vertices."""
    mid = m.geom_dataid[g]
    va, vn, fa, fn = m.mesh_vertadr[mid], m.mesh_vertnum[mid], m.mesh_faceadr[mid], m.mesh_facenum[mid]
    V = m.mesh_vert[va:va + vn].astype(np.float64)
    F = m.mesh_face[fa:fa + fn]
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    n = int(np.ceil(area.sum() / spacing ** 2))
    idx = rng.choice(len(F), n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    return np.concatenate([V, a[idx] + u[:, None] * (b[idx] - a[idx]) + v[:, None] * (c[idx] - a[idx])])


class SelfCollision:
    """CAD self-collision check: the distal links (lower arm, wrist, gripper, moving jaw, wrist camera mount and
    board) against the fixed base and the shoulder (pan) link, plus the upper arm against the base.

    Replaces hw_eval's radius guard (gripper < 10.5 cm from the base axis below 9 cm height), which also blocked
    blocks close to the base that the arm can reach without touching itself.

    The fixed parts are voxelised (VOX) in their own body frames (base: world, shoulder: shoulder-link frame) and
    filled, so a point inside a part reads distance 0; the moving parts are surface samples (SPACING) in their body
    frames. clearance(q6) is a few transforms + grid lookups (~0.3 ms). Distances are conservative by one voxel.
    The real base clamps are not in the CAD model (they sit at the table edge behind/beside the base)."""

    VOX = 0.002
    SPACING = 0.003
    STATIC_BODIES = ("world", "shoulder_link")
    PAIRS = {"world": ("upper_arm_link", "lower_arm_link", "wrist_link", "gripper_link", "moving_jaw_so101_v1_link"),
             "shoulder_link": ("lower_arm_link", "wrist_link", "gripper_link", "moving_jaw_so101_v1_link")}

    def __init__(self, arm: "ArmModel | None" = None):
        from scipy.ndimage import binary_closing, binary_fill_holes, distance_transform_edt
        self.arm = arm or ArmModel()
        m, d = self.arm.m, self.arm.d
        rng = np.random.default_rng(0)
        d.qpos[:] = 0
        mujoco.mj_kinematics(m, d)

        def body_frame_pts(g, spacing):
            P = _surface_samples(m, g, spacing, rng) @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            b = m.geom_bodyid[g]
            return (P - d.xpos[b]) @ d.xmat[b].reshape(3, 3), b       # world -> body frame

        body_id = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b): b for b in range(m.nbody)}
        arm_geoms = [g for g in range(m.ngeom) if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
                     and m.geom_dataid[g] >= 0
                     and not (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(
                         ("table", "wall", "floor", "distractor"))]
        self.fields = {}
        for name in self.STATIC_BODIES:
            b = body_id[name]
            P = np.concatenate([body_frame_pts(g, self.VOX / 2)[0] for g in arm_geoms if m.geom_bodyid[g] == b])
            lo = P.min(0) - 0.03
            shape = np.ceil((P.max(0) + 0.03 - lo) / self.VOX).astype(int) + 1
            occ = np.zeros(shape, bool)
            occ[tuple(np.floor((P - lo) / self.VOX).astype(int).T)] = True
            occ = binary_fill_holes(binary_closing(occ, iterations=1))
            self.fields[name] = (b, lo, distance_transform_edt(~occ) * self.VOX)
        self.moving = {}
        for name in set(sum(self.PAIRS.values(), ())):
            b = body_id[name]
            P = np.concatenate([body_frame_pts(g, self.SPACING)[0] for g in arm_geoms if m.geom_bodyid[g] == b])
            P = P[np.unique(np.floor(P / self.SPACING).astype(np.int64), axis=0, return_index=True)[1]]
            self.moving[name] = (b, P)

    def clearance(self, q6):
        """(min distance in m, moving-body name, static-body name, world point) over all checked pairs."""
        m, d = self.arm.m, self.arm.d
        q6 = np.asarray(q6, float)
        d.qpos[self.arm.ids.qadr_arm[:len(q6)]] = q6[:len(self.arm.ids.qadr_arm)]
        mujoco.mj_kinematics(m, d)
        best = (9.9, "", "", np.zeros(3))
        for sname, mnames in self.PAIRS.items():
            sb, lo, dist = self.fields[sname]
            Rs, ps = d.xmat[sb].reshape(3, 3), d.xpos[sb]
            for mname in mnames:
                mb, P = self.moving[mname]
                W = P @ d.xmat[mb].reshape(3, 3).T + d.xpos[mb]
                L = (W - ps) @ Rs
                i = np.floor((L - lo) / self.VOX).astype(int)
                inside = ((i >= 0) & (i < np.array(dist.shape))).all(1)
                if not inside.any():
                    continue
                dv = dist[tuple(i[inside].T)] - self.VOX               # conservative by one voxel
                k = int(np.argmin(dv))
                if dv[k] < best[0]:
                    best = (float(max(dv[k], 0.0)), mname, sname, W[inside][k])
        return best


@dataclass
class ObstacleMap:
    dist: np.ndarray          # distance (m) from each voxel centre to the nearest obstacle voxel
    occ: np.ndarray
    origin: np.ndarray
    arm: ArmModel
    table_z: float
    cam: tuple | None = None          # (T_rc, fx, fy, cx, cy, mirror_x) of from_depth, for carve()
    free: np.ndarray | None = None    # per-voxel count of frames that saw THROUGH it (carve)

    @classmethod
    def from_points(cls, P, q6, table_z, arm: ArmModel | None = None):
        from scipy.ndimage import distance_transform_edt
        from scipy.spatial import cKDTree
        arm = arm or ArmModel()
        P = P[np.isfinite(P).all(1)]
        P = P[((P >= BOX[:, 0]) & (P < BOX[:, 1])).all(1)]
        own = arm.points(q6, include_static=True)
        near, _ = cKDTree(own).query(P, distance_upper_bound=ARM_CLEAR)
        P = P[~np.isfinite(near)]                           # not the arm itself
        P = P[~((np.hypot(P[:, 0], P[:, 1]) < BASE_R) & (P[:, 2] < BASE_H))]   # not the base / shoulder
        P = P[P[:, 2] > table_z + MIN_H]
        shape = np.ceil((BOX[:, 1] - BOX[:, 0]) / VOXEL).astype(int)
        idx = np.floor((P - BOX[:, 0]) / VOXEL).astype(int)
        cnt = np.zeros(shape, np.int32)
        np.add.at(cnt, tuple(idx.T), 1)
        occ = cnt >= MIN_COUNT
        if occ.any():
            from scipy.ndimage import label
            lab, n = label(occ, structure=np.ones((3, 3, 3)))
            size = np.bincount(lab.ravel())
            occ &= size[lab] >= MIN_CLUSTER
        kt = int(np.floor((table_z - BOX[2, 0]) / VOXEL))
        col = occ.any(2)
        for k in range(max(kt, 0), shape[2]):               # extrude occupied columns down to the table
            top_ok = occ[:, :, k:].any(2)
            occ[:, :, k] |= col & top_ok
        dist = distance_transform_edt(~occ) * VOXEL if occ.any() else np.full(shape, 9.9)
        return cls(dist=dist, occ=occ, origin=BOX[:, 0].copy(), arm=arm, table_z=table_z)

    @classmethod
    def from_depth(cls, depth_m, T_rc, q6, table_z, fx, fy, cx, cy, arm: ArmModel | None = None, mirror_x=False):
        """mirror_x: libfreenect2 delivers left-right mirrored images; the rig calibration (calib_rig.py) is solved
        on the un-mirrored image (flip columns, cx -> w-1-cx), and the yaml says so (extrinsics.mirror_x)."""
        h, w = depth_m.shape
        cam0 = (np.asarray(T_rc, float), fx, fy, cx, cy, mirror_x)
        if mirror_x:
            depth_m, cx = depth_m[:, ::-1], (w - 1) - cx
        u, v = np.meshgrid(np.arange(w), np.arange(h))
        z = depth_m.astype(np.float64)
        ok = z > 0
        Pc = np.stack([(u - cx) / fx * z, (v - cy) / fy * z, z], -1)[ok]
        P = Pc @ T_rc[:3, :3].T + T_rc[:3, 3]
        m = cls.from_points(P, q6, table_z, arm)
        m.cam = cam0
        return m

    def carve(self, depth_m, beyond=CARVE_BEYOND, need=CARVE_FRAMES):
        """Free-space carving with a later depth frame (same camera): an occupied voxel whose pixel shows a surface
        more than `beyond` BEHIND the voxel centre was seen through; after `need` such frames it is deleted.
        Removes what the map-time frame could not separate from the arm (its cables, flying pixels, depth bias)
        once the arm has moved away, and the fake posts that extrusion built under them. Walls, furniture and the
        tower are never seen through, so they stay. Returns the number of voxels removed (distance field updated)."""
        from scipy.ndimage import distance_transform_edt
        if self.cam is None or not self.occ.any():
            return 0
        T, fx, fy, cx, cy, mirror_x = self.cam
        h, w = depth_m.shape
        if mirror_x:
            depth_m, cx = depth_m[:, ::-1], (w - 1) - cx
        if self.free is None:
            self.free = np.zeros(self.occ.shape, np.uint8)
        idx = np.argwhere(self.occ)
        X = idx * VOXEL + self.origin + VOXEL / 2
        Pc = (X - T[:3, 3]) @ T[:3, :3]                       # robot -> camera
        z = Pc[:, 2]
        u = np.round(fx * Pc[:, 0] / np.maximum(z, 1e-6) + cx).astype(int)
        v = np.round(fy * Pc[:, 1] / np.maximum(z, 1e-6) + cy).astype(int)
        ok = (z > 0.3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        dm = np.zeros(len(X))
        dm[ok] = depth_m[v[ok], u[ok]]
        through = ok & (dm > 0) & (dm > z + beyond)
        if not through.any():
            return 0
        sel = tuple(idx[through].T)
        self.free[sel] = np.minimum(self.free[sel] + 1, 255)
        gone = self.occ & (self.free >= need)
        n = int(gone.sum())
        if n:
            self.occ &= ~gone
            self.dist = distance_transform_edt(~self.occ) * VOXEL if self.occ.any() else np.full(self.occ.shape, 9.9)
        return n

    def lookup(self, X):
        i = np.floor((X - self.origin) / VOXEL).astype(int)
        inside = ((i >= 0) & (i < np.array(self.dist.shape))).all(1)
        out = np.full(len(X), 9.9)
        out[inside] = self.dist[tuple(i[inside].T)]
        return out

    def clearance(self, q6):
        """(min distance in m, arm point closest to an obstacle) for joints q6."""
        X = self.arm.points(q6)
        d = self.lookup(X)
        k = int(np.argmin(d))
        return float(d[k]), X[k]

    def obstacle_points(self):
        return np.argwhere(self.occ) * VOXEL + self.origin + VOXEL / 2
