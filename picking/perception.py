"""Class-agnostic Orbbec RGB-D high-scan fusion, table RANSAC, box detection, and 3D antipodal grasp synthesis.

Zero assumptions about object color or shape: works on baubles, stars, bells, trees, candy canes, gifts, pinecones,
snowmen, or arbitrary unseen household objects.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import cv2
import numpy as np
from scipy.ndimage import binary_dilation, label, median_filter

from .orbbec import OrbbecFrame, backproject_frame

# Workspace heightmap grid covering the SO-101 reachable table + storage box
HM_X = (0.075, 0.315)
HM_Y = (-0.200, 0.200)
HM_RES = 0.0025  # 2.5 mm/cell

# Pickable reach bounds for SO-101 top-down grasps
PICK_X = (0.105, 0.275)
PICK_Y = (-0.170, 0.170)
PICK_R = (0.115, 0.285)


@dataclass
class TablePlane:
    normal: np.ndarray   # (3,) unit normal pointing +z
    d: float             # plane equation: normal . p + d = 0

    def height(self, pts: np.ndarray) -> np.ndarray:
        return np.einsum("ij,j->i", pts, self.normal) + self.d

    def z_at(self, x: float, y: float) -> float:
        return float(-(self.normal[0] * x + self.normal[1] * y + self.d) / self.normal[2])


@dataclass
class HeightMap:
    H: np.ndarray          # (nx, ny) float32 height above table in m (-1 = unseen)
    rgb: np.ndarray        # (nx, ny, 3) uint8 average/top color
    count: np.ndarray      # (nx, ny) int32 point count
    plane: TablePlane
    x0: float = HM_X[0]
    y0: float = HM_Y[0]
    res: float = HM_RES

    def xy_to_ij(self, x: float, y: float) -> tuple[int, int]:
        return int((x - self.x0) / self.res), int((y - self.y0) / self.res)

    def ij_to_xy(self, ij: np.ndarray) -> np.ndarray:
        ij = np.asarray(ij, dtype=np.float64)
        return np.stack([self.x0 + (ij[..., 0] + 0.5) * self.res,
                         self.y0 + (ij[..., 1] + 0.5) * self.res], axis=-1)


@dataclass
class DetectedBox:
    center_xy: np.ndarray
    inner_min_xy: np.ndarray
    inner_max_xy: np.ndarray
    outer_min_xy: np.ndarray
    outer_max_xy: np.ndarray
    rim_h: float
    mask: np.ndarray       # (nx, ny) bool mask of full box footprint (walls + interior)


@dataclass
class GraspCandidate:
    xy: np.ndarray         # (2,) grasp center in robot frame
    z_grasp: float         # TCP height in robot frame (world z)
    h_top: float           # object max height above table
    yaw: float             # tool yaw (rad in [-pi/2, pi/2)): direction ALONG finger pads (closing is perpendicular)
    width_m: float         # object width across closing axis (m)
    open_width_m: float    # recommended pre-grasp jaw gap (m)
    score: float
    obj_id: int = 0
    area_cm2: float = 0.0
    pad_clear_m: float = 0.0


@dataclass
class DetectedObject:
    obj_id: int
    centroid_xy: np.ndarray
    h_max: float
    area_cm2: float
    mask: np.ndarray
    mean_rgb: np.ndarray
    grasp: GraspCandidate | None = None


def fit_table_plane(pts: np.ndarray, n_iters: int = 120, inlier_tol: float = 0.0035,
                    seed: int = 0) -> TablePlane:
    """RANSAC plane fit on the lowest band of fused 3D points (handles zip-tie mount tilt & z-offset!)."""
    if len(pts) < 50:
        return TablePlane(np.array([0.0, 0.0, 1.0]), 0.0)
    # Table sits near z ~ 0 in robot frame (filter out below-table drop-offs at table edges!)
    pts_above = pts[pts[:, 2] >= -0.028]
    if len(pts_above) < 50:
        pts_above = pts
    z_low = float(np.percentile(pts_above[:, 2], 15))
    cand = pts_above[(pts_above[:, 2] >= z_low - 0.015) & (pts_above[:, 2] <= z_low + 0.025)]
    if len(cand) < 50:
        cand = pts
    if len(cand) > 6000:
        rng = np.random.default_rng(seed)
        cand = cand[rng.choice(len(cand), 6000, replace=False)]

    rng = np.random.default_rng(seed)
    best_inliers = -1
    best_plane = (np.array([0.0, 0.0, 1.0]), -float(np.median(cand[:, 2])))

    for _ in range(n_iters):
        idx = rng.choice(len(cand), 3, replace=False)
        p0, p1, p2 = cand[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-6:
            continue
        n = n / norm
        if n[2] < 0:
            n = -n
        if n[2] < 0.94:  # table is nearly horizontal (< ~20 deg tilt even with wild zip-tie error)
            continue
        d = -float(n @ p0)
        dist = np.abs(np.einsum("ij,j->i", cand, n) + d)
        nin = int(np.sum(dist < inlier_tol))
        if nin > best_inliers:
            best_inliers = nin
            best_plane = (n, d)

    # Refine by least-squares SVD on all inliers
    n0, d0 = best_plane
    inl = cand[np.abs(np.einsum("ij,j->i", cand, n0) + d0) < inlier_tol]
    if len(inl) >= 20:
        mu = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - mu, full_matrices=False)
        n = vt[-1]
        if n[2] < 0:
            n = -n
        d = -float(n @ mu)
        return TablePlane(n, d)
    return TablePlane(n0, d0)


def build_heightmap(frames: list[OrbbecFrame], plane: TablePlane | None = None,
                    max_world_z: float = 0.095, min_cam_z: float = 0.135,
                    stride: int = 1, per_frame_plane: bool = False) -> HeightMap:
    """Fuse one or more Orbbec RGB-D frames into a metric 2.5D heightmap in the robot frame.

    When `per_frame_plane=True`, each frame fits its own RANSAC table plane before fusing heights —
    completely eliminating multi-pan table tilt artifacts caused by uncalibrated zip-tie mount angles!
    """
    all_pts = []
    all_rgb = []
    all_h = []
    last_plane = plane
    for fr in frames:
        pts, rgb = backproject_frame(fr, stride=stride, min_z_cam=min_cam_z, max_z_cam=0.80)
        if len(pts) == 0:
            continue
        m = (
            (pts[:, 0] >= HM_X[0]) & (pts[:, 0] < HM_X[1]) &
            (pts[:, 1] >= HM_Y[0]) & (pts[:, 1] < HM_Y[1]) &
            (pts[:, 2] >= -0.05) & (pts[:, 2] <= max_world_z)
        )
        if np.any(m):
            pm, cm = pts[m], rgb[m]
            all_pts.append(pm)
            all_rgb.append(cm)
            if per_frame_plane:
                pl_i = fit_table_plane(pm)
                last_plane = pl_i
                all_h.append(pl_i.height(pm))

    nx = int(round((HM_X[1] - HM_X[0]) / HM_RES))
    ny = int(round((HM_Y[1] - HM_Y[0]) / HM_RES))

    if not all_pts:
        pl = plane or TablePlane(np.array([0.0, 0.0, 1.0]), 0.0)
        return HeightMap(np.full((nx, ny), -1.0, np.float32),
                         np.zeros((nx, ny, 3), np.uint8),
                         np.zeros((nx, ny), np.int32), pl)

    P = np.concatenate(all_pts, axis=0)
    C = np.concatenate(all_rgb, axis=0)
    if per_frame_plane:
        plane = last_plane or fit_table_plane(P)
        h = np.concatenate(all_h, axis=0)
    else:
        if plane is None:
            plane = fit_table_plane(P)
        h = plane.height(P)
    # Keep points from -1.5 cm to +max_world_z above table
    ok = (h > -0.015) & (h < max(0.095, max_world_z))
    P, C, h = P[ok], C[ok], h[ok]

    ix = np.clip(((P[:, 0] - HM_X[0]) / HM_RES).astype(np.int32), 0, nx - 1)
    iy = np.clip(((P[:, 1] - HM_Y[0]) / HM_RES).astype(np.int32), 0, ny - 1)

    H = np.full((nx, ny), -1.0, dtype=np.float32)
    count = np.zeros((nx, ny), dtype=np.int32)
    np.add.at(count, (ix, iy), 1)
    np.maximum.at(H, (ix, iy), h.astype(np.float32))

    # Color of the highest point in each cell
    flat_idx = ix * ny + iy
    order = np.argsort(h)  # ascending so highest overwrites last
    rgb_grid = np.zeros((nx * ny, 3), dtype=np.uint8)
    rgb_grid[flat_idx[order]] = C[order]
    rgb_grid = rgb_grid.reshape(nx, ny, 3)

    # Mild 3x3 median filter on seen cells to suppress single-pixel stereo noise spikes
    seen = H > -0.5
    if np.any(seen):
        H_fill = np.where(seen, H, 0.0)
        H_med = median_filter(H_fill, size=3)
        H = np.where(seen, H_med, -1.0).astype(np.float32)

    return HeightMap(H=H, rgb=rgb_grid, count=count, plane=plane)


def detect_storage_box(hm: HeightMap, hint_center_xy: np.ndarray | None = None) -> DetectedBox | None:
    """Detect an open-top storage box (square, rect, rotated, or octagonal/round bowl) from pure depth heightmap."""
    H = hm.H
    nx, ny = H.shape
    tall = H > 0.018  # box walls stand >= 1.8 cm above table (catches 2.2 cm low-wall randomized boxes too!)
    # Bridge small stereo depth-shadow gaps (unseen cells H < -0.5) between tall box walls (> 3 cm)
    # without ever merging separate tabletop objects across flat table cells!
    tall_rim = (H > 0.030).astype(np.uint8)
    unseen = H < -0.5
    if np.any(unseen) and np.any(tall_rim):
        br_r = max(2, int(round(0.035 / hm.res)))
        br_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * br_r + 1, 2 * br_r + 1))
        closed_rim = cv2.morphologyEx(tall_rim, cv2.MORPH_CLOSE, br_ker).astype(bool)
        tall_conn = tall | (closed_rim & unseen)
    else:
        tall_conn = tall
    lab, n = label(tall_conn)

    def _eval_candidate(comp_mask: np.ndarray) -> tuple[float, DetectedBox] | None:
        cells = np.argwhere(comp_mask)
        if len(cells) < 55:
            return None
        i0, j0 = cells.min(axis=0)
        i1, j1 = cells.max(axis=0)
        sx = (i1 - i0 + 1) * hm.res
        sy = (j1 - j0 + 1) * hm.res
        # Box outer walls span ~7.2 to 28 cm in both x and y (handles sim & real household boxes / bowls!)
        if not (0.072 <= sx <= 0.285 and 0.072 <= sy <= 0.285):
            return None
        pad_c = max(2, int(round(0.015 / hm.res)))
        if i1 - i0 <= 2 * pad_c or j1 - j0 <= 2 * pad_c:
            return None
        hull_pts = cv2.convexHull(cells[:, ::-1].astype(np.int32))
        hull_mask = np.zeros((nx, ny), dtype=np.uint8)
        cv2.fillConvexPoly(hull_mask, hull_pts, 1)
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad_c + 1, 2 * pad_c + 1))
        int_mask = cv2.erode(hull_mask, ker).astype(bool)
        if int(int_mask.sum()) < 20:
            return None
        seen_int = H[int_mask & (H > -0.5)]
        if seen_int.size < 16:
            return None
        rim_h = float(np.percentile(H[comp_mask], 85))
        low_frac = float(np.mean(seen_int < rim_h - 0.010))
        if low_frac < 0.25:
            return None
        int_cells = np.argwhere(int_mask)
        center_xy = hm.ij_to_xy(int_cells.mean(axis=0))
        score = float(hull_mask.sum()) * (hm.res ** 2) * (0.5 + low_frac)
        if hint_center_xy is not None:
            dist = float(np.linalg.norm(center_xy - np.asarray(hint_center_xy)))
            if dist > 0.10:
                return None
            score -= 0.05 * dist
        outer_min = hm.ij_to_xy(np.array([i0, j0])) - hm.res * 0.5
        outer_max = hm.ij_to_xy(np.array([i1, j1])) + hm.res * 0.5
        int_xy = hm.ij_to_xy(int_cells)
        inner_min = int_xy.min(axis=0)
        inner_max = int_xy.max(axis=0)
        m_pad = max(1, int(round(0.012 / hm.res)))
        dker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * m_pad + 1, 2 * m_pad + 1))
        mask = cv2.dilate(hull_mask, dker).astype(bool)
        return score, DetectedBox(
            center_xy=center_xy,
            inner_min_xy=inner_min,
            inner_max_xy=inner_max,
            outer_min_xy=outer_min,
            outer_max_xy=outer_max,
            rim_h=rim_h,
            mask=mask,
        )

    best = None
    best_score = -1.0
    wall_comps: list[np.ndarray] = []
    for k in range(1, n + 1):
        comp_seen = (lab == k) & tall
        res = _eval_candidate(comp_seen)
        if res is not None and res[0] > best_score:
            best_score, best = res
        # Track tall wall segments (>= 3.5 cm high, >= 7.5 cm long) in case the box's front/back wall is
        # outside the FOV or occluded by stereo shadow, splitting the box into two parallel side walls!
        cs = np.argwhere(comp_seen)
        if len(cs) >= 40:
            span = (cs.max(axis=0) - cs.min(axis=0) + 1) * hm.res
            if max(float(span[0]), float(span[1])) >= 0.075 and float(np.percentile(H[comp_seen], 85)) >= 0.035:
                wall_comps.append(comp_seen)

    # Also test pairs of tall wall segments that together enclose a hollow open-top box cavity
    for a in range(len(wall_comps)):
        for b in range(a + 1, len(wall_comps)):
            merged = wall_comps[a] | wall_comps[b]
            res = _eval_candidate(merged)
            if res is not None and res[0] > best_score:
                best_score, best = res
    return best


def _is_reachable_xy(xy: np.ndarray) -> bool:
    x, y = float(xy[0]), float(xy[1])
    r = float(np.hypot(x, y))
    return PICK_X[0] <= x <= PICK_X[1] and PICK_Y[0] <= y <= PICK_Y[1] and PICK_R[0] <= r <= PICK_R[1]


def plan_grasp_for_object(
    hm: HeightMap,
    obj_mask: np.ndarray,
    obj_id: int = 0,
    max_jaw_width_m: float = 0.050,
    pad_thickness_m: float = 0.013,
    pad_half_len_m: float = 0.009,
    clear_margin_m: float = 0.004,
) -> GraspCandidate | None:
    """Shape-agnostic 3D antipodal top-down grasp synthesis directly from the metric heightmap.

    Evaluates candidate centers (including non-convex interior skeleton points for candy canes / stars / L-shapes)
    and 18 jaw orientations, checking object cross-section width, bilateral jaw-pad collision clearance against
    the FULL heightmap (neighbors, box walls, other parts of non-convex object), and grasp height.
    """
    H = hm.H
    cells = np.argwhere(obj_mask)
    if len(cells) < 16:
        return None
    pts_xy = hm.ij_to_xy(cells)
    pts_h = H[obj_mask]
    h_max = float(np.percentile(pts_h, 97))
    if h_max < 0.006:
        return None

    # Weighted centroid & high-point centroid
    w_h = np.maximum(pts_h, 0.001)
    c_com = (pts_xy * w_h[:, None]).sum(axis=0) / w_h.sum()
    top_sel = pts_h >= 0.70 * h_max
    c_top = pts_xy[top_sel].mean(axis=0) if np.any(top_sel) else c_com

    # Candidate centers: CoM, top peak, plus subsampled points on the object (crucial for non-convex shapes!)
    cand_centers = [c_com, c_top]
    # Pick up to 10 evenly spaced points from the object's upper-half mask
    upper_pts = pts_xy[pts_h >= max(0.005, 0.45 * h_max)]
    if len(upper_pts) > 0:
        step = max(1, len(upper_pts) // 10)
        for p in upper_pts[::step][:10]:
            cand_centers.append(p)

    # Local crop of the FULL heightmap around the object for fast collision checking
    i0, j0 = cells.min(axis=0)
    i1, j1 = cells.max(axis=0)
    rad_c = int(round(0.055 / hm.res))
    ci0, ci1 = max(0, i0 - rad_c), min(H.shape[0], i1 + rad_c + 1)
    cj0, cj1 = max(0, j0 - rad_c), min(H.shape[1], j1 + rad_c + 1)

    ii, jj = np.meshgrid(np.arange(ci0, ci1), np.arange(cj0, cj1), indexing="ij")
    loc_xy = hm.ij_to_xy(np.stack([ii, jj], axis=-1)).reshape(-1, 2)
    loc_h = H[ci0:ci1, cj0:cj1].reshape(-1)
    loc_obj = obj_mask[ci0:ci1, cj0:cj1].reshape(-1)
    # Keep only cells that have some height above table
    active = loc_h > 0.003
    loc_xy, loc_h, loc_obj = loc_xy[active], loc_h[active], loc_obj[active]
    if len(loc_xy) < 10:
        return None

    # Grasp height (TCP z above table):
    # moving_pad extends 10.0 mm below TCP (-0.105 vs -0.095). With measured-FK sag compensation,
    # h_tcp = 14.0 mm keeps pad bottoms ~2-4 mm above the table (zero table drag under gentle torque)
    # while still engaging 6-8 mm vertically on a 10.4 mm piernik and 10+ mm on a 13.6 mm candy cane.
    if h_max <= 0.025:
        h_tcp = 0.0140
    else:
        h_tcp = float(np.clip(0.45 * h_max, 0.0145, h_max - 0.009))
    pad_bottom_h = max(0.003, h_tcp - 0.009)
    # Height slice of the object that the jaw pads will actually pinch
    z_slice_lo = max(0.004, min(pad_bottom_h + 0.002, 0.45 * h_max))

    area_cm2 = float(len(cells) * (hm.res * 100.0) ** 2)
    best: GraspCandidate | None = None

    # Sweep 18 tool yaws in [-pi/2, pi/2)
    # Convention from stacking/control.py: tool yaw psi is the angle of gripper y (ALONG the finger pads);
    # gripper closing axis (fixed <-> moving pad) is perpendicular to psi: u_dir = (-sin(psi), cos(psi)).
    yaws = np.linspace(-np.pi / 2.0, np.pi / 2.0, 18, endpoint=False)

    for c0 in cand_centers:
        rel = loc_xy - c0[None, :]
        for psi in yaws:
            cp, sp = float(np.cos(psi)), float(np.sin(psi))
            # v = along pad width, u = across closing axis
            v = rel[:, 0] * cp + rel[:, 1] * sp
            u = -rel[:, 0] * sp + rel[:, 1] * cp

            in_corridor = np.abs(v) <= pad_half_len_m
            obj_in_cor = in_corridor & loc_obj & (loc_h >= z_slice_lo)
            if int(np.sum(obj_in_cor)) < 6:
                continue

            u_obj = u[obj_in_cor]
            # Use 3rd..97th percentiles to ignore 1-cell jagged spikes at the edge
            u_min = float(np.percentile(u_obj, 3))
            u_max = float(np.percentile(u_obj, 97))
            w = u_max - u_min
            if not (0.006 <= w <= max_jaw_width_m):
                continue

            u_mid = 0.5 * (u_min + u_max)
            # Re-center grasp point exactly between the two contact faces
            u_dir = np.array([-sp, cp])
            g_xy = c0 + u_mid * u_dir
            if not _is_reachable_xy(g_xy):
                continue

            # Shift u into centered grasp coordinates
            uc = u - u_mid
            half_w = 0.5 * w

            # Check bilateral jaw-pad clearance against the FULL heightmap (neighbors, box, rest of non-convex object)
            pad_corr = np.abs(v) <= (pad_half_len_m + 0.002)
            # Outer jaw opening during descent: each jaw sits clear_margin outside half_w, thickness pad_thickness_m
            open_half = half_w + clear_margin_m + 0.003
            in_left_pad = pad_corr & (uc >= -(open_half + pad_thickness_m)) & (uc <= -(half_w + 0.002))
            in_right_pad = pad_corr & (uc >= (half_w + 0.002)) & (uc <= (open_half + pad_thickness_m))
            pad_cells = in_left_pad | in_right_pad

            # Any obstacle taller than pad_bottom_h + 2 mm inside either pad footprint = collision!
            obs_h = loc_h[pad_cells]
            if obs_h.size > 0 and float(obs_h.max()) > pad_bottom_h + 0.003:
                continue

            # Also compute extra clearance beyond the pads for ranking
            extra_band = pad_corr & (
                ((uc >= -(open_half + pad_thickness_m + 0.010)) & (uc < -(open_half + pad_thickness_m))) |
                ((uc > (open_half + pad_thickness_m)) & (uc <= (open_half + pad_thickness_m + 0.010)))
            )
            extra_obs = loc_h[extra_band]
            extra_clear = 0.010 if (extra_obs.size == 0 or float(extra_obs.max()) <= pad_bottom_h + 0.004) else 0.0

            # Enclosed fill ratio: how solid is the object between the pads?
            enclosed = (np.abs(v) <= pad_half_len_m) & (np.abs(uc) <= half_w) & loc_obj & (loc_h >= z_slice_lo)
            expected_cells = max(1.0, (2.0 * pad_half_len_m * w) / (hm.res ** 2))
            fill = min(1.0, float(np.sum(enclosed)) / expected_cells)
            if fill < 0.30:
                continue

            # Check bilateral contact support (object present on both left and right halves of the pinch)
            left_fill = float(np.sum(enclosed & (uc < 0)))
            right_fill = float(np.sum(enclosed & (uc >= 0)))
            symmetry = min(left_fill, right_fill) / max(1.0, max(left_fill, right_fill))

            # Distance from object CoM (closer to CoM = less torque / tipping on lift!)
            d_com = float(np.linalg.norm(g_xy - c_com))

            # Distance from ideal workspace center (prefer easy-to-reach objects first)
            d_ws = float(np.linalg.norm(g_xy - np.array([0.19, -0.05])))

            # Narrower width is easier & has wider jaw clearance; slightly prefer widths 12-38 mm
            width_score = 1.0 - max(0.0, w - 0.018) / 0.045

            score = (
                2.0 * fill
                + 1.2 * symmetry
                + 1.0 * width_score
                + 0.6 * (extra_clear / 0.010)
                - 25.0 * d_com
                - 1.5 * d_ws
            )

            if best is None or score > best.score:
                z_table = hm.plane.z_at(float(g_xy[0]), float(g_xy[1]))
                open_w = float(np.clip(w + 0.018, 0.030, 0.058))
                best = GraspCandidate(
                    xy=g_xy.copy(),
                    z_grasp=z_table + h_tcp,
                    h_top=h_max,
                    yaw=float(psi),
                    width_m=float(w),
                    open_width_m=open_w,
                    score=float(score),
                    obj_id=obj_id,
                    area_cm2=area_cm2,
                    pad_clear_m=float(extra_clear),
                )
    return best


def detect_objects_and_grasps(
    hm: HeightMap,
    box: DetectedBox | None,
    min_h: float = 0.006,
    min_cells: int = 20,
) -> list[DetectedObject]:
    """Segment all foreground objects outside the storage box and synthesize 3D antipodal grasps for each."""
    fg = hm.H > min_h
    if box is not None:
        fg = fg & (~box.mask)

    lab, n = label(fg)
    objects: list[DetectedObject] = []
    oid = 0
    for k in range(1, n + 1):
        mask = lab == k
        cnt = int(mask.sum())
        if cnt < min_cells:
            continue
        cells = np.argwhere(mask)
        pts_xy = hm.ij_to_xy(cells)
        centroid = pts_xy.mean(axis=0)
        h_max = float(np.percentile(hm.H[mask], 97))
        area_cm2 = float(cnt * (hm.res * 100.0) ** 2)
        mean_rgb = hm.rgb[mask].mean(axis=0).astype(np.uint8)
        oid += 1
        grasp = plan_grasp_for_object(hm, mask, obj_id=oid)
        objects.append(DetectedObject(
            obj_id=oid,
            centroid_xy=centroid,
            h_max=h_max,
            area_cm2=area_cm2,
            mask=mask,
            mean_rgb=mean_rgb,
            grasp=grasp,
        ))
    # Sort best graspable objects first
    objects.sort(key=lambda o: -(o.grasp.score if o.grasp is not None else -1e9))
    return objects


def detect_clutter_grasps(
    hm: HeightMap,
    box: DetectedBox | None,
    min_h: float = 0.008,
    max_jaw_width_m: float = 0.038,
    pad_thickness_m: float = 0.013,
    pad_half_len_m: float = 0.0085,
    clear_margin_m: float = 0.004,
    max_candidates: int = 12,
) -> list[GraspCandidate]:
    """Clutter- & wide-object-proof local antipodal grasp finder directly on the pure-depth heightmap.

    Unlike connected-component-only segmentation (which merges touching toys and rejects >5 cm wide hollow
    toys like rings, bowls, or tabbed stands), this scans local 1D contiguous cross-sections across ALL
    reachable foreground peaks, rims, handles, and tabs — checking full bilateral pad clearance against the
    entire heightmap so piles of up to 10 touching items peel cleanly from the outside-in & top-down!
    """
    H = hm.H
    nx, ny = H.shape
    fg = H > min_h
    if box is not None:
        fg = fg & (~box.mask)

    # Reject tall elongated straight walls (unmasked box edges / background walls > 6 cm tall & > 11 cm long)
    # and record height-weighted CoM of compact isolated components (<= 65 cm^2) for balanced antipodal scoring!
    lab_raw, n_raw = label(fg)
    comp_coms: dict[int, np.ndarray] = {}
    for k in range(1, n_raw + 1):
        m_k = lab_raw == k
        cnt_k = int(m_k.sum())
        if cnt_k < 24:
            fg[m_k] = False
            continue
        cs = np.argwhere(m_k)
        span = (cs.max(axis=0) - cs.min(axis=0) + 1) * hm.res
        ls = max(float(span[0]), float(span[1]))
        ss = max(1e-3, min(float(span[0]), float(span[1])))
        hk = float(np.percentile(H[m_k], 95))
        if hk > 0.058 and (ls > 0.105 or ls / ss > 2.4):
            fg[m_k] = False
            continue
        area_k_cm2 = cnt_k * (hm.res * 100.0) ** 2
        if area_k_cm2 <= 65.0:
            xy_k = hm.ij_to_xy(cs)
            w_k = np.maximum(H[m_k], 0.002)
            comp_coms[k] = (xy_k * w_k[:, None]).sum(axis=0) / float(w_k.sum())

    fg_cells = np.argwhere(fg)
    if len(fg_cells) < 20:
        return []
    fg_xy = hm.ij_to_xy(fg_cells)
    fg_h = H[fg]

    # Keep only reachable foreground points as candidate centers
    r_arr = np.hypot(fg_xy[:, 0], fg_xy[:, 1])
    reach_m = (
        (fg_xy[:, 0] >= PICK_X[0]) & (fg_xy[:, 0] <= PICK_X[1]) &
        (fg_xy[:, 1] >= PICK_Y[0]) & (fg_xy[:, 1] <= PICK_Y[1]) &
        (r_arr >= 0.135) & (r_arr <= PICK_R[1])
    )
    cand_xy = fg_xy[reach_m]
    cand_h = fg_h[reach_m]
    if len(cand_xy) < 8:
        return []

    # Sample up to 110 spatially diverse candidate centers (biased toward higher ridges/tabs/rims!)
    order_h = np.argsort(-cand_h)
    centers: list[np.ndarray] = []
    for idx in order_h:
        p = cand_xy[idx]
        if all((p[0] - c[0]) ** 2 + (p[1] - c[1]) ** 2 >= (0.011 ** 2) for c in centers):
            centers.append(p)
            if len(centers) >= 110:
                break

    # Pre-extract all elevated cells (including box walls!) for fast local collision checks
    obs_mask = H > 0.004
    obs_cells = np.argwhere(obs_mask)
    obs_xy = hm.ij_to_xy(obs_cells)
    obs_h_all = H[obs_mask]

    yaws = np.linspace(-0.5 * np.pi, 0.5 * np.pi, 12, endpoint=False)
    raw: list[GraspCandidate] = []

    for c0 in centers:
        rel = obs_xy - c0[None, :]
        near = (rel[:, 0] ** 2 + rel[:, 1] ** 2) <= (0.052 ** 2)
        if not np.any(near):
            continue
        r_loc = rel[near]
        h_loc = obs_h_all[near]

        for psi in yaws:
            cp, sp = float(np.cos(psi)), float(np.sin(psi))
            v = r_loc[:, 0] * cp + r_loc[:, 1] * sp
            u = -r_loc[:, 0] * sp + r_loc[:, 1] * cp

            in_corr = np.abs(v) <= pad_half_len_m
            local_band = in_corr & (np.abs(u) <= 0.028) & (h_loc >= min_h)
            if int(np.sum(local_band)) < 6:
                continue

            # Find local contiguous 1D ridge/rim/tab containing u=0 (bin=2.5 mm)
            u_vals = u[local_band]
            h_vals = h_loc[local_band]
            h_peak_loc = float(np.percentile(h_vals, 90))
            # Slice at upper half of local feature so a raised tab on a wide flat base splits cleanly from the base!
            z_feat = max(min_h, h_peak_loc - 0.016) if h_peak_loc > 0.024 else min_h
            u_feat = u_vals[h_vals >= z_feat]
            if len(u_feat) < 4:
                continue

            nb = 23
            bins = np.clip(np.floor((u_feat + 0.028) / 0.0025).astype(np.int32), 0, nb - 1)
            occ_b = np.zeros(nb, dtype=bool)
            occ_b[bins] = True
            b0 = 11
            if not occ_b[b0]:
                occ_idx = np.where(occ_b)[0]
                if len(occ_idx) == 0:
                    continue
                b0 = int(occ_idx[np.argmin(np.abs(occ_idx - 11))])
                if abs(b0 - 11) > 2:
                    continue
            lo_b, hi_b = b0, b0
            while lo_b > 0 and occ_b[lo_b - 1]:
                lo_b -= 1
            while hi_b < nb - 1 and occ_b[hi_b + 1]:
                hi_b += 1

            u_min = -0.028 + lo_b * 0.0025
            u_max = -0.028 + (hi_b + 1) * 0.0025
            w = u_max - u_min
            if not (0.007 <= w <= max_jaw_width_m):
                continue

            u_mid = 0.5 * (u_min + u_max)
            u_dir = np.array([-sp, cp])
            g_xy = c0 + u_mid * u_dir
            if not _is_reachable_xy(g_xy) or float(np.hypot(g_xy[0], g_xy[1])) < 0.138:
                continue
            if box is not None:
                bi, bj = hm.xy_to_ij(float(g_xy[0]), float(g_xy[1]))
                if 0 <= bi < nx and 0 <= bj < ny and box.mask[bi, bj]:
                    continue
                # Hard 1.4 cm outer box-wall exclusion zone so box rims never leak in while nearby toys stay pickable!
                if (
                    (box.outer_min_xy[0] - 0.014 <= g_xy[0] <= box.outer_max_xy[0] + 0.014)
                    and (box.outer_min_xy[1] - 0.014 <= g_xy[1] <= box.outer_max_xy[1] + 0.014)
                ):
                    continue

            in_pinch = in_corr & (u >= u_min) & (u <= u_max) & (h_loc >= z_feat)
            if int(np.sum(in_pinch)) < 5:
                continue
            h_pinch = float(np.percentile(h_loc[in_pinch], 92))
            if h_pinch < min_h or h_pinch > 0.052:
                continue

            if h_pinch <= 0.024:
                h_tcp = 0.0140
            else:
                h_tcp = float(np.clip(h_pinch - 0.010, 0.0140, min(0.036, h_pinch - 0.007)))
            pad_bot_h = max(0.003, h_tcp - 0.0095)

            # Bilateral pad collision check against the FULL heightmap (neighbors, wide bases, box walls!)
            uc = u - u_mid
            hw = 0.5 * w
            open_half = hw + clear_margin_m + 0.003
            pad_corr = np.abs(v) <= (pad_half_len_m + 0.002)
            in_lpad = pad_corr & (uc >= -(open_half + pad_thickness_m)) & (uc <= -(hw + 0.002))
            in_rpad = pad_corr & (uc >= (hw + 0.002)) & (uc <= (open_half + pad_thickness_m))
            obs_p = h_loc[in_lpad | in_rpad]
            if obs_p.size >= 4 and float(np.percentile(obs_p, 92)) > pad_bot_h + 0.004:
                continue

            # Extra outer clearance bonus (peels outer/isolated items & open rims first!)
            extra_band = pad_corr & (
                ((uc >= -(open_half + pad_thickness_m + 0.012)) & (uc < -(open_half + pad_thickness_m))) |
                ((uc > (open_half + pad_thickness_m)) & (uc <= (open_half + pad_thickness_m + 0.012)))
            )
            extra_obs = h_loc[extra_band]
            extra_clear = 0.012 if (extra_obs.size < 4 or float(np.percentile(extra_obs, 92)) <= pad_bot_h + 0.005) else 0.0

            expected = max(1.0, (2.0 * pad_half_len_m * w) / (hm.res ** 2))
            fill = min(1.0, float(np.sum(in_pinch)) / expected)
            if fill < 0.30:
                continue

            # Antipodal parallel-wall & bilateral face coverage check along finger length `v`!
            # Rejects slippery tapered corners/wedges (like scissors tips or Beyblade edges) in favor of parallel opposite sides!
            u_p = u[in_pinch]
            v_p = v[in_pinch]
            u_p_min, u_p_max = float(np.min(u_p)), float(np.max(u_p))
            n_sl = 5
            v_edges = np.linspace(-pad_half_len_m, pad_half_len_m, n_sl + 1)
            sl_v, sl_lo, sl_hi, sl_w = [], [], [], []
            for si in range(n_sl):
                sm = (v_p >= v_edges[si]) & (v_p <= v_edges[si + 1])
                if int(np.sum(sm)) >= 1:
                    lo_s, hi_s = float(np.min(u_p[sm])), float(np.max(u_p[sm]))
                    sl_v.append(0.5 * (v_edges[si] + v_edges[si + 1]))
                    sl_lo.append(lo_s)
                    sl_hi.append(hi_s)
                    sl_w.append(hi_s - lo_s)
            if len(sl_v) < 2:
                continue
            sl_v_a = np.asarray(sl_v)
            sl_lo_a = np.asarray(sl_lo)
            sl_hi_a = np.asarray(sl_hi)
            sl_w_a = np.asarray(sl_w)
            tol_edge = max(0.0045, 0.22 * w)
            face_cov = float(np.mean((sl_lo_a <= u_p_min + tol_edge) & (sl_hi_a >= u_p_max - tol_edge))) * (len(sl_v) / float(n_sl))
            if len(sl_v) >= 3:
                vc = sl_v_a - sl_v_a.mean()
                denom = float(np.sum(vc * vc)) + 1e-9
                s_lo = float(np.sum(vc * (sl_lo_a - sl_lo_a.mean())) / denom)
                s_hi = float(np.sum(vc * (sl_hi_a - sl_hi_a.mean())) / denom)
                taper = abs(float(np.sum(vc * (sl_w_a - sl_w_a.mean())) / denom))
                skew = 0.5 * (abs(s_lo) + abs(s_hi))
            else:
                taper = 0.25
                skew = 0.20
            if taper > 0.65 or face_cov < 0.25:
                continue
            parallel_score = float(np.exp(-3.0 * taper - 1.2 * skew))

            # Local CoM balance bonus for isolated items (avoids tipping off-center edge picks!)
            gi_c, gj_c = hm.xy_to_ij(float(g_xy[0]), float(g_xy[1]))
            d_com = 0.0
            if 0 <= gi_c < nx and 0 <= gj_c < ny:
                cid = int(lab_raw[gi_c, gj_c])
                if cid in comp_coms:
                    d_com = float(np.linalg.norm(g_xy - comp_coms[cid]))

            d_ws = float(np.linalg.norm(g_xy - np.array([0.195, 0.0])))
            w_score = 1.0 - max(0.0, w - 0.024) / 0.035
            score = (
                2.4 * parallel_score
                + 1.6 * face_cov
                + 1.4 * fill
                + 0.7 * w_score
                + 0.8 * (extra_clear / 0.012)
                + 0.6 * min(1.0, h_pinch / 0.024)
                - 9.0 * d_com
                - 1.5 * d_ws
            )
            z_table = hm.plane.z_at(float(g_xy[0]), float(g_xy[1]))
            open_w = float(np.clip(w + 0.020, 0.034, 0.062))
            raw.append(GraspCandidate(
                xy=g_xy.copy(),
                z_grasp=z_table + h_tcp,
                h_top=h_pinch,
                yaw=float(psi),
                width_m=float(w),
                open_width_m=open_w,
                score=float(score),
                obj_id=0,
                area_cm2=float(w * 2.0 * pad_half_len_m * 1e4),
                pad_clear_m=float(extra_clear),
            ))

    if not raw:
        return []
    raw.sort(key=lambda g: -g.score)
    selected: list[GraspCandidate] = []
    for g in raw:
        if all(float(np.linalg.norm(g.xy - s.xy)) >= 0.024 for s in selected):
            g.obj_id = len(selected) + 1
            selected.append(g)
            if len(selected) >= max_candidates:
                break
    return selected


def choose_box_drop_xy(hm: HeightMap, box: DetectedBox, margin_m: float = 0.022) -> tuple[np.ndarray, float]:
    """Heightmap-guided 10-item box packing: pick the LOWEST reachable interior pocket inside `box`."""
    H = hm.H
    nx, ny = H.shape
    i0, j0 = hm.xy_to_ij(float(box.inner_min_xy[0] + margin_m), float(box.inner_min_xy[1] + margin_m))
    i1, j1 = hm.xy_to_ij(float(box.inner_max_xy[0] - margin_m), float(box.inner_max_xy[1] - margin_m))
    i0, i1 = max(0, min(i0, nx - 1)), max(0, min(i1, nx - 1))
    j0, j1 = max(0, min(j0, ny - 1)), max(0, min(j1, ny - 1))
    if i1 <= i0 + 2 or j1 <= j0 + 2:
        return box.center_xy.copy(), 0.010

    sub = H[i0:i1 + 1, j0:j1 + 1]
    # Treat unseen cavity bottom cells as low (0.005 m) so stereo shadows near walls don't look "tall"
    sub_fill = np.where(sub > -0.5, np.clip(sub, 0.0, 0.12), 0.008).astype(np.float32)
    # 3.5 cm x 3.5 cm footprint average finds the roomiest lowest pocket for the next toy!
    k_sz = max(3, int(round(0.035 / hm.res)) | 1)
    smooth = cv2.blur(sub_fill, (k_sz, k_sz), borderType=cv2.BORDER_REPLICATE)

    best_xy = box.center_xy.copy()
    best_h = float("inf")
    best_cost = float("inf")
    for ii in range(0, smooth.shape[0], 2):
        for jj in range(0, smooth.shape[1], 2):
            xy = hm.ij_to_xy(np.array([i0 + ii, j0 + jj]))
            r = float(np.hypot(xy[0], xy[1]))
            if not (0.130 <= r <= 0.275):
                continue
            h_est = float(smooth[ii, jj])
            # Slight tie-breaker toward box center so items stay well clear of walls
            d_ctr = float(np.linalg.norm(xy - box.center_xy))
            cost = h_est + 0.06 * d_ctr
            if cost < best_cost:
                best_cost = cost
                best_h = h_est
                best_xy = xy
    if not np.isfinite(best_h):
        return box.center_xy.copy(), 0.010
    return best_xy, best_h


def render_heightmap_hud(hm: HeightMap, box: DetectedBox | None,
                         objects: list[DetectedObject], selected_id: int | None = None,
                         scale: int = 3) -> np.ndarray:
    """Render a crisp top-down RGB visualization of the fused heightmap, detected box, objects, and grasp axes."""
    nx, ny = hm.H.shape
    # Rotate/flip so +x is UP, +y is LEFT (natural robot-base viewer orientation!)
    # Display pixel (row, col): row = nx - 1 - ix, col = ny - 1 - iy
    h_vis = np.clip(hm.H / 0.050, 0.0, 1.0)
    img_bgr = cv2.applyColorMap((h_vis * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    img_bgr[hm.H < -0.5] = (30, 30, 34)
    img_bgr[(hm.H >= -0.5) & (hm.H <= 0.005)] = (58, 60, 66)
    img_bgr = img_bgr[::-1, ::-1].copy()
    img = cv2.resize(img_bgr, (ny * scale, nx * scale), interpolation=cv2.INTER_NEAREST)

    def xy_to_px(xy):
        ix, iy = hm.xy_to_ij(float(xy[0]), float(xy[1]))
        row = (nx - 1 - ix) * scale + scale // 2
        col = (ny - 1 - iy) * scale + scale // 2
        return (int(col), int(row))

    if box is not None:
        p1 = xy_to_px(box.outer_min_xy)
        p2 = xy_to_px(box.outer_max_xy)
        cv2.rectangle(img, (min(p1[0], p2[0]), min(p1[1], p2[1])),
                      (max(p1[0], p2[0]), max(p1[1], p2[1])), (80, 140, 255), 2)
        ip1 = xy_to_px(box.inner_min_xy)
        ip2 = xy_to_px(box.inner_max_xy)
        cv2.rectangle(img, (min(ip1[0], ip2[0]), min(ip1[1], ip2[1])),
                      (max(ip1[0], ip2[0]), max(ip1[1], ip2[1])), (120, 240, 140), 1)
        bc = xy_to_px(box.center_xy)
        cv2.putText(img, "BOX", (bc[0] - 18, bc[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)

    for obj in objects:
        cpx = xy_to_px(obj.centroid_xy)
        col = (0, 255, 120) if obj.obj_id == selected_id else (240, 240, 240)
        if obj.grasp is not None:
            g = obj.grasp
            gpx = xy_to_px(g.xy)
            cp, sp = np.cos(g.yaw), np.sin(g.yaw)
            u_dir = np.array([-sp, cp])   # jaw closing direction
            v_dir = np.array([cp, sp])    # along pad
            hw = 0.5 * g.open_width_m
            # Draw two jaw-pad bars at +- open_width/2 along u_dir
            for sgn in (-1.0, 1.0):
                p_center = g.xy + sgn * hw * u_dir
                a = xy_to_px(p_center - 0.008 * v_dir)
                b = xy_to_px(p_center + 0.008 * v_dir)
                cv2.line(img, a, b, (0, 255, 255) if obj.obj_id == selected_id else (255, 220, 80), 2)
            # Draw closing line
            pL = xy_to_px(g.xy - hw * u_dir)
            pR = xy_to_px(g.xy + hw * u_dir)
            cv2.line(img, pL, pR, col, 1)
            cv2.circle(img, gpx, 3, (0, 255, 0) if obj.obj_id == selected_id else (255, 255, 255), -1)
            cv2.putText(img, f"#{obj.obj_id} w{g.width_m*1000:.0f}", (cpx[0] + 6, cpx[1] - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)
        else:
            cv2.circle(img, cpx, 4, (60, 60, 255), -1)

    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
