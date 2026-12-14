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
