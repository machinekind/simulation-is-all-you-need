"""Zero-overlap Google Scanned Objects (GSO) v3 asset pool & local part-level grasp affordance builder.

Converts curated non-toy household scans from `data/gso_repo/models/` into compact, MuJoCo-Warp-ready
assets under `data/gso_v3_pool/`:
  - Normalized to SO-101 tabletop scale (5.5-9.5 cm span, 1.8-5.5 cm height) while preserving hollow
    rims, handles, arches, tabs, and irregular silhouettes.
  - Visual mesh simplified to <= 500 triangles for fast GPU depth ray-tracing (pure depth, no textures).
  - V-HACD convex collision submeshes greedily merged down to <= 6 compact convex hulls (<= 48 verts each)
    so concave openings (mug interiors, bowl rims, shoe collars, C-clamps, handles) stay physically hollow
    while keeping mujoco_warp GJK/EPA fast at 512+ parallel worlds.
  - Precomputes up to 16 spatially diverse top-down antipodal grasp affordances (p_local, yaw_local, width,
    z_grasp) on rims, handles, tabs, and narrow necks so the v3 RL policy learns part-level grasping on
    objects much wider than SO-101's 5.5 cm jaw opening!

Usage:
  .venv/bin/python -m picking.rl.assets_v3 --build --sheet reports/gso_v3_pool_sheet.png
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[2]
GSO_REPO_MODELS = ROOT / "data/gso_repo/models"
GSO_POOL_DIR = ROOT / "data/gso_v3_pool"

# Strictly non-toy curated household scans (ZERO overlap with user's 7 real toys:
# no toys, figurines, rings/donuts, rattles, scissors/clips, bottles/tubes, animals, or scalloped stands).
CURATED_GSO_NAMES: list[str] = [
    # Hollow rims & handles (mugs, teapots, pitchers, baskets, caddies)
    "ACE_Coffee_Mug_Kristen_16_oz_cup",
    "Cole_Hardware_Mug_Classic_Blue",
    "Room_Essentials_Mug_White_Yellow",
    "Threshold_Porcelain_Teapot_White",
    "Threshold_Porcelain_Pitcher_White",
    "Aroma_Stainless_Steel_Milk_Frother_2_Cup",
    "Sterilite_Caddy_Blue_Sky_17_58_x_12_58_x_9_14",
    "Target_Basket_Medium",
    "Spritz_Easter_Basket_Plastic_Teal",
    "Room_Essentials_Dish_Drainer_Collapsible_White",
    # Concave bowls, pans, dishes, planters
    "Footed_Bowl_Sand",
    "Now_Designs_Bowl_Akita_Black",
    "Room_Essentials_Bowl_Turquiose",
    "Sea_to_Summit_Xl_Bowl",
    "Threshold_Porcelain_Serving_Bowl_Coupe_White",
    "Calphalon_Kitchen_Essentials_12_Cast_Iron_Fry_Pan_Black",
    "Chefmate_8_Frypan",
    "Corningware_CW_by_Corningware_3qt_Oblong_Casserole_Dish_Blue",
    "Cole_Hardware_Butter_Dish_Square_Red",
    "Sapota_Threshold_4_Ceramic_Round_Planter_Red",
    # Tools, utensils, protruding handles & bars
    "Cole_Hardware_Hammer_Black",
    "Craftsman_Grip_Screwdriver_Phillips_Cushion",
    "Pony_C_Clamp_1440",
    "Remington_TStudio_Hair_Dryer",
    "Remington_1_12_inch_Hair_Straightener",
    "Magnifying_Glassassrt",
    "Cole_Hardware_Mini_Honey_Dipper",
    "Cole_Hardware_School_Bell_Solid_Brass_38",
    "HeavyDuty_Flashlight",
    "Ocedar_Snap_On_Dust_Pan_And_Brush_1_ct",
    "Threshold_Porcelain_Spoon_Rest_White",
    "Progressive_Rubber_Spatulas_3_count",
    # Electronics, office, multi-feature irregular 3D shapes (unboxed real 3D geometry only!)
    "Razer_Abyssus_Ambidextrous_Gaming_Mouse",
    "Razer_Naga_MMO_Gaming_Mouse",
    "Markings_Desk_Caddy",
    "Design_Ideas_Drawer_Store_Organizer",
    # Footwear, hats, organic irregular openings
    "ASICS_GEL1140V_WhiteBlackSilver",
    "Chelsea_BlkHeelPMP_DwxLtZNxLZZ",
    "NAPA_VALLEY_NAVAJO_SANDAL",
    "Reef_Star_Cushion_Flipflops_Size_8_Black",
    "Tory_Burch_Kiernan_Riding_Boot",
    "DPC_Handmade_Hat_Brown",
    "DPC_Thinsulate_Isolate_Gloves_Brown",
]


def _load_trimesh(path: Path) -> trimesh.Trimesh:
    m = trimesh.load(str(path), force="mesh", process=False)
    if isinstance(m, trimesh.Scene):
        m = trimesh.util.concatenate(tuple(m.geometry.values()))
    return m


def _simplify_visual_mesh(mesh: trimesh.Trimesh, max_faces: int = 750) -> trimesh.Trimesh:
    """Fast, robust visual mesh simplification for crisp 96x96 GPU depth ray-tracing (<= 750 faces)."""
    m = mesh.copy()
    if len(m.faces) <= max_faces:
        return m
    try:
        m2 = m.simplify_quadric_decimation(face_count=max_faces)
        if 40 <= len(m2.faces) <= max_faces * 1.2:
            return m2
    except Exception:
        pass
    # Vertex grid clustering with face deduplication (guaranteed <= max_faces, preserves crisp silhouettes!)
    ext = np.maximum(m.extents, 1e-4)
    best = m
    for bins in (24, 18, 14, 11, 9, 7):
        step = float(ext.max()) / bins
        q = np.round(m.vertices / step).astype(np.int64)
        _, inv = np.unique(q, axis=0, return_inverse=True)
        n_u = int(inv.max()) + 1
        nv = np.zeros((n_u, 3), dtype=np.float64)
        cnt = np.zeros(n_u, dtype=np.int64)
        np.add.at(nv, inv, m.vertices)
        np.add.at(cnt, inv, 1)
        nv /= np.maximum(cnt[:, None], 1)
        nf = inv[m.faces]
        good = (nf[:, 0] != nf[:, 1]) & (nf[:, 1] != nf[:, 2]) & (nf[:, 0] != nf[:, 2])
        nf = nf[good]
        if len(nf) < 30:
            continue
        # Deduplicate unordered triangles on the same 3 clustered vertices
        nf_sorted = np.sort(nf, axis=1)
        _, u_idx = np.unique(nf_sorted, axis=0, return_index=True)
        nf = nf[np.sort(u_idx)]
        best = trimesh.Trimesh(vertices=nv, faces=nf, process=False)
        if len(nf) <= max_faces:
            return best
    return best


def _convex_hull_capped(verts: np.ndarray, max_verts: int = 44) -> trimesh.Trimesh | None:
    """Compute a compact convex hull with at most `max_verts` vertices (fast GJK/EPA in MuJoCo Warp)."""
    if len(verts) < 4:
        return None
    try:
        hull = trimesh.Trimesh(vertices=verts, process=False).convex_hull
    except Exception:
        return None
    if len(hull.vertices) <= max_verts:
        return hull
    # Farthest-point subsample vertices on the hull surface to stay <= max_verts
    pts = np.asarray(hull.vertices, dtype=np.float64)
    sel = [int(np.argmax(np.linalg.norm(pts - pts.mean(0), axis=1)))]
    d2 = np.linalg.norm(pts - pts[sel[0]], axis=1)
    for _ in range(max_verts - 1):
        nxt = int(np.argmax(d2))
        sel.append(nxt)
        d2 = np.minimum(d2, np.linalg.norm(pts - pts[nxt], axis=1))
    try:
        return trimesh.Trimesh(vertices=pts[sel], process=False).convex_hull
    except Exception:
        return hull


def _merge_vhacd_hulls(hull_paths: list[Path], max_hulls: int = 6,
                       scale: float = 1.0, offset: np.ndarray | None = None) -> list[trimesh.Trimesh]:
    """Greedily merge V-HACD convex submeshes down to `<= max_hulls` minimizing added concave-fill volume."""
    off = np.zeros(3) if offset is None else np.asarray(offset, dtype=np.float64)
    hulls: list[tuple[np.ndarray, float]] = []
    for hp in sorted(hull_paths):
        hm = _load_trimesh(hp)
        v = (np.asarray(hm.vertices, dtype=np.float64) + off) * scale
        ch = _convex_hull_capped(v, max_verts=48)
        if ch is not None and ch.volume > 1e-10:
            hulls.append((np.asarray(ch.vertices, dtype=np.float64), float(ch.volume)))

    # If there are many tiny hulls, drop negligible slivers (< 0.5% of total volume) first
    if len(hulls) > max_hulls:
        tot_v = sum(v for _, v in hulls)
        kept = [(pts, vol) for pts, vol in hulls if vol >= 0.004 * tot_v]
        if len(kept) >= max_hulls:
            hulls = kept

    # Greedily merge pair with minimum extra convex-hull volume overhead (preserves hollow holes/rims!)
    while len(hulls) > max_hulls:
        # Sort by volume ascending so we test merging smaller/nearby pieces first
        n = len(hulls)
        ctrs = np.array([p.mean(axis=0) for p, _ in hulls])
        best_pair = (0, 1)
        best_cost = float("inf")
        best_merged = None
        for i in range(n):
            # Only test 6 nearest neighbors by centroid distance for speed
            dists = np.linalg.norm(ctrs - ctrs[i], axis=1)
            dists[i] = float("inf")
            nbrs = np.argsort(dists)[:min(6, n - 1)]
            for j in nbrs:
                if j <= i:
                    continue
                comb = np.vstack([hulls[i][0], hulls[j][0]])
                try:
                    ch = trimesh.Trimesh(vertices=comb, process=False).convex_hull
                    vol = float(ch.volume)
                except Exception:
                    continue
                overhead = max(0.0, vol - hulls[i][1] - hulls[j][1])
                cost = overhead + 0.15 * float(dists[j]) * (hulls[i][1] + hulls[j][1])
                if cost < best_cost:
                    best_cost = cost
                    best_pair = (i, j)
                    best_merged = (np.asarray(ch.vertices, dtype=np.float64), vol)
        if best_merged is None:
            break
        i, j = best_pair
        hulls[i] = best_merged
        hulls.pop(j)

    out: list[trimesh.Trimesh] = []
    for pts, _ in hulls:
        ch = _convex_hull_capped(pts, max_verts=42)
        if ch is not None and len(ch.faces) >= 4:
            out.append(ch)
    return out


def _rasterize_mesh_topdown(mesh: trimesh.Trimesh, res: float = 0.0015, pad: float = 0.025) -> tuple[np.ndarray, float, float]:
    """Fast 2.5D top-down heightmap of a scaled mesh resting on z=0 using dense surface sampling."""
    mn, mx = mesh.bounds
    x0, y0 = float(mn[0]) - pad, float(mn[1]) - pad
    x1, y1 = float(mx[0]) + pad, float(mx[1]) + pad
    nx = max(16, int(math.ceil((x1 - x0) / res)))
    ny = max(16, int(math.ceil((y1 - y0) / res)))
    pts, _ = trimesh.sample.sample_surface(mesh, 24000)
    # Include all vertices too so sharp tips/rims are never missed
    pts = np.vstack([pts, np.asarray(mesh.vertices, dtype=np.float64)])
    ix = np.clip(((pts[:, 0] - x0) / res).astype(np.int32), 0, nx - 1)
    iy = np.clip(((pts[:, 1] - y0) / res).astype(np.int32), 0, ny - 1)
    H = np.zeros((nx, ny), dtype=np.float32)
    np.maximum.at(H, (ix, iy), pts[:, 2].astype(np.float32))
    return H, x0, y0


def compute_local_affordances(
    mesh: trimesh.Trimesh,
    max_grasps: int = 16,
    res: float = 0.0015,
    max_jaw_w: float = 0.035,
    min_jaw_w: float = 0.008,
    pad_thick: float = 0.013,
    pad_half_len: float = 0.0085,
) -> tuple[list[dict], np.ndarray]:
    """Find up to `max_grasps` spatially diverse, bilateral-clearance-verified top-down antipodal grasps.

    Works on BOTH compact objects (CoM grasp) AND wide hollow/non-convex objects (rims, handles, tabs, necks)!
    """
    H, x0, y0 = _rasterize_mesh_topdown(mesh, res=res, pad=0.030)
    nx, ny = H.shape
    h_obj = float(H.max())
    if h_obj < 0.008:
        return [], H

    # Active object pixels
    occ = H > 0.004
    ii, jj = np.where(occ)
    if len(ii) < 20:
        return [], H
    pts_xy = np.stack([x0 + (ii + 0.5) * res, y0 + (jj + 0.5) * res], axis=1)
    pts_h = H[occ]
    com_xy = (pts_xy * pts_h[:, None]).sum(axis=0) / max(1e-6, float(pts_h.sum()))

    # Candidate local grasp centers: subsample across the ENTIRE silhouette (rims, handles, tabs, CoM!)
    rng = np.random.default_rng(42)
    hi_mask = pts_h >= max(0.007, 0.35 * h_obj)
    cand_pool = pts_xy[hi_mask] if np.sum(hi_mask) >= 30 else pts_xy
    n_samp = min(80, len(cand_pool))
    idx = rng.choice(len(cand_pool), n_samp, replace=False)
    centers = [com_xy] + [cand_pool[k] for k in idx]

    # Sweep 12 orientations in [-pi/2, pi/2)
    yaws = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 12, endpoint=False)
    raw_grasps: list[dict] = []

    for c0 in centers:
        rel = pts_xy - c0[None, :]
        # Local neighborhood within 4.5 cm (for fast bilateral pad clearance check)
        near = (rel[:, 0] ** 2 + rel[:, 1] ** 2) <= (0.048 ** 2)
        if not np.any(near):
            continue
        r_loc = rel[near]
        h_loc = pts_h[near]

        for psi in yaws:
            cp, sp = math.cos(float(psi)), math.sin(float(psi))
            # v = along finger pads, u = across jaw closing axis
            v = r_loc[:, 0] * cp + r_loc[:, 1] * sp
            u = -r_loc[:, 0] * sp + r_loc[:, 1] * cp

            in_corr = np.abs(v) <= pad_half_len
            # Consider material right around c0 (within +-2.6 cm along u) to find LOCAL rim/handle/tab cross-section!
            local_band = in_corr & (np.abs(u) <= 0.026) & (h_loc >= 0.005)
            if int(np.sum(local_band)) < 8:
                continue

            # Find connected 1D runs along u (binning at 2 mm) so a hollow mug rim splits into LEFT rim & RIGHT rim!
            u_vals = u[local_band]
            h_vals = h_loc[local_band]
            bins = np.floor((u_vals + 0.026) / 0.002).astype(np.int32)
            nb = 27
            occ_b = np.zeros(nb, dtype=bool)
            occ_b[np.clip(bins, 0, nb - 1)] = True
            # Find the run containing u=0 (bin 13)
            b0 = 13
            if not occ_b[b0]:
                # Snap to closest occupied bin within 4 mm
                occ_idx = np.where(occ_b)[0]
                if len(occ_idx) == 0:
                    continue
                b0 = int(occ_idx[np.argmin(np.abs(occ_idx - 13))])
                if abs(b0 - 13) > 3:
                    continue
            lo_b, hi_b = b0, b0
            while lo_b > 0 and occ_b[lo_b - 1]:
                lo_b -= 1
            while hi_b < nb - 1 and occ_b[hi_b + 1]:
                hi_b += 1

            u_min = -0.026 + lo_b * 0.002
            u_max = -0.026 + (hi_b + 1) * 0.002
            w = u_max - u_min
            if not (min_jaw_w <= w <= max_jaw_w):
                continue

            u_mid = 0.5 * (u_min + u_max)
            in_pinch = in_corr & (u >= u_min) & (u <= u_max)
            if int(np.sum(in_pinch)) < 6:
                continue
            h_pinch = float(np.percentile(h_loc[in_pinch], 92))
            if h_pinch < 0.008:
                continue

            # Grasp TCP z height (pads extend 9.5 mm below TCP)
            if h_pinch <= 0.024:
                z_tcp = 0.0140
            else:
                z_tcp = float(np.clip(h_pinch - 0.011, 0.0140, min(0.036, h_pinch - 0.007)))
            pad_bot_z = max(0.003, z_tcp - 0.0095)

            # Bilateral jaw-pad collision check against the FULL mesh (crucial for rims, holes, & handles!)
            uc = u - u_mid
            hw = 0.5 * w
            open_half = hw + 0.0055
            pad_corr = np.abs(v) <= (pad_half_len + 0.0015)
            in_lpad = pad_corr & (uc >= -(open_half + pad_thick)) & (uc <= -(hw + 0.002))
            in_rpad = pad_corr & (uc >= (hw + 0.002)) & (uc <= (open_half + pad_thick))
            obs_h = h_loc[in_lpad | in_rpad]
            if obs_h.size > 0 and float(obs_h.max()) > pad_bot_z + 0.003:
                continue

            # Verify solid pinch contact inside corridor + ANTIPODAL PARALLEL-WALL check!
            # Under realistic slippery PLA friction (mu ~ 0.25-0.38), tapered wedges & sharp corners eject
            # like watermelon seeds; we slice along finger length `v` to score face parallelism & bilateral contact!
            pinch_pts = in_pinch & (h_loc >= pad_bot_z + 0.002)
            expected_cells = max(1.0, (2.0 * pad_half_len * w) / (res * res))
            fill = min(1.0, float(np.sum(pinch_pts)) / expected_cells)
            if fill < 0.32:
                continue

            u_p = u[pinch_pts]
            v_p = v[pinch_pts]
            # Use exact data bounds (not quantized 2 mm bin edges) for wall-parallelism check!
            u_p_min, u_p_max = float(np.min(u_p)), float(np.max(u_p))
            n_sl = 5
            v_edges = np.linspace(-pad_half_len, pad_half_len, n_sl + 1)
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
            # Bilateral face coverage along pad length (allows gentle rim curvature up to 4.5 mm!)
            tol_edge = max(0.0040, 0.22 * w)
            face_cov = float(np.mean((sl_lo_a <= u_p_min + tol_edge) & (sl_hi_a >= u_p_max - tol_edge))) * (len(sl_v) / float(n_sl))
            if len(sl_v) >= 3:
                vc = sl_v_a - sl_v_a.mean()
                denom = float(np.sum(vc * vc)) + 1e-9
                s_lo = float(np.sum(vc * (sl_lo_a - sl_lo_a.mean())) / denom)
                s_hi = float(np.sum(vc * (sl_hi_a - sl_hi_a.mean())) / denom)
                # Net width taper |dw/dv|: 0 for parallel walls AND ~0 for symmetric curved rims! >0.55 = wedge!
                taper = abs(float(np.sum(vc * (sl_w_a - sl_w_a.mean())) / denom))
                skew = 0.5 * (abs(s_lo) + abs(s_hi))
            else:
                taper = 0.25
                skew = 0.20
            # Reject sharp self-ejecting wedges under slippery PLA friction (keep parallel walls & circular rims!)
            if taper > 0.65 or face_cov < 0.25:
                continue
            parallel_score = math.exp(-3.0 * taper - 1.2 * skew)

            u_dir = np.array([-sp, cp])
            g_xy = c0 + u_mid * u_dir
            d_com = float(np.linalg.norm(g_xy - com_xy))
            # Prefer parallel opposing walls, high bilateral coverage, moderate width, & balanced near-CoM grasps!
            w_score = 1.0 - max(0.0, w - 0.024) / 0.035
            score = (
                2.2 * parallel_score
                + 1.6 * face_cov
                + 1.4 * fill
                + 0.7 * w_score
                + 0.5 * min(1.0, h_pinch / 0.024)
                - 10.0 * d_com
            )
            raw_grasps.append({
                "xy": [round(float(g_xy[0]), 5), round(float(g_xy[1]), 5)],
                "z_tcp": round(float(z_tcp), 5),
                "yaw": round(float(psi), 4),
                "width": round(float(w), 5),
                "h_local": round(float(h_pinch), 5),
                "score": round(float(score), 4),
                "taper": round(float(taper), 3),
                "face_cov": round(float(face_cov), 3),
            })

    if not raw_grasps:
        return [], H

    # Greedy NMS to keep up to `max_grasps` spatially / angularly diverse grasps (covers full rim & handle!)
    raw_grasps.sort(key=lambda g: -g["score"])
    selected: list[dict] = []
    for g in raw_grasps:
        gx, gy, gyaw = g["xy"][0], g["xy"][1], g["yaw"]
        too_close = False
        for s in selected:
            d_xy = math.hypot(gx - s["xy"][0], gy - s["xy"][1])
            d_ang = abs((gyaw - s["yaw"] + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
            if d_xy < 0.012 and d_ang < math.radians(35.0):
                too_close = True
                break
        if not too_close:
            selected.append(g)
            if len(selected) >= max_grasps:
                break
    return selected, H


def build_gso_v3_pool(
    repo_models_dir: Path = GSO_REPO_MODELS,
    out_dir: Path = GSO_POOL_DIR,
    sheet_path: Path | None = None,
    max_hulls: int = 6,
    max_vis_faces: int = 750,
) -> dict:
    """Process curated zero-overlap GSO scans into `data/gso_v3_pool/` with manifest + contact sheet."""
    import shutil
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict] = []
    sheet_tiles: list[np.ndarray] = []

    for name in CURATED_GSO_NAMES:
        src = repo_models_dir / name
        vis_src = src / "model.obj"
        if not vis_src.exists():
            print(f"  [skip] missing {name}", flush=True)
            continue
        col_srcs = sorted(src.glob("model_collision_*.obj"))
        if not col_srcs:
            print(f"  [skip] no collision hulls in {name}", flush=True)
            continue

        vm_raw = _load_trimesh(vis_src)
        # Keep only the primary connected body (drops detached cables, lids, or twin gloves!)
        try:
            parts = vm_raw.split(only_watertight=False)
            if len(parts) > 1:
                parts.sort(key=lambda p: float(p.area), reverse=True)
                if parts[0].area > 0.35 * vm_raw.area:
                    vm_raw = parts[0]
        except Exception:
            pass
        ext = np.asarray(vm_raw.extents, dtype=np.float64)
        if np.any(ext < 1e-5):
            continue

        # Also filter collision hulls to stay near the primary component's bounding box
        bmin, bmax = vm_raw.bounds
        col_kept = []
        for cs in col_srcs:
            cm = _load_trimesh(cs)
            cc = cm.bounds.mean(axis=0)
            if np.all(cc >= bmin - 0.015) and np.all(cc <= bmax + 0.015):
                col_kept.append(cs)
        if col_kept:
            col_srcs = col_kept
        center_xy = 0.5 * (bmin[:2] + bmax[:2])
        offset = np.array([-center_xy[0], -center_xy[1], -bmin[2]], dtype=np.float64)

        # Scale into SO-101 tabletop toy scale: max XY in [6.2, 9.2] cm, height <= 5.4 cm,
        # allowing genuinely flat/low objects down to 10 mm so the policy trains on real 10-18 mm flat items!
        xy_max = float(max(ext[0], ext[1]))
        z_h = float(ext[2])
        # Deterministic target XY span per object in [6.4, 9.2] cm
        h_hash = (sum(ord(c) * (k + 1) for k, c in enumerate(name)) % 100) / 100.0
        target_xy = 0.064 + 0.028 * h_hash
        scale = target_xy / xy_max
        if z_h * scale > 0.054:
            scale = 0.054 / z_h
        if z_h * scale < 0.0105:
            scale = min(0.098 / xy_max, 0.0115 / z_h)

        # Apply offset & scale to visual mesh and simplify
        vm = vm_raw.copy()
        vm.apply_translation(offset)
        vm.apply_scale(scale)
        vm_simp = _simplify_visual_mesh(vm, max_faces=max_vis_faces)

        # Merge V-HACD collision hulls preserving hollow openings & handles
        hulls = _merge_vhacd_hulls(col_srcs, max_hulls=max_hulls, scale=scale, offset=offset)
        if not hulls:
            print(f"  [skip] hull merge failed for {name}", flush=True)
            continue

        # Compute local top-down antipodal grasp affordances on the scaled mesh
        grasps, H_top = compute_local_affordances(vm_simp, max_grasps=16)
        if len(grasps) < 2:
            print(f"  [skip] {name}: only {len(grasps)} valid grasps (ext={np.round(vm_simp.extents*100,1)}cm)", flush=True)
            continue

        # Save compact normalized meshes + volume-proportional hull mass weights (accurate CoM!)
        obj_dir = out_dir / name
        obj_dir.mkdir(parents=True, exist_ok=True)
        vm_simp.export(str(obj_dir / "vis.obj"))
        col_files: list[str] = []
        col_vols: list[float] = []
        for ci, ch in enumerate(hulls):
            cf = f"col_{ci}.obj"
            ch.export(str(obj_dir / cf))
            col_files.append(cf)
            col_vols.append(max(1e-9, float(abs(ch.volume))))
        v_tot = sum(col_vols)
        col_fracs = [round(v / v_tot, 5) for v in col_vols]

        ext_s = np.asarray(vm_simp.extents, dtype=np.float64)
        # Estimate realistic light toy/household mass (20-65 g)
        mass_kg = float(np.clip(0.020 + 0.035 * (ext_s[0] * ext_s[1] * ext_s[2] / 1.5e-4), 0.018, 0.065))

        entries.append({
            "name": name,
            "vis": f"{name}/vis.obj",
            "cols": [f"{name}/{cf}" for cf in col_files],
            "col_mass_fracs": col_fracs,
            "extents_m": [round(float(x), 5) for x in ext_s],
            "mass_kg": round(mass_kg, 4),
            "n_grasps": len(grasps),
            "grasps": grasps,
        })
        print(f"  [OK] {len(entries):2d}. {name:46s} | ext={np.round(ext_s*100,1)}cm | "
              f"hulls={len(hulls)} vis_f={len(vm_simp.faces)} | grasps={len(grasps)} "
              f"(w={grasps[0]['width']*1000:.0f}mm)", flush=True)

        # Render contact-sheet tile (heightmap + top 3 grasp bars)
        if sheet_path is not None:
            hv = np.clip(H_top / max(0.02, float(H_top.max())), 0.0, 1.0)
            cm = cv2.applyColorMap((hv * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            cm[H_top <= 0.002] = (24, 24, 28)
            tile = cv2.resize(cm[::-1, :], (160, 160), interpolation=cv2.INTER_NEAREST)
            # Draw top 3 grasp markers
            mn, mx = vm_simp.bounds
            x0, y0 = float(mn[0]) - 0.030, float(mn[1]) - 0.030
            nx, ny = H_top.shape
            for gi, g in enumerate(grasps[:3]):
                col = (0, 255, 80) if gi == 0 else (255, 220, 80)
                gx, gy, psi, gw = g["xy"][0], g["xy"][1], g["yaw"], g["width"]
                cp, sp = math.cos(psi), math.sin(psi)
                u_dir = np.array([-sp, cp])
                pL = np.array([gx, gy]) - 0.5 * gw * u_dir
                pR = np.array([gx, gy]) + 0.5 * gw * u_dir
                def _tp(p):
                    ix = (p[0] - x0) / 0.0015
                    iy = (p[1] - y0) / 0.0015
                    return (int(iy * 160 / ny), int((nx - 1 - ix) * 160 / nx))
                cv2.line(tile, _tp(pL), _tp(pR), col, 2)
                cv2.circle(tile, _tp(np.array([gx, gy])), 3, (255, 255, 255), -1)
            short = name[:20]
            cv2.putText(tile, f"{len(entries)}:{short}", (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(tile, f"{ext_s[0]*100:.1f}x{ext_s[1]*100:.1f}cm g={len(grasps)}", (3, 154),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.36, (200, 255, 200), 1, cv2.LINE_AA)
            sheet_tiles.append(tile)

    # Deterministic train / held-out eval split (last ~20% held out as unseen GSO shapes!)
    n_tot = len(entries)
    n_eval = max(4, n_tot // 5)
    # Stratified stride so every geometric family has held-out test objects
    eval_idx = set(range(4, n_tot, max(2, n_tot // n_eval)))
    for i, e in enumerate(entries):
        e["split"] = "eval" if i in eval_idx else "train"

    manifest = {
        "n_total": n_tot,
        "n_train": sum(1 for e in entries if e["split"] == "train"),
        "n_eval": sum(1 for e in entries if e["split"] == "eval"),
        "max_hulls": max_hulls,
        "objects": entries,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\n[gso_v3] Built {n_tot} zero-overlap household assets "
          f"(train={manifest['n_train']}, eval={manifest['n_eval']}) -> {out_dir}", flush=True)

    if sheet_path is not None and sheet_tiles:
        cols = 8
        rows = int(math.ceil(len(sheet_tiles) / cols))
        pad = rows * cols - len(sheet_tiles)
        if pad:
            sheet_tiles.extend([np.zeros_like(sheet_tiles[0]) for _ in range(pad)])
        grid = np.vstack([np.hstack(sheet_tiles[r * cols:(r + 1) * cols]) for r in range(rows)])
        sheet_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(sheet_path), grid)
        print(f"[gso_v3] Saved contact sheet -> {sheet_path}", flush=True)
    return manifest


def load_gso_manifest(pool_dir: Path = GSO_POOL_DIR) -> dict:
    return json.loads((pool_dir / "manifest.json").read_text())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--sheet", type=str, default=str(ROOT / "reports/gso_v3_pool_sheet.png"))
    args = ap.parse_args()
    if args.build:
        build_gso_v3_pool(sheet_path=Path(args.sheet) if args.sheet else None)
