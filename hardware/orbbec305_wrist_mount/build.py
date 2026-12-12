"""Wrist mount for the Orbbec Gemini 305 on the Seeed Studio SO-ARM101 Arm Kit Pro gripper.

The kit's RGB wrist-camera mount (SO-ARM101_CAMERA_MOUNT in Seeed's soarm_soft_gripper.stp) slides into the
gripper body on a dovetail key. This script keeps that end of the original solid untouched (tab, dovetail key,
two screw holes, the first straight wall) and replaces everything from the first bend onwards with a new arm
and a camera plate for the Gemini 305 (42 x 42 x 23 mm, 2x M3 on the rear face, 20 mm apart, max insertion
4.8 mm). The camera looks along the same optical axis as the kit camera, with its depth origin where the kit
lens' centre of projection was.

Reference file (not stored here):
  https://github.com/xiehuangbao888/soarm_soft_gripper/blob/main/soarm_soft_gripper.stp

Run:  python build.py /path/to/soarm_soft_gripper.stp      (needs cadquery)

Output frame: the Seeed assembly frame, straightened so the part is a prism along z, moved so z = 0 is the bed.
"""
import sys
from pathlib import Path

import cadquery as cq
import numpy as np
from OCP.BRepAdaptor import BRepAdaptor_Surface

HERE = Path(__file__).parent

# ---- Orbbec Gemini 305 (datasheet V1.0, 2026-01-05, drawing p.13) -----------------------------------------------
CAM_W, CAM_H, CAM_D = 42.0, 42.0, 23.0   # width (stereo baseline direction), height, depth
CAM_HOLE_SPACING = 20.0       # 2x M3 on the rear face, on the centreline, along the width
CAM_HOLE_D = 3.4              # M3 clearance
CAM_DEPTH_ORIGIN = 3.95       # depth origin behind the front glass

# ---- design choices ---------------------------------------------------------------------------------------------
T = 4.0                       # wall thickness, as on the kit part
KIT_COP_AHEAD = 23.0          # kit lens' centre of projection, mm in front of the kit plate's lens-side face
Y_CUT = -1.0                  # everything of the kit part with y > Y_CUT is kept as is (bend starts at y = -2.4)
ELBOW_GAP = 4.5               # plate length between the camera edge and the elbow
VENT = (8.0, 22.0)            # two slots (along plate, along z) that expose the camera's rear case
VENT_OFFSET = 12.0            # slot centre, measured from the optical axis along the plate
FILLET = 2.5


def load_kit(step_path):
    """Kit mount and the other gripper solids, rotated so the mount's prism axis is exactly z."""
    solids = cq.importers.importStep(str(step_path)).solids().vals()
    # the mount is the only solid with four dia. 2 camera-board holes; pick it by its plate faces instead of by order
    def plate_faces(s):
        return [f for f in s.Faces() if f.geomType() == "PLANE" and f.Area() > 500 and abs(abs(f.normalAt().x) - 0.906) < 0.01]
    mount = next(s for s in solids if len(plate_faces(s)) == 2 and s.Volume() < 12000)
    others = [s for s in solids if s is not mount]
    # prism axis = axis of the long edge fillets
    axis = None
    for f in mount.Faces():
        if f.geomType() == "CYLINDER" and f.BoundingBox().zlen > 30:
            d = BRepAdaptor_Surface(f.wrapped).Cylinder().Axis().Direction()
            axis = np.array([d.X(), d.Y(), d.Z()]) * np.sign(d.Z())
            break
    tilt = np.degrees(np.arctan2(axis[0], axis[2]))           # about y; the y component is zero in this file
    fix = lambda s: s.rotate(cq.Vector(0, 0, 0), cq.Vector(0, 1, 0), -tilt)
    return fix(mount), [fix(s) for s in others]


def kit_geometry(mount):
    """Optical axis, plate directions and z range, measured on the kit mount."""
    bb = mount.BoundingBox()
    inner = next(f for f in mount.Faces() if f.geomType() == "PLANE" and f.Area() > 500 and f.normalAt().x < -0.9)
    n = inner.normalAt()
    N = np.array([n.x, n.y])                                  # viewing direction (towards the fingers)
    U = np.array([-N[1], N[0]])                               # along the plate, from the elbow to the free end
    d0 = np.dot(N, [inner.Center().x, inner.Center().y])
    # centre of the four camera-board holes, along the plate
    us = []
    for f in mount.Faces():
        if f.geomType() == "CYLINDER" and abs(BRepAdaptor_Surface(f.wrapped).Cylinder().Radius() - 1.0) < 0.01:
            c = f.Center()
            ax = BRepAdaptor_Surface(f.wrapped).Cylinder().Axis().Direction()
            if abs(ax.Z()) < 0.1:
                us.append(np.dot(U, [c.x, c.y]))
    u0 = (min(us) + max(us)) / 2
    wall = next(f for f in mount.Faces() if f.geomType() == "PLANE" and f.Area() > 300 and f.normalAt().x > 0.99)
    return dict(N=N, U=U, axis_on_kit_face=u0 * U + d0 * N, z0=bb.zmin, z1=bb.zmax, wall_x=wall.Center().x - T / 2,
                hole_span=max(us) - min(us))


def build(mount, g):
    N, U, z0, z1 = g["N"], g["U"], g["z0"], g["z1"]
    H = z1 - z0
    face = g["axis_on_kit_face"] + N * (KIT_COP_AHEAD - (CAM_D - CAM_DEPTH_ORIGIN))   # camera side of the new plate
    mid = face - N * T / 2

    def strip(p, q):
        p, q = np.asarray(p, float), np.asarray(q, float)
        L = np.linalg.norm(q - p)
        ang = np.degrees(np.arctan2(*(q - p)[::-1]))
        s = cq.Workplane("XY").rect(L, T).extrude(H).union(
            cq.Workplane("XY").pushPoints([(-L / 2, 0), (L / 2, 0)]).circle(T / 2).extrude(H))
        return s.rotate((0, 0, 0), (0, 0, 1), ang).translate((*(p + q) / 2, z0))

    def plate_wp(offset_n):
        o = face + N * offset_n
        return cq.Workplane(cq.Plane(origin=(o[0], o[1], (z0 + z1) / 2), xDir=(U[0], U[1], 0), normal=(N[0], N[1], 0)))

    start = (g["wall_x"], Y_CUT - 2.0)                        # first bend, directly below the kept wall
    elbow = mid - U * (CAM_H / 2 + ELBOW_GAP)
    tip = mid + U * (CAM_H / 2 - T / 2)
    # the first segment butts against the cut face of the kept wall (no overlap, so the union stays clean)
    stub = cq.Workplane("XY").box(T, Y_CUT - start[1], H, centered=(True, False, False)).translate((start[0], start[1], z0))
    arm = stub.union(strip(start, elbow)).union(strip(elbow, tip))
    # round the inside corner of the elbow (the first bend is obtuse and stays sharp: filleting it breaks the solid)
    sel = cq.selectors.BoxSelector((elbow[0] - 3.5, elbow[1] - 3.5, z0 + 0.1), (elbow[0] + 3.5, elbow[1] + 3.5, z1 - 0.1))
    arm = arm.edges(sel).edges("|Z").fillet(FILLET)
    cut = plate_wp(1).pushPoints([(0, -CAM_HOLE_SPACING / 2), (0, CAM_HOLE_SPACING / 2)]).circle(CAM_HOLE_D / 2).extrude(-(T + 2))
    cut = cut.union(plate_wp(1).pushPoints([(-VENT_OFFSET, 0), (VENT_OFFSET, 0)]).slot2D(VENT[1], VENT[0], 90).extrude(-(T + 2)))
    arm = arm.cut(cut)
    keep = cq.Workplane(obj=mount).intersect(cq.Workplane("XY").box(400, 200, 400, centered=(True, False, True)).translate((0, Y_CUT, 0)))
    part = keep.union(arm, clean=True)
    camera = plate_wp(0).rect(CAM_H, CAM_W).extrude(CAM_D)
    front = plate_wp(CAM_D - 2).rect(39, 39).extrude(2).cut(plate_wp(CAM_D - 0.8).pushPoints([(0, -9), (0, 9)]).circle(6).extrude(0.8))
    lens = plate_wp(CAM_D - 0.8).pushPoints([(0, -9), (0, 9)]).circle(4.2).extrude(0.5)
    screws = plate_wp(-T).pushPoints([(0, -10), (0, 10)]).circle(2.75).extrude(-3).union(
        plate_wp(-T).pushPoints([(0, -10), (0, 10)]).circle(1.5).extrude(8))
    return part, dict(camera=camera, front=front, lens=lens, screws=screws), dict(face=face, z0=z0)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    mount, others = load_kit(sys.argv[1])
    g = kit_geometry(mount)
    part, extras, info = build(mount, g)
    drop = (0, 0, -info["z0"])                                # z = 0 on the bed
    cq.exporters.export(part.translate(drop), str(HERE / "orbbec305_wrist_mount.step"))
    cq.exporters.export(part.translate(drop), str(HERE / "orbbec305_wrist_mount.stl"), tolerance=0.01, angularTolerance=0.1)
    cq.exporters.export(extras["camera"].translate(drop), str(HERE / "gemini305_dummy.stl"), tolerance=0.01)
    bb = part.val().BoundingBox()
    print(f"bbox {bb.xlen:.1f} x {bb.ylen:.1f} x {bb.zlen:.1f} mm, volume {part.val().Volume() / 1000:.2f} cm3, solids {part.solids().size()}")
    print("optical axis on kit face", np.round(g["axis_on_kit_face"], 2), "| hole span", round(g["hole_span"], 2), "| viewing direction", np.round(g["N"], 4))
