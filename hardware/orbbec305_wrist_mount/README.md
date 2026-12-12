# Orbbec Gemini 305 wrist mount for the Seeed SO-ARM101 Arm Kit Pro

A printable replacement for the RGB wrist-camera mount that ships with the Seeed Studio SO-ARM101 Arm Kit Pro.
It carries an Orbbec Gemini 305 instead of the 32x32 UVC board and slides into the gripper the same way.

![preview](preview.png)

| File | What |
|---|---|
| `orbbec305_wrist_mount.stl` | print this |
| `orbbec305_wrist_mount.step` | editable solid |
| `gemini305_dummy.stl` | 42 x 42 x 23 mm camera envelope in the same frame, for fit checks |
| `viewer.html` | interactive 3D view: mount, camera, kit gripper, and the kit mount as a ghost |
| `build.py` | CadQuery source |

## Where the geometry comes from

The kit mount is the solid `SO-ARM101_CAMERA_MOUNT` in Seeed's
[soarm_soft_gripper.stp](https://github.com/xiehuangbao888/soarm_soft_gripper/blob/main/soarm_soft_gripper.stp),
which Seeed's wiki links as the "camera mount insert". That file is not stored here; `build.py` takes its path.

`build.py` keeps the gripper end of that solid as it is and replaces the rest:

- **Kept unchanged:** the 4 mm tab that lies on the gripper, the dovetail key that slides into the gripper body,
  the two counterbored screw holes through the key, and the first straight wall. In CAD this region of the new part
  is identical to the kit part (0 mm3 difference).
- **New:** the arm from the first bend onwards and the camera plate.

## What changed for the Gemini 305

- **Camera bolts:** the four dia. 2 holes of the UVC board are replaced by **2x dia. 3.4 holes, 20 mm apart**, for the
  two M3 threads on the 305's rear face. They lie along the part's 35 mm height, so the stereo baseline runs the
  same way as the kit camera's image x axis.
- The camera sits on the finger-facing side of the plate with its back against it (the kit board sits behind the
  plate and looks through a window). The plate moved 4 mm forward and grew to 42 mm so the body fits.
- Same optical axis as the kit camera. The 305's depth origin sits where the kit lens' centre of projection was,
  taking that as 23 mm in front of the kit plate (an estimate from the lens length, not a measurement).
- The lens window is gone; two slots expose the camera's aluminium back for cooling.

## Print and assemble

- Orientation: flat on the 35 mm-tall profile, as the kit part. The tab and its dovetail key start a few
  millimetres above the bed (the key at 5 mm), so enable supports touching the build plate.
- PETG or PLA, 4 perimeters, 40 % infill or more. The camera weighs 68 g, far more than the UVC board, and the
  mount is held by the dovetail fit. If it is loose on your gripper, use the two screw holes in the tab.
- Camera: **2x M3x8**, no washers. The plate is 4 mm thick and the threads accept at most 4.8 mm, so M3x8 gives
  4 mm of engagement. M3x10 will bottom out.
- The camera is 42 mm wide and the plate 35 mm, so it overhangs 3.5 mm on each side. The USB-C port is on one of
  those overhanging sides and stays clear. The hole pattern is symmetric, so the camera can go on either way up.

## Checked, and not checked

Checked in CAD against the Seeed assembly: the part is one valid, watertight solid; the camera envelope does not
intersect the mount and stays 17 mm clear of the gripper body and 37 mm clear of the fingers as drawn.

Not checked: nothing has been printed or fitted. The Seeed STEP is assumed to match the printed kit parts; it
was not compared with measurements of a real gripper. Finger travel and clearance to the forearm at extreme wrist
flex were not simulated. The rear M3 hole positions are read off the datasheet drawing (Gemini 305 Datasheet
V1.0, 2026-01-05, p.13): 20.00 +/- 0.10 apart on the horizontal centreline, taken as centred on the rear face,
since no edge offset is dimensioned. Measure the camera before printing.

The sim in this repo still uses the upstream bolt-on mount and camera pose; `WRIST_MOUNT_IN_GRIPPER`,
`WRIST_CAMBODY_IN_MOUNT` and the hand-eye correction need redoing once this is on the arm.

The kept end of the part is Seeed's geometry. Their repository states no licence, so treat this as a part for
your own arm rather than something to redistribute.
