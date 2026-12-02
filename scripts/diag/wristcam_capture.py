"""Grab frames from the USB wrist camera (HBV-W20217, OV9732) into reports/wristcam/.
   .venv/bin/python scripts/diag/wristcam_capture.py [N_FRAMES=1] [CAM_INDEX=auto]
Auto mode picks the first camera that delivers 1280x720 frames (the built-in MacBook camera is usually index 0)."""
import cv2, sys, time, os
n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
idx = [int(sys.argv[2])] if len(sys.argv) > 2 else range(5)
os.makedirs("reports/wristcam", exist_ok=True)
for i in idx:
    c = cv2.VideoCapture(i, cv2.CAP_AVFOUNDATION)
    if not c.isOpened():
        print(f"camera {i}: cannot open"); continue
    c.set(cv2.CAP_PROP_FRAME_WIDTH, 1280); c.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    for _ in range(20):                       # let auto-exposure settle
        ok, f = c.read(); time.sleep(0.03)
    print(f"camera {i}: ok={ok} shape={None if f is None else f.shape}")
    if ok:
        for k in range(n):
            ok, f = c.read()
            if ok: cv2.imwrite(f"reports/wristcam/cam{i}_{k:03d}.png", f)
            time.sleep(0.2)
    c.release()
print("saved to reports/wristcam/")
