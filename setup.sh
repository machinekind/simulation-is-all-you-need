#!/bin/sh
# One-shot setup on macOS (Apple silicon): Python env, libfreenect2, Kinect binding, calibration.
# Needs Homebrew and uv.  Re-running is safe: finished steps are skipped.
set -e
cd "$(dirname "$0")"
ROOT=$(pwd)

brew list libusb jpeg-turbo glfw cmake pkgconf >/dev/null 2>&1 || brew install libusb jpeg-turbo glfw cmake pkgconf

# 1. Python 3.12 venv with LeRobot (+ dataset extras), IK solver and the binding's build deps
[ -x .venv/bin/python ] || uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'lerobot[dataset,serial-motors]==0.7.0' placo pybind11 opencv-python-headless \
  'mujoco==4.0.1' scipy tensorboard matplotlib

# 2. libfreenect2 (Kinect v2 driver), built from source into third_party/freenect2
if [ ! -f third_party/freenect2/lib/libfreenect2.dylib ]; then
  mkdir -p third_party && cd third_party
  [ -d libfreenect2-master ] || curl -sL https://github.com/OpenKinect/libfreenect2/archive/refs/heads/master.tar.gz | tar xz
  mkdir -p libfreenect2-master/build && cd libfreenect2-master/build
  JT=$(brew --prefix jpeg-turbo)
  cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ROOT/third_party/freenect2" \
    -DENABLE_CUDA=OFF -DENABLE_OPENCL=OFF -DENABLE_OPENGL=ON -DENABLE_CXX11=ON \
    -DCMAKE_POLICY_VERSION_MINIMUM=3.5 \
    -DTurboJPEG_INCLUDE_DIRS="$JT/include" -DTurboJPEG_LIBRARIES="$JT/lib/libturbojpeg.dylib"
  make -j8 install
  cd "$ROOT"
fi

# 3. pybind11 binding + the LeRobot camera plugin (editable)
lerobot_camera_kinect2/build.sh
uv pip install --python .venv/bin/python -e ./lerobot_camera_kinect2

# 4. Arm calibration into LeRobot's cache (don't overwrite a newer one)
CAL=~/.cache/huggingface/lerobot/calibration
for f in robots/so_follower/my_follower.json teleoperators/so_leader/my_leader.json; do
  [ -f "$CAL/$f" ] || { mkdir -p "$(dirname "$CAL/$f")"; cp "calibration/$f" "$CAL/$f"; echo "installed $CAL/$f"; }
done
echo "done. Start the UI:  .venv/bin/python scripts/arm_ui.py"
