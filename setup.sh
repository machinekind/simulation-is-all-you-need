#!/bin/sh
# Setup script for macOS (Apple Silicon) and Linux: Python 3.12 venv + hardware runtime dependencies.
# Optional: pass --kinect to also build libfreenect2 + the Kinect v2 Python binding (for Jenga stacking).
# Safe to re-run: completed steps are skipped.
set -e
cd "$(dirname "$0")"
ROOT=$(pwd)

WITH_KINECT=0
for arg in "$@"; do
  [ "$arg" = "--kinect" ] && WITH_KINECT=1
done

# Helper: use uv if available, otherwise fall back cleanly to python3.12 -m venv + pip
if command -v uv >/dev/null 2>&1; then
  MAKE_VENV() { uv venv --python 3.12 .venv; }
  PIP_INSTALL() { uv pip install --python .venv/bin/python "$@"; }
else
  PY312=$(command -v python3.12 || command -v python3)
  echo "note: uv not found; using $PY312 -m venv + pip"
  MAKE_VENV() { "$PY312" -m venv .venv; }
  PIP_INSTALL() { .venv/bin/python -m pip install "$@"; }
fi

# 1. Python 3.12 virtualenv + inference & hardware dependencies
[ -x .venv/bin/python ] || MAKE_VENV
PIP_INSTALL \
  'lerobot[dataset,serial-motors]==0.7.0' \
  'mujoco==4.0.1' \
  torch torchvision transformers \
  opencv-python-headless scipy pyyaml placo pybind11

# 2. Orbbec Gemini 305 SDK (for Experiment 2: pure-depth toy cleanup)
PIP_INSTALL pyorbbecsdk2 || \
  echo "note: pyorbbecsdk2 wheel unavailable for this platform; install OrbbecSDK v2 manually if using Orbbec Gemini 305."

# 3. Optional: Kinect v2 (libfreenect2 + pybind11 LeRobot camera plugin, for Experiment 1: Jenga stacking)
if [ "$WITH_KINECT" = "1" ]; then
  OS=$(uname)
  if [ "$OS" = "Darwin" ]; then
    brew list libusb jpeg-turbo glfw cmake pkgconf ffmpeg >/dev/null 2>&1 || \
      brew install libusb jpeg-turbo glfw cmake pkgconf ffmpeg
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
  else
    if [ ! -f third_party/freenect2/lib/libfreenect2.so ]; then
      echo "Building libfreenect2 on Linux (requires build-essential cmake pkg-config libusb-1.0-0-dev libturbojpeg0-dev libglfw3-dev)..."
      mkdir -p third_party && cd third_party
      [ -d libfreenect2-master ] || curl -sL https://github.com/OpenKinect/libfreenect2/archive/refs/heads/master.tar.gz | tar xz
      mkdir -p libfreenect2-master/build && cd libfreenect2-master/build
      cmake .. -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$ROOT/third_party/freenect2" \
        -DENABLE_CUDA=OFF -DENABLE_OPENCL=OFF -DENABLE_OPENGL=ON -DENABLE_CXX11=ON \
        -DCMAKE_POLICY_VERSION_MINIMUM=3.5
      make -j"$(nproc)" install
      cd "$ROOT"
    fi
  fi
  lerobot_camera_kinect2/build.sh
  PIP_INSTALL -e ./lerobot_camera_kinect2
fi

echo ""
echo "Setup complete."
echo "Next: calibrate your own SO-101 arm with lerobot-calibrate (see README.md)."
