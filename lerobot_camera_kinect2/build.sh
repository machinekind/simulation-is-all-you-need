#!/bin/sh
# Build the pykinect2 extension (libfreenect2 binding) into the plugin package.
# Needs: third_party/freenect2 (see ../setup.sh --kinect) and pybind11 in .venv.
set -e
cd "$(dirname "$0")/lerobot_camera_kinect2"
ROOT=$(cd ../.. && pwd)
PY=$ROOT/.venv/bin/python
LF2=$ROOT/third_party/freenect2
EXT=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")

if [ "$(uname)" = "Darwin" ]; then
  EXTRA_FLAGS="-undefined dynamic_lookup"
else
  EXTRA_FLAGS="-fPIC"
fi

c++ -O3 -std=c++17 -shared $EXTRA_FLAGS \
  $($PY -m pybind11 --includes) -I"$LF2/include" \
  pykinect2.cpp -o "pykinect2$EXT" \
  -L"$LF2/lib" -lfreenect2 -Wl,-rpath,"$LF2/lib"
echo "built pykinect2$EXT"
