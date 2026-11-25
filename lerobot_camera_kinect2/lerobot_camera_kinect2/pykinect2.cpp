// Minimal Python binding for libfreenect2 (Kinect v2): RGB, depth, and color registered to depth.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/logger.h>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using namespace libfreenect2;

class Kinect {
 public:
  explicit Kinect(const std::string& pipeline, bool quiet) {
    if (quiet) setGlobalLogger(createConsoleLogger(Logger::Warning));
    if (fn_.enumerateDevices() == 0) throw std::runtime_error("No Kinect v2 found (needs a USB 3 port).");
    serial_ = fn_.getDefaultDeviceSerialNumber();
    PacketPipeline* pp = nullptr;
#ifdef LIBFREENECT2_WITH_OPENGL_SUPPORT
    if (pipeline == "gl") pp = new OpenGLPacketPipeline();
#endif
    if (!pp) pp = new CpuPacketPipeline();
    dev_ = fn_.openDevice(serial_, pp);
    if (!dev_) throw std::runtime_error("Could not open Kinect " + serial_);
    listener_ = std::make_unique<SyncMultiFrameListener>(Frame::Color | Frame::Depth | Frame::Ir);
    dev_->setColorFrameListener(listener_.get());
    dev_->setIrAndDepthFrameListener(listener_.get());
    if (!dev_->start()) throw std::runtime_error("Kinect failed to start streaming.");
    reg_ = std::make_unique<Registration>(dev_->getIrCameraParams(), dev_->getColorCameraParams());
    auto ir = dev_->getIrCameraParams();
    auto c = dev_->getColorCameraParams();
    intr_ = py::dict(py::arg("depth_fx") = ir.fx, py::arg("depth_fy") = ir.fy, py::arg("depth_cx") = ir.cx,
                     py::arg("depth_cy") = ir.cy, py::arg("color_fx") = c.fx, py::arg("color_fy") = c.fy,
                     py::arg("color_cx") = c.cx, py::arg("color_cy") = c.cy);
  }
  ~Kinect() { close(); }

  void close() {
    if (dev_) {
      dev_->stop();
      dev_->close();
      delete dev_;
      dev_ = nullptr;
    }
  }

  // Returns {color: HxWx3 RGB uint8 (1080x1920), depth: 424x512 float32 mm (0 = invalid),
  //          ir: 424x512 float32, registered: 424x512x3 RGB uint8 aligned to depth, timestamp}
  py::dict get(int timeout_ms, bool color_depth) {
    if (!dev_) throw std::runtime_error("Kinect is closed.");
    FrameMap frames;
    bool ok;
    {
      py::gil_scoped_release nogil;
      ok = listener_->waitForNewFrame(frames, timeout_ms);
    }
    if (!ok) throw std::runtime_error("Kinect frame timeout.");
    Frame* color = frames[Frame::Color];
    Frame* depth = frames[Frame::Depth];
    Frame* ir = frames[Frame::Ir];
    Frame undist(512, 424, 4), regd(512, 424, 4), big(1920, 1082, 4);
    reg_->apply(color, depth, &undist, &regd, true, color_depth ? &big : nullptr);

    auto rgb = bgrx_to_rgb(color->data, color->height, color->width);
    auto reg_rgb = bgrx_to_rgb(regd.data, 424, 512);
    py::array_t<float> d({424, 512}), i({424, 512});
    std::memcpy(d.mutable_data(), undist.data, 424 * 512 * 4);
    std::memcpy(i.mutable_data(), ir->data, 424 * 512 * 4);
    py::dict out(py::arg("color") = rgb, py::arg("depth") = d, py::arg("ir") = i,
                 py::arg("registered") = reg_rgb, py::arg("timestamp") = color->timestamp);
    if (color_depth) {  // depth (mm) for every color pixel; bigdepth has a padding row top and bottom
      py::array_t<float> cd({1080, 1920});
      std::memcpy(cd.mutable_data(), big.data + 1920 * 4, 1080 * 1920 * 4);
      out["color_depth"] = cd;
    }
    listener_->release(frames);
    return out;
  }

  std::string serial() const { return serial_; }
  py::dict intrinsics() const { return intr_; }

 private:
  static py::array_t<uint8_t> bgrx_to_rgb(const unsigned char* src, size_t h, size_t w) {
    py::array_t<uint8_t> out({h, w, (size_t)3});
    uint8_t* o = out.mutable_data();
    for (size_t p = 0; p < h * w; ++p) {
      o[3 * p] = src[4 * p + 2];
      o[3 * p + 1] = src[4 * p + 1];
      o[3 * p + 2] = src[4 * p];
    }
    return out;
  }

  Freenect2 fn_;
  Freenect2Device* dev_ = nullptr;
  std::unique_ptr<SyncMultiFrameListener> listener_;
  std::unique_ptr<Registration> reg_;
  std::string serial_;
  py::dict intr_;
};

PYBIND11_MODULE(pykinect2, m) {
  m.doc() = "Kinect v2 via libfreenect2";
  py::class_<Kinect>(m, "Kinect")
      .def(py::init<const std::string&, bool>(), py::arg("pipeline") = "cpu", py::arg("quiet") = true)
      .def("get", &Kinect::get, py::arg("timeout_ms") = 2000, py::arg("color_depth") = false)
      .def("close", &Kinect::close)
      .def_property_readonly("serial", &Kinect::serial)
      .def_property_readonly("intrinsics", &Kinect::intrinsics);
}
