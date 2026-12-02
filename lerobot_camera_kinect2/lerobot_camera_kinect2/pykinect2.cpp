// Minimal Python binding for libfreenect2 (Kinect v2): RGB, depth, and color registered to depth.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <libfreenect2/libfreenect2.hpp>
#include <libfreenect2/frame_listener_impl.h>
#include <libfreenect2/registration.h>
#include <libfreenect2/packet_pipeline.h>
#include <libfreenect2/logger.h>
#include <chrono>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

namespace py = pybind11;
using namespace libfreenect2;

class Kinect {
 public:
  Kinect(const std::string& pipeline, bool quiet, float min_depth, float max_depth, bool bilateral,
         bool edge_aware) {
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
    // Depth processing config must be set before start(). Defaults = libfreenect2 defaults.
    cfg_.MinDepth = min_depth;
    cfg_.MaxDepth = max_depth;
    cfg_.EnableBilateralFilter = bilateral;
    cfg_.EnableEdgeAwareFilter = edge_aware;
    dev_->setConfiguration(cfg_);
    listener_ = std::make_unique<SyncMultiFrameListener>(Frame::Color | Frame::Depth | Frame::Ir);
    dev_->setColorFrameListener(listener_.get());
    dev_->setIrAndDepthFrameListener(listener_.get());
    if (!dev_->start()) throw std::runtime_error("Kinect failed to start streaming.");
    reg_ = std::make_unique<Registration>(dev_->getIrCameraParams(), dev_->getColorCameraParams());
    auto ir = dev_->getIrCameraParams();
    auto c = dev_->getColorCameraParams();
    intr_ = py::dict(py::arg("depth_fx") = ir.fx, py::arg("depth_fy") = ir.fy, py::arg("depth_cx") = ir.cx,
                     py::arg("depth_cy") = ir.cy, py::arg("color_fx") = c.fx, py::arg("color_fy") = c.fy,
                     py::arg("color_cx") = c.cx, py::arg("color_cy") = c.cy, py::arg("depth_k1") = ir.k1,
                     py::arg("depth_k2") = ir.k2, py::arg("depth_k3") = ir.k3, py::arg("depth_p1") = ir.p1,
                     py::arg("depth_p2") = ir.p2);
    firmware_ = dev_->getFirmwareVersion();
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
    double host_t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    Frame* color = frames[Frame::Color];
    Frame* depth = frames[Frame::Depth];
    Frame* ir = frames[Frame::Ir];
    Frame undist(512, 424, 4), regd(512, 424, 4), big(1920, 1082, 4);
    reg_->apply(color, depth, &undist, &regd, true, color_depth ? &big : nullptr);

    auto rgb = bgrx_to_rgb(color->data, color->height, color->width);
    auto reg_rgb = bgrx_to_rgb(regd.data, 424, 512);
    py::array_t<float> d({424, 512}), i({424, 512}), raw({424, 512});
    std::memcpy(d.mutable_data(), undist.data, 424 * 512 * 4);
    std::memcpy(i.mutable_data(), ir->data, 424 * 512 * 4);
    std::memcpy(raw.mutable_data(), depth->data, 424 * 512 * 4);
    // depth: undistorted (Registration::apply), mm, 0 = invalid. depth_raw: pipeline output before
    // undistortion. Device timestamps are in units of 0.125 ms; host_time = steady clock (s) on arrival.
    py::dict out(py::arg("color") = rgb, py::arg("depth") = d, py::arg("ir") = i, py::arg("depth_raw") = raw,
                 py::arg("registered") = reg_rgb, py::arg("timestamp") = color->timestamp,
                 py::arg("depth_timestamp") = depth->timestamp, py::arg("depth_sequence") = depth->sequence,
                 py::arg("color_sequence") = color->sequence, py::arg("host_time") = host_t);
    if (color_depth) {  // depth (mm) for every color pixel; bigdepth has a padding row top and bottom
      py::array_t<float> cd({1080, 1920});
      std::memcpy(cd.mutable_data(), big.data + 1920 * 4, 1080 * 1920 * 4);
      out["color_depth"] = cd;
    }
    listener_->release(frames);
    return out;
  }

  // Depth pixel (u, v) of the UNDISTORTED depth image with depth z (mm) -> color image pixel (cx, cy).
  // Lets callers sample colour for depth pixels that have no measurement, using a depth guess.
  py::array_t<float> depth_to_color(py::array_t<int> u, py::array_t<int> v, py::array_t<float> z) const {
    if (!reg_) throw std::runtime_error("Kinect is closed.");
    auto U = u.unchecked<1>(); auto V = v.unchecked<1>(); auto Z = z.unchecked<1>();
    py::ssize_t n = U.shape(0);
    py::array_t<float> out({n, (py::ssize_t)2});
    auto O = out.mutable_unchecked<2>();
    for (py::ssize_t k = 0; k < n; ++k) {
      float cx, cy;
      reg_->apply(U(k), V(k), Z(k), cx, cy);
      O(k, 0) = cx; O(k, 1) = cy;
    }
    return out;
  }

  std::string serial() const { return serial_; }
  std::string firmware() const { return firmware_; }
  py::dict intrinsics() const { return intr_; }
  py::dict config() const {
    return py::dict(py::arg("min_depth_m") = cfg_.MinDepth, py::arg("max_depth_m") = cfg_.MaxDepth,
                    py::arg("bilateral_filter") = cfg_.EnableBilateralFilter,
                    py::arg("edge_aware_filter") = cfg_.EnableEdgeAwareFilter);
  }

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
  std::string firmware_;
  py::dict intr_;
  Freenect2Device::Config cfg_;
};

PYBIND11_MODULE(pykinect2, m) {
  m.doc() = "Kinect v2 via libfreenect2";
  py::class_<Kinect>(m, "Kinect")
      .def(py::init<const std::string&, bool, float, float, bool, bool>(), py::arg("pipeline") = "cpu",
           py::arg("quiet") = true, py::arg("min_depth") = 0.5f, py::arg("max_depth") = 4.5f,
           py::arg("bilateral") = true, py::arg("edge_aware") = true)
      .def("get", &Kinect::get, py::arg("timeout_ms") = 2000, py::arg("color_depth") = false)
      .def("close", &Kinect::close)
      .def("depth_to_color", &Kinect::depth_to_color, py::arg("u"), py::arg("v"), py::arg("z_mm"))
      .def_property_readonly("serial", &Kinect::serial)
      .def_property_readonly("intrinsics", &Kinect::intrinsics)
      .def_property_readonly("firmware", &Kinect::firmware)
      .def_property_readonly("config", &Kinect::config);
}
