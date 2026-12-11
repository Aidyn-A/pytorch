#include <sstream>

#ifndef ROCM_ON_WINDOWS
#if CUDART_VERSION >= 13000 || defined(TORCH_CUDA_USE_NVTX3)
#include <nvtx3/nvtx3.hpp>
#else
#include <nvToolsExt.h>
#endif
#else // ROCM_ON_WINDOWS
#include <c10/util/Exception.h>
#endif // ROCM_ON_WINDOWS
#include <c10/cuda/CUDAGuard.h>
#ifndef USE_ROCM
#include <c10/cuda/driver_api.h>
#endif
#include <c10/util/ApproximateClock.h>
#include <c10/util/ScopeExit.h>
#include <c10/util/irange.h>
#include <torch/csrc/profiler/stubs/base.h>
#include <torch/csrc/profiler/util.h>

namespace torch::profiler::impl {
namespace {

static void cudaCheck(cudaError_t result, const char* file, int line) {
  if (result != cudaSuccess) {
    std::stringstream ss;
    ss << file << ':' << line << ": ";
    if (result == cudaErrorInitializationError) {
      // It is common for users to use DataLoader with multiple workers
      // and the autograd profiler. Throw a nice error message here.
      ss << "CUDA initialization error. "
         << "This can occur if one runs the profiler in CUDA mode on code "
         << "that creates a DataLoader with num_workers > 0. This operation "
         << "is currently unsupported; potential workarounds are: "
         << "(1) don't use the profiler in CUDA mode or (2) use num_workers=0 "
         << "in the DataLoader or (3) Don't profile the data loading portion "
         << "of your code. https://github.com/pytorch/pytorch/issues/6313 "
         << "tracks profiler support for multi-worker DataLoader.";
    } else {
      ss << cudaGetErrorString(result);
    }
    TORCH_CHECK(false, std::move(ss).str());
  }
}
#define TORCH_CUDA_CHECK(result) cudaCheck(result, __FILE__, __LINE__);

#ifndef USE_ROCM
auto useContext(CUcontext context) {
  auto* driver = c10::cuda::DriverAPI::get();
  CUcontext previous = nullptr;
  C10_CUDA_DRIVER_CHECK(driver->cuCtxGetCurrent_(&previous));
  if (previous != context) {
    C10_CUDA_DRIVER_CHECK(driver->cuCtxSetCurrent_(context));
  }
  return c10::make_scope_exit([=] {
    if (previous != context) {
      C10_CUDA_DRIVER_CHECK_WARN(
          driver->cuCtxSetCurrent_(previous), "restoring profiler context");
    }
  });
}
#endif

struct ProfilerCUDAEvent {
  explicit ProfilerCUDAEvent(c10::DeviceIndex device_index)
      : device(device_index) {
    TORCH_CUDA_CHECK(cudaEventCreate(&event));
#ifndef USE_ROCM
    C10_CUDA_DRIVER_CHECK(
        c10::cuda::DriverAPI::get()->cuCtxGetCurrent_(&context));
#endif
  }

  ~ProfilerCUDAEvent() {
#ifdef USE_ROCM
    c10::cuda::OptionalCUDAGuard guard;
    if (c10::cuda::current_context_device() != device) {
      guard.set_index(device);
    }
#else
    auto guard = useContext(context);
#endif
    C10_CUDA_CHECK_WARN(cudaEventDestroy(event));
  }

  cudaEvent_t event = nullptr;
  c10::DeviceIndex device;
#ifndef USE_ROCM
  CUcontext context = nullptr;
#endif
};

struct CUDAMethods : public ProfilerStubs {
  void record(
      c10::DeviceIndex* device,
      ProfilerVoidEventStub* event,
      int64_t* cpu_ns) const override {
    auto context_device = c10::cuda::current_context_device();
    at::cuda::OptionalCUDAGuard guard;
    if (!context_device) {
      context_device = c10::cuda::getDeviceIndexWithPrimaryContext();
      if (context_device) {
        guard.set_index(*context_device);
      }
    }
    const auto index =
        context_device ? *context_device : c10::cuda::current_device();
    if (device) {
      *device = index;
    }
    auto cuda_event = std::make_shared<ProfilerCUDAEvent>(index);
    auto stream = at::cuda::getCurrentCUDAStream(index);
    if (cpu_ns) {
      *cpu_ns = c10::getTime();
    }
    TORCH_CUDA_CHECK(cudaEventRecord(cuda_event->event, stream));
    *event = std::move(cuda_event);
  }

  float elapsed(
      const ProfilerVoidEventStub* event_,
      const ProfilerVoidEventStub* event2_) const override {
    const auto* event = static_cast<const ProfilerCUDAEvent*>(event_->get());
    const auto* event2 = static_cast<const ProfilerCUDAEvent*>(event2_->get());
#ifdef USE_ROCM
    if (event->device != event2->device) {
      return 0;
    }
    c10::cuda::OptionalCUDAGuard guard;
    if (c10::cuda::current_context_device() != event->device) {
      guard.set_index(event->device);
    }
#else
    if (event->context != event2->context) {
      return 0;
    }
    auto guard = useContext(event->context);
#endif
    TORCH_CUDA_CHECK(cudaEventSynchronize(event->event));
    TORCH_CUDA_CHECK(cudaEventSynchronize(event2->event));
    float ms = 0;
    TORCH_CUDA_CHECK(cudaEventElapsedTime(&ms, event->event, event2->event));
    // NOLINTNEXTLINE(bugprone-narrowing-conversions,cppcoreguidelines-avoid-magic-numbers,cppcoreguidelines-narrowing-conversions)
    return ms * 1000.0;
  }

#ifndef ROCM_ON_WINDOWS
  void mark(const char* name) const override {
    ::nvtxMark(name);
  }

  void rangePush(const char* name) const override {
    ::nvtxRangePushA(name);
  }

  void rangePop() const override {
    ::nvtxRangePop();
  }
#else // ROCM_ON_WINDOWS
  static void printUnavailableWarning() {
    TORCH_WARN_ONCE("Warning: roctracer isn't available on Windows");
  }
  void mark(const char* name) const override {
    printUnavailableWarning();
  }
  void rangePush(const char* name) const override {
    printUnavailableWarning();
  }
  void rangePop() const override {
    printUnavailableWarning();
  }
#endif

  void onEachDevice(std::function<void(int)> op) const override {
    at::cuda::OptionalCUDAGuard device_guard;
    for (const auto i : c10::irange(at::cuda::device_count())) {
      device_guard.set_index(i);
      op(i);
    }
  }

  void synchronize() const override {
    TORCH_CUDA_CHECK(cudaDeviceSynchronize());
  }

  bool enabled() const override {
    return true;
  }
};

struct RegisterCUDAMethods {
  RegisterCUDAMethods() {
    static CUDAMethods methods;
    registerCUDAMethods(&methods);
  }
};
RegisterCUDAMethods reg;

} // namespace
} // namespace torch::profiler::impl
