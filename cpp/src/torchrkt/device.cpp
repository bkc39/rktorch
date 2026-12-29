#include "torchrkt/c_api/device.h"

#include <ATen/detail/MPSHooksInterface.h>
#include <torch/torch.h>

#include <atomic>
#include <cstdint>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>

#include "torchrkt/detail/device.hpp"
#include "torchrkt/detail/dtype.hpp"
#include "torchrkt/detail/error.hpp"
#include "torchrkt/detail/op_call.hpp"
#include "torchrkt/detail/tensor_handle.hpp"

#ifdef TORCHRKT_WITH_CUDA_ALLOCATOR
#include <c10/cuda/CUDAAllocatorConfig.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#endif

namespace torchrkt {

namespace {

std::atomic<int64_t> g_default_device{0};

int64_t pack_device(tr_device_type type, int64_t index) {
  return (index << 2) | static_cast<int64_t>(type);
}

}  // namespace

tr_device_type type_of(const torch::Device& d) {
  if (d.is_cuda()) {
    return TR_DEVICE_CUDA;
  }
  if (d.is_mps()) {
    return TR_DEVICE_MPS;
  }
  return TR_DEVICE_CPU;
}

torch::Device to_torch_device(tr_device_type type, int64_t index) {
  switch (type) {
    case TR_DEVICE_CPU:
      if (index != 0) {
        throw std::invalid_argument("CPU device index must be 0");
      }
      return torch::Device(torch::kCPU);
    case TR_DEVICE_CUDA:
      if (index < 0 ||
          index >= static_cast<int64_t>(torch::cuda::device_count())) {
        throw std::invalid_argument("CUDA device index out of range");
      }
      return torch::Device(torch::kCUDA,
                           static_cast<torch::DeviceIndex>(index));
    case TR_DEVICE_MPS:
      // MPS exposes a single device; there is no ordinal to pick. Validated
      // before availability so the check is provable on Metal-less hosts.
      if (index != 0) {
        throw std::invalid_argument("MPS device index must be 0");
      }
      // Unlike CUDA (rejected via device_count), MPS has no count query, so
      // the direct to-device/creation paths need their own guard.
      if (!torch::mps::is_available()) {
        throw std::invalid_argument("MPS is not available");
      }
      return torch::Device(torch::kMPS);
    case TR_DEVICE_KEEP:
      break;
  }
  throw std::invalid_argument("unknown tr_device_type");
}

torch::Tensor convert(const torch::Tensor& v, tr_device_type type,
                      int64_t index, tr_dtype dtype) {
  std::optional<torch::Device> device;
  if (type != TR_DEVICE_KEEP) {
    device = to_torch_device(type, index);
  }
  std::optional<torch::ScalarType> scalar_type;
  if (dtype != TR_DTYPE_KEEP) {
    scalar_type = to_scalar_type(dtype);
  }
  return v.to(scalar_type, /*layout=*/std::nullopt, device,
              /*pin_memory=*/std::nullopt, /*non_blocking=*/false,
              /*copy=*/false, /*memory_format=*/std::nullopt);
}

// set_data's own precondition (has_compatible_shallow_copy_type), checked
// up front so the rebinding steps of tr_tensor_to_ cannot throw
bool rebindable(const torch::Tensor& dst, const torch::Tensor& src) {
  return dst.unsafeGetTensorImpl()->has_compatible_shallow_copy_type(
      src.key_set());
}

torch::Device current_default_device() {
  const int64_t packed = g_default_device.load(std::memory_order_seq_cst);
  const auto type = static_cast<tr_device_type>(packed & 3);
  const int64_t index =
      static_cast<int64_t>(static_cast<uint64_t>(packed) >> 2U);
  return to_torch_device(type, index);
}

void set_default_device(tr_device_type type, int64_t index) {
  if (type == TR_DEVICE_CUDA) {
    if (!torch::cuda::is_available()) {
      throw std::invalid_argument("CUDA is not available");
    }
    if (index < 0 ||
        index >= static_cast<int64_t>(torch::cuda::device_count())) {
      throw std::invalid_argument("CUDA device index out of range");
    }
  } else if (type == TR_DEVICE_MPS) {
    if (index != 0) {
      throw std::invalid_argument("MPS device index must be 0");
    }
    if (!torch::mps::is_available()) {
      throw std::invalid_argument("MPS is not available");
    }
  } else if (type == TR_DEVICE_CPU) {
    if (index != 0) {
      throw std::invalid_argument("CPU device index must be 0");
    }
  } else {
    throw std::invalid_argument("unknown tr_device_type");
  }
  g_default_device.store(pack_device(type, index), std::memory_order_seq_cst);
}

#ifdef TORCHRKT_WITH_CUDA_ALLOCATOR
namespace {

// the precondition every per-device CUDA query shares
c10::DeviceIndex checked_cuda_index(int64_t device_index) {
  if (!torch::cuda::is_available()) {
    throw std::runtime_error("CUDA is not available");
  }
  if (device_index < 0 ||
      device_index >= static_cast<int64_t>(torch::cuda::device_count())) {
    throw std::invalid_argument("CUDA device index out of range");
  }
  return static_cast<c10::DeviceIndex>(device_index);
}

}  // namespace
#endif

}  // namespace torchrkt

extern "C" {

// Value-returning ABI: hand-rolled catch returns 0 but records tr_last_error.
int tr_cuda_is_available(void) {
  torchrkt::clear_error();
  try {
    return torch::cuda::is_available() ? 1 : 0;
  } catch (const std::exception& e) {
    torchrkt::record_failure("tr_cuda_is_available", e);
    return 0;
  } catch (...) {
    torchrkt::record_unknown_failure("tr_cuda_is_available");
    return 0;
  }
}

int tr_cuda_device_count(void) {
  torchrkt::clear_error();
  try {
    return torch::cuda::is_available()
               ? static_cast<int>(torch::cuda::device_count())
               : 0;
  } catch (const std::exception& e) {
    torchrkt::record_failure("tr_cuda_device_count", e);
    return 0;
  } catch (...) {
    torchrkt::record_unknown_failure("tr_cuda_device_count");
    return 0;
  }
}

int tr_mps_is_available(void) {
  torchrkt::clear_error();
  try {
    return torch::mps::is_available() ? 1 : 0;
  } catch (const std::exception& e) {
    torchrkt::record_failure("tr_mps_is_available", e);
    return 0;
  } catch (...) {
    torchrkt::record_unknown_failure("tr_mps_is_available");
    return 0;
  }
}

int tr_cuda_memory_stats(int64_t device_index, int64_t* out_allocated,
                         int64_t* out_reserved, int64_t* out_peak_allocated) {
  if (!out_allocated || !out_reserved || !out_peak_allocated) {
    return torchrkt::null_arg_status("tr_cuda_memory_stats");
  }
#ifndef TORCHRKT_WITH_CUDA_ALLOCATOR
  (void)device_index;
  return torchrkt::status_call("tr_cuda_memory_stats", [] {
    throw std::runtime_error("CUDA support is not compiled into this build");
  });
#else
  return torchrkt::status_call("tr_cuda_memory_stats", [&] {
    const c10::DeviceIndex device = torchrkt::checked_cuda_index(device_index);
    // getDeviceStats throws on a never-initialized allocator; report zeros.
    if (!c10::cuda::CUDACachingAllocator::get()->initialized()) {
      *out_allocated = 0;
      *out_reserved = 0;
      *out_peak_allocated = 0;
      return;
    }
    const auto stats = c10::cuda::CUDACachingAllocator::getDeviceStatsBroken(device);
    const auto agg =
        static_cast<size_t>(c10::CachingDeviceAllocator::StatType::AGGREGATE);
    *out_allocated = stats.allocated_bytes[agg].current;
    *out_reserved = stats.reserved_bytes[agg].current;
    *out_peak_allocated = stats.allocated_bytes[agg].peak;
  });
#endif
}

int tr_cuda_mem_get_info(int64_t device_index, int64_t* out_free,
                         int64_t* out_total) {
  if (!out_free || !out_total) {
    return torchrkt::null_arg_status("tr_cuda_mem_get_info");
  }
#ifndef TORCHRKT_WITH_CUDA_ALLOCATOR
  (void)device_index;
  return torchrkt::status_call("tr_cuda_mem_get_info", [] {
    throw std::runtime_error("CUDA support is not compiled into this build");
  });
#else
  return torchrkt::status_call("tr_cuda_mem_get_info", [&] {
    const c10::DeviceIndex device = torchrkt::checked_cuda_index(device_index);
    const c10::cuda::CUDAGuard guard(device);
    size_t free_bytes = 0;
    size_t total_bytes = 0;
    C10_CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    *out_free = static_cast<int64_t>(free_bytes);
    *out_total = static_cast<int64_t>(total_bytes);
  });
#endif
}

int tr_cuda_reset_peak_stats(int64_t device_index) {
#ifndef TORCHRKT_WITH_CUDA_ALLOCATOR
  (void)device_index;
  return torchrkt::status_call("tr_cuda_reset_peak_stats", [] {
    throw std::runtime_error("CUDA support is not compiled into this build");
  });
#else
  return torchrkt::status_call("tr_cuda_reset_peak_stats", [&] {
    const c10::DeviceIndex device = torchrkt::checked_cuda_index(device_index);
    if (!c10::cuda::CUDACachingAllocator::get()->initialized()) {
      return;
    }
    c10::cuda::CUDACachingAllocator::resetPeakStats(device);
  });
#endif
}

int tr_cuda_set_allocator_settings(const char* settings) {
  if (!settings) {
    return torchrkt::null_arg_status("tr_cuda_set_allocator_settings");
  }
  return torchrkt::status_call("tr_cuda_set_allocator_settings", [&] {
#ifdef TORCHRKT_WITH_CUDA_ALLOCATOR
    c10::cuda::CUDACachingAllocator::setAllocatorSettings(
        std::string(settings));
#endif
  });
}

int tr_cuda_empty_cache(void) {
  return torchrkt::status_call("tr_cuda_empty_cache", [&] {
#ifdef TORCHRKT_WITH_CUDA_ALLOCATOR
    if (torch::cuda::is_available()) {
      c10::cuda::CUDACachingAllocator::emptyCache();
    }
#endif
  });
}

int tr_mps_empty_cache(void) {
  return torchrkt::status_call("tr_mps_empty_cache", [&] {
    // The hooks' default implementation throws when the backend is absent;
    // mirror tr_cuda_empty_cache's no-op success instead.
    if (torch::mps::is_available()) {
      at::detail::getMPSHooks().emptyCache();
    }
  });
}

int tr_mps_memory_info(int64_t* out_allocated, int64_t* out_driver,
                       int64_t* out_recommended_max) {
  if (!out_allocated || !out_driver || !out_recommended_max) {
    return torchrkt::null_arg_status("tr_mps_memory_info");
  }
  return torchrkt::status_call("tr_mps_memory_info", [&] {
    *out_allocated = 0;
    *out_driver = 0;
    *out_recommended_max = 0;
    // The hooks' defaults throw when the backend is absent; report zeros
    // instead, as tr_mps_empty_cache reports a no-op success.
    if (!torch::mps::is_available()) {
      return;
    }
    const at::MPSHooksInterface& hooks = at::detail::getMPSHooks();
    *out_allocated = static_cast<int64_t>(hooks.getCurrentAllocatedMemory());
    *out_driver = static_cast<int64_t>(hooks.getDriverAllocatedMemory());
    *out_recommended_max =
        static_cast<int64_t>(hooks.getRecommendedMaxMemory());
  });
}

int tr_set_default_device(tr_device_type type, int64_t index) {
  return torchrkt::status_call("tr_set_default_device", [&] {
    torchrkt::set_default_device(type, index);
  });
}

int tr_get_default_device(tr_device_type* out_type, int64_t* out_index) {
  if (!out_type || !out_index) {
    return torchrkt::null_arg_status("tr_get_default_device");
  }
  return torchrkt::status_call("tr_get_default_device", [&] {
    const torch::Device d = torchrkt::current_default_device();
    *out_type = torchrkt::type_of(d);
    *out_index = d.has_index() ? static_cast<int64_t>(d.index()) : 0;
  });
}

tr_tensor* tr_tensor_to_device(const tr_tensor* t, tr_device_type type,
                               int64_t index) {
  if (!t) {
    return torchrkt::null_arg("tr_tensor_to_device");
  }
  return torchrkt::alloc_result("tr_tensor_to_device", [&] {
    return torchrkt::convert(t->value, type, index, TR_DTYPE_KEEP);
  });
}

tr_tensor* tr_tensor_to(const tr_tensor* t, tr_device_type type, int64_t index,
                        tr_dtype dtype) {
  if (!t) {
    return torchrkt::null_arg("tr_tensor_to");
  }
  return torchrkt::alloc_result("tr_tensor_to", [&] {
    return torchrkt::convert(t->value, type, index, dtype);
  });
}

int tr_tensor_to_(tr_tensor* t, tr_device_type type, int64_t index,
                  tr_dtype dtype) {
  if (!t) {
    return torchrkt::null_arg_status("tr_tensor_to_");
  }
  return torchrkt::status_call("tr_tensor_to_", [&] {
    // no_grad: a grad-tracking conversion would hand set_data a non-leaf.
    const torch::NoGradGuard no_grad;
    torch::Tensor& v = t->value;
    const torch::Tensor moved = torchrkt::convert(v, type, index, dtype);
    if (moved.is_same(v)) {
      return;
    }
    // Everything expected to throw — both allocating conversions and the
    // shallow-copy compatibility checks set_data would make — happens
    // before either rebind; should the grad rebind still throw, the
    // tensor rebind is rolled back. Either way t is untouched on failure:
    // nothing is half-moved, and a retry cannot short-circuit past the grad.
    torch::Tensor moved_grad;
    if (v.grad().defined()) {
      moved_grad = torchrkt::convert(v.grad(), type, index, dtype);
    }
    const bool rebind_grad =
        moved_grad.defined() && !moved_grad.is_same(v.grad());
    TORCH_CHECK(torchrkt::rebindable(v, moved),
                "tr_tensor_to_: incompatible tensor type for set_data");
    TORCH_CHECK(!rebind_grad || torchrkt::rebindable(v.grad(), moved_grad),
                "tr_tensor_to_: incompatible grad type for set_data");
    const torch::Tensor before = v.detach();
    v.set_data(moved);
    if (rebind_grad) {
      try {
        v.mutable_grad().set_data(moved_grad);
      } catch (...) {
        v.set_data(before);
        throw;
      }
    }
  });
}

int tr_tensor_device(const tr_tensor* t, tr_device_type* out_type,
                     int64_t* out_index) {
  if (!t || !out_type || !out_index) {
    return torchrkt::null_arg_status("tr_tensor_device");
  }
  return torchrkt::status_call("tr_tensor_device", [&] {
    const torch::Device d = t->value.device();
    if (!d.is_cpu() && !d.is_cuda() && !d.is_mps()) {
      throw std::invalid_argument("tensor is on an unsupported device kind");
    }
    *out_type = torchrkt::type_of(d);
    *out_index = d.has_index() ? static_cast<int64_t>(d.index()) : 0;
  });
}

int tr_cuda_bf16_supported(int64_t device_index) {
  torchrkt::clear_error();
#ifndef TORCHRKT_WITH_CUDA_ALLOCATOR
  (void)device_index;
  return 0;
#else
  try {
    if (!torch::cuda::is_available() || device_index < 0 ||
        device_index >= static_cast<int64_t>(torch::cuda::device_count())) {
      return 0;
    }
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, static_cast<int>(device_index)) !=
        cudaSuccess) {
      static_cast<void>(cudaGetLastError());
      return 0;
    }
    return prop.major >= 8 ? 1 : 0;
  } catch (const std::exception& e) {
    torchrkt::record_failure("tr_cuda_bf16_supported", e);
    return 0;
  } catch (...) {
    torchrkt::record_unknown_failure("tr_cuda_bf16_supported");
    return 0;
  }
#endif
}

}  // extern "C"
