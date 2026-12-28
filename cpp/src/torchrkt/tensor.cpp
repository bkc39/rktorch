#include "torchrkt/c_api/tensor.h"

#include <torch/torch.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <exception>
#include <sstream>
#include <string>

#include "torchrkt/detail/device.hpp"
#include "torchrkt/detail/dtype.hpp"
#include "torchrkt/detail/error.hpp"
#include "torchrkt/detail/op_call.hpp"
#include "torchrkt/detail/tensor_handle.hpp"

extern "C" {

void tr_tensor_free(tr_tensor* t) {
  // GC finalizer; deliberately NO try/catch — a throw terminates inside
  // libtorch's noexcept release first (pinned by finalizer_death_test.cpp).
  delete t;
}

void tr_tensor_array_free(tr_tensor** array) {
  delete[] array;
}

int tr_tensor_numel(const tr_tensor* t, int64_t* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_numel");
  }
  return torchrkt::status_call("tr_tensor_numel",
                               [&] { *out = t->value.numel(); });
}

int tr_tensor_nbytes(const tr_tensor* t, int64_t* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_nbytes");
  }
  return torchrkt::status_call("tr_tensor_nbytes", [&] {
    *out = static_cast<int64_t>(t->value.nbytes());
  });
}

int tr_tensor_data_ptr(const tr_tensor* t, uint64_t* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_data_ptr");
  }
  return torchrkt::status_call("tr_tensor_data_ptr", [&] {
    *out = reinterpret_cast<std::uintptr_t>(t->value.const_data_ptr());
  });
}

int tr_tensor_storage_ptr(const tr_tensor* t, uint64_t* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_storage_ptr");
  }
  return torchrkt::status_call("tr_tensor_storage_ptr", [&] {
    *out = reinterpret_cast<std::uintptr_t>(t->value.storage().data());
  });
}

int tr_tensor_ndim(const tr_tensor* t, int64_t* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_ndim");
  }
  return torchrkt::status_call("tr_tensor_ndim",
                               [&] { *out = t->value.dim(); });
}

int tr_tensor_shape(const tr_tensor* t, int64_t capacity, int64_t* out_dims,
                    int64_t* out_ndim) {
  if (!t || !out_ndim) {
    torchrkt::set_error("tr_tensor_shape: null argument");
    return 1;
  }
  *out_ndim = 0;
  try {
    const auto sizes = t->value.sizes();
    *out_ndim = static_cast<int64_t>(sizes.size());
    if (capacity < *out_ndim) {
      return 2;
    }
    if (out_dims) {
      for (int64_t i = 0; i < *out_ndim; ++i) {
        out_dims[i] = sizes[static_cast<size_t>(i)];
      }
    }
    return 0;
  } catch (const std::exception& e) {
    torchrkt::record_failure("tr_tensor_shape", e);
    return 1;
  } catch (...) {
    torchrkt::record_unknown_failure("tr_tensor_shape");
    return 1;
  }
}

int tr_tensor_dtype(const tr_tensor* t, tr_dtype* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_dtype");
  }
  return torchrkt::status_call("tr_tensor_dtype", [&] {
    switch (t->value.scalar_type()) {
      case torch::kFloat32:
        *out = TR_DTYPE_FLOAT32;
        return;
      case torch::kFloat64:
        *out = TR_DTYPE_FLOAT64;
        return;
      case torch::kInt64:
        *out = TR_DTYPE_INT64;
        return;
      case torch::kBool:
        *out = TR_DTYPE_BOOL;
        return;
      case torch::kUInt8:
        *out = TR_DTYPE_UINT8;
        return;
      case torch::kFloat16:
        *out = TR_DTYPE_FLOAT16;
        return;
      case torch::kBFloat16:
        *out = TR_DTYPE_BFLOAT16;
        return;
      case torch::kInt8:
        *out = TR_DTYPE_INT8;
        return;
      case torch::kInt16:
        *out = TR_DTYPE_INT16;
        return;
      case torch::kInt32:
        *out = TR_DTYPE_INT32;
        return;
      default:
        throw std::invalid_argument("tensor has an unsupported dtype");
    }
  });
}

int tr_tensor_copy_data_i64(const tr_tensor* t, uint64_t capacity, int64_t* out,
                            uint64_t* out_numel) {
  if (!t || !out_numel) {
    return torchrkt::null_arg_status("tr_tensor_copy_data_i64");
  }
  return torchrkt::copy_data_call(
      "tr_tensor_copy_data_i64", capacity, out, out_numel,
      [&] { return t->value.to(torch::kCPU).to(torch::kInt64).contiguous(); });
}

int tr_tensor_copy_data_f64(const tr_tensor* t, uint64_t capacity, double* out,
                            uint64_t* out_numel) {
  if (!t || !out_numel) {
    return torchrkt::null_arg_status("tr_tensor_copy_data_f64");
  }
  return torchrkt::copy_data_call(
      "tr_tensor_copy_data_f64", capacity, out, out_numel, [&] {
        return t->value.to(torch::kCPU).to(torch::kFloat64).contiguous();
      });
}

int tr_tensor_copy_data_u8(const tr_tensor* t, uint64_t capacity, uint8_t* out,
                           uint64_t* out_numel) {
  if (!t || !out_numel) {
    return torchrkt::null_arg_status("tr_tensor_copy_data_u8");
  }
  return torchrkt::copy_data_call(
      "tr_tensor_copy_data_u8", capacity, out, out_numel,
      [&] { return t->value.to(torch::kCPU).to(torch::kUInt8).contiguous(); });
}

int tr_tensor_copy_data(const tr_tensor* t, uint64_t capacity, float* out,
                        uint64_t* out_numel) {
  if (!t || !out_numel) {
    return torchrkt::null_arg_status("tr_tensor_copy_data");
  }
  return torchrkt::copy_data_call(
      "tr_tensor_copy_data", capacity, out, out_numel, [&] {
        return t->value.to(torch::kCPU).to(torch::kFloat32).contiguous();
      });
}

int tr_tensor_copy_bytes(const tr_tensor* t, uint64_t capacity, uint8_t* out,
                         uint64_t* out_nbytes) {
  if (!t || !out_nbytes) {
    return torchrkt::null_arg_status("tr_tensor_copy_bytes");
  }
  return torchrkt::copy_tensor_bytes("tr_tensor_copy_bytes", t->value, capacity,
                                     out, out_nbytes);
}

int tr_tensor_item(const tr_tensor* t, double* out) {
  if (!t || !out) {
    return torchrkt::null_arg_status("tr_tensor_item");
  }
  return torchrkt::status_call("tr_tensor_item",
                               [&] { *out = t->value.item<double>(); });
}

tr_tensor* tr_tensor_to_dtype(const tr_tensor* t, tr_dtype dtype) {
  if (!t) {
    return torchrkt::null_arg("tr_tensor_to_dtype");
  }
  return torchrkt::alloc_result("tr_tensor_to_dtype", [&] {
    return torchrkt::convert(t->value, TR_DEVICE_KEEP, 0, dtype);
  });
}

int tr_tensor_print(const tr_tensor* t, uint64_t buffer_capacity,
                    char* out_buffer, uint64_t* out_len) {
  if (!t || !out_len) {
    torchrkt::set_error("tr_tensor_print: null argument");
    return 1;
  }
  *out_len = 0;
  try {
    std::ostringstream os;
    os << t->value;
    const std::string rendered = os.str();
    const uint64_t len = static_cast<uint64_t>(rendered.size());
    *out_len = len;
    if (buffer_capacity < len) {
      return 2;
    }
    if (out_buffer && len > 0) {
      std::copy(rendered.data(), rendered.data() + len, out_buffer);
    }
    return 0;
  } catch (const std::exception& e) {
    torchrkt::record_failure("tr_tensor_print", e);
    return 1;
  } catch (...) {
    torchrkt::record_unknown_failure("tr_tensor_print");
    return 1;
  }
}

}  // extern "C"
