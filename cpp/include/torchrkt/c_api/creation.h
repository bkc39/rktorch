#pragma once

#include <stdint.h>

#include "torchrkt/c_api/device.h"
#include "torchrkt/c_api/scalar.h"
#include "torchrkt/c_api/tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Tensor constructors. All follow tr_randn's contract: return a new
 * tr_tensor the caller releases with tr_tensor_free, or NULL on error (see
 * tr_last_error). `dims` points at `ndim` sizes; ndim==0 yields a scalar.
 * The plain constructors allocate float32 on the process default device;
 * the _on variants below choose device and dtype. */

tr_tensor* tr_zeros(const int64_t* dims, int64_t ndim);

tr_tensor* tr_ones(const int64_t* dims, int64_t ndim);

/* Every element set to `value`. */
tr_tensor* tr_full(const int64_t* dims, int64_t ndim, double value);

/* The same constructors with the device and dtype chosen at construction
 * (torch.zeros(..., device=, dtype=)); TR_DEVICE_KEEP / TR_DTYPE_KEEP fall
 * back to the process default device / float32. The tensor is allocated
 * where it will live: no construct-then-move hop through another device. */
tr_tensor* tr_zeros_on(const int64_t* dims, int64_t ndim, tr_device_type type,
                       int64_t index, tr_dtype dtype);

tr_tensor* tr_ones_on(const int64_t* dims, int64_t ndim, tr_device_type type,
                      int64_t index, tr_dtype dtype);

tr_tensor* tr_full_on(const int64_t* dims, int64_t ndim, double value,
                      tr_device_type type, int64_t index, tr_dtype dtype);

/* The elements are not set: write each one before reading it. */
tr_tensor* tr_empty_on(const int64_t* dims, int64_t ndim, tr_device_type type,
                       int64_t index, tr_dtype dtype);

/* tr_full_on with an int64 fill, exact across the whole int64 range where a
 * double holds only integers up to 2^53. */
tr_tensor* tr_full_i64_on(const int64_t* dims, int64_t ndim, int64_t value,
                          tr_device_type type, int64_t index, tr_dtype dtype);

/* Values in [start, end) with the given stride, like torch.arange (always
 * float32 here, where PyTorch would infer int64 from integer arguments). */
tr_tensor* tr_arange(double start, double end, double step);

/* n x m identity (ones on the main diagonal). */
tr_tensor* tr_eye(int64_t n, int64_t m);

tr_tensor* tr_arange_on(double start, double end, double step,
                        tr_device_type type, int64_t index, tr_dtype dtype);

/* `steps` values from start to end, both included, like torch.linspace. The
 * spacing is computed in floating point, so an integer endpoint beyond 2^53
 * may be rounded unless steps is 1. */
tr_tensor* tr_linspace_on(double start, int64_t start_int, int64_t start_kind,
                          double end, int64_t end_int, int64_t end_kind,
                          int64_t steps, tr_device_type type, int64_t index,
                          tr_dtype dtype);

tr_tensor* tr_eye_on(int64_t n, int64_t m, tr_device_type type, int64_t index,
                     tr_dtype dtype);

/* Build a tensor from `numel` row-major float32 values reshaped to `dims`.
 * numel must equal the product of dims; the data is copied. */
tr_tensor* tr_from_data(const float* data, uint64_t numel, const int64_t* dims,
                        int64_t ndim);

tr_tensor* tr_from_data_on_device(const float* data, uint64_t numel,
                                  const int64_t* dims, int64_t ndim,
                                  tr_device_type device_type,
                                  int64_t device_index);

tr_tensor* tr_from_data_i64(const int64_t* data, uint64_t numel,
                            const int64_t* dims, int64_t ndim);

tr_tensor* tr_from_data_i64_on_device(const int64_t* data, uint64_t numel,
                                      const int64_t* dims, int64_t ndim,
                                      tr_device_type device_type,
                                      int64_t device_index);

/* float64 values kept exact: no float32 transit. */
tr_tensor* tr_from_data_f64(const double* data, uint64_t numel,
                            const int64_t* dims, int64_t ndim);

tr_tensor* tr_from_data_f64_on_device(const double* data, uint64_t numel,
                                      const int64_t* dims, int64_t ndim,
                                      tr_device_type device_type,
                                      int64_t device_index);

/* uint8 from a byte buffer (torch.frombuffer(..., dtype=torch.uint8)); the
 * bytes are copied, so the caller's buffer may move or die afterwards. */
tr_tensor* tr_from_data_u8(const uint8_t* data, uint64_t numel,
                           const int64_t* dims, int64_t ndim);

tr_tensor* tr_from_data_u8_on_device(const uint8_t* data, uint64_t numel,
                                     const int64_t* dims, int64_t ndim,
                                     tr_device_type device_type,
                                     int64_t device_index);

/* A tensor of `dtype` over a copy of `nbytes` element bytes in the host's
 * byte order, the inverse of tr_tensor_copy_bytes: nbytes must equal the
 * product of dims times the element size. TR_DTYPE_KEEP is rejected. Lands
 * on the process default device. */
tr_tensor* tr_from_bytes(const uint8_t* data, uint64_t nbytes,
                         const int64_t* dims, int64_t ndim, tr_dtype dtype);

/* tr_from_bytes onto the given device, as tr_from_data_on_device is to
 * tr_from_data: the process default device is neither read nor changed. */
tr_tensor* tr_from_bytes_on_device(const uint8_t* data, uint64_t nbytes,
                                   const int64_t* dims, int64_t ndim,
                                   tr_dtype dtype, tr_device_type device_type,
                                   int64_t device_index);

#ifdef __cplusplus
}
#endif
