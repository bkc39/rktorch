#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Opaque handle owning a single torch::Tensor. Create one with tr_randn (see
 * random.h); release it with tr_tensor_free. All accessors below take the
 * same size-then-fill / integer-status contract as the rest of the C API:
 *   0: success
 *   1: error  — call tr_last_error()
 *   2: caller buffer too small — the required size is written to the *out_*
 *      count and nothing is copied. */
typedef struct tr_tensor tr_tensor;

/* Element types reachable from Racket. Values are part of the C ABI, and so
 * is the enum's width: the Racket FFI marshals it as a C int, so a narrower
 * base type would be an ABI break (and C can't specify one before C23). */
/* NOLINTNEXTLINE(performance-enum-size) */
typedef enum tr_dtype {
  TR_DTYPE_FLOAT32 = 0,
  TR_DTYPE_FLOAT64 = 1,
  TR_DTYPE_INT64 = 2,
  TR_DTYPE_BOOL = 3,
  TR_DTYPE_UINT8 = 4,
  /* Appended from here on, so the earlier values stay ABI. */
  TR_DTYPE_FLOAT16 = 5,
  TR_DTYPE_BFLOAT16 = 6,
  TR_DTYPE_INT8 = 7,
  TR_DTYPE_INT16 = 8,
  TR_DTYPE_INT32 = 9,
  /* "leave the dtype alone", meaning the tensor's own dtype for a conversion
   * and float32 for a constructor. Accepted by tr_tensor_to, tr_tensor_to_,
   * tr_tensor_to_dtype, tr_zeros_on, tr_ones_on, tr_full_on, and
   * tr_full_i64_on (device.h, creation.h); every other entry point rejects
   * it as an unknown dtype. */
  TR_DTYPE_KEEP = -1
} tr_dtype;

/* Free a handle returned by tr_randn. Safe on NULL. If the underlying
 * storage release fails (e.g. a CUDA context error), the failure cannot be
 * intercepted at this layer — it terminates inside libtorch's noexcept
 * release path (see tests/torchrkt/finalizer_death_test.cpp) — so direct C
 * callers get no error report; the Racket binding layer adds its own
 * finalizer-side guard for the failure classes it can observe. */
void tr_tensor_free(tr_tensor* t);

/* Free the array in which an op returned a list of tensors, not its handles:
 * each of those needs a tr_tensor_free. NULL is a no-op. */
void tr_tensor_array_free(tr_tensor** array);

/* Total number of elements. */
int tr_tensor_numel(const tr_tensor* t, int64_t* out);

/* Total bytes of the tensor's element data: numel x element size — the
 * view's extent, not the underlying (possibly shared) storage's. */
int tr_tensor_nbytes(const tr_tensor* t, int64_t* out);

/* Address of the first element, torch.Tensor.data_ptr(): a view at a
 * nonzero offset differs from its base, a copy never matches its source, and
 * an in-place move (tr_tensor_to_) changes it whenever it moves anything. */
int tr_tensor_data_ptr(const tr_tensor* t, uint64_t* out);

/* Address of the start of the tensor's storage,
 * torch.Tensor.untyped_storage().data_ptr(): every view of one storage
 * answers the same, whatever its offset. */
int tr_tensor_storage_ptr(const tr_tensor* t, uint64_t* out);

/* Number of dimensions. */
int tr_tensor_ndim(const tr_tensor* t, int64_t* out);

/* Copy the dimension sizes into out_dims (capacity in elements). *out_ndim
 * always receives the true ndim; rc=2 if capacity < ndim. */
int tr_tensor_shape(const tr_tensor* t, int64_t capacity, int64_t* out_dims,
                    int64_t* out_ndim);

/* Copy the tensor's values as row-major float32 into out (capacity in
 * elements). The tensor is moved to CPU + float32 + contiguous first.
 * *out_numel always receives the true element count; rc=2 if capacity <
 * numel. */
int tr_tensor_copy_data(const tr_tensor* t, uint64_t capacity, float* out,
                        uint64_t* out_numel);

/* Extract the value of a single-element tensor as a double (like
 * torch.Tensor.item). Errors if the tensor has more than one element. */
int tr_tensor_item(const tr_tensor* t, double* out);

/* Copy converted to the given element type (like torch.Tensor.to). Returns a
 * new handle, NULL on error. */
tr_tensor* tr_tensor_to_dtype(const tr_tensor* t, tr_dtype dtype);

/* Report a tensor's dtype. 0: success with *out set; 1 (see
 * tr_last_error) for NULL args or a dtype outside the tr_dtype enum. */
int tr_tensor_dtype(const tr_tensor* t, tr_dtype* out);

int tr_tensor_copy_data_i64(const tr_tensor* t, uint64_t capacity, int64_t* out,
                            uint64_t* out_numel);

int tr_tensor_copy_data_f64(const tr_tensor* t, uint64_t capacity, double* out,
                            uint64_t* out_numel);

int tr_tensor_copy_data_u8(const tr_tensor* t, uint64_t capacity, uint8_t* out,
                           uint64_t* out_numel);

/* Copy the tensor's element bytes as they are, row-major in its own dtype
 * and the host's byte order (capacity in bytes): the safetensors payload,
 * and the only way a 16-bit float leaves the process without widening.
 * *out_nbytes always receives the true byte count; rc=2 if capacity <
 * nbytes. */
int tr_tensor_copy_bytes(const tr_tensor* t, uint64_t capacity, uint8_t* out,
                         uint64_t* out_nbytes);

/* Render the tensor via ATen's ostream operator into out_buffer (capacity in
 * bytes, no NUL terminator written). *out_len always receives the byte length;
 * rc=2 if buffer_capacity < len. */
int tr_tensor_print(const tr_tensor* t, uint64_t buffer_capacity,
                    char* out_buffer, uint64_t* out_len);

#ifdef __cplusplus
}
#endif
