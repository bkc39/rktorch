/* Compile-only: pins C linkage for string arguments, memory formats and lists
 * of tensors. */
#include "torchrkt/c_api.h"

void torchrkt_c_api_compile_strings_lists_check(void);

void torchrkt_c_api_compile_strings_lists_check(void) {
  void (*tensor_array_free)(tr_tensor**) = tr_tensor_array_free;
  int (*split_tensor)(const tr_tensor*, int64_t, int64_t, tr_tensor***,
                      int64_t*) = tr_gen_split_tensor;
  tr_tensor* (*einsum)(const char*, int64_t, const tr_tensor* const*, int64_t,
                       const int64_t*, int64_t, bool) = tr_gen_einsum;
  tr_tensor* (*clone)(const tr_tensor*, int32_t) = tr_gen_clone;
  (void)tensor_array_free;
  (void)split_tensor;
  (void)einsum;
  (void)clone;
}
