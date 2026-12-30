/* Compile-only: pins C linkage for linspace, empty, a gradient passed to
 * backward, and the name of a grad_fn. */
#include "torchrkt/c_api.h"

void torchrkt_c_api_compile_autograd_check(void);

void torchrkt_c_api_compile_autograd_check(void) {
  tr_tensor* (*linspace)(double, int64_t, int64_t, double, int64_t, int64_t,
                         int64_t, tr_device_type, int64_t, tr_dtype) =
      tr_linspace_on;
  tr_tensor* (*empty)(const int64_t*, int64_t, tr_device_type, int64_t,
                      tr_dtype) = tr_empty_on;
  int (*backward_with)(tr_tensor*, const tr_tensor*, int) =
      tr_tensor_backward_with;
  int (*grad_fn_name)(const tr_tensor*, const char**) = tr_tensor_grad_fn_name;
  (void)linspace;
  (void)empty;
  (void)backward_with;
  (void)grad_fn_name;
}
