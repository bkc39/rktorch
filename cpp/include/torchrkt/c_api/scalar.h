#pragma once

/* An at::Scalar crosses as three arguments, `double x, int64_t x_int,
 * int64_t x_kind`; x_kind says which of the first two holds the value, so an
 * exact integer is never rounded to a double. A Scalar[] is the same three as
 * columns and one length. Every one is 64 bits wide: arm64 macOS packs
 * narrower arguments once they reach the stack. */
/* NOLINTNEXTLINE(performance-enum-size) */
enum tr_scalar_kind {
  TR_SCALAR_ABSENT = 0, /* None; refused where the op requires a Scalar */
  TR_SCALAR_REAL = 1,
  TR_SCALAR_INTEGER = 2
};
