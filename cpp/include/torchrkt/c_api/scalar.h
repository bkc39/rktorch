#pragma once

/* Every argument of a Scalar is 64 bits wide: arm64 macOS packs narrower
 * arguments once they reach the stack. */
/* NOLINTNEXTLINE(performance-enum-size) */
enum tr_scalar_kind {
  TR_SCALAR_ABSENT = 0,
  TR_SCALAR_REAL = 1,
  TR_SCALAR_INTEGER = 2
};
