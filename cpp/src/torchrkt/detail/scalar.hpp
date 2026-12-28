#pragma once

#include <ATen/core/Scalar.h>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "torchrkt/c_api/scalar.h"

namespace torchrkt {

inline std::optional<at::Scalar> optional_scalar(double real, int64_t integer,
                                                 int64_t kind) {
  switch (kind) {
    case TR_SCALAR_ABSENT:
      return std::nullopt;
    case TR_SCALAR_REAL:
      return at::Scalar(real);
    case TR_SCALAR_INTEGER:
      return at::Scalar(integer);
    default:
      throw std::invalid_argument("unknown scalar kind " +
                                  std::to_string(kind));
  }
}

inline at::Scalar scalar(double real, int64_t integer, int64_t kind) {
  const std::optional<at::Scalar> value = optional_scalar(real, integer, kind);
  if (!value) {
    throw std::invalid_argument("a required scalar is absent");
  }
  return *value;
}

inline std::vector<at::Scalar> scalar_list(const double* reals,
                                           const int64_t* integers,
                                           const int64_t* kinds, int64_t len) {
  std::vector<at::Scalar> values;
  values.reserve(static_cast<std::size_t>(len));
  for (int64_t i = 0; i < len; ++i) {
    values.push_back(scalar(reals[i], integers[i], kinds[i]));
  }
  return values;
}

}  // namespace torchrkt
