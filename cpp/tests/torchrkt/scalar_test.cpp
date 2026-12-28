#include "torchrkt/detail/scalar.hpp"

#include <ATen/ops/scalar_tensor.h>
#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "torchrkt/c_api.h"
#include "torchrkt/detail/op_call.hpp"

namespace {

using torchrkt::optional_scalar;
using torchrkt::scalar;
using torchrkt::scalar_list;

constexpr int64_t kNoDoubleHolds = (int64_t{1} << 53) + 1;
constexpr int64_t kUnknown = 7;

tr_tensor* tensor_of(double real, int64_t integer, int64_t kind) {
  return torchrkt::alloc_result("scalar_test", [&] {
    return at::scalar_tensor(scalar(real, integer, kind));
  });
}

TEST(TorchrktScalar, ARealDecodesToAFloatingPointScalar) {
  const at::Scalar value = scalar(2.5, 9, TR_SCALAR_REAL);
  EXPECT_TRUE(value.isFloatingPoint());
  EXPECT_EQ(value.toDouble(), 2.5);
}

TEST(TorchrktScalar, AnIntegerDecodesToAnIntegralScalarUnrounded) {
  for (const int64_t n : {kNoDoubleHolds, std::numeric_limits<int64_t>::max(),
                          std::numeric_limits<int64_t>::min()}) {
    const at::Scalar value = scalar(0.5, n, TR_SCALAR_INTEGER);
    EXPECT_TRUE(value.isIntegral(/*includeBool=*/false));
    EXPECT_EQ(value.toLong(), n);
  }
}

TEST(TorchrktScalar, AnOptionalScalarDecodesAsARequiredOneOrToNone) {
  EXPECT_EQ(optional_scalar(1.0, 2, TR_SCALAR_ABSENT), std::nullopt);
  const std::optional<at::Scalar> real =
      optional_scalar(2.5, 0, TR_SCALAR_REAL);
  ASSERT_TRUE(real.has_value());
  EXPECT_TRUE(real->isFloatingPoint());
  const std::optional<at::Scalar> integer =
      optional_scalar(0.0, kNoDoubleHolds, TR_SCALAR_INTEGER);
  ASSERT_TRUE(integer.has_value());
  EXPECT_EQ(integer->toLong(), kNoDoubleHolds);
}

TEST(TorchrktScalar, AnUnknownKindIsRefusedAndAnAbsentOneWhereRequired) {
  EXPECT_THROW(scalar(1.0, 1, TR_SCALAR_ABSENT), std::invalid_argument);
  for (const int64_t kind : {kUnknown, int64_t{-1}, int64_t{3}}) {
    EXPECT_THROW(scalar(1.0, 1, kind), std::invalid_argument) << kind;
    EXPECT_THROW(optional_scalar(1.0, 1, kind), std::invalid_argument) << kind;
  }
}

TEST(TorchrktScalar, AListDecodesEachElementByItsOwnKind) {
  const std::array<double, 2> reals{2.5, 0.0};
  const std::array<int64_t, 2> integers{0, kNoDoubleHolds};
  const std::array<int64_t, 2> kinds{TR_SCALAR_REAL, TR_SCALAR_INTEGER};
  const std::vector<at::Scalar> values =
      scalar_list(reals.data(), integers.data(), kinds.data(), 2);
  ASSERT_EQ(values.size(), 2U);
  EXPECT_EQ(values[0].toDouble(), 2.5);
  EXPECT_EQ(values[1].toLong(), kNoDoubleHolds);
  EXPECT_TRUE(scalar_list(nullptr, nullptr, nullptr, 0).empty());

  const std::array<int64_t, 2> one_absent{TR_SCALAR_REAL, TR_SCALAR_ABSENT};
  EXPECT_THROW(scalar_list(reals.data(), integers.data(), one_absent.data(), 2),
               std::invalid_argument);
}

TEST(TorchrktScalar, ARefusedKindIsTheOpsErrorStatus) {
  tr_tensor* accepted = tensor_of(0.0, 3, TR_SCALAR_INTEGER);
  EXPECT_NE(accepted, nullptr) << tr_last_error();
  tr_tensor_free(accepted);

  EXPECT_EQ(tensor_of(1.0, 1, TR_SCALAR_ABSENT), nullptr);
  EXPECT_STREQ(tr_last_error(), "scalar_test: a required scalar is absent");
  EXPECT_EQ(tensor_of(1.0, 1, kUnknown), nullptr);
  EXPECT_STREQ(tr_last_error(), "scalar_test: unknown scalar kind 7");
}

}  // namespace
