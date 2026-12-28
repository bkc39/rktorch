#include <gtest/gtest.h>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "torchrkt/c_api.h"
#include "torchrkt/scalar_args.hpp"

namespace {

using Handle = std::unique_ptr<tr_tensor, decltype(&tr_tensor_free)>;

constexpr int64_t kNoDoubleHolds = (int64_t{1} << 53) + 1;

Handle own(tr_tensor* t) {
  EXPECT_NE(t, nullptr) << tr_last_error();
  return {t, tr_tensor_free};
}

template <typename T>
std::vector<T> values_of(const Handle& t,
                         int (*copy)(const tr_tensor*, uint64_t, T*,
                                     uint64_t*)) {
  int64_t numel = 0;
  EXPECT_EQ(tr_tensor_numel(t.get(), &numel), 0) << tr_last_error();
  std::vector<T> out(static_cast<size_t>(numel));
  uint64_t copied = 0;
  EXPECT_EQ(copy(t.get(), out.size(), out.data(), &copied), 0)
      << tr_last_error();
  return out;
}

std::vector<int64_t> integers_of(const Handle& t) {
  return values_of<int64_t>(t, tr_tensor_copy_data_i64);
}

std::vector<double> reals_of(const Handle& t) {
  return values_of<double>(t, tr_tensor_copy_data_f64);
}

tr_dtype dtype_of(const Handle& t) {
  tr_dtype dtype = TR_DTYPE_KEEP;
  EXPECT_EQ(tr_tensor_dtype(t.get(), &dtype), 0) << tr_last_error();
  return dtype;
}

TEST(TorchrktCreation, LinspaceIncludesBothEndpoints) {
  const Handle t = own(tr_linspace_on(REAL(0.0), INTEGER(1), 5, TR_DEVICE_KEEP,
                                      0, TR_DTYPE_KEEP));
  EXPECT_EQ(dtype_of(t), TR_DTYPE_FLOAT32);
  EXPECT_EQ(reals_of(t), (std::vector<double>{0.0, 0.25, 0.5, 0.75, 1.0}));
  const Handle none = own(tr_linspace_on(REAL(0.0), REAL(1.0), 0, TR_DEVICE_CPU,
                                         0, TR_DTYPE_FLOAT64));
  EXPECT_EQ(reals_of(none), std::vector<double>{});
}

TEST(TorchrktCreation, LinspaceTruncatesToAnIntegerDtype) {
  const Handle t = own(tr_linspace_on(INTEGER(0), INTEGER(10), 5, TR_DEVICE_CPU,
                                      0, TR_DTYPE_INT64));
  EXPECT_EQ(integers_of(t), (std::vector<int64_t>{0, 2, 5, 7, 10}));
}

TEST(TorchrktCreation, LinspaceKeepsAnIntegerEndpointNoDoubleHolds) {
  const Handle t =
      own(tr_linspace_on(INTEGER(kNoDoubleHolds), INTEGER(kNoDoubleHolds), 1,
                         TR_DEVICE_CPU, 0, TR_DTYPE_INT64));
  EXPECT_EQ(integers_of(t), std::vector<int64_t>{kNoDoubleHolds});
}

TEST(TorchrktCreation, LinspaceRefusesWhatPyTorchRefuses) {
  EXPECT_EQ(tr_linspace_on(REAL(0.0), REAL(1.0), -1, TR_DEVICE_CPU, 0,
                           TR_DTYPE_FLOAT32),
            nullptr);
  EXPECT_NE(std::string(tr_last_error()).find("tr_linspace_on: "),
            std::string::npos);
  EXPECT_EQ(tr_linspace_on(NO_SCALAR, REAL(1.0), 2, TR_DEVICE_CPU, 0,
                           TR_DTYPE_FLOAT32),
            nullptr);
  EXPECT_STREQ(tr_last_error(), "tr_linspace_on: a required scalar is absent");
}

TEST(TorchrktCreation, EmptyHasTheShapeAndDtypeAskedFor) {
  const std::vector<int64_t> dims{2, 0, 3};
  const Handle t =
      own(tr_empty_on(dims.data(), 3, TR_DEVICE_CPU, 0, TR_DTYPE_INT16));
  EXPECT_EQ(dtype_of(t), TR_DTYPE_INT16);
  std::vector<int64_t> shape(3, -1);
  int64_t ndim = 0;
  ASSERT_EQ(tr_tensor_shape(t.get(), 3, shape.data(), &ndim), 0)
      << tr_last_error();
  EXPECT_EQ(shape, dims);
  const Handle scalar =
      own(tr_empty_on(nullptr, 0, TR_DEVICE_KEEP, 0, TR_DTYPE_KEEP));
  EXPECT_EQ(dtype_of(scalar), TR_DTYPE_FLOAT32);
  EXPECT_EQ(reals_of(scalar).size(), 1U);
}

TEST(TorchrktCreation, EmptyRefusesNullDims) {
  EXPECT_EQ(tr_empty_on(nullptr, 1, TR_DEVICE_CPU, 0, TR_DTYPE_FLOAT32),
            nullptr);
  EXPECT_STREQ(tr_last_error(), "tr_empty_on: null argument");
}

}  // namespace
