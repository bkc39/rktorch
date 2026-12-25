#include <gtest/gtest.h>

#include <cstdint>
#include <string>
#include <vector>

#include "torchrkt/c_api.h"
#include "torchrkt/scalar_args.hpp"

namespace {

constexpr int64_t kNoDoubleHolds = (int64_t{1} << 53) + 1;

struct Handle {
  tr_tensor* t;
  explicit Handle(tr_tensor* p) : t(p) {
    EXPECT_NE(t, nullptr) << tr_last_error();
  }
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  ~Handle() {
    tr_tensor_free(t);
  }
};

Handle make(const std::vector<int64_t>& values,
            const std::vector<int64_t>& dims) {
  return Handle(tr_from_data_i64(values.data(), values.size(), dims.data(),
                                 static_cast<int64_t>(dims.size())));
}

std::vector<int64_t> data_of(const tr_tensor* t) {
  std::uint64_t numel = 0;
  EXPECT_EQ(tr_tensor_copy_data_i64(t, 0, nullptr, &numel), 2)
      << tr_last_error();
  std::vector<int64_t> out(numel);
  EXPECT_EQ(tr_tensor_copy_data_i64(t, numel, out.data(), &numel), 0)
      << tr_last_error();
  return out;
}

int64_t ndim_of(const tr_tensor* t) {
  int64_t ndim = -1;
  EXPECT_EQ(tr_tensor_ndim(t, &ndim), 0) << tr_last_error();
  return ndim;
}

tr_dtype dtype_of(const tr_tensor* t) {
  tr_dtype out = TR_DTYPE_KEEP;
  EXPECT_EQ(tr_tensor_dtype(t, &out), 0) << tr_last_error();
  return out;
}

TEST(GeneratedArguments, AnIntegerScalarKeepsAnIntegerTensorsDtype) {
  const Handle x = make({1, kNoDoubleHolds}, {2});
  const Handle sum(tr_gen_add_scalar(x.t, INTEGER(1), INTEGER(1)));
  EXPECT_EQ(dtype_of(sum.t), TR_DTYPE_INT64);
  EXPECT_EQ(data_of(sum.t), (std::vector<int64_t>{2, kNoDoubleHolds + 1}));
  const Handle clamped(tr_gen_clamp(x.t, INTEGER(kNoDoubleHolds), NO_SCALAR));
  EXPECT_EQ(data_of(clamped.t),
            (std::vector<int64_t>{kNoDoubleHolds, kNoDoubleHolds}));
  const Handle promoted(tr_gen_add_scalar(x.t, REAL(1.0), INTEGER(1)));
  EXPECT_EQ(dtype_of(promoted.t), TR_DTYPE_FLOAT32);
}

TEST(GeneratedArguments, AScalarListKeepsEachElementsKind) {
  Handle x = make({3}, {1});
  std::vector<tr_tensor*> selves{x.t};
  const std::vector<double> reals{0.5};
  const std::vector<int64_t> integers{0};
  const std::vector<int64_t> absent{TR_SCALAR_ABSENT};
  EXPECT_EQ(tr_gen__foreach_div__scalarlist(selves.data(), 1, reals.data(),
                                            integers.data(), absent.data(), 1),
            1);
  EXPECT_STREQ(tr_last_error(),
               "tr_gen__foreach_div__scalarlist: a required scalar is absent");
  EXPECT_EQ(data_of(x.t), std::vector<int64_t>{3});
}

TEST(GeneratedArguments, AnEmptyIntListIsAValueAndItsPointerMayBeNull) {
  const Handle one = make({7}, {1});
  const std::vector<int64_t> dims{1};
  for (const int64_t* empty :
       {dims.data(), static_cast<const int64_t*>(nullptr)}) {
    const Handle scalar(tr_gen_reshape(one.t, empty, 0));
    EXPECT_EQ(ndim_of(scalar.t), 0);
    const Handle total(
        tr_gen_sum_dim_intlist(one.t, empty, 0, true, false, -1));
    EXPECT_EQ(data_of(total.t), std::vector<int64_t>{7});
  }
}

TEST(GeneratedArguments, AnEmptyTensorListGetsTorchsOwnError) {
  EXPECT_EQ(tr_gen_cat(nullptr, 0, 0), nullptr);
  EXPECT_NE(std::string(tr_last_error()).find("non-empty list of Tensors"),
            std::string::npos)
      << tr_last_error();
}

}  // namespace
