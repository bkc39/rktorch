#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <new>
#include <stdexcept>
#include <vector>

#include "torchrkt/c_api.h"
#include "torchrkt/detail/op_call.hpp"

// Replaces the global allocation functions for the whole test binary; they
// behave as the defaults until a test arms a one-shot failure on its thread.
namespace {
constexpr int kNeverFail = -1;
thread_local int allocations_before_failure = kNeverFail;
}  // namespace

void* operator new(std::size_t size) {
  if (allocations_before_failure == 0) {
    allocations_before_failure = kNeverFail;
    throw std::bad_alloc();
  }
  if (allocations_before_failure > 0) {
    --allocations_before_failure;
  }
  if (void* p = std::malloc(size == 0 ? 1 : size)) {
    return p;
  }
  throw std::bad_alloc();
}

void operator delete(void* p) noexcept {
  std::free(p);
}

void operator delete(void* p, std::size_t /*size*/) noexcept {
  std::free(p);
}

namespace {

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

tr_tensor* armed_grads(tr_tensor* const* ts, int64_t n, tr_tensor** grads,
                       int64_t* nbytes, int* types, int64_t* indices, int* rc) {
  allocations_before_failure = 0;
  *rc = tr_tensors_grad(ts, n, grads, nbytes, types, indices);
  allocations_before_failure = kNeverFail;
  return grads[0];
}

TEST(TorchrktAllocFailure, TensorsGradReportsAHostOomAsAStatus) {
  const std::vector<float> values{1.0F, 2.0F};
  const std::vector<int64_t> dims{2};
  const Handle x(tr_from_data(values.data(), values.size(), dims.data(), 1));
  ASSERT_EQ(tr_tensor_requires_grad_(x.t, 1), 0) << tr_last_error();
  {
    const Handle y(tr_sum(x.t));
    ASSERT_EQ(tr_tensor_backward(y.t), 0) << tr_last_error();
  }
  std::vector<tr_tensor*> ts{x.t};
  std::vector<tr_tensor*> grads{nullptr};
  std::vector<int64_t> nbytes{-1};
  std::vector<int> types{-1};
  std::vector<int64_t> indices{-1};
  int rc = -1;

  EXPECT_NO_THROW(armed_grads(ts.data(), 1, grads.data(), nbytes.data(),
                              types.data(), indices.data(), &rc))
      << "a bad_alloc escaped the C boundary";
  EXPECT_EQ(rc, 1);
  EXPECT_EQ(tr_last_error_kind(), 1) << tr_last_error();
  EXPECT_EQ(grads[0], nullptr);
}

struct ResultArray {
  tr_tensor* stale = nullptr;
  tr_tensor** array = &stale;
  int64_t length = 7;

  void expect_empty() const {
    EXPECT_EQ(array, nullptr);
    EXPECT_EQ(length, 0);
  }
};

std::vector<at::Tensor> three_of(const at::Tensor& t) {
  return {t, t, t};
}

TEST(TorchrktResultArray, AThrowAfterAnyNumberOfResultsLeavesNothing) {
  const at::Tensor t = at::ones({2});
  const auto before = t.use_count();
  constexpr int kReserveThreeHandlesAndTheArray = 5;
  for (int made = 0; made < kReserveThreeHandlesAndTheArray; ++made) {
    SCOPED_TRACE(made);
    ResultArray out;
    std::vector<at::Tensor> results = three_of(t);
    const int rc = torchrkt::alloc_result_array(
        "result_array", &out.array, &out.length, [&] {
          allocations_before_failure = made;
          return std::move(results);
        });
    allocations_before_failure = kNeverFail;
    EXPECT_EQ(rc, 1);
    EXPECT_EQ(tr_last_error_kind(), 1) << tr_last_error();
    out.expect_empty();
    EXPECT_EQ(t.use_count(), before);
  }
}

TEST(TorchrktResultArray, AThrowingOpLeavesNothing) {
  ResultArray out;
  EXPECT_EQ(
      torchrkt::alloc_result_array("result_array", &out.array, &out.length,
                                   []() -> std::vector<at::Tensor> {
                                     throw std::runtime_error("refused");
                                   }),
      1);
  EXPECT_STREQ(tr_last_error(), "result_array: refused");
  out.expect_empty();
}

TEST(TorchrktResultArray, TheArrayAndItsHandlesAreFreedApart) {
  const at::Tensor t = at::ones({2});
  const auto before = t.use_count();
  ResultArray out;
  ASSERT_EQ(
      torchrkt::alloc_result_array("result_array", &out.array, &out.length,
                                   [&] { return three_of(t); }),
      0);
  ASSERT_EQ(out.length, 3);
  const std::vector<tr_tensor*> handles(out.array, out.array + out.length);
  tr_tensor_array_free(out.array);
  EXPECT_EQ(t.use_count(), before + 3);
  for (tr_tensor* handle : handles) {
    int64_t numel = 0;
    EXPECT_EQ(tr_tensor_numel(handle, &numel), 0) << tr_last_error();
    EXPECT_EQ(numel, 2);
    tr_tensor_free(handle);
  }
  EXPECT_EQ(t.use_count(), before);
}

TEST(TorchrktResultArray, NoResultsIsASuccessWithoutAnArray) {
  ResultArray out;
  EXPECT_EQ(
      torchrkt::alloc_result_array("result_array", &out.array, &out.length,
                                   [] { return std::vector<at::Tensor>{}; }),
      0);
  out.expect_empty();
  tr_tensor_array_free(out.array);
}

}  // namespace
