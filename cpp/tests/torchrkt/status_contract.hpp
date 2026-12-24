#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "torchrkt/c_api.h"

// What tests/torchrkt/generated/*_test.cpp call: a refused call answers NULL
// or status 1, says why under the op's own name, and leaves NULL in every out
// slot it could reach.
class StatusContract : public ::testing::Test {
 protected:
  template <std::size_t N>
  class Slots {
   public:
    explicit Slots(tr_tensor* stale) : stale_(stale) {
      slots_.fill(stale);
    }

    tr_tensor** operator[](std::size_t i) {
      return &slots_[i];
    }

    void expect_cleared(const char* fault, std::size_t unreachable) {
      for (std::size_t i = 0; i < N; ++i) {
        if (i != unreachable) {
          EXPECT_EQ(slots_[i], nullptr) << fault << ": out slot " << i;
        }
      }
      slots_.fill(stale_);
    }

   private:
    tr_tensor* stale_;
    std::array<tr_tensor*, N> slots_;
  };

  StatusContract() : tensor(tr_ones(dims.data(), 1)), tensors{tensor, tensor} {}

  ~StatusContract() override {
    tr_tensor_free(tensor);
  }

  void SetUp() override {
    ASSERT_NE(tensor, nullptr) << tr_last_error();
    forget_last_error();
  }

  void refuses(const std::string& reason, const char* fault,
               const tr_tensor* answer) {
    EXPECT_EQ(answer, nullptr) << fault;
    expect_reason(reason, fault);
  }

  void refuses(const std::string& reason, const char* fault, int status) {
    EXPECT_EQ(status, 1) << fault;
    expect_reason(reason, fault);
  }

  template <std::size_t N>
  void refuses(const std::string& reason, const char* fault, int status,
               Slots<N>& out, std::size_t unreachable = N) {
    refuses(reason, fault, status);
    out.expect_cleared(fault, unreachable);
  }

  const std::array<int64_t, 1> dims{3};
  const std::array<double, 1> reals{1.0};
  tr_tensor* const tensor;
  const std::array<tr_tensor*, 2> tensors;
  const std::array<tr_tensor*, 1> null_entry{nullptr};

 private:
  static void expect_reason(const std::string& reason, const char* fault) {
    EXPECT_EQ(tr_last_error(), reason) << fault;
    forget_last_error();
  }

  static void forget_last_error() {
    EXPECT_EQ(tr_tensor_numel(nullptr, nullptr), 1);
  }
};
