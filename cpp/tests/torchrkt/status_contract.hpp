#pragma once

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "torchrkt/c_api.h"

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

  class ArraySlot {
   public:
    ArraySlot() {
      soil();
    }

    tr_tensor*** array() {
      return &array_;
    }

    int64_t* length() {
      return &length_;
    }

    void expect_cleared(const char* fault, std::size_t unreachable) {
      if (unreachable != 0) {
        EXPECT_EQ(array_, nullptr) << fault << ": out";
      }
      if (unreachable != 1) {
        EXPECT_EQ(length_, 0) << fault << ": out_len";
      }
      soil();
    }

   private:
    void soil() {
      array_ = &stale_;
      length_ = 7;
    }

    tr_tensor* stale_ = nullptr;
    tr_tensor** array_ = nullptr;
    int64_t length_ = 0;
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

  void refuses(const std::string& reason, const char* fault, int status,
               ArraySlot& out, std::size_t unreachable = 2) {
    refuses(reason, fault, status);
    out.expect_cleared(fault, unreachable);
  }

  const std::array<int64_t, 1> dims{3};
  const std::array<double, 1> reals{1.0};
  const std::array<int64_t, 1> integers{1};
  const std::array<int64_t, 1> kinds{TR_SCALAR_REAL};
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
