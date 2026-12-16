#include <ATen/ATen.h>
#include <ATen/Parallel.h>
#include <gtest/gtest.h>

#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>

#include "torchrkt/c_api.h"

namespace {

constexpr int kThreads = 8;
constexpr int kRounds = 200;
constexpr int64_t kSide = 16;

struct Handle {
  tr_tensor* t;
  explicit Handle(tr_tensor* p) : t(p) {}
  Handle(const Handle&) = delete;
  Handle& operator=(const Handle&) = delete;
  Handle(Handle&& other) noexcept : t(other.t) {
    other.t = nullptr;
  }
  Handle& operator=(Handle&&) = delete;
  ~Handle() {
    tr_tensor_free(t);
  }
};

float scalar_of(const tr_tensor* t) {
  std::uint64_t numel = 1;
  float out = 0.0F;
  if (tr_tensor_copy_data(t, 1, &out, &numel) != 0) {
    return -1.0F;
  }
  return out;
}

Handle square(tr_tensor* (*make)(const int64_t*, int64_t)) {
  const std::vector<int64_t> dims = {kSide, kSide};
  return Handle(make(dims.data(), 2));
}

float one_round() {
  const Handle ones = square(tr_ones);
  const Handle twos = Handle(tr_add(ones.t, ones.t));
  const Handle product = Handle(tr_matmul(twos.t, ones.t));
  const Handle total = Handle(tr_sum(product.t));
  return scalar_of(total.t);
}

template <typename Body>
void run_threads(int count, Body body) {
  std::vector<std::thread> threads;
  threads.reserve(static_cast<size_t>(count));
  for (int k = 0; k < count; ++k) {
    threads.emplace_back(body, k);
  }
  for (auto& thread : threads) {
    thread.join();
  }
}

TEST(TorchrktThreads, ThreadsCreateOperateAndFreeIndependently) {
  constexpr float expected = 2.0F * kSide * kSide * kSide;
  std::atomic<int> wrong{0};
  run_threads(kThreads, [&wrong](int /*k*/) {
    for (int i = 0; i < kRounds; ++i) {
      if (one_round() != expected) {
        wrong.fetch_add(1);
      }
    }
  });
  EXPECT_EQ(wrong.load(), 0);
}

TEST(TorchrktThreads, ViewsOfOneStorageFreeInAnyOrderOnAnyThread) {
  const std::vector<int64_t> dims = {kThreads, kSide};
  std::vector<Handle> views;
  views.reserve(kThreads);
  {
    const Handle base = Handle(tr_ones(dims.data(), 2));
    for (int k = 0; k < kThreads; ++k) {
      views.emplace_back(tr_gen_narrow(base.t, 0, k, 1));
    }
  }
  std::atomic<int> wrong{0};
  run_threads(kThreads, [&views, &wrong](int k) {
    const Handle total = Handle(tr_sum(views[static_cast<size_t>(k)].t));
    if (scalar_of(total.t) != static_cast<float>(kSide)) {
      wrong.fetch_add(1);
    }
    tr_tensor_free(views[static_cast<size_t>(k)].t);
    views[static_cast<size_t>(k)].t = nullptr;
  });
  EXPECT_EQ(wrong.load(), 0);
}

std::string failing_mm(int64_t inner) {
  const std::vector<int64_t> left = {2, inner};
  const std::vector<int64_t> right = {inner + 1, 2};
  const Handle a = Handle(tr_zeros(left.data(), 2));
  const Handle b = Handle(tr_zeros(right.data(), 2));
  const Handle product = Handle(tr_mm(a.t, b.t));
  return product.t == nullptr ? std::string("failed") : std::string();
}

TEST(TorchrktThreads, LastErrorBelongsToTheFailingThread) {
  std::barrier both_failed(2);
  std::vector<std::string> messages(2);
  run_threads(2, [&both_failed, &messages](int k) {
    const int64_t inner = k == 0 ? 3 : 5;
    const std::string outcome = failing_mm(inner);
    both_failed.arrive_and_wait();
    messages[static_cast<size_t>(k)] = outcome + ": " + tr_last_error();
  });
  EXPECT_NE(messages[0].find("2x3 and 4x2"), std::string::npos) << messages[0];
  EXPECT_NE(messages[1].find("2x5 and 6x2"), std::string::npos) << messages[1];
}

TEST(TorchrktThreads, GradModeIsPerThread) {
  std::barrier set(2);
  std::vector<int> seen(2, -1);
  run_threads(2, [&set, &seen](int k) {
    if (k == 0) {
      EXPECT_EQ(tr_set_grad_enabled(0), 0);
    }
    set.arrive_and_wait();
    int on = -1;
    EXPECT_EQ(tr_is_grad_enabled(&on), 0);
    seen[static_cast<size_t>(k)] = on;
  });
  EXPECT_EQ(seen[0], 0);
  EXPECT_EQ(seen[1], 1);
}

template <typename Body>
auto on_new_thread(Body body) {
  decltype(body()) result{};
  std::thread([&result, &body] { result = body(); }).join();
  return result;
}

int fresh_count() {
  return on_new_thread([] { return at::get_num_threads(); });
}

void run_parallel_add() {
  const at::Tensor x = at::ones({int64_t{1} << 22});
  const at::Tensor y = at::add(x, x);
  (void)y;
}

struct LocalSet {
  int rc = -1;
  int previous = -1;
  int after_set = -1;
  int after_op = -1;
};

TEST(TorchrktNumThreads, LocalSetHoldsOnItsThreadThroughAParallelOp) {
  const int k = at::get_num_threads() + 1;
  const int fresh = fresh_count();
  const LocalSet seen = on_new_thread([k] {
    LocalSet s;
    s.rc = tr_set_num_threads_local(k, &s.previous);
    s.after_set = at::get_num_threads();
    run_parallel_add();
    s.after_op = at::get_num_threads();
    return s;
  });
  EXPECT_EQ(seen.rc, 0) << tr_last_error();
  EXPECT_EQ(seen.previous, fresh);
  EXPECT_EQ(seen.after_set, k);
  EXPECT_EQ(seen.after_op, k);
}

TEST(TorchrktNumThreads, LocalSetLeavesMainAndLaterThreadsAlone) {
  const int main_count = at::get_num_threads();
  const int k = main_count + 1;
  const int fresh = fresh_count();
  const int rc = on_new_thread([k] {
    int previous = -1;
    return tr_set_num_threads_local(k, &previous);
  });
  EXPECT_EQ(rc, 0) << tr_last_error();
  EXPECT_EQ(at::get_num_threads(), main_count);
  EXPECT_EQ(fresh_count(), fresh);
  EXPECT_NE(fresh_count(), k);
}

TEST(TorchrktNumThreads, LocalSetRefusalsWriteNothing) {
  const int before = at::get_num_threads();
  for (const int n : {0, -1}) {
    int previous = -7;
    EXPECT_EQ(tr_set_num_threads_local(n, &previous), 1) << n;
    EXPECT_NE(std::string(tr_last_error()), "") << n;
    EXPECT_EQ(previous, -7) << n;
    EXPECT_EQ(at::get_num_threads(), before) << n;
  }
  EXPECT_EQ(tr_set_num_threads_local(before + 1, nullptr), 1);
  EXPECT_EQ(at::get_num_threads(), before);
}

[[noreturn]] void exit_with_fresh_count_after_set_on_a_thread(int k) {
  std::thread([k] { at::set_num_threads(k); }).join();
  std::exit(fresh_count() == k ? 0 : 1);
}

TEST(TorchrktNumThreads, ATenSetOnAThreadMovesEveryLaterThread) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  const int k = at::get_num_threads() + 1;
  EXPECT_EXIT(exit_with_fresh_count_after_set_on_a_thread(k),
              ::testing::ExitedWithCode(0), "");
}

TEST(TorchrktNumThreads, GetAndSetRoundTrip) {
  int start = -1;
  ASSERT_EQ(tr_get_num_threads(&start), 0) << tr_last_error();
  EXPECT_EQ(start, at::get_num_threads());
  const int k = start + 1;
  EXPECT_EQ(tr_set_num_threads(k), 0) << tr_last_error();
  int read = -1;
  EXPECT_EQ(tr_get_num_threads(&read), 0);
  EXPECT_EQ(read, k);
  EXPECT_EQ(tr_set_num_threads(0), 1);
  EXPECT_EQ(tr_get_num_threads(&read), 0);
  EXPECT_EQ(read, k);
  EXPECT_EQ(tr_get_num_threads(nullptr), 1);
  EXPECT_EQ(tr_set_num_threads(start), 0);
}

}  // namespace
