#pragma once

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

const char* tr_version(void);

/* SHA-256 of the c_api headers this shim was built from. */
const char* tr_abi_stamp(void);

/* Thread-local, as is tr_last_error_kind. */
const char* tr_last_error(void);

/* 0 generic, 1 out-of-memory. */
int tr_last_error_kind(void);

int tr_manual_seed(uint64_t seed);

/* at::get_cpu_capability(): the instruction set ATen's CPU kernels dispatch
 * to ("DEFAULT", "AVX2", "AVX512", ...), lowered by ATEN_CPU_CAPABILITY at
 * process start. Read once and fixed for the process; NULL with
 * tr_last_error set if it could not be read. */
const char* tr_cpu_capability(void);

/* Process-wide flags of at::globalContext(), shared by every thread: a write
 * is seen by every op dispatched after it on any thread, and nothing orders
 * it against an op already running. The cuDNN flags are stored on a build
 * without CUDA too. Each getter writes *out (0 or 1) and returns 0, or
 * returns 1 on a NULL out. */
int tr_set_deterministic_algorithms(int enabled, int warn_only);
int tr_get_deterministic_algorithms(int* out);
int tr_get_deterministic_algorithms_warn_only(int* out);
int tr_set_cudnn_deterministic(int enabled);
int tr_get_cudnn_deterministic(int* out);
int tr_set_cudnn_benchmark(int enabled);
int tr_get_cudnn_benchmark(int* out);

/* TF32 and float32 matmul precision, flags of the same context. A precision
 * code is 0 highest, 1 high, 2 medium, as at::Float32MatmulPrecision; the
 * setter returns 1 on any other code and writes nothing. The precision getter
 * returns 1 and leaves *out unwritten where libtorch refuses to answer:
 * after tr_set_cuda_matmul_allow_tf32 has contradicted a high or medium
 * precision. */
int tr_set_float32_matmul_precision(int precision);
int tr_get_float32_matmul_precision(int* out);
int tr_set_cuda_matmul_allow_tf32(int enabled);
int tr_get_cuda_matmul_allow_tf32(int* out);
int tr_set_cudnn_allow_tf32(int enabled);
int tr_get_cudnn_allow_tf32(int* out);

/* The intra-op thread count, which libtorch keeps per OS thread. The getter
 * writes the calling thread's count to *out and returns 0, or returns 1 on a
 * NULL out. The setter is at::set_num_threads: it sets the calling thread's
 * count and the count every thread that has not yet run a parallel op starts
 * at, and returns 1 for n < 1. */
int tr_get_num_threads(int* out);
int tr_set_num_threads(int n);

/* Sets the calling OS thread's count only, after the thread's first-use
 * set-up, and writes nothing process-wide. Writes the thread's previous count
 * to *previous and returns 0; returns 1 for n < 1 or a NULL previous, writing
 * nothing. */
int tr_set_num_threads_local(int n, int* previous);

#ifdef __cplusplus
}
#endif
