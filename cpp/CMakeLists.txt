cmake_minimum_required(VERSION 3.20)
project(torchrkt VERSION 0.1.0 LANGUAGES C CXX)

include(CTest)
include(GNUInstallDirs)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

include(cmake/TorchrktWarnings.cmake)
include(cmake/TorchrktTools.cmake)
include(cmake/abi_stamp.cmake)

# Provided by libtorch-bin (or python3Packages.torch's dev output) on
# CMAKE_PREFIX_PATH; see flake.nix's `torchSource` knob.
find_package(Torch CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)
pkg_check_modules(STB REQUIRED IMPORTED_TARGET stb)
pkg_check_modules(LIBJPEG REQUIRED IMPORTED_TARGET libjpeg)

# Torch's bundled Caffe2 config leaks MKL stub link directories
# ("/lib;/lib/intel64;...") into the RPATH CMake expects to rewrite at
# install time, which makes `cmake --install` fail on x86_64-linux with
# "file RPATH_CHANGE could not write new RPATH". The toolchain already
# records the real libtorch RUNPATH at link time, so drop the stubs.
if(TARGET caffe2::mkl)
  set_property(TARGET caffe2::mkl PROPERTY INTERFACE_LINK_DIRECTORIES "")
endif()

add_library(torchrkt SHARED)
add_library(torchrkt::torchrkt ALIAS torchrkt)

target_sources(torchrkt
  PRIVATE
    src/torchrkt/audio.cpp
    src/torchrkt/autocast.cpp
    src/torchrkt/autograd.cpp
    src/torchrkt/creation.cpp
    src/torchrkt/detail/error.cpp
    src/torchrkt/detail/jpeg.cpp
    src/torchrkt/detail/stb_image.c
    src/torchrkt/device.cpp
    src/torchrkt/elementwise.cpp
    src/torchrkt/global.cpp
    src/torchrkt/image.cpp
    src/torchrkt/linalg.cpp
    src/torchrkt/random.cpp
    src/torchrkt/reduce.cpp
    src/torchrkt/shape_ops.cpp
    src/torchrkt/spectral.cpp
    src/torchrkt/tensor.cpp
)

set_source_files_properties(src/torchrkt/global.cpp
  PROPERTIES COMPILE_DEFINITIONS "TORCHRKT_ABI_STAMP=\"${TORCHRKT_ABI_STAMP}\"")

# Generated shim sources; the file is owned by the codegen generator
# (nix run .#codegen), which rewrites it on every run.
include(src/torchrkt/generated/sources.cmake)

target_include_directories(torchrkt
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
)

# CUDA-only allocator surface (tr_cuda_memory_stats / tr_cuda_empty_cache):
# compiled in only against the CUDA libtorch distribution. Probe for the
# libtorch_cuda LIBRARY, not the c10/cuda headers — the CPU distribution
# ships those headers too, but they #include CUDA toolkit headers it
# does not carry. The CPU build keeps the same C API; those entry points
# report "not compiled in" (stats) or no-op cleanly (empty_cache).
# Probe beside the RESOLVED libtorch.so (TORCH_LIBRARY): with split nix
# outputs, TORCH_INSTALL_PREFIX is the -dev output whose lib/ holds no
# shared objects.
get_filename_component(TORCHRKT_TORCH_LIBDIR "${TORCH_LIBRARY}" DIRECTORY)
if(EXISTS "${TORCHRKT_TORCH_LIBDIR}/libtorch_cuda.so")
  target_compile_definitions(torchrkt PRIVATE TORCHRKT_WITH_CUDA_ALLOCATOR)
endif()

# Treat libtorch headers as system headers so -Wall/-Wextra/-Wpedantic report
# only our own code, not ATen's.
target_include_directories(torchrkt SYSTEM PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(torchrkt PRIVATE ${TORCH_LIBRARIES} PkgConfig::LIBJPEG
  PkgConfig::SNDFILE PkgConfig::STB)

# tr_set_num_threads_local calls omp_set_num_threads in libtorch_cpu's own
# OpenMP runtime. On Linux, link the runtime the Torch lib dir ships, so the
# platform package's --no-undefined link (enforced here too) resolves it and
# the shim NEEDs the soname libtorch_cpu already loads; ld64 instead leaves
# it to the dynamic linker.
if(APPLE)
  target_link_options(torchrkt PRIVATE
    "LINKER:-U,_omp_set_num_threads")
else()
  target_link_options(torchrkt PRIVATE "LINKER:--no-undefined")
  file(GLOB TORCHRKT_TORCH_OPENMP "${TORCHRKT_TORCH_LIBDIR}/libgomp*.so*")
  if(NOT TORCHRKT_TORCH_OPENMP)
    message(FATAL_ERROR
      "no OpenMP runtime (libgomp*.so*) beside ${TORCH_LIBRARY}")
  endif()
  list(SORT TORCHRKT_TORCH_OPENMP)
  list(GET TORCHRKT_TORCH_OPENMP 0 TORCHRKT_TORCH_OPENMP)
  target_link_libraries(torchrkt PRIVATE "${TORCHRKT_TORCH_OPENMP}")
endif()

# libtorch ships ABI flags (notably -D_GLIBCXX_USE_CXX11_ABI=...) that our TUs
# including ATen headers must match, or std::string symbols won't link.
if(TORCH_CXX_FLAGS)
  separate_arguments(TORCHRKT_TORCH_CXX_FLAGS UNIX_COMMAND "${TORCH_CXX_FLAGS}")
  target_compile_options(torchrkt PRIVATE ${TORCHRKT_TORCH_CXX_FLAGS})
endif()

torchrkt_enable_warnings(torchrkt)
torchrkt_apply_nix_cflags(torchrkt)
torchrkt_add_format_target(format-check)
torchrkt_add_tidy_target(tidy torchrkt)

if(BUILD_TESTING)
  find_package(GTest REQUIRED)
  include(GoogleTest)

  add_library(torchrkt_c_api_compile_test OBJECT
    tests/torchrkt/c_api_compile_autograd_test.c
    tests/torchrkt/c_api_compile_global_test.c
    tests/torchrkt/c_api_compile_strings_lists_test.c
    tests/torchrkt/c_api_compile_test.c
    tests/torchrkt/c_api_compile_tranche13_test.c
    tests/torchrkt/c_api_compile_tranche14_test.c
  )
  target_include_directories(torchrkt_c_api_compile_test
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
  )
  torchrkt_apply_nix_cflags(torchrkt_c_api_compile_test)

  add_executable(torchrkt_tests
    tests/torchrkt/alloc_failure_test.cpp
    tests/torchrkt/audio_test.cpp
    tests/torchrkt/autocast_test.cpp
    tests/torchrkt/autograd_test.cpp
    tests/torchrkt/classify_test.cpp
    tests/torchrkt/creation_test.cpp
    tests/torchrkt/device_test.cpp
    tests/torchrkt/dtype_test.cpp
    tests/torchrkt/finalizer_death_test.cpp
    tests/torchrkt/generated_arguments_test.cpp
    tests/torchrkt/generated_asr_test.cpp
    tests/torchrkt/generated_golden_test.cpp
    tests/torchrkt/generated_optim_test.cpp
    tests/torchrkt/generated_tranche2_test.cpp
    tests/torchrkt/generated_tranche3_test.cpp
    tests/torchrkt/generated_tranche4_test.cpp
    tests/torchrkt/generated_tranche5_test.cpp
    tests/torchrkt/generated_tranche6_test.cpp
    tests/torchrkt/generated_tranche7_test.cpp
    tests/torchrkt/generated_tranche8_test.cpp
    tests/torchrkt/generated_tranche9_test.cpp
    tests/torchrkt/generated_tranche10_test.cpp
    tests/torchrkt/generated_tranche11_test.cpp
    tests/torchrkt/generated_tranche12_test.cpp
    tests/torchrkt/generated_tranche13_test.cpp
    tests/torchrkt/generated_tranche14_test.cpp
    tests/torchrkt/image_golden_test.cpp
    tests/torchrkt/image_test.cpp
    tests/torchrkt/ops_test.cpp
    tests/torchrkt/random_test.cpp
    tests/torchrkt/rng_state_test.cpp
    tests/torchrkt/scalar_test.cpp
    tests/torchrkt/spectral_test.cpp
    tests/torchrkt/storage_test.cpp
    tests/torchrkt/switches_test.cpp
    tests/torchrkt/threads_test.cpp
    tests/torchrkt/to_test.cpp
    $<TARGET_OBJECTS:torchrkt_c_api_compile_test>
  )
  include(tests/torchrkt/generated/sources.cmake)
  file(GLOB TORCHRKT_TEST_DATA CONFIGURE_DEPENDS
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/torchrkt/data/*.jpg
    ${CMAKE_CURRENT_SOURCE_DIR}/tests/torchrkt/data/*.txt)
  torchrkt_embed_files(
    ${CMAKE_CURRENT_BINARY_DIR}/test-data/test_data.hpp
    ${TORCHRKT_TEST_DATA})
  target_include_directories(torchrkt_tests
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/tests
      ${CMAKE_CURRENT_BINARY_DIR}/test-data
      # finalizer_death_test is deliberately white-box: it builds a real
      # tr_tensor around a throwing from_blob deleter, so it needs the
      # private handle header and the torch headers other tests don't.
      ${CMAKE_CURRENT_SOURCE_DIR}/src
  )
  target_include_directories(torchrkt_tests SYSTEM PRIVATE
    ${TORCH_INCLUDE_DIRS}
  )
  # The death test's TU includes ATen headers directly, so it must match
  # libtorch's ABI flags exactly like the library TUs above.
  if(TORCH_CXX_FLAGS)
    target_compile_options(torchrkt_tests PRIVATE ${TORCHRKT_TORCH_CXX_FLAGS})
  endif()
  target_link_libraries(torchrkt_tests
    PRIVATE
      torchrkt
      # for the white-box finalizer death test's direct from_blob use.
      ${TORCH_LIBRARIES}
      GTest::gtest_main
  )
  torchrkt_enable_warnings(torchrkt_tests)
  torchrkt_apply_nix_cflags(torchrkt_tests)
  # PRE_TEST defers test discovery from build time to ctest time: on CI
  # runners the freshly linked binary aborts under the 5s build-time
  # discovery probe (cold-loading libtorch's dylibs), killing the build
  # before ctest ever runs. At ctest time discovery shares the test
  # timeout and failures come with real output.
  gtest_discover_tests(torchrkt_tests DISCOVERY_MODE PRE_TEST)
endif()

install(TARGETS torchrkt
  EXPORT torchrktTargets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})

install(EXPORT torchrktTargets
  FILE torchrktTargets.cmake
  NAMESPACE torchrkt::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/torchrkt
)
