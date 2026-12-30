#!/usr/bin/env bash
#
#   bash /src/scripts/platform/linux/in-container.sh   (run by build.sh)
set -euo pipefail

jobs=${JOBS:-4}
work=/work
toolchain=${IMAGE:?build.sh passes the image reference}
here=/src/scripts/platform/linux
variant=${VARIANT:?build.sh passes the variant}
case $variant in
  cpu) libtorch_zip="libtorch-shared-with-deps-2.14.0-cpu.zip" ;;
  cuda) libtorch_zip="" ;;
esac
codec_cflags="-O2 -fPIC"
codec_ldflags=""
# shellcheck source=scripts/platform/build-common.sh
. /src/scripts/platform/build-common.sh
configure_flags["mpg123-1.33.4.tar.bz2"]+=" --with-cpu=x86-64"
jpeg_flags+=(-DCMAKE_ASM_NASM_COMPILER=yasm)
cuda_flags=()
dlopened=()
preloads=()
gtest_path=()
if [ "$variant" = cuda ]; then
  bundle=$work/bundle-cuda
  libtorch=/inputs/libtorch
  # libtorch_cuda opens these by name when it first needs them.
  dlopened=(libtorch_cuda_linalg.so libcaffe2_nvrtc.so)
  preloads=(/src/pkgs/torch-cuda-x86_64-linux/preload.rktd)
  gtest_path=("$libtorch/lib")
  libtorch_pin=${LIBTORCH_PIN:?build.sh passes the store paths}
  # libtorch's CMake config puts the toolkit's libnvrtc on the link line;
  # this is the copy libtorch_cuda itself loads.
  cuda_flags=(-DCUDA_TOOLKIT_ROOT_DIR=/inputs/cuda -DCUDAToolkit_ROOT=/inputs/cuda
              -DCMAKE_CUDA_COMPILER=/inputs/cuda/bin/nvcc
              "-DCUDA_NVRTC_LIB=$libtorch/lib/libnvrtc.so.13")
fi

fetch_sources
[ "$variant" = cuda ] || unpack_libtorch
stage_stb
build_codecs
build_gtest

# --exclude-libs keeps gcc-toolset's static libstdc++_nonshared pieces out of
# the shim's exports.
LD_LIBRARY_PATH=$deps/lib:$libtorch/lib build_shim \
  '-DCMAKE_INSTALL_RPATH=$ORIGIN' \
  "-DCMAKE_SHARED_LINKER_FLAGS=-Wl,--no-undefined -Wl,--exclude-libs,ALL -Wl,--enable-new-dtags -Wl,--as-needed" \
  "${cuda_flags[@]}"

rm -rf "$bundle"
mkdir -p "$bundle"
strip --strip-unneeded -o "$bundle/libtorchrkt.so" "$work/shim-build/libtorchrkt.so"
# Linked --as-needed, so only a shim that calls the CUDA allocator NEEDs it.
if [ "$variant" = cuda ] && ! readelf -d "$bundle/libtorchrkt.so" | grep -F '[libc10_cuda.so]' >/dev/null; then
  echo "build: the shim does not use libc10_cuda.so; it was built without CUDA support" >&2
  exit 1
fi
queue=("$bundle/libtorchrkt.so")
for lib in "${dlopened[@]}"; do
  cp "$libtorch/lib/$lib" "$bundle/"
  queue+=("$bundle/$lib")
done
while [ "${#queue[@]}" -gt 0 ]; do
  lib=${queue[0]}
  queue=("${queue[@]:1}")
  for needed in $(readelf -d "$lib" | sed -n 's/.*(NEEDED).*\[\(.*\)\]/\1/p'); do
    [ ! -e "$bundle/$needed" ] || continue
    if [ "$variant" = cuda ] && grep -qF "\"$needed\"" "${preloads[@]}"; then
      continue
    elif [ -f "$libtorch/lib/$needed" ]; then
      case $needed in
        libtorch*|libc10*|libcaffe2*|libgomp.so.1) cp "$libtorch/lib/$needed" "$bundle/" ;;
        *) echo "build: $needed is not PyTorch's, and preload.rktd does not list it" >&2; exit 1 ;;
      esac
    elif [ -e "$deps/lib/$needed" ]; then
      strip --strip-unneeded -o "$bundle/$needed" "$deps/lib/$needed"
      patchelf --set-rpath '$ORIGIN' "$bundle/$needed"
    else
      continue
    fi
    queue+=("$bundle/$needed")
  done
done
chmod 0644 "$bundle"/*

# preload.rktd lists NVIDIA's libraries, which the CUDA bundle leaves out; the
# gtests take them from libtorch's zip.
bash "$here/audit-bundle.sh" "$bundle" "${preloads[@]}" | tee "$log/audit.txt"
run_gtests LD_LIBRARY_PATH "${gtest_path[@]}"
report_bundle
