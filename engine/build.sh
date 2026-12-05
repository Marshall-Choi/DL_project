#!/usr/bin/env bash
# Build the INT8 engine.
#  -ffp-contract=off  keeps a*b+c as two rounded float ops (no FMA fusion); the
#                     bit-exact contract with NumPy relies on it. Do not remove.
#  -O3 -march=native  lets GCC vectorize the conv loops for this CPU (AVX2/AVX-512).
#                     The binary then only runs on CPUs like the build machine.
#  AVX-512 VNNI kernels (engine/vnni_kernels.hpp) are used when the target CPU has them;
#                     CXXFLAGS="-DACONV_NO_VNNI" builds the plain C++ version instead.
# Override optimization flags with OPTFLAGS, e.g. OPTFLAGS="-O2" bash engine/build.sh
# Output path: ACONV_OUT (default engine/build/aconvnet_int8).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$ROOT/build"
g++ -std=c++17 ${OPTFLAGS:--O3 -march=native} -ffp-contract=off -Wall -Wextra ${CXXFLAGS:-} -I"$ROOT" \
  -o "${ACONV_OUT:-$ROOT/build/aconvnet_int8}" \
  "$ROOT/main.cpp" "$ROOT/aconvnet_engine.cpp"
