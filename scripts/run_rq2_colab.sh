#!/usr/bin/env bash
# RQ2 on Google Colab (Runtime > Change runtime type > T4 GPU). No dataset needed.
# Gives (1) the PyTorch FP32 GPU row and (2) the whole RQ2 benchmark on a second CPU.
#
# In a Colab cell:
#   !git clone -b rq2 https://github.com/Marshall-Choi/DL_project.git
#   %cd DL_project
#   !bash scripts/run_rq2_colab.sh
# Then download runs/rq2_colab.zip and put its benchmark_gpu.json into runs/rq2/ locally.
set -euo pipefail
cd "$(dirname "$0")/.."

command -v /usr/bin/time >/dev/null || { apt-get -qq update && apt-get -qq install -y time >/dev/null; }
python -c "import numpy, torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
echo "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
grep -q avx512_vnni /proc/cpuinfo && echo "AVX-512 VNNI: yes" || echo "AVX-512 VNNI: no (plain C++ path)"

bash engine/build.sh

# bit-exact on this CPU too
python scripts/verify_cpp_engine.py --int8-dir artifacts/int8_package_full_p999 --mode full_int8 --layers --torch-check
python scripts/verify_cpp_engine.py --mode full_int8 --layers

# GPU row (skipped with a message if there is no GPU)
python scripts/benchmark_gpu.py || echo "GPU benchmark skipped"

# full CPU benchmark on this machine; table kept apart from the main one
python scripts/benchmark_rq2.py --report runs/rq2/RQ2_TABLE_colab.md

cd runs && zip -qr rq2_colab.zip rq2 -x 'rq2/*.npy' 'rq2/verify/*/_batch_in.npy' 'rq2/aconvnet_int8_no_vnni'
echo "done: download runs/rq2_colab.zip (benchmark_gpu.json, benchmark.json, RQ2_TABLE_colab.md)"
