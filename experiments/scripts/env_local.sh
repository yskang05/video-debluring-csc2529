# Environment for the local (single-GPU) experiment scripts run_all.sh / run_isaac.sh. Edit for your machine.
# Used for the report: conda env with Python 3.11, torch 2.5.1+cu124 (see envs/requirements-torch25.txt), CUDA 12.6
# toolkit for DAVIDE's JIT-compiled ops, an RTX 3090 (sm_86).
source ~/miniconda3/etc/profile.d/conda.sh && conda activate ${DEBLUR_ENV:-davide_owen}
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda-12.6} TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-8.6}
export PATH=$CUDA_HOME/bin:$PATH
export TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR:-$HOME/.cache/torch_extensions_davide}
export PYTHONPATH=$PWD:$PWD/third_party/DAVIDE-Benchmark${PYTHONPATH:+:$PYTHONPATH}
