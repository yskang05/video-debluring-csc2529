# Source from the repo root on the Compute Canada (Killarney) cluster: `source env.sh`
# Activates the uv venv and the toolchain for DAVIDE's JIT-compiled CUDA extensions.
unset PYTHONPATH                                   # CC's site-packages must not leak into the venv
module load gcc11/11.5.0 cuda11.8/toolkit/11.8.0   # nvcc 11.8 accepts gcc <= 11
export CC=$(which gcc) CXX=$(which g++) CUDAHOSTCXX=$(which g++)
export COMPILER_PATH=/usr/bin                      # link with the system ld, not CC's gentoo ld (glibc mismatch)
source "$(dirname "${BASH_SOURCE[0]}")/.venv/bin/activate"
