# source this: modules + venv + paths for the deblur project on Killarney
module load StdEnv/2023 gcc/12.3 cuda/12.6 python/3.11 opencv/4.11.0
W=/scratch/owensun/deblur_2026-11-17
source $W/venv/bin/activate
export PYTHONPATH=$W/code:$W/code/third_party/DAVIDE-Benchmark:$PYTHONPATH
export TORCH_EXTENSIONS_DIR=$W/torch_ext TORCH_CUDA_ARCH_LIST="8.9;9.0"
export WANDB_MODE=disabled OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TORCH_HOME=$W/torch_home
