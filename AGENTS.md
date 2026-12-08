# CLAUDE.md - Working with this Robot Learning Codebase

## Project Overview

The goal of this project is to investigate if conditioning on depth and exposure-time 6-DoF camera motion improve video deblurring compared with RGB video alone, or RGB video augmented with only depth or only camera motion.

## Code Patterns and Conventions

### Docstrings
When writing new functions or classes, make sure to add a docstring. When modifying an existing function make sure to update the docstring if necessary.

### Type Checking
You should use type hints wherever possible. For basic python types like `int`, `str` and `list[int]` make sure you include the proper pep style typing. For Tensors and numpy arrays see below for proper type & shape checking with `dltype` (see below).

### Shape & Type Checking with dltype

This codebase uses the `dltype` library for runtime type checking. Look for the `@dltyped()` decorator and `Annotated[torch.Tensor, FloatTensor[...]]` type hints:

```python
from dltype import FloatTensor, dltyped

@dltyped()
def forward(
    self, x: Annotated[torch.Tensor, FloatTensor["B C H W"]]
) -> Annotated[torch.Tensor, FloatTensor["B C_out H_out W_out"]]:
    # Function body
```

This provides runtime validation of tensor shapes.

### Tools

Please use ripgrep `rg` instead of `grep` falling back only if `rg` isn't found.


## Build Environment (uv, Compute Canada cluster)

On the Compute Canada (Killarney) cluster there is no conda: the env is a uv venv from `pyproject.toml`. From the repo root:

```bash
source env.sh    # unset PYTHONPATH, module load gcc11 + cuda11.8, COMPILER_PATH=/usr/bin, activate .venv
python test.py --crop 128 --batch 1 2 --iters 3   # sanity check / memory benchmark
```
Run uv commands (`uv sync`, `uv add`) with `PYTHONPATH` unset.

## Build Environment (davide conda env, other machines)

The CUDA extensions in `third_party/DAVIDE-Benchmark/basicsr/models/archs/op/` are JIT-compiled on import. nvcc 11.7 rejects the system gcc 13 ("unsupported GNU version"), so point it at the env's gcc 11.4 first:

```bash
B=/home/kangyo19/miniconda3/envs/davide/bin
export CC=$B/x86_64-conda-linux-gnu-gcc CXX=$B/x86_64-conda-linux-gnu-g++ CUDAHOSTCXX=$B/x86_64-conda-linux-gnu-g++ PATH=$B:$PATH
python test.py --crop 128 --batch 1 2 --iters 3   # sanity check / memory benchmark
```
