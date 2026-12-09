# CUDA transformer inference kernels
 Optimization of CUDA transformer inference kernels

## Results

All of those values were measured and optimized on my machine, these are the hardware specs:

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3070, 8 GB, compute capability 8.6 (driver 620.85.02) |
| CPU | AMD Ryzen 7 3700X (8 cores / 16 threads, boost 4.4 GHz) |
| RAM | 32 GB |
| SO | Arch Linux, kernel 7.3.6-arch1-2 |
| Toolchain | CUDA 13.5, GCC 16.2.1, CMake 4.5.1, build Release (`-O3`, `sm_86`) |


The collected execution times are the median of 7 rounds of 200 lauches, the ones from the pipeline are the median of 7 executions of `block_foward` (each one with 10).

### Block size on V2 kernels
Note: time in milliseconds

| Kernel | 8 | 16 | 32 | 64 | 128 | 256 | 512 | 1024 | Escolhido |
|---|---|---|---|---|---|---|---|---|---|
| gelu | | | 0.0238 | 0.0230 | 0.0228 | **0.0228** | 0.0229 | 0.0232 | 256 |
| residual | | | 0.0350 | 0.0330 | 0.0329 | **0.0329** | 0.0330 | 0.0330 | 256 |
| layernorm | | | 0.0085 | 0.0065 | **0.0062** | 0.0085 | 0.0142 | 0.0340 | 128 |
| softmax | | | 0.0110 | 0.0075 | 0.0071 | 0.0072 | **0.0071** | 0.0080 | 512 |
| attention (TILE) | 0.2344 | 0.1485 | 0.1009 | **0.0795** | n/a | | | | 64 |

#### Notes
- The gelu and residual kernels are limited by the memory bandwith, so theres no perceptible diffrences

- On the attention kernel, the TILE is the number of thread perblock and the number of keys on each tile, for example with TILEs of 128 would be needed 64KB of shared memory, the limit if 48.


### Kernels V1 vs V2

| Kernel | V1 (ms) | V2 (ms) | Speedup |
|---|---|---|---|
| gelu | 0.0242 | 0.0228 | 1.06x |
| residual | 0.0354 | 0.0329 | 1.07x |
| layernorm | 0.0867 | 0.0062 | 14.1x |
| softmax | 0.0837 | 0.0071 | 11.8x |
| attention | 1.1474 | 0.0795 | 14.4x |

### Complete Pipeline

- "Compute" is the time with the data already on the GPU
- "With H2D/D2H" if the complete execution time

| Version | Streams | Compute | W/ H2D/D2H |
|---|---|---|---|
| v1 | 0 (default) | 1.731 | 1.811 |
| v1 | 1 | 1.736 | 1.814 |
| v1 | 2 | 1.851 | 1.848 |
| v1 | 4 | 1.835 | 1.874 |
| v1 | 8 | 1.836 | 1.851 |
| v2 | 0 (default) | 0.366 | 0.473 |
| v2 | 1 | 0.366 | 0.464 |
| **v2** | **2** | **0.364** | **0.392** |
| v2 | 3 | 0.375 | 0.403 |
| v2 | 4 | 0.409 | 0.433 |
| v2 | 8 | 0.472 | 0.510 |

## Resume of the execution impact

| Configuration | ms | Speedup (vs CPU) |
|---|---|---|
| CPU (reference, 1 thread) | 586.7 | 1x |
| GPU v1, wihout streams | 1.811 | 324x |
| GPU v1, with streams (melhor: 2) | 1.848 | 317x |
| GPU v2, without streams | 0.473 | 1240x |
| **GPU v2, with 2 streams** | **0.392** | **1497x** |

The best configuration on this CPU was the v2 with 2 streams (witch is ~4.2x faster than the initial GPU pipeline).

