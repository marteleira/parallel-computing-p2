// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// must be a multiple of 32 (block_sum)
#ifndef LAYERNORM_BLOCK_V2
#define LAYERNORM_BLOCK_V2 128
#endif

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    if (const unsigned r = blockIdx.x * blockDim.x + threadIdx.x; r < rows) {
        const float* x = inp + r * C;
        float* y = out + r * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += x[c];
        mean /= static_cast<float>(C);
        float var = 0.0f;
        for (int c = 0; c < C; c++) {
            float d = x[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(C);
        float rstd = 1.0f / std::sqrt(var + eps);
        for (int c = 0; c < C; c++) {
            y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

// Sum a warp (32 thread)
__device__ static inline float warp_sum(float v) {
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffff, v, off);
    return v;
}

// Sum across the block (block multiple of 32)
__device__ static inline float block_sum(float v) {
    __shared__ float warp_sums[32];
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    v = warp_sum(v);

    //one thread per warp
    if (lane == 0) warp_sums[warp] = v;
    __syncthreads();

    //One thread per warp sums the results(all on the first warp)
    v = warp_sum(lane < blockDim.x / 32 ? warp_sums[lane] : 0.0f);
    __syncthreads();

    return v;
}

__global__ static void layernorm_forward_kernel_v2(float* out, const float* inp,
                                                   const float* weight, const float* bias,
                                                   int C, float eps) {
    const float* x = inp + blockIdx.x * C;
    float* y = out + blockIdx.x * C;
    float sum = 0.0f;

    for (int c = threadIdx.x; c < C; c += blockDim.x) sum += x[c];
    const float mean = block_sum(sum) / static_cast<float>(C);

    float sq = 0.0f;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        const float d = x[c] - mean;
        sq += d * d;
    }
    const float rstd = rsqrtf(block_sum(sq) / static_cast<float>(C) + eps);

    for (int c = threadIdx.x; c < C; c += blockDim.x)
        y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
}

void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps,
                        cudaStream_t stream) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2: {
            constexpr int block = LAYERNORM_BLOCK_V2;
            layernorm_forward_kernel_v2<<<rows, block, 0, stream>>>(d_out, d_inp, d_weight, d_bias, C, eps);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

