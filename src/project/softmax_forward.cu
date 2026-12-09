// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

// must be a multiple of 32 (one warp per row)
#ifndef SOFTMAX_BLOCK_V2
#define SOFTMAX_BLOCK_V2 512
#endif


__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    if (const unsigned r = blockDim.x * blockIdx.x + threadIdx.x; r < rows) {
        const float* x = inp + r * C;
        float* y = out + r * C;

        float maxv = x[0];
        for (int c = 1; c < C; c++) if (x[c] > maxv) maxv = x[c];

        float sum = 0.0f;
        for (int c = 0; c < C; c++) {
            float e = std::exp(x[c] - maxv);
            y[c] = e;
            sum += e;
        }
        for (int c = 0; c < C; c++) y[c] /= sum;
    }
}

// Merge two partial states
// Rescales the sum with the smaller max to the larger one
__device__ static inline void online_merge(float& m, float& s, const float m_o, const float s_o) {
    const float m_new = fmaxf(m, m_o);
    if (m_new == -INFINITY) return; //if both empty (avoid NAns)

    s = s * __expf(m - m_new) + s_o * __expf(m_o - m_new);
    m = m_new;
}

__global__ static void softmax_forward_kernel_v2(float* out, const float* inp, int rows, int C) {
    const unsigned lane = threadIdx.x % 32;
    const unsigned row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return; // whole warp exit

    const float* x = inp + row * C;
    float* y = out + row * C;

    //Per-thread pass (compute loc max and sum)
    float m = -INFINITY, s = 0.0f;
    for (int c = lane; c < C; c += 32) {
        const float v = x[c];
        if (v > m) {
            s = s * __expf(m - v) + 1.0f;
            m = v;
        } else {
            s += __expf(v - m);
        }
    }

    // Warp reduction of the pairs (compute abs max and sum)
    for (int off = 16; off > 0; off >>= 1) {
        const float m_o = __shfl_xor_sync(0xffffffff, m, off);
        const float s_o = __shfl_xor_sync(0xffffffff, s, off);
        online_merge(m, s, m_o, s_o);
    }

    // Calculate the result (per-thread pass)
    for (int c = lane; c < C; c += 32) y[c] = __expf(x[c] - m) / s;
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C,
                     cudaStream_t stream) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }

        case 2: {
            constexpr int block = SOFTMAX_BLOCK_V2; //one warp per row
            constexpr int rows_per_block = block / 32;
            const int grid = (rows + rows_per_block - 1) / rows_per_block;
            softmax_forward_kernel_v2<<<grid, block, 0, stream>>>(d_out, d_inp, rows, C);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
