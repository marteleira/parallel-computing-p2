
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define SQRT__2_DIV_PI 0.7978845608f

#ifndef GELU_BLOCK_V2
#define GELU_BLOCK_V2 256
#endif

__device__ static inline float gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(SQRT__2_DIV_PI * (x + 0.044715f * x * x* x)));
}

__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    if (const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < N) {
        const float x = inp[i];
        out[i] = gelu(x);
    }
}

// Each thread loads/stores 16 bytes and processes 4 elements
//NOTE: assumes 16byte aligned pointers (cudaMalloc ensures it)
__global__ static void gelu_forward_kernel_v2(float* out, const float* inp, int N) {
    if (const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i + 3 < N) {
        float4 x = reinterpret_cast<const float4*>(inp)[i / 4];
        x.x = gelu(x.x);
        x.y = gelu(x.y);
        x.z = gelu(x.z);
        x.w = gelu(x.w);
        reinterpret_cast<float4*>(out)[i / 4] = x;
    } else {
        for (unsigned j = i; j < N; j++) {
            const float x = inp[j];
            out[j] = gelu(x);
        }
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N,
                  cudaStream_t stream) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel <<<grid, block, 0, stream>>>(d_out, d_inp, N);
            break;

        case 2:
            gelu_forward_kernel_v2 <<<(N + 4 * GELU_BLOCK_V2 - 1) / (4 * GELU_BLOCK_V2), GELU_BLOCK_V2, 0, stream>>>(d_out, d_inp, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
