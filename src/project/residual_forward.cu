
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#ifndef RESIDUAL_BLOCK_V2
#define RESIDUAL_BLOCK_V2 256
#endif

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, int N) {
    if (const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < N) {
        out[i] = a[i] + b[i];
    }
}

// Each thread loads/stores 16 bytes and processes 4 elements
//NOTE: Assumes 16byte aligned pointers (cudaMalloc ensures it)
__global__ static void residual_forward_kernel_v2(float* out, const float* a, const float* b, int N) {
    if (const unsigned i = (blockIdx.x * blockDim.x + threadIdx.x) * 4; i + 3 < N) {
        const float4 va = reinterpret_cast<const float4*>(a)[i / 4];
        const float4 vb = reinterpret_cast<const float4*>(b)[i / 4];
        reinterpret_cast<float4*>(out)[i / 4] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    } else {
        for (unsigned j = i; j < N; j++)
            out[j] = a[j] + b[j];
    }
}

void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N,
                      cudaStream_t stream) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    switch (version) {
        case 1:
            residual_forward_kernel<<<grid, block, 0, stream>>>(d_out, d_a, d_b, N);
            break;

        case 2:
            residual_forward_kernel_v2<<<(N + 4 * RESIDUAL_BLOCK_V2 - 1) / (4 * RESIDUAL_BLOCK_V2), RESIDUAL_BLOCK_V2, 0, stream>>>(d_out, d_a, d_b, N);
            break;

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
