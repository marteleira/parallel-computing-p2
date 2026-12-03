
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define SQRT__2_DIV_PI 0.7978845608f


__global__ static void gelu_forward_kernel(float* out, const float* inp, int N) {
    if (const unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < N) {
        const float x = inp[i];
        out[i] = x * 0.5f * (1.0f + tanhf(SQRT__2_DIV_PI * (x + 0.044715f * x * x * x)));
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

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
