// Attention forward: causal multi-head scaled-dot-product self-attention
// core (GPT-2 style), operating on already-projected Q/K/V (the QKV
// projection itself is a cuBLAS linear layer -- see
// common/cublas_linear.cu -- not part of this kernel).
//
// q, k, v, out: [B, T, NH, HS] contiguous (== [B, T, C] with C = NH*HS).
//
// This is the centerpiece kernel of the project

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_T 256  // must be >= the T used at launch; bump if you need a longer sequence

__global__ static void attention_forward_kernel(float* out, const float* q, const float* k,
                                           const float* v, int B, int T, int NH, int HS) {
    extern __shared__ float shared_mem[];
    float* scores = shared_mem + threadIdx.x * T;

    int C = NH * HS;
    float scale = 1.0f / std::sqrt(static_cast<float>(HS));

    const unsigned idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * NH * T;

    if (idx < total) {
        int t = idx % T;
        int h = (idx / T) % NH;
        int b = idx / (T * NH);

        const float* qt = q + (static_cast<std::size_t>(b) * T + t) * C + static_cast<std::size_t>(h) * HS;

        float maxv = -1e30f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* kt2 = k + (static_cast<std::size_t>(b) * T + t2) * C + static_cast<std::size_t>(h) * HS;
            float dot = 0.0f;
            for (int s = 0; s < HS; s++) dot += qt[s] * kt2[s];
            dot *= scale;
            scores[t2] = dot;
            if (dot > maxv) maxv = dot;
        }
        float sum = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            float e = std::exp(scores[t2] - maxv);
            scores[t2] = e;
            sum += e;
        }
        for (int t2 = 0; t2 <= t; t2++) scores[t2] /= sum;

        float* ot = out + (static_cast<std::size_t>(b) * T + t) * C + static_cast<std::size_t>(h) * HS;
        for (int s = 0; s < HS; s++) ot[s] = 0.0f;
        for (int t2 = 0; t2 <= t; t2++) {
            const float* vt2 = v + (static_cast<std::size_t>(b) * T + t2) * C + static_cast<std::size_t>(h) * HS;
            float w = scores[t2];
            for (int s = 0; s < HS; s++) ot[s] += w * vt2[s];
        }
    }
}

//version with shared-memory tiling
// queries per block (= threads per block) and keys per sharedmem tile
#ifndef TILE
#define TILE 64
#endif

template <int HS>
__global__ static void attention_forward_kernel_v2(float* out, const float* q, const float* k,
                                                   const float* v, int B, int T, int NH) {
    __shared__ float k_tile[TILE][HS];
    __shared__ float v_tile[TILE][HS];

    const int C = NH * HS;
    const float scale = 1.0f / sqrtf(static_cast<float>(HS));

    // each block handles 32 queries
    const int num_q_tiles = (T + TILE - 1) / TILE;
    const int q_start = (blockIdx.x % num_q_tiles) * TILE;
    const int h = (blockIdx.x / num_q_tiles) % NH;
    const int b = blockIdx.x / (num_q_tiles * NH);

    const int t = q_start + threadIdx.x;  // query of this thread
    const bool valid_query = t < T;

    const std::size_t base = static_cast<std::size_t>(b) * T * C + static_cast<std::size_t>(h) * HS;

    // Load current thread query into registers
    float q_reg[HS];
    for (int s = 0; s < HS; s++) q_reg[s] = valid_query ? q[base + t * C + s] * scale : 0.0f;

    float max_score = -INFINITY;  // running max
    float sum = 0.0f;             // running sum
    float acc[HS];                // running weighted sum
    for (int s = 0; s < HS; s++) acc[s] = 0.0f;

    for (int k_start = 0; k_start <= min(q_start + TILE, T) - 1; k_start += TILE) {
        // All threads of the block load one tile
        for (int i = threadIdx.x; i < TILE * HS; i += blockDim.x) {
            const int row = i / HS;
            const int col = i % HS;
            const int key = k_start + row;
            k_tile[row][col] = key < T ? k[base + key * C + col] : 0.0f;
            v_tile[row][col] = key < T ? v[base + key * C + col] : 0.0f;
        }
        __syncthreads();

        if (valid_query) {
            for (int j = 0; j < TILE; j++) {
                const int key = k_start + j;
                if (key > t) break;  // causal mask (also covers key >= T)

                float score = 0.0f;
                for (int s = 0; s < HS; s++) score += q_reg[s] * k_tile[j][s];

                //rescale old sum if the max changes
                const float new_max = fmaxf(max_score, score);
                const float correction = expf(max_score - new_max);
                const float p = expf(score - new_max);
                sum = sum * correction + p;
                for (int s = 0; s < HS; s++) acc[s] = acc[s] * correction + p * v_tile[j][s];
                max_score = new_max;
            }
        }
        __syncthreads();
    }

    if (valid_query) {
        for (int s = 0; s < HS; s++) out[base + t * C + s] = acc[s] / sum;
    }
}


void attention_forward(const int version, float* d_out, const float* d_q, const float* d_k,
                        const float* d_v, const int B, const int T, const int NH, const int HS,
                        cudaStream_t stream) {
    if (T > MAX_T) {
        std::cerr << "attention_forward: T=" << T << " exceeds MAX_T=" << MAX_T
                  << ", bump MAX_T in attention_forward.cu" << std::endl;
        std::exit(1);
    }
    const int total = B * NH * T;
    const int block = 8;  // TODO: test with other values
    int grid = (total + block - 1) / block;

    switch (version) {
        case 1:
            attention_forward_kernel<<<grid, block, block * T * sizeof(float), stream>>>(d_out, d_q, d_k, d_v, B, T, NH, HS);
            break;

        case 2: {
            if (HS != 64) { //This need to be defined at compiletime..
                std::cerr << "ERROR: kernel attention_forward v2: only HS=64 is supported, got HS=" << HS << std::endl;
                std::exit(1);
            }
            const int grid_v2 = B * NH * ((T + TILE - 1) / TILE);
            attention_forward_kernel_v2<64><<<grid_v2, TILE, 0, stream>>>(d_out, d_q, d_k, d_v, B, T, NH);
            break;
        }

        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

