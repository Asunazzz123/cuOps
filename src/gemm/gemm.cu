#include "../../include/cuda_check.cuh"
#include "../../include/cuda_profile.cuh"
#include<cmath>
#include<vector>

constexpr int TILE = 16;


__global__ void kernel(
    const float* A,
    const float* B,
    float* C,
    int M,
    int N,
    int K
){
    __shared__ int s_a[TILE][TILE];
    __shared__ int s_b[TILE][TILE];

    int row = blockIdx.y * TILE + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;

    float sum = 0.0f;

    for (int k = 0; k < (K+TILE-1) / TILE; K++){
        int a_col = k * TILE + threadIdx.x;
        int b_col = k * TILE + threadIdx.y;
        // 写入buffer
        if (row < M && a_col < K){
            s_a[threadIdx.y][threadIdx.x] = A[row * k + col];
        }
        else{
            s_a[threadIdx.y][threadIdx.x] = 0.0f;
        }

        if (row < N && b_col < K){
            s_b[threadIdx.y][threadIdx.x] = B[row*k+col];
        }
        else{
            s_b[threadIdx.y][threadIdx.x] = 0.0f;
        }

        // 同步
        __syncthreads();
        // 乘法
        for (int i = 0; i < TILE; i++){
            sum += s_a[threadIdx.y][i] * s_b[i][threadIdx.x];
        }

        __syncthreads();

    }

    // 写入
    if(row < M && col < N){
        C[row * N + col] = sum;
    }
}
