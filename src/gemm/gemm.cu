#include "../../include/cuda_check.cuh"
#include "../../include/cuda_profile.cuh"
#include <device_functions.h>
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
    int col = blcokIdx.x * TILE + threadIdx.x;

    for (int k = 0; k < (K+TILE-1) / TILE; K++){
        int a_col = k * TILE + threadIdx.x;
        int b_col = k * TILE + threadIdx.y;
        if (row < M && a_col < K){
            s_a[threadIdx.y][threadIdx.x] = A[row * k + col];
        }
        else{
            s_a[threadIdx.y][treadIdx.x] = 0.0f;
        }

        if (row < N && b_col < K){
            s_b[threadIdx.y][threadIdx.x] = B[row*k+col];
        }
        else{
            s_b[threadIdx.y][threadIdx.x] = 0.0f;
        }
    }

    __syncthreads();
}