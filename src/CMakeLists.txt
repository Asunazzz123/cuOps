if(CUDAToolkit_VERSION VERSION_LESS 12.0)
    message(FATAL_ERROR "The Transformer experiments require CUDA 12.0+ (12.8+ for SM120)")
endif()

# Kernels and their launchers live in the same translation unit. Only host
# functions cross object boundaries, so no relocatable device code is needed.
add_library(cuops_transformer STATIC
    attention/attention.cu
    attention/online_softmax.cu
    attention/flash_decode.cu
    attention/rope_kv.cu
    decoder/decoder.cu
    gemm/gemm.cu
    gemm/optimized.cu
    gemm/linear.cu
    gemm/wmma.cu
    gemm/mma.cu
    pointwise/pointwise.cu
    pointwise/norm.cu
    quant/quant.cu
)
target_compile_features(cuops_transformer PUBLIC cuda_std_17 cxx_std_17)
target_link_libraries(cuops_transformer PUBLIC cuops_cuda CUDA::cublas)
target_compile_options(cuops_transformer PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-lineinfo>)

# Keep architecture-specific PTX out of the shared SM80/SM120 build.
option(CUOPS_SM120A_FP4 "Build the standalone RTX PRO 6000 block-scaled FP4 experiment" OFF)
if(CUOPS_SM120A_FP4)
    if(CUDAToolkit_VERSION VERSION_LESS 12.8 OR NOT CMAKE_CUDA_COMPILER_ID STREQUAL "NVIDIA")
        message(FATAL_ERROR "CUOPS_SM120A_FP4 requires NVIDIA nvcc >= 12.8")
    endif()
    add_library(cuops_fp4_sm120a STATIC quant/fp4_sm120a.cu)
    target_compile_features(cuops_fp4_sm120a PUBLIC cuda_std_17 cxx_std_17)
    target_link_libraries(cuops_fp4_sm120a PUBLIC cuops_cuda)
    set_target_properties(cuops_fp4_sm120a PROPERTIES CUDA_ARCHITECTURES OFF)
    target_compile_options(cuops_fp4_sm120a PRIVATE
        -lineinfo --generate-code=arch=compute_120a,code=sm_120a)
endif()
