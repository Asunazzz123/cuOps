cmake_minimum_required(VERSION 3.25)
set(root "${CMAKE_CURRENT_LIST_DIR}/..")
set(loader "${root}/cmake/DeviceConfig.cmake")

# Run in an isolated build directory so tests never replace the CUDA build header.
foreach(sm IN ITEMS 80 89 120)
    set(CUOPS_DEVICE_CONFIG "${root}/setting/device/sm${sm}.yaml")
    include("${loader}")
    if(NOT cuda_architecture STREQUAL sm)
        message(FATAL_ERROR "Wrong architecture for SM${sm}")
    endif()
endforeach()

set(CUOPS_DEVICE_CONFIG "${CMAKE_CURRENT_BINARY_DIR}/override.yaml")
set(profile "cuda_architecture: 120\ncuda_toolkit_min_version: 12.8\n")
file(WRITE "${CUOPS_DEVICE_CONFIG}" "${profile}softmax_threads: 256\nflash_decode_splits: 16\ngemm_prefill_tile: 32\n")
include("${loader}")
file(READ generated/cuops/kernels.hpp header)
foreach(entry IN ITEMS "softmax_threads = 256" "flash_decode_splits = 16"
        "gemm_prefill_tile = 32" "softmax_items = ${softmax_items}")
    if(NOT header MATCHES "${entry};")
        message(FATAL_ERROR "Missing generated setting: ${entry}")
    endif()
endforeach()

foreach(bad IN ITEMS "softmax_threads: 33" "flash_decode_splits: 33" "gemm_prefill_tile: 48"
        "softmax_items: 0" "flash_decode_target_ctas: 0" "gemm_pv_split_min_length: 128")
    file(WRITE "${CUOPS_DEVICE_CONFIG}" "${profile}${bad}\n")
    execute_process(COMMAND "${CMAKE_COMMAND}" "-DCUOPS_DEVICE_CONFIG=${CUOPS_DEVICE_CONFIG}"
        -P "${loader}" RESULT_VARIABLE status ERROR_VARIABLE error)
    if(status EQUAL 0 OR NOT error MATCHES "Expected one valid|must be a multiple|SplitK8 requires")
        message(FATAL_ERROR "Unexpected result for ${bad}: ${error}")
    endif()
endforeach()
