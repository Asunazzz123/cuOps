cmake_minimum_required(VERSION 3.25)
project(cuOps LANGUAGES CXX)

option(CUOPS_BUILD_CUDA "Build CUDA operators" ON)
option(CUOPS_BUILD_TRANSFORMER "Build the Transformer lab" ON)
set(CUTLASS_ROOT "" CACHE PATH "Optional local NVIDIA CUTLASS checkout for bench_linear")
include(CTest)

find_package(yaml-cpp 0.8 CONFIG QUIET)
if(NOT TARGET yaml-cpp::yaml-cpp)
    include(FetchContent)
    set(YAML_CPP_BUILD_TOOLS OFF)
    set(YAML_CPP_BUILD_TESTS OFF)
    FetchContent_Declare(yaml-cpp
        URL https://codeload.github.com/jbeder/yaml-cpp/tar.gz/refs/tags/0.8.0
        URL_HASH SHA256=fbe74bbdcee21d656715688706da3c8becfd946d92cd44705cc6098bb23b3a16
    )
    block()
        # yaml-cpp 0.8 declares CMake 3.4 compatibility, removed in CMake 4.
        if(CMAKE_VERSION VERSION_GREATER_EQUAL 4 AND NOT DEFINED CMAKE_POLICY_VERSION_MINIMUM)
            set(CMAKE_POLICY_VERSION_MINIMUM 3.5)
        endif()
        FetchContent_MakeAvailable(yaml-cpp)
    endblock()
endif()

add_library(cuops_yaml STATIC src/utils/yaml.cpp)
target_compile_features(cuops_yaml PUBLIC cxx_std_17)
target_include_directories(cuops_yaml PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(cuops_yaml PUBLIC yaml-cpp::yaml-cpp)

set(CUOPS_RUNTIME_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/setting/runtime.yaml" CACHE FILEPATH
    "Default runtime settings for examples and benchmarks")
cmake_path(ABSOLUTE_PATH CUOPS_RUNTIME_CONFIG NORMALIZE)
target_compile_definitions(cuops_yaml PRIVATE CUOPS_RUNTIME_CONFIG="${CUOPS_RUNTIME_CONFIG}")

if(CUOPS_BUILD_CUDA)
    set(CUOPS_DEVICE_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/setting/device/sm120.yaml" CACHE FILEPATH
        "Default device profile for the build and runtime")
    cmake_path(ABSOLUTE_PATH CUOPS_DEVICE_CONFIG NORMALIZE)
    include(cmake/DeviceConfig.cmake)
    target_compile_definitions(cuops_yaml PRIVATE CUOPS_DEVICE_CONFIG="${CUOPS_DEVICE_CONFIG}")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "${cuda_architecture}")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit ${cuda_toolkit_min_version} REQUIRED)

    add_library(cuops_cuda INTERFACE)
    target_include_directories(cuops_cuda INTERFACE
        "${CMAKE_CURRENT_SOURCE_DIR}/include" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(cuops_cuda INTERFACE CUDA::cudart CUDA::nvtx3)

    add_executable(conv1d src/conv/conv1d.cu)
    add_executable(relu src/relu/relu.cu)
    foreach(example IN ITEMS conv1d relu)
        target_compile_features(${example} PRIVATE cuda_std_17)
        target_compile_options(${example} PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-lineinfo>)
        set_target_properties(${example} PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
        target_link_libraries(${example} PRIVATE cuops_cuda cuops_yaml)
        if(BUILD_TESTING)
            add_test(NAME gpu_${example} COMMAND ${example})
            set_tests_properties(gpu_${example} PROPERTIES LABELS gpu RUN_SERIAL TRUE)
        endif()
    endforeach()
endif()

if(CUOPS_BUILD_TRANSFORMER)
    if(CUOPS_BUILD_CUDA)
        add_subdirectory(src)
    endif()
    add_subdirectory(benchmark)
endif()
