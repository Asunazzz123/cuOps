cmake_minimum_required(VERSION 3.25)
project(cuOps LANGUAGES CXX)

option(CUOPS_BUILD_CUDA "Build CUDA operators" ON)
option(CUOPS_BUILD_YAML "Build the YAML utility and the conv1d example that needs it" ON)
option(CUOPS_BUILD_TRANSFORMER "Build the Transformer lab" ON)
set(CUTLASS_ROOT "" CACHE PATH "Optional local NVIDIA CUTLASS checkout for bench_linear")
include(CTest)

if(CUOPS_BUILD_YAML)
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
    target_compile_features(cuops_yaml PRIVATE cxx_std_17)
    target_include_directories(cuops_yaml PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(cuops_yaml PUBLIC yaml-cpp::yaml-cpp)
endif()


if(CUOPS_BUILD_CUDA)
    set(CUOPS_DEVICE_CONFIG "${CMAKE_CURRENT_SOURCE_DIR}/setting/conv/sm120.yaml" CACHE FILEPATH
        "Default device profile for the build and runtime")
    set(gpu_config "${CUOPS_DEVICE_CONFIG}")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${gpu_config}")
    # These build settings use a flat YAML mapping of numeric scalars.
    function(read_gpu_setting key pattern)
        file(STRINGS "${gpu_config}" matches REGEX "^${key}:[ \t]*")
        list(LENGTH matches count)
        if(NOT count EQUAL 1 OR NOT matches MATCHES "^${key}:[ \t]*(${pattern})[ \t]*(#.*)?$")
            message(FATAL_ERROR "Expected one valid ${key} in ${gpu_config}")
        endif()
        set(${key} "${CMAKE_MATCH_1}" PARENT_SCOPE)
    endfunction()
    read_gpu_setting(cuda_architecture "[1-9][0-9]*")
    read_gpu_setting(cuda_toolkit_min_version "[0-9]+[.][0-9]+")
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND "$ENV{CUDAARCHS}" STREQUAL "")
        set(CMAKE_CUDA_ARCHITECTURES "${cuda_architecture}")
    endif()
    enable_language(CUDA)
    find_package(CUDAToolkit ${cuda_toolkit_min_version} REQUIRED)

    add_library(cuops_cuda INTERFACE)
    target_include_directories(cuops_cuda INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(cuops_cuda INTERFACE CUDA::cudart CUDA::nvtx3)

    if(CUOPS_BUILD_YAML)
        add_executable(conv1d src/conv/conv1d.cu)
        target_compile_definitions(conv1d PRIVATE CUOPS_DEFAULT_DEVICE_CONFIG="${gpu_config}")
        target_compile_features(conv1d PRIVATE cuda_std_17)
        target_compile_options(conv1d PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-lineinfo>)
        set_target_properties(conv1d PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
        target_link_libraries(conv1d PRIVATE cuops_cuda cuops_yaml)
    endif()

    add_executable(relu src/relu/relu.cu)
    target_compile_features(relu PRIVATE cuda_std_17)
    target_compile_options(relu PRIVATE $<$<COMPILE_LANG_AND_ID:CUDA,NVIDIA>:-lineinfo>)
    target_link_libraries(relu PRIVATE cuops_cuda)
endif()

if(CUOPS_BUILD_TRANSFORMER)
    add_subdirectory(benchmark)
endif()
