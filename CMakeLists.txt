cmake_minimum_required(VERSION 3.24)

project(MoshTOP LANGUAGES CXX CUDA)

set(TD_SDK_DIR
    "C:/Program Files/Derivative/TouchDesigner.2025.33500/Samples/CPlusPlus/CudaTOP"
    CACHE PATH "Folder containing TOP_CPlusPlusBase.h and CPlusPlus_Common.h")

option(PS_ALLOW_UNSUPPORTED_COMPILER "Pass -allow-unsupported-compiler to nvcc" ON)

set(NVCODEC_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../thirdparty/Video_Codec_SDK_13.0.37"
    CACHE PATH "NVIDIA Video Codec SDK root (contains Interface/ and Lib/)")

if(NOT EXISTS "${NVCODEC_DIR}/Interface/nvEncodeAPI.h")
    message(FATAL_ERROR
        "nvEncodeAPI.h not found in NVCODEC_DIR='${NVCODEC_DIR}'.
"
        "Point -DNVCODEC_DIR=... at an extracted Video Codec SDK.")
endif()

if(NOT EXISTS "${TD_SDK_DIR}/TOP_CPlusPlusBase.h")
    message(FATAL_ERROR
        "TOP_CPlusPlusBase.h not found in TD_SDK_DIR='${TD_SDK_DIR}'.\n"
        "Point -DTD_SDK_DIR=... at a TD CPlusPlus sample folder (e.g. .../Samples/CPlusPlus/CudaTOP).")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

set(PS_CUDA_ARCHITECTURES "75-real;86-real;89-real;120-real;120-virtual"
    CACHE STRING "GPU architectures to embed (CMake CUDA_ARCHITECTURES syntax)")

set(MOSH_SOURCES
    src/MoshTOP.cpp
    src/MoshCUDA.cu
    src/NvEnc.cpp
    src/NvDec.cpp
    src/NalRing.cpp
    src/Pipeline.cpp
    src/Scheduler.cpp
    src/NvMotion.cpp
    src/VectorPath.cu
)

add_library(MoshTOP SHARED ${MOSH_SOURCES})

find_package(CUDAToolkit REQUIRED)

target_include_directories(MoshTOP PRIVATE
    "${TD_SDK_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${NVCODEC_DIR}/Interface"
    ${CUDAToolkit_INCLUDE_DIRS}
)

if(EXISTS "${CUDAToolkit_TARGET_DIR}/include/cccl")
    target_include_directories(MoshTOP PRIVATE "${CUDAToolkit_TARGET_DIR}/include/cccl")
endif()

target_link_libraries(MoshTOP PRIVATE
    CUDA::cudart_static
    CUDA::cuda_driver
    "${NVCODEC_DIR}/Lib/win/x64/nvencodeapi.lib"
    "${NVCODEC_DIR}/Lib/win/x64/nvcuvid.lib"
)

set_target_properties(MoshTOP PROPERTIES
    PREFIX ""                       # no "lib" prefix
    OUTPUT_NAME "MoshTOP"
    CUDA_ARCHITECTURES "${PS_CUDA_ARCHITECTURES}"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Static
)

set_property(TARGET MoshTOP PROPERTY
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")

target_compile_definitions(MoshTOP PRIVATE
    $<$<CONFIG:Debug>:_DEBUG>
    WIN32_LEAN_AND_MEAN
)

target_compile_options(MoshTOP PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
)
if(PS_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(MoshTOP PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)
endif()

add_executable(mosh_param_test EXCLUDE_FROM_ALL
    test/test_setupparameters.cpp
    ${MOSH_SOURCES}
)
target_include_directories(mosh_param_test PRIVATE
    "${TD_SDK_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/src"
    "${NVCODEC_DIR}/Interface"
    ${CUDAToolkit_INCLUDE_DIRS}
)
if(EXISTS "${CUDAToolkit_TARGET_DIR}/include/cccl")
    target_include_directories(mosh_param_test PRIVATE "${CUDAToolkit_TARGET_DIR}/include/cccl")
endif()
target_link_libraries(mosh_param_test PRIVATE
    CUDA::cudart_static
    CUDA::cuda_driver
    "${NVCODEC_DIR}/Lib/win/x64/nvencodeapi.lib"
    "${NVCODEC_DIR}/Lib/win/x64/nvcuvid.lib"
)
set_target_properties(mosh_param_test PROPERTIES
    CUDA_ARCHITECTURES "75-real"
    CUDA_SEPARABLE_COMPILATION OFF
    CUDA_RUNTIME_LIBRARY Static)
set_property(TARGET mosh_param_test PROPERTY
    MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>DLL")
target_compile_definitions(mosh_param_test PRIVATE NDEBUG WIN32_LEAN_AND_MEAN
    MOSH_GLUE_SOURCE="${CMAKE_CURRENT_SOURCE_DIR}/src/MoshTOP.cpp")
target_compile_options(mosh_param_test PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>
)
if(PS_ALLOW_UNSUPPORTED_COMPILER)
    target_compile_options(mosh_param_test PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-allow-unsupported-compiler>)
endif()

add_custom_target(check
    COMMAND "$<TARGET_FILE:mosh_param_test>"
    DEPENDS mosh_param_test
    COMMENT "Checking that setupParameters() really appends its parameters")

if(DEFINED ENV{USERPROFILE})
    set(TD_PLUGIN_DIR "$ENV{USERPROFILE}/Documents/Derivative/Plugins")
    add_custom_target(install_to_td
        COMMAND ${CMAKE_COMMAND} -E make_directory "${TD_PLUGIN_DIR}"
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:MoshTOP>" "${TD_PLUGIN_DIR}/"
        DEPENDS MoshTOP
        COMMENT "Copying MoshTOP.dll to ${TD_PLUGIN_DIR}")
    option(PS_VERIFY_PARAMETERS "Run the parameter test before installing" ON)
    if(PS_VERIFY_PARAMETERS)
        add_dependencies(install_to_td check)
    endif()
endif()
