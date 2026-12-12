cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(testAttnLstm LANGUAGES CXX CUDA)

# Keep the generator's normal output layout (Debug/Release in Visual Studio).
# The v3 kernels and their tests need only the CUDA runtime, not CUTLASS/cuBLAS.
function(attnlstm_cuda_test target source)
    add_executable(${target} src/${source})
    set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
        CUDA_ARCHITECTURES "75;80;86" VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:${target}>")
    target_link_libraries(${target} PRIVATE ecoSim::attnlstm)
    if(MSVC)
        target_compile_options(${target} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
    endif()
endfunction()

attnlstm_cuda_test(testAttnUnit attnlstm_unit_test.cu)
attnlstm_cuda_test(testAttnIntegration attnlstm_integration_test.cu)
attnlstm_cuda_test(testAttnLstmBench attnlstm_bench.cu)

# Windows example: deploy just the DLL and the dynamically loading C++ client.
# No import-library link from the client; CUDA and its headers stay behind the ABI.
if(WIN32)
    add_library(attnlstm SHARED example/attnlstm_dll.cu)
    target_link_libraries(attnlstm PRIVATE ecoSim::attnlstm)
    add_custom_command(TARGET attnlstm POST_BUILD
        COMMAND "${CMAKE_COMMAND}" -E make_directory "$<TARGET_FILE_DIR:attnlstm>/include"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different
            "${CMAKE_CURRENT_SOURCE_DIR}/example/attnlstm_api.h"
            "$<TARGET_FILE_DIR:attnlstm>/include/attnlstm_api.h"
        COMMENT "Publish standalone AttnLSTM C ABI header" VERBATIM)
    set_target_properties(attnlstm PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES
        CUDA_ARCHITECTURES "75;80;86" CUDA_RUNTIME_LIBRARY Static)
    add_executable(attnlstm_example example/attnlstm_example.cpp)
    target_compile_features(attnlstm_example PRIVATE cxx_std_17)
    target_include_directories(attnlstm_example PRIVATE "$<TARGET_FILE_DIR:attnlstm>/include")
    add_dependencies(attnlstm_example attnlstm)
    if(MSVC)
        set_target_properties(attnlstm attnlstm_example PROPERTIES
            MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
        target_compile_options(attnlstm PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>)
        target_compile_options(attnlstm_example PRIVATE /utf-8)
    endif()
endif()

# Ordinary builds need no Python. This opt-in check generates three fixtures in
# the selected Debug/Release directory and runs host + CUDA/NumPy integration tests.
find_package(Python3 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    set(generator "${CMAKE_CURRENT_SOURCE_DIR}/../../python/tools/generate_golden_attnlstm.py")
    set(dir "$<TARGET_FILE_DIR:testAttnIntegration>")
    add_custom_target(checkAttnLstmGolden
        COMMAND "${Python3_EXECUTABLE}" "${generator}" --steps 1 "${dir}/golden_attnlstm_1.bin"
        COMMAND "${Python3_EXECUTABLE}" "${generator}" --steps 3 "${dir}/golden_attnlstm_3.bin"
        COMMAND "${Python3_EXECUTABLE}" "${generator}" --steps 10 "${dir}/golden_attnlstm_10.bin"
        COMMAND "$<TARGET_FILE:testAttnIntegration>" "${dir}/golden_attnlstm_1.bin" "${dir}/golden_attnlstm_3.bin" "${dir}/golden_attnlstm_10.bin"
        DEPENDS testAttnIntegration VERBATIM)
endif()
