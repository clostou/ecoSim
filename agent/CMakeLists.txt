# Native CUDA source module. Consumers include <attnlstm/net_host.cuh> in a .cu TU.
add_library(ecosim_attnlstm INTERFACE)
add_library(ecoSim::attnlstm ALIAS ecosim_attnlstm)
target_include_directories(ecosim_attnlstm INTERFACE "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>")
target_compile_features(ecosim_attnlstm INTERFACE cxx_std_17 cuda_std_17)

# Standalone agent implementation subprojects (independent of agent_core and each other).
add_subdirectory(src/ruleset)
add_subdirectory(src/fcn)

# Pure C++17 core domain, modular formulas, thread pool, and async chunk pipeline.
add_library(ecosim_agent_core STATIC
    src/hyperparams.cpp
    src/entity_pools.cpp
    src/parallel_executor.cpp
)
add_library(ecoSim::agent_core ALIAS ecosim_agent_core)
target_include_directories(ecosim_agent_core PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_compile_features(ecosim_agent_core PUBLIC cxx_std_17)

find_package(CUDAToolkit REQUIRED)

# Unified agent facade linking agent_core + attnlstm + fcn + ruleset behind pure C++17 headers.
add_library(ecosim_agent STATIC
    src/ruleset_backend.cpp
    src/fcn_backend.cpp
    src/attnlstm_backend.cu
)
add_library(ecoSim::agent ALIAS ecosim_agent)
set_target_properties(ecosim_agent PROPERTIES
    CUDA_STANDARD 17
    CUDA_STANDARD_REQUIRED YES
    CUDA_ARCHITECTURES "75;80;86"
)
target_include_directories(ecosim_agent PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_compile_features(ecosim_agent PUBLIC cxx_std_17)
target_link_libraries(ecosim_agent
    PUBLIC  ecoSim::agent_core
    PRIVATE ecoSim::attnlstm ecoSim::fcn ecoSim::ruleset CUDA::cudart
)

if(MSVC)
    target_compile_options(ecosim_agent_core PRIVATE /utf-8 /EHsc)
    target_compile_options(ecosim_agent PRIVATE
        $<$<COMPILE_LANGUAGE:CXX>:/utf-8 /EHsc>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8 -Xcompiler=/EHsc>
    )
endif()
