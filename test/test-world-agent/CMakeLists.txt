cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(testWorldAgent LANGUAGES CXX)

# Pure C++17 functional & correctness integration test between ecoSim::world and ecoSim::agent.
add_executable(testWorldAgent
    src/test_world_agent_main.cpp
)
target_compile_features(testWorldAgent PRIVATE cxx_std_17)
target_link_libraries(testWorldAgent PRIVATE ecoSim::world ecoSim::agent)
set_target_properties(testWorldAgent PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:testWorldAgent>"
)

if(MSVC)
    target_compile_options(testWorldAgent PRIVATE /utf-8 /EHsc /W4)
endif()
