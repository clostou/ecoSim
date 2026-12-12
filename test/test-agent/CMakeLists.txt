cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(testAgent LANGUAGES CXX)

# Pure C++17 consumer: verifies downstream modules (like world/ and main/) need no CUDA compiler to use ecoSim::agent.
add_executable(testAgent
    src/test_agent_main.cpp
)
target_compile_features(testAgent PRIVATE cxx_std_17)
target_link_libraries(testAgent PRIVATE ecoSim::agent ecoSim::fcn ecoSim::ruleset)
set_target_properties(testAgent PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:testAgent>"
)

if(MSVC)
    target_compile_options(testAgent PRIVATE /utf-8 /EHsc /W4)
endif()
