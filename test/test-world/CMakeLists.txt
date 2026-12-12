cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(testWorld LANGUAGES CXX)

add_executable(testWorld
    src/test_world_main.cpp
)
target_compile_features(testWorld PRIVATE cxx_std_17)
target_link_libraries(testWorld PRIVATE ecoSim::world)
set_target_properties(testWorld PROPERTIES
    VS_DEBUGGER_WORKING_DIRECTORY "$<TARGET_FILE_DIR:testWorld>"
)

if(MSVC)
    target_compile_options(testWorld PRIVATE /utf-8 /EHsc /W4)
endif()
