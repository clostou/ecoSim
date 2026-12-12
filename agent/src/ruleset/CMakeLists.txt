cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(ecosim_ruleset LANGUAGES CXX)

add_library(ecosim_ruleset STATIC
    rule_engine.cpp
)
add_library(ecoSim::ruleset ALIAS ecosim_ruleset)

target_include_directories(ecosim_ruleset PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>"
)
target_compile_features(ecosim_ruleset PUBLIC cxx_std_17)

if(MSVC)
    target_compile_options(ecosim_ruleset PRIVATE /utf-8 /EHsc)
endif()
