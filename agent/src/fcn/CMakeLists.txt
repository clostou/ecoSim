cmake_minimum_required(VERSION 3.18 FATAL_ERROR)
project(ecosim_fcn LANGUAGES CXX)

add_library(ecosim_fcn STATIC
    fcn_engine.cpp
)
add_library(ecoSim::fcn ALIAS ecosim_fcn)

target_include_directories(ecosim_fcn PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../../include>"
)
target_compile_features(ecosim_fcn PUBLIC cxx_std_17)

if(MSVC)
    target_compile_options(ecosim_fcn PRIVATE /utf-8 /EHsc)
endif()
