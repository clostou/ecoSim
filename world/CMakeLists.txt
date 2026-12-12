add_library(ecosim_world STATIC
    src/sdf_map.cpp
    src/spatial_grids.cpp
    src/climate_env.cpp
    src/world.cpp
)
add_library(ecoSim::world ALIAS ecosim_world)

target_include_directories(ecosim_world PUBLIC
    "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_compile_features(ecosim_world PUBLIC cxx_std_17)
target_link_libraries(ecosim_world PUBLIC ecoSim::agent)

if(MSVC)
    target_compile_options(ecosim_world PRIVATE /utf-8 /EHsc /W4)
endif()
