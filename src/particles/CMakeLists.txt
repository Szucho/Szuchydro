#src/particles: Lagrangian particles with two-way drag (port of Sedimentation)
file(GLOB PARTICLE_SOURCES CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/*.cpp)
add_library(szuchydro_particles STATIC ${PARTICLE_SOURCES})
target_link_libraries(szuchydro_particles PUBLIC szuchydro_io szuchydro_solver szuchydro_mesh)
