cmake_minimum_required(VERSION 3.26)
project(iree_gemm_cli VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(IREE_SOURCE_DIR "" CACHE PATH "Path to the IREE source checkout")
if(NOT IREE_SOURCE_DIR OR NOT EXISTS "${IREE_SOURCE_DIR}/CMakeLists.txt")
  message(FATAL_ERROR
    "Set -DIREE_SOURCE_DIR=/absolute/path/to/iree-source.\n"
    "The project builds the IREE Runtime from this source tree and links iree_runtime_runtime.")
endif()

# Build only the IREE Runtime components needed by this command-line app.
# This deliberately uses the IREE source tree matching the compiler used for VMFB.
set(IREE_BUILD_COMPILER OFF CACHE BOOL "" FORCE)
set(IREE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(IREE_BUILD_SAMPLES OFF CACHE BOOL "" FORCE)
set(IREE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
set(IREE_HAL_DRIVER_DEFAULTS OFF CACHE BOOL "" FORCE)
set(IREE_HAL_DRIVER_LOCAL_TASK ON CACHE BOOL "" FORCE)
set(IREE_HAL_DRIVER_LOCAL_SYNC ON CACHE BOOL "" FORCE)
set(IREE_HAL_EXECUTABLE_LOADER_DEFAULTS OFF CACHE BOOL "" FORCE)
set(IREE_HAL_EXECUTABLE_LOADER_EMBEDDED_ELF ON CACHE BOOL "" FORCE)
set(IREE_ENABLE_THREADING ON CACHE BOOL "" FORCE)

add_subdirectory("${IREE_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/iree" EXCLUDE_FROM_ALL)

add_executable(gemm_cli src/main.cpp)
target_link_libraries(gemm_cli PRIVATE iree_runtime_runtime)
if(DEFINED IREE_DEFAULT_COPTS)
  target_compile_options(gemm_cli PRIVATE ${IREE_DEFAULT_COPTS})
endif()

message(STATUS "IREE source: ${IREE_SOURCE_DIR}")
message(STATUS "IREE Runtime drivers enabled: local-task, local-sync")
