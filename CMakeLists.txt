cmake_minimum_required(VERSION 3.26)
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()
project(iree_gemm_cli VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# This application consumes an already-built/installed IREE Runtime.
# It does NOT add the IREE source tree as a subdirectory and does NOT build IREE.
#
# Preferred: install/export IREE's Runtime CMake targets and let find_package
# discover them. Package/target names can vary between IREE build versions,
# so users may explicitly provide IREE_RUNTIME_TARGET.
#
# Fallback: point IREE_RUNTIME_ROOT at a Runtime development install containing
# headers and libraries. Linking a static Runtime may require its transitive
# dependencies; in that case use the exported CMake target instead.

set(IREE_RUNTIME_ROOT "/usr/local" CACHE PATH
    "IREE Runtime install/build prefix (contains include/ and lib/ or lib/iree/) ")
set(IREE_RUNTIME_CMAKE_DIR "/usr/local/cmake" CACHE PATH
    "Directory containing IREE Runtime CMake package config files")
set(IREE_RUNTIME_TARGET "" CACHE STRING
    "Existing imported IREE Runtime target to link (overrides auto-detection)")

if(IREE_RUNTIME_CMAKE_DIR)
  list(PREPEND CMAKE_PREFIX_PATH "${IREE_RUNTIME_CMAKE_DIR}")
endif()
if(IREE_RUNTIME_ROOT)
  list(PREPEND CMAKE_PREFIX_PATH "${IREE_RUNTIME_ROOT}")
endif()

# Try commonly used package names. Not all IREE distributions export a package.
find_package(IREE CONFIG QUIET)
find_package(IREERuntime CONFIG REQUIRED
    PATHS /usr/local/lib/cmake/IREE
    NO_DEFAULT_PATH
)

if(NOT IREE_RUNTIME_TARGET)
  foreach(_candidate IN ITEMS
      iree_runtime_runtime
      IREE::Runtime
      iree::runtime
      iree_runtime)
    if(TARGET ${_candidate})
      set(IREE_RUNTIME_TARGET "${_candidate}")
      break()
    endif()
  endforeach()
endif()

add_executable(gemm_cli src/main.cpp)

if(IREE_RUNTIME_TARGET)
  message(STATUS "Using IREE Runtime CMake target: ${IREE_RUNTIME_TARGET}")
  target_link_libraries(gemm_cli PRIVATE ${IREE_RUNTIME_TARGET})
  foreach(_inline_target IN ITEMS
      iree_modules_hal_inline_inline
      iree_modules_hal_loader_loader
      iree_hal_local_loaders_embedded_elf_loader)
    if(TARGET ${_inline_target})
      target_link_libraries(gemm_cli PRIVATE ${_inline_target})
    endif()
  endforeach()
else()
  # Simple shared-library/header fallback. This is suitable only if the
  # installed Runtime library is self-contained or its dependencies are
  # already available through the platform linker/runtime search path.
  find_path(IREE_RUNTIME_INCLUDE_DIR
      NAMES iree/runtime/api.h
      HINTS "${IREE_RUNTIME_ROOT}"
      PATH_SUFFIXES include)

  find_library(IREE_RUNTIME_LIBRARY
      NAMES iree_runtime_runtime iree_runtime
      HINTS "${IREE_RUNTIME_ROOT}"
      PATH_SUFFIXES lib lib64 lib/iree)

  if(NOT IREE_RUNTIME_INCLUDE_DIR OR NOT IREE_RUNTIME_LIBRARY)
    message(FATAL_ERROR
      "Could not find IREE Runtime C API headers/library.\n"
      "The iree-compile executable alone is the compiler and is not enough\n"
      "to build this C++ Runtime client. Install/build the IREE Runtime dev\n"
      "libraries (headers + linkable libs + dependencies), then configure\n"
      "with -DIREE_RUNTIME_ROOT=/path/to/runtime/install, or provide an\n"
      "exported CMake target using -DIREE_RUNTIME_TARGET=<target>.\n"
      "If IREE provides a package config, set -DIREE_RUNTIME_CMAKE_DIR=<dir>.\n"
      "For static libraries, prefer the exported CMake target so transitive\n"
      "dependencies are linked correctly.")
  endif()

  message(STATUS "IREE Runtime headers: ${IREE_RUNTIME_INCLUDE_DIR}")
  message(STATUS "IREE Runtime library: ${IREE_RUNTIME_LIBRARY}")
  target_include_directories(gemm_cli PRIVATE "${IREE_RUNTIME_INCLUDE_DIR}")
  target_link_libraries(gemm_cli PRIVATE "${IREE_RUNTIME_LIBRARY}")
endif()

find_package(Threads REQUIRED)
target_link_libraries(gemm_cli PRIVATE Threads::Threads)
if(APPLE)
  target_compile_definitions(gemm_cli PRIVATE ACCELERATE_NEW_LAPACK)
  target_link_libraries(gemm_cli PRIVATE "-framework Accelerate")
endif()

install(TARGETS gemm_cli RUNTIME DESTINATION bin)
