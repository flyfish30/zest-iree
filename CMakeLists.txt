cmake_minimum_required(VERSION 3.26)
if(POLICY CMP0144)
    cmake_policy(SET CMP0144 NEW)
endif()
project(zest_iree VERSION 0.3.0 LANGUAGES C CXX)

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

# Host-native Zest objects let --device native call the SME2 kernels without
# the IREE VM/HAL invoke path.
if(APPLE)
  set(ZEST_ROOT "$ENV{HOME}/myproject/Zig/zig-sme-dsl" CACHE PATH
      "Zest / zig-sme-dsl source root")
  set(ZESTC "${ZEST_ROOT}/zig-out/bin/zestc" CACHE FILEPATH "zestc compiler")
  if(EXISTS "${ZESTC}")
    set(ZEST_HOST_DIR "${CMAKE_BINARY_DIR}/zest_host")
    file(MAKE_DIRECTORY "${ZEST_HOST_DIR}")
    set(ZEST_HOST_PACK_O "${ZEST_HOST_DIR}/pack_sme_f32.o")
    set(ZEST_HOST_GEMM_O "${ZEST_HOST_DIR}/gemm_sme_packed_f32.o")
    set(ZEST_HOST_PACK_H "${ZEST_HOST_DIR}/pack_sme_f32_api.h")
    set(ZEST_HOST_GEMM_H "${ZEST_HOST_DIR}/gemm_sme_packed_f32_api.h")
    set(ZEST_HOST_SHIM_O "${ZEST_HOST_DIR}/iree_zest_shim.o")
    set(ZEST_HOST_ABI_O "${ZEST_HOST_DIR}/sme_abi.o")
    add_custom_command(
      OUTPUT "${ZEST_HOST_PACK_O}" "${ZEST_HOST_PACK_H}"
      COMMAND "${ZESTC}" compile --mode=ezig
              --target aarch64-macos --cpu apple-m4 --features +sme2,+reserve-x18
              --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api --emit-c-header
              -o "${ZEST_HOST_PACK_O}"
              "${CMAKE_SOURCE_DIR}/kernels/zest/pack_sme_f32.zig"
      DEPENDS "${CMAKE_SOURCE_DIR}/kernels/zest/pack_sme_f32.zig" "${ZESTC}"
      VERBATIM)
    add_custom_command(
      OUTPUT "${ZEST_HOST_GEMM_O}" "${ZEST_HOST_GEMM_H}"
      COMMAND "${ZESTC}" compile --mode=ezig
              --target aarch64-macos --cpu apple-m4 --features +sme2,+reserve-x18
              --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api --emit-c-header
              -o "${ZEST_HOST_GEMM_O}"
              "${CMAKE_SOURCE_DIR}/kernels/zest/gemm_sme_packed_f32.zig"
      DEPENDS "${CMAKE_SOURCE_DIR}/kernels/zest/gemm_sme_packed_f32.zig" "${ZESTC}"
      VERBATIM)
    add_custom_command(
      OUTPUT "${ZEST_HOST_SHIM_O}"
      COMMAND /usr/bin/clang -O3 -mcpu=apple-m4 -ffixed-x18
              -I "${ZEST_HOST_DIR}"
              -I "${ZEST_ROOT}/zig-out/include"
              -c "${CMAKE_SOURCE_DIR}/kernels/zest/iree_zest_shim.c"
              -o "${ZEST_HOST_SHIM_O}"
      DEPENDS "${CMAKE_SOURCE_DIR}/kernels/zest/iree_zest_shim.c"
              "${ZEST_HOST_PACK_H}"
              "${ZEST_HOST_GEMM_H}"
              "${ZEST_ROOT}/zig-out/include/zest.h"
      VERBATIM)
    add_custom_command(
      OUTPUT "${ZEST_HOST_ABI_O}"
      COMMAND /usr/bin/clang -c "${ZEST_ROOT}/src/runtime/aarch64/sme_abi.S"
              -o "${ZEST_HOST_ABI_O}"
      DEPENDS "${ZEST_ROOT}/src/runtime/aarch64/sme_abi.S"
      VERBATIM)
    target_sources(gemm_cli PRIVATE
      "${ZEST_HOST_PACK_O}"
      "${ZEST_HOST_GEMM_O}"
      "${ZEST_HOST_SHIM_O}"
      "${ZEST_HOST_ABI_O}")
    target_compile_definitions(gemm_cli PRIVATE GEMM_CLI_HAS_NATIVE_ZEST=1)
    message(STATUS "Native Zest host kernels enabled via ${ZESTC}")

    # Standalone C tests + IREE bitcode artifacts for Zest SME2 ukernels.
    set(ZEST_IREE_KERNEL_DIR "${CMAKE_SOURCE_DIR}/kernels/zest")
    set(ZEST_IREE_UK_SRC "${ZEST_IREE_KERNEL_DIR}/iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.zig")
    set(ZEST_IREE_PACK_LHS_SRC "${ZEST_IREE_KERNEL_DIR}/iree_uk_pack_lhs_arm_sme2_p2vlx1_f32.zig")
    set(ZEST_IREE_PACK_RHS_SRC "${ZEST_IREE_KERNEL_DIR}/iree_uk_pack_rhs_arm_sme2_p2vlx1_f32.zig")
    set(IREE_SOURCE_DIR "${CMAKE_SOURCE_DIR}/../iree" CACHE PATH
        "IREE source tree that embeds the Zest SME2 ukernel bitcode")
    set(IREE_UKERNEL_DIR
        "${IREE_SOURCE_DIR}/compiler/plugins/target/LLVMCPU/builtins/ukernel")
    if(EXISTS "${ZEST_IREE_UK_SRC}")
      set(ZEST_IREE_DIR "${CMAKE_BINARY_DIR}/zest_iree")
      file(MAKE_DIRECTORY "${ZEST_IREE_DIR}")
      set(ZEST_IREE_UK_HOST_O "${ZEST_IREE_DIR}/iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.o")
      set(ZEST_IREE_UK_ELF_O "${ZEST_IREE_DIR}/iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.elf.o")
      set(ZEST_IREE_UK_BC "${ZEST_IREE_DIR}/iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.aarch64_sme2.bc")
      set(ZEST_IREE_PACK_LHS_O "${ZEST_IREE_DIR}/iree_uk_pack_lhs_arm_sme2_p2vlx1_f32.o")
      set(ZEST_IREE_PACK_RHS_O "${ZEST_IREE_DIR}/iree_uk_pack_rhs_arm_sme2_p2vlx1_f32.o")
      set(ZEST_IREE_PACK_LHS_BC "${ZEST_IREE_DIR}/iree_uk_pack_lhs_arm_sme2_p2vlx1_f32.aarch64_sme2.bc")
      set(ZEST_IREE_PACK_RHS_BC "${ZEST_IREE_DIR}/iree_uk_pack_rhs_arm_sme2_p2vlx1_f32.aarch64_sme2.bc")
      add_custom_command(
        OUTPUT "${ZEST_IREE_UK_HOST_O}"
        COMMAND "${ZESTC}" compile --mode=ezig
                --target aarch64-macos --cpu apple-m4 --features +sme2,+reserve-x18
                --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api
                -o "${ZEST_IREE_UK_HOST_O}"
                "${ZEST_IREE_UK_SRC}"
        DEPENDS "${ZEST_IREE_UK_SRC}" "${ZESTC}"
        VERBATIM)
      add_custom_command(
        OUTPUT "${ZEST_IREE_UK_ELF_O}" "${ZEST_IREE_UK_BC}"
        COMMAND "${ZESTC}" compile --mode=ezig
                --target aarch64-unknown-unknown-eabi-elf --features +sme2,+reserve-x18
                --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api
                --emit-bc=${ZEST_IREE_UK_BC}
                -o "${ZEST_IREE_UK_ELF_O}"
                "${ZEST_IREE_UK_SRC}"
        DEPENDS "${ZEST_IREE_UK_SRC}" "${ZESTC}"
        VERBATIM)
      add_custom_command(
        OUTPUT "${ZEST_IREE_PACK_LHS_O}"
        COMMAND "${ZESTC}" compile --mode=ezig
                --target aarch64-macos --cpu apple-m4 --features +sme2,+reserve-x18
                --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api
                -o "${ZEST_IREE_PACK_LHS_O}"
                "${ZEST_IREE_PACK_LHS_SRC}"
        DEPENDS "${ZEST_IREE_PACK_LHS_SRC}" "${ZESTC}"
        VERBATIM)
      add_custom_command(
        OUTPUT "${ZEST_IREE_PACK_RHS_O}"
        COMMAND "${ZESTC}" compile --mode=ezig
                --target aarch64-macos --cpu apple-m4 --features +sme2,+reserve-x18
                --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api
                -o "${ZEST_IREE_PACK_RHS_O}"
                "${ZEST_IREE_PACK_RHS_SRC}"
        DEPENDS "${ZEST_IREE_PACK_RHS_SRC}" "${ZESTC}"
        VERBATIM)
      add_custom_command(
        OUTPUT "${ZEST_IREE_PACK_LHS_BC}"
        COMMAND "${ZESTC}" compile --mode=ezig
                --target aarch64-unknown-unknown-eabi-elf --features +sme2,+reserve-x18
                --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api
                --emit-bc=${ZEST_IREE_PACK_LHS_BC}
                -o "${ZEST_IREE_DIR}/iree_uk_pack_lhs_arm_sme2_p2vlx1_f32.elf.o"
                "${ZEST_IREE_PACK_LHS_SRC}"
        DEPENDS "${ZEST_IREE_PACK_LHS_SRC}" "${ZESTC}"
        VERBATIM)
      add_custom_command(
        OUTPUT "${ZEST_IREE_PACK_RHS_BC}"
        COMMAND "${ZESTC}" compile --mode=ezig
                --target aarch64-unknown-unknown-eabi-elf --features +sme2,+reserve-x18
                --lib-dir "${ZEST_ROOT}/lib" -O3 --no-emit-api
                --emit-bc=${ZEST_IREE_PACK_RHS_BC}
                -o "${ZEST_IREE_DIR}/iree_uk_pack_rhs_arm_sme2_p2vlx1_f32.elf.o"
                "${ZEST_IREE_PACK_RHS_SRC}"
        DEPENDS "${ZEST_IREE_PACK_RHS_SRC}" "${ZESTC}"
        VERBATIM)
      set(ZEST_IREE_UK_BC_NAME
          "iree_uk_mma_arm_sme2_fmopa_2vlx2vlx1_f32_f32.aarch64_sme2.bc")
      set(ZEST_IREE_PACK_LHS_BC_NAME
          "iree_uk_pack_lhs_arm_sme2_p2vlx1_f32.aarch64_sme2.bc")
      set(ZEST_IREE_PACK_RHS_BC_NAME
          "iree_uk_pack_rhs_arm_sme2_p2vlx1_f32.aarch64_sme2.bc")
      set(IREE_UK_MMA_BC "${IREE_UKERNEL_DIR}/${ZEST_IREE_UK_BC_NAME}")
      set(IREE_UK_PACK_LHS_BC "${IREE_UKERNEL_DIR}/${ZEST_IREE_PACK_LHS_BC_NAME}")
      set(IREE_UK_PACK_RHS_BC "${IREE_UKERNEL_DIR}/${ZEST_IREE_PACK_RHS_BC_NAME}")
      if(EXISTS "${IREE_UKERNEL_DIR}")
        add_custom_command(
          OUTPUT "${IREE_UK_MMA_BC}"
          COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                  "${ZEST_IREE_UK_BC}" "${IREE_UK_MMA_BC}"
          DEPENDS "${ZEST_IREE_UK_BC}"
          COMMENT "Copying ${ZEST_IREE_UK_BC_NAME} into IREE"
          VERBATIM)
        add_custom_command(
          OUTPUT "${IREE_UK_PACK_LHS_BC}"
          COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                  "${ZEST_IREE_PACK_LHS_BC}" "${IREE_UK_PACK_LHS_BC}"
          DEPENDS "${ZEST_IREE_PACK_LHS_BC}"
          COMMENT "Copying ${ZEST_IREE_PACK_LHS_BC_NAME} into IREE"
          VERBATIM)
        add_custom_command(
          OUTPUT "${IREE_UK_PACK_RHS_BC}"
          COMMAND "${CMAKE_COMMAND}" -E copy_if_different
                  "${ZEST_IREE_PACK_RHS_BC}" "${IREE_UK_PACK_RHS_BC}"
          DEPENDS "${ZEST_IREE_PACK_RHS_BC}"
          COMMENT "Copying ${ZEST_IREE_PACK_RHS_BC_NAME} into IREE"
          VERBATIM)
        add_custom_target(zest_iree_ukernel_bc ALL DEPENDS
          "${ZEST_IREE_UK_BC}" "${ZEST_IREE_PACK_LHS_BC}" "${ZEST_IREE_PACK_RHS_BC}"
          "${IREE_UK_MMA_BC}" "${IREE_UK_PACK_LHS_BC}" "${IREE_UK_PACK_RHS_BC}")
      else()
        message(WARNING
          "IREE ukernel directory not found at ${IREE_UKERNEL_DIR}; "
          "SME2 bitcode will be generated locally but not copied into IREE. "
          "Set -DIREE_SOURCE_DIR=/path/to/iree.")
        add_custom_target(zest_iree_ukernel_bc ALL DEPENDS
          "${ZEST_IREE_UK_BC}" "${ZEST_IREE_PACK_LHS_BC}" "${ZEST_IREE_PACK_RHS_BC}")
      endif()
      add_executable(test_iree_uk_mma_sme2
        tests/test_iree_uk_mma_sme2.c
        "${ZEST_IREE_UK_HOST_O}"
        "${ZEST_HOST_ABI_O}")
      target_compile_options(test_iree_uk_mma_sme2 PRIVATE -O3 -mcpu=apple-m4 -ffixed-x18)
      target_link_libraries(test_iree_uk_mma_sme2 PRIVATE m)
      add_executable(test_iree_uk_pack_sme2
        tests/test_iree_uk_pack_sme2.c
        "${ZEST_IREE_PACK_LHS_O}"
        "${ZEST_IREE_PACK_RHS_O}"
        "${ZEST_HOST_ABI_O}")
      target_compile_options(test_iree_uk_pack_sme2 PRIVATE -O3 -mcpu=apple-m4 -ffixed-x18)
      target_link_libraries(test_iree_uk_pack_sme2 PRIVATE m)
    endif()
  else()
    message(WARNING "zestc not found at ${ZESTC}; --device native disabled")
  endif()
endif()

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
