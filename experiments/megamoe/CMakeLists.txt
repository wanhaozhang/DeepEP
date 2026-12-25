# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

# MegaMoE is an optional Torch-bound extension. The core _C keeps its original ABI.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Headers.cmake")
ascend_deepep_find_mega_moe_headers()
find_program(BISHENG bisheng PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" NO_DEFAULT_PATH REQUIRED)
# Reuse the framework and ABI discovered by the top-level build.
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

set(DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE "1" CACHE STRING "BF16 training forward: 0=interleaved, 1=staged")
if(NOT DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE MATCHES "^[01]$")
    message(FATAL_ERROR "DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE must be 0 or 1")
endif()

set(DEEPEP_MEGAMOE_BUILD_MODE "full" CACHE STRING "MegaMoE entry points to build")
set_property(CACHE DEEPEP_MEGAMOE_BUILD_MODE PROPERTY STRINGS full train w8a8_train bf16_train bf16_dev flexbal_train flexbal_dev)
if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^(full|train|w8a8_train|bf16_train|bf16_dev|flexbal_train|flexbal_dev)$")
    message(FATAL_ERROR "Invalid DEEPEP_MEGAMOE_BUILD_MODE")
endif()

set(megamoe_definitions CATLASS_ARCH=3510)
option(DEEPEP_MEGAMOE_UDMA "Use UDMA for remote MegaMoE training payloads" OFF)
if(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "bf16_dev")
    if(NOT DEEPEP_MEGAMOE_UDMA)
        message(FATAL_ERROR "bf16_dev requires UDMA")
    endif()
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_BF16_DEV=1)
elseif(DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^flexbal_(train|dev)$")
    if(NOT DEEPEP_MEGAMOE_UDMA)
        message(FATAL_ERROR "${DEEPEP_MEGAMOE_BUILD_MODE} requires UDMA")
    endif()
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_MOONEP_ONLY=1)
    if(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "flexbal_dev")
        list(APPEND megamoe_definitions DEEPEP_MEGAMOE_FLEXBAL_TRAIN_ONLY=1)
    endif()
endif()
if(DEEPEP_MEGAMOE_UDMA)
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_UDMA=1)
endif()
if(DEEPEP_MEGAMOE_TIMER)
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_TIMER=1)
endif()
option(DEEPEP_MEGAMOE_TIMER_DETAIL "Record every training wait and pipeline flag identity" OFF)
if(DEEPEP_MEGAMOE_TIMER_DETAIL)
    if(NOT DEEPEP_MEGAMOE_TIMER)
        message(FATAL_ERROR "TIMER_DETAIL requires TIMER=ON")
    endif()
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_TIMER_DETAIL=1)
endif()
set(quantized_include_dirs
    "${PROJECT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe"
    "${CATLASS_ROOT}/include" "${CATLASS_ROOT}/examples/common"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/include/op_common"
    "${ASCEND_HOME_PATH}/pkg_inc/op_common"
    "${ASCEND_HOME_PATH}/compiler/ascendc/act"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/atcos"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}/tensor_api"
    "${ASCEND_DEEPEP_MEGA_MOE_COMMON_INCLUDE_DIR}/tensor_api/include")
set(bf16_include_dirs "${CMAKE_CURRENT_SOURCE_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe"
    "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/common"
    "${CATLASS_ROOT}/include" "${CATLASS_ROOT}/examples/common"
    "${SHMEM_ROOT}/include" "${SHMEM_ROOT}/src" "${SHMEM_ROOT}/src/device"
    "${ASCEND_HOME_PATH}/include" "${ASCEND_HOME_PATH}/pkg_inc"
    "${ASCEND_HOME_PATH}/include/experiment/runtime"
    "${ASCEND_HOME_PATH}/pkg_inc/runtime" "${ASCEND_HOME_PATH}/pkg_inc/runtime/runtime"
    "${ASCEND_HOME_PATH}/aarch64-linux/include" "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc"
    "${ASCEND_HOME_PATH}/aarch64-linux/pkg_inc/runtime"
    "${ASCEND_HOME_PATH}/aarch64-linux/asc/include"
    "${ASCEND_HOME_PATH}/compiler/tikcpp" "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw"
    "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/interface" "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/impl"
    "${PROJECT_SOURCE_DIR}")
# The Host writes forwardSchedule into tiling. Keep the device-side definition
# at its original default so changing this Host option preserves device caches.
set(bf16_definitions DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=${DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE})

# One compile configuration for every entry: the training kernels align to
# the quantized regime (auto-sync off, static compile, tensor API), keeping
# only the BF16 schedule macros the code consumes.
set(megamoe_device_flags -O2 -std=c++17 -fPIC -xasc --npu-arch=dav-3510
    --cce-auto-infer-kernel-type=false --cce-auto-sync=off -DL2_CACHE_HINT
    -DASCEND_DEEPEP_DIRECT_TENSOR_INPUT=1
    -DASCEND_DEEPEP_DISABLE_MEGA_MOE_EXCEPTION_DUMP=1 -DENABLE_TENSOR_API
    -DNOT_DYNAMIC_COMPILE -DHIGH_PERFORMANCE=1 -DDETERMINISTIC_MODE=0)
foreach(definition IN LISTS megamoe_definitions)
    list(APPEND megamoe_device_flags "-D${definition}")
endforeach()
list(APPEND megamoe_device_flags -DDEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE=0)
foreach(path IN LISTS quantized_include_dirs bf16_include_dirs)
    list(APPEND megamoe_device_flags "-I${path}")
endforeach()
find_file(api_header ascendc_api_version.h
    PATHS "${ASCEND_HOME_PATH}/compiler/tikcpp/tikcfw/lib"
    "${ASCEND_HOME_PATH}/aarch64-linux/tikcpp/tikcfw/lib" NO_DEFAULT_PATH)
if(api_header)
    file(STRINGS "${api_header}" api_version REGEX "^#define ASCENDC_API_VERSION [0-9]+")
    string(REGEX REPLACE ".*ASCENDC_API_VERSION ([0-9]+).*" "\\1" api_version "${api_version}")
    list(APPEND megamoe_device_flags "-DASCENDC_API_VERSION=${api_version}")
endif()

# Reconfigure only invalidates an entry if its actual options changed.
function(megamoe_device_object object source)
    set(launcher "${CMAKE_CURRENT_SOURCE_DIR}/scripts/compile_device.py")
    file(GENERATE OUTPUT "${object}.flags" CONTENT "${BISHENG}\n${ARGN}\n")
    # The object cache fingerprints the compiler working directory as well as
    # the full inputs. Keep it stable across different wheel build directories.
    add_custom_command(OUTPUT "${object}"
        COMMAND "${Python_EXECUTABLE}" "${launcher}" "${object}" "${source}" "${BISHENG}" ${ARGN}
        WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
        DEPENDS "${source}" "${launcher}" "${BISHENG}" "${object}.flags"
        DEPFILE "${object}.d" VERBATIM)
endfunction()

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/W8A8.cmake")
if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^bf16_(train|dev)$")
    if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^flexbal_")
        megamoe_w8a8_variant(native)
    endif()
    megamoe_w8a8_variant(flexbal)
endif()

set(build_inference 0)
set(build_bf16_train 0)
set(build_w8a8_train 0)
set(megamoe_entries)
if(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "full")
    set(build_inference 1)
    set(build_bf16_train 1)
    list(APPEND megamoe_entries mega_moe_bf16_forward mega_moe_bf16_backward mega_moe_balance moonep_rank mega_moe)
elseif(DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^(train|bf16_train|bf16_dev)$")
    set(build_bf16_train 1)
    list(APPEND megamoe_entries mega_moe_bf16_forward mega_moe_bf16_backward mega_moe_balance moonep_rank)
else()
    # Keep the public ABI and runtime probes available in training wheels.
    set(build_bf16_train 1)
    list(APPEND megamoe_entries mega_moe_bf16_forward mega_moe_bf16_backward mega_moe_balance moonep_rank)
endif()

set(megamoe_objects)
foreach(entry IN LISTS megamoe_entries)
    set(entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/${entry}.cpp")
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${entry}.o")
    megamoe_device_object("${object}" "${entry_source}" ${megamoe_device_flags})
    list(APPEND megamoe_objects "${object}")
endforeach()

set(kernel_library "${CMAKE_CURRENT_BINARY_DIR}/libmegamoe_kernel.so")
# A narrower mode may remove prerequisites without producing a newer object.
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/megamoe.entries" CONTENT "${megamoe_objects}\n")
add_custom_command(OUTPUT "${kernel_library}"
    COMMAND "${BISHENG}" -shared --cce-fatobj-link ${megamoe_objects}
    "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
    -Wl,--no-as-needed -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl
    -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN"
    -Wl,-soname,libmegamoe_kernel.so -o "${kernel_library}"
    DEPENDS ${megamoe_objects} "${CMAKE_CURRENT_BINARY_DIR}/megamoe.entries" VERBATIM)
add_custom_target(megamoe_device DEPENDS "${kernel_library}")
add_library(megamoe_kernel SHARED IMPORTED)
set_target_properties(megamoe_kernel PROPERTIES IMPORTED_LOCATION "${kernel_library}")

pybind11_add_module(megamoe_ext csrc/bindings.cpp csrc/forward.cpp csrc/backward.cpp)
if(build_inference)
    target_sources(megamoe_ext PRIVATE csrc/plan_quantized.cpp)
endif()
if(build_bf16_train)
    target_sources(megamoe_ext PRIVATE csrc/plan_bf16.cpp csrc/balance.cpp)
endif()
set_target_properties(megamoe_ext PROPERTIES OUTPUT_NAME _C
    INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ext PRIVATE ${quantized_include_dirs} ${bf16_include_dirs}
    ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/..")
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(megamoe_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ext PRIVATE ${megamoe_definitions} ${bf16_definitions}
    DEEPEP_MEGAMOE_BUILD_MODE="${DEEPEP_MEGAMOE_BUILD_MODE}"
    DEEPEP_MEGAMOE_BUILD_INFERENCE=${build_inference}
    DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=${build_w8a8_train}
    DEEPEP_MEGAMOE_BUILD_BF16_TRAIN=${build_bf16_train})
target_link_libraries(megamoe_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
    "${DEEPEP_TORCH_NPU}" megamoe_kernel shmem ascendcl ascend_runtime)
target_link_directories(megamoe_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(megamoe_ext PRIVATE platform tiling_api)
target_link_options(megamoe_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
add_dependencies(megamoe_ext megamoe_device)

install(TARGETS megamoe_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${kernel_library}" DESTINATION ../deep_ep_experimental/megamoe)
