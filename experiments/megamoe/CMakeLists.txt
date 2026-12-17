# Copyright (c) 2026, Lu Lu
# Modified by SimpleBright_Man 2026

# MegaMoE is an optional Torch-bound extension. The core _C keeps its original ABI.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Headers.cmake")
ascend_deepep_find_mega_moe_headers()
find_program(BISHENG bisheng PATHS "${ASCEND_HOME_PATH}/tools/bisheng_compiler/bin" NO_DEFAULT_PATH REQUIRED)
execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "import torch,torch_npu; from pathlib import Path; print(torch.utils.cmake_prefix_path); print(Path(torch_npu.__file__).parent)"
    OUTPUT_VARIABLE framework_paths OUTPUT_STRIP_TRAILING_WHITESPACE COMMAND_ERROR_IS_FATAL ANY)
string(REPLACE "\n" ";" framework_paths "${framework_paths}")
list(GET framework_paths 0 torch_cmake)
list(GET framework_paths 1 torch_npu_root)
list(APPEND CMAKE_PREFIX_PATH "${torch_cmake}")
find_package(Torch REQUIRED)
find_library(TORCH_NPU_LIBRARY torch_npu PATHS "${torch_npu_root}/lib" NO_DEFAULT_PATH REQUIRED)
find_library(TORCH_PYTHON_LIBRARY torch_python PATHS "${TORCH_INSTALL_PREFIX}/lib" NO_DEFAULT_PATH REQUIRED)

set(DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE "0" CACHE STRING "BF16 training forward: 0=interleaved, 1=staged")
if(NOT DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE MATCHES "^[01]$")
    message(FATAL_ERROR "DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE must be 0 or 1")
endif()

set(megamoe_definitions CATLASS_ARCH=3510)
set(DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE "0" CACHE STRING "Experimental W8A8 EP8 ping-pong Unpermute")
if(NOT DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE MATCHES "^[01]$")
    message(FATAL_ERROR "DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE must be 0 or 1")
endif()
list(APPEND megamoe_definitions DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE=${DEEPEP_MEGAMOE_W8A8_PIPELINED_UNPERMUTE})
# W8A8 training policies are fingerprinted by build_support.py.
foreach(item IN ITEMS INDEPENDENT_SCALE DATA_STAGES SCALE_K_BLOCKS WEIGHT_ORDER FORWARD_ORDER PERSISTENT_WGRAD WEIGHT_PREFETCH)
    if(item STREQUAL "DATA_STAGES")
        set(default_value "3")
    elseif(item STREQUAL "SCALE_K_BLOCKS")
        set(default_value "16")
    elseif(item STREQUAL "FORWARD_ORDER")
        set(default_value "0")
    elseif(item STREQUAL "WEIGHT_PREFETCH")
        set(default_value "${DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE}")
    else()
        set(default_value "1")
    endif()
    set(DEEPEP_MEGAMOE_W8A8_${item} "${default_value}" CACHE STRING "W8A8 tuning ${item}")
    if(item STREQUAL "DATA_STAGES")
        set(valid_pattern "^[23]$")
    elseif(item STREQUAL "SCALE_K_BLOCKS")
        set(valid_pattern "^(2|4|8|16)$")
    elseif(item STREQUAL "WEIGHT_ORDER" OR item STREQUAL "FORWARD_ORDER")
        set(valid_pattern "^[0-8]$")
    else()
        set(valid_pattern "^[01]$")
    endif()
    if(NOT DEEPEP_MEGAMOE_W8A8_${item} MATCHES "${valid_pattern}")
        message(FATAL_ERROR "Invalid DEEPEP_MEGAMOE_W8A8_${item}")
    endif()
    list(APPEND megamoe_definitions DEEPEP_MEGAMOE_W8A8_${item}=${DEEPEP_MEGAMOE_W8A8_${item}})
endforeach()
if(DEEPEP_MEGAMOE_W8A8_WEIGHT_PREFETCH AND NOT DEEPEP_MEGAMOE_W8A8_INDEPENDENT_SCALE)
    message(FATAL_ERROR "WEIGHT_PREFETCH requires INDEPENDENT_SCALE=1")
endif()
option(DEEPEP_MEGAMOE_UDMA "Use UDMA for remote MegaMoE training payloads" OFF)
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
    -mllvm -cce-aicore-record-overflow=false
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
    add_custom_command(OUTPUT "${object}"
        COMMAND "${Python_EXECUTABLE}" "${launcher}" "${object}" "${source}" "${BISHENG}" ${ARGN}
        DEPENDS "${source}" "${launcher}" "${BISHENG}" "${object}.flags"
        DEPFILE "${object}.d" VERBATIM)
endfunction()

# Only the two W8A8 training entries use these policies. Keep inference,
# BF16 and the two placement kernels independent of training switches.
set(baseline_device_flags ${megamoe_device_flags})
list(FILTER baseline_device_flags EXCLUDE REGEX "^-DDEEPEP_MEGAMOE_W8A8_")
foreach(item IN ITEMS PIPELINED_UNPERMUTE INDEPENDENT_SCALE WEIGHT_ORDER FORWARD_ORDER PERSISTENT_WGRAD WEIGHT_PREFETCH)
    list(APPEND baseline_device_flags "-DDEEPEP_MEGAMOE_W8A8_${item}=0")
endforeach()
list(APPEND baseline_device_flags -DDEEPEP_MEGAMOE_W8A8_DATA_STAGES=2
    -DDEEPEP_MEGAMOE_W8A8_SCALE_K_BLOCKS=2)
set(DEEPEP_MEGAMOE_BUILD_MODE "full" CACHE STRING "MegaMoE entry points to build")
set_property(CACHE DEEPEP_MEGAMOE_BUILD_MODE PROPERTY STRINGS full train w8a8_train bf16_train)
if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^(full|train|w8a8_train|bf16_train)$")
    message(FATAL_ERROR "DEEPEP_MEGAMOE_BUILD_MODE must be full, train, w8a8_train or bf16_train")
endif()
set(build_inference 0)
set(build_bf16_train 0)
set(build_w8a8_train 0)
set(megamoe_entries)
if(DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "full")
    set(build_inference 1)
endif()
if(NOT DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "w8a8_train")
    set(build_bf16_train 1)
    list(APPEND megamoe_entries mega_moe)
endif()
if(NOT DEEPEP_MEGAMOE_BUILD_MODE STREQUAL "bf16_train")
    set(build_w8a8_train 1)
    list(APPEND megamoe_entries mega_moe_w8a8_forward mega_moe_w8a8_backward mega_moe_balance moonep_rank)
    add_custom_target(megamoe_check_w8a8)
    add_custom_target(megamoe_objects_w8a8)
endif()
set(megamoe_objects)
foreach(entry IN LISTS megamoe_entries)
    # Pin only unused settings to their normal values. Keep WEIGHT_ORDER
    # on both sides because shared forward also includes the weight scheduler.
    if(entry STREQUAL "mega_moe_w8a8_forward")
        set(entry_flags ${megamoe_device_flags})
        list(TRANSFORM entry_flags REPLACE "^(-DDEEPEP_MEGAMOE_W8A8_PERSISTENT_WGRAD)=[01]$" "\\1=1")
    elseif(entry STREQUAL "mega_moe_w8a8_backward")
        set(entry_flags ${megamoe_device_flags})
        list(TRANSFORM entry_flags REPLACE "^(-DDEEPEP_MEGAMOE_W8A8_(FORWARD_ORDER|PIPELINED_UNPERMUTE))=[0-8]$" "\\1=0")
    else()
        set(entry_flags ${baseline_device_flags})
    endif()
    set(entry_source "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/${entry}.cpp")
    set(object "${CMAKE_CURRENT_BINARY_DIR}/${entry}.o")
    if(NOT build_inference AND entry MATCHES "^(mega_moe|mega_moe_w8a8_forward|mega_moe_w8a8_backward)$")
        list(APPEND entry_flags -DDEEPEP_MEGAMOE_TRAIN_ONLY=1)
    endif()
    megamoe_device_object("${object}" "${entry_source}" ${entry_flags})
    if(entry MATCHES "^mega_moe_w8a8_(forward|backward)$")
        # Developer-only. Use the actual flags for all three compiler passes.
        # Do not publish a depfile, device object or object cache entry here.
        set(check_target "megamoe_check_w8a8_${CMAKE_MATCH_1}")
        add_custom_target(${check_target}
            COMMAND "${BISHENG}" ${entry_flags} -fsyntax-only "${entry_source}"
            VERBATIM)
        add_dependencies(megamoe_check_w8a8 ${check_target})
        # Reuse the production object rule, its depfile and its cache.
        set(object_target "megamoe_objects_w8a8_${CMAKE_MATCH_1}")
        add_custom_target(${object_target} DEPENDS "${object}")
        add_dependencies(megamoe_objects_w8a8 ${object_target})
    endif()
    list(APPEND megamoe_objects "${object}")
endforeach()

if(build_inference)
    set(optimized_entry "${CMAKE_CURRENT_SOURCE_DIR}/csrc/kernels/mega_moe/quantized/mega_moe.cpp")
    set(optimized_object "${CMAKE_CURRENT_BINARY_DIR}/mega_moe_quantized.o")
    megamoe_device_object("${optimized_object}" "${optimized_entry}"
        ${baseline_device_flags} -DDEEPEP_MEGAMOE_S1_FUSED_UNPERMUTE=1)
    list(APPEND megamoe_objects "${optimized_object}")
endif()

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
if(build_w8a8_train)
    target_sources(megamoe_ext PRIVATE csrc/plan_quantized.cpp csrc/balance.cpp)
endif()
if(build_bf16_train)
    target_sources(megamoe_ext PRIVATE csrc/plan_bf16.cpp)
endif()
if(build_inference)
    target_sources(megamoe_ext PRIVATE csrc/plan_optimized.cpp)
endif()
set_target_properties(megamoe_ext PROPERTIES OUTPUT_NAME _C
    INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
target_include_directories(megamoe_ext PRIVATE ${quantized_include_dirs} ${bf16_include_dirs}
    ${TORCH_INCLUDE_DIRS} "${torch_npu_root}/include" "${torch_npu_root}/..")
separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
target_compile_options(megamoe_ext PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
target_compile_definitions(megamoe_ext PRIVATE ${megamoe_definitions} ${bf16_definitions}
    DEEPEP_MEGAMOE_BUILD_MODE="${DEEPEP_MEGAMOE_BUILD_MODE}"
    DEEPEP_MEGAMOE_BUILD_INFERENCE=${build_inference}
    DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=${build_w8a8_train}
    DEEPEP_MEGAMOE_BUILD_BF16_TRAIN=${build_bf16_train})
option(DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER "Build the training profiler device-entry barrier" OFF)
if(DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER)
    target_compile_definitions(megamoe_ext PRIVATE DEEPEP_MEGAMOE_BENCH_LAUNCH_BARRIER=1)
endif()
target_link_libraries(megamoe_ext PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
    "${TORCH_NPU_LIBRARY}" megamoe_kernel shmem ascendcl ascend_runtime)
target_link_directories(megamoe_ext PRIVATE "${ASCEND_HOME_PATH}/lib64")
target_link_libraries(megamoe_ext PRIVATE platform tiling_api)
target_link_options(megamoe_ext PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
add_dependencies(megamoe_ext megamoe_device)

install(TARGETS megamoe_ext LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
install(FILES "${kernel_library}" DESTINATION ../deep_ep_experimental/megamoe)
