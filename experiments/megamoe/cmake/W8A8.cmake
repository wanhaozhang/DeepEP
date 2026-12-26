# Preserve the include layout inside each ABI. Only explicitly listed
# headers may cross the boundary between the core and a training variant.
function(megamoe_stage_w8a8_sources variant src)
    set(core_headers kernels/common/mega_moe_wave_math.hpp)
    set(megamoe_headers
        check.hpp
        context_upload.hpp
        kernels/mega_moe/catlass_gmm/a8w4_k_plan.hpp
        kernels/mega_moe/catlass_gmm/resource.hpp
        kernels/mega_moe/common/ascend_timer_v2.hpp
        kernels/mega_moe/common/ascend_timer_v2_device.hpp
        kernels/mega_moe/common/mega_moe_bf16_peer_row_view.hpp
        kernels/mega_moe/common/mega_moe_bf16_wave_completion.hpp
        kernels/mega_moe/common/mega_moe_bf16_wave_plan.hpp
        kernels/mega_moe/common/mega_moe_block_scheduler.hpp
        kernels/mega_moe/common/mega_moe_constants.hpp
        kernels/mega_moe/common/mega_moe_exception_dump_policy.hpp
        kernels/mega_moe/common/mega_moe_forward_combine_peers.hpp
        kernels/mega_moe/common/mega_moe_replay_peer_range.hpp
        kernels/mega_moe/common/mega_moe_shared_policy.hpp
        kernels/mega_moe/common/mega_moe_weight_swizzle.hpp
        kernels/mega_moe/epilogue/activation/activation_common.hpp
        kernels/mega_moe/epilogue/activation/situglu_activation.hpp
        kernels/mega_moe/epilogue/activation/swiglu_math.hpp
        kernels/mega_moe/epilogue/activation/swigluoai_activation.hpp
        kernels/mega_moe/epilogue/block_epilogue_ub_layout.hpp
        kernels/mega_moe/epilogue/quant/mxfp4_quant.hpp
        kernels/mega_moe/epilogue/quant/mxfp8_quant.hpp
        kernels/mega_moe/epilogue/topk_grad_reduce.hpp
        kernels/mega_moe/mc2_common/mc2_exception_dump.hpp
        kernels/mega_moe/mc2_common/mc2_kernel_utils.hpp
        kernels/mega_moe/mc2_common/mc2_moe_context.hpp
        kernels/mega_moe/stage/mega_moe_combine_send.hpp
        kernels/mega_moe/stage/mega_moe_count_arrival.hpp
        kernels/mega_moe/stage/mega_moe_send_mask.hpp
        kernels/mega_moe/stage/mega_moe_shared_expert_input.hpp
        kernels/mega_moe/stage/mega_moe_workspace_reset.hpp)
    if(variant STREQUAL "native")
        list(APPEND megamoe_headers
            kernels/mega_moe/epilogue/activation/swiglu_activation.hpp)
    elseif(variant STREQUAL "flexbal")
        list(APPEND core_headers kernels/common/timer/ascend_timer_device.hpp)
        list(APPEND megamoe_headers
            kernels/mega_moe/common/mega_moe_dispatch_meta_batch.hpp
            kernels/mega_moe/common/mega_moe_flexbal_training.hpp
            kernels/mega_moe/common/mega_moe_forward_burst.hpp
            kernels/mega_moe/common/mega_moe_forward_gmm2.hpp
            kernels/mega_moe/common/mega_moe_forward_transport.hpp
            kernels/mega_moe/common/mega_moe_gmm_utils.hpp
            kernels/mega_moe/common/mega_moe_peer_slots.hpp
            kernels/mega_moe/common/mega_moe_route_experts.hpp
            kernels/mega_moe/common/mega_moe_shared_bf16_job_rotation.hpp
            kernels/mega_moe/common/mega_moe_stage_mx.hpp
            kernels/mega_moe/common/mega_moe_transport.hpp
            kernels/mega_moe/common/moonep_cost_placement.hpp
            kernels/mega_moe/common/moonep_owner_cost.hpp
            kernels/mega_moe/common/moonep_placement.hpp
            kernels/mega_moe/common/moonep_placement_v4.hpp
            kernels/mega_moe/common/moonep_rank_barrier.hpp
            kernels/mega_moe/stage/mega_moe_route_compact.hpp)
    else()
        message(FATAL_ERROR "Unknown W8A8 training variant: ${variant}")
    endif()

    foreach(file IN LISTS core_headers)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../csrc/${file}" "${src}/${file}" COPYONLY)
    endforeach()
    foreach(file IN LISTS megamoe_headers)
        configure_file("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../csrc/${file}" "${src}/${file}" COPYONLY)
    endforeach()
    set(staged ${core_headers} ${megamoe_headers})
    foreach(layer IN ITEMS common ${variant})
        set(input "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../csrc/w8a8/${layer}")
        file(GLOB_RECURSE files CONFIGURE_DEPENDS RELATIVE "${input}" "${input}/*.cpp" "${input}/*.hpp" "${input}/*.h")
        foreach(file IN LISTS files)
            if(file IN_LIST staged)
                message(FATAL_ERROR "W8A8 ${variant}: multiple sources for ${file}")
            endif()
            configure_file("${input}/${file}" "${src}/${file}" COPYONLY)
        endforeach()
        list(APPEND staged ${files})
    endforeach()
endfunction()

# Compile the two training ABIs independently. Relative includes in common
# headers must resolve against the selected variant, never the BF16 tree.
function(megamoe_w8a8_variant variant)
    set(root "${CMAKE_CURRENT_BINARY_DIR}/w8a8/${variant}")
    set(src "${root}/csrc")
    set(kernels "${src}/kernels/mega_moe")
    megamoe_stage_w8a8_sources("${variant}" "${src}")

    set(entries mega_moe_w8a8_forward mega_moe_w8a8_backward)
    set(host "${src}/bindings.cpp" "${src}/forward.cpp" "${src}/backward.cpp" "${src}/plan_quantized.cpp")
    set(symbols mega_moe_w8a8_training_forward mega_moe_w8a8_training_forward_do
        mega_moe_w8a8_backward mega_moe_w8a8_backward_do)
    if(variant STREQUAL "flexbal")
        # StageMxReplica lives in moonep_rank. Only legacy placement
        # requires mega_moe_balance and the matching Host calls.
        if(NOT DEEPEP_MEGAMOE_BUILD_MODE MATCHES "^flexbal_")
            list(APPEND entries mega_moe_balance)
        endif()
        list(APPEND entries moonep_rank)
        list(APPEND host "${src}/balance.cpp")
        list(APPEND symbols mega_moe_moonep_placement moonep_placement_do mega_moe_moonep_rank
            moonep_rank_budget_do mega_moe_stage_mx_replica stage_mx_replica_do)
    endif()
    set(definitions)
    foreach(symbol IN LISTS symbols)
        list(APPEND definitions "${symbol}=${variant}_${symbol}")
    endforeach()
    set(includes "${root}" "${src}" "${kernels}" "${kernels}/common")
    set(flags -DDEEPEP_MEGAMOE_TRAIN_ONLY=1)
    foreach(definition IN LISTS definitions)
        list(APPEND flags "-D${definition}")
    endforeach()
    foreach(path IN LISTS includes)
        list(APPEND flags "-I${path}")
    endforeach()
    set(objects)
    foreach(entry IN LISTS entries)
        set(object "${root}/${entry}.o")
        megamoe_device_object("${object}" "${kernels}/${entry}.cpp" ${flags} ${megamoe_device_flags})
        list(APPEND objects "${object}")
    endforeach()

    set(target "megamoe_w8a8_${variant}")
    set(module "_${variant}_C")
    set(soname "lib${target}.so")
    if(w8a8_primary AND variant STREQUAL "flexbal")
        set(module "_C")
        set(soname "libmegamoe_kernel.so")
    endif()
    set(library "${root}/${soname}")
    # Re-link when a narrower mode removes an object from the input list.
    file(GENERATE OUTPUT "${root}/kernel.entries" CONTENT "${objects}\n")
    add_custom_command(OUTPUT "${library}"
        COMMAND "${BISHENG}" -shared --cce-fatobj-link ${objects}
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -Wl,--no-as-needed -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl
        -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN" "-Wl,-soname,${soname}" -o "${library}"
        DEPENDS ${objects} "${root}/kernel.entries" VERBATIM)
    add_custom_target(${target}_device DEPENDS "${library}")
    pybind11_add_module(${target} ${host})
    add_dependencies(${target} ${target}_device)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "${module}"
        INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
    target_include_directories(${target} PRIVATE ${includes} ${quantized_include_dirs} ${bf16_include_dirs}
        ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/..")
    separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(${target} PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
    target_compile_definitions(${target} PRIVATE ${megamoe_definitions} ${bf16_definitions} ${definitions}
        DEEPEP_MEGAMOE_PY_MODULE=${module}
        DEEPEP_MEGAMOE_BUILD_MODE="${DEEPEP_MEGAMOE_BUILD_MODE}" DEEPEP_MEGAMOE_BUILD_INFERENCE=0
        DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=1 DEEPEP_MEGAMOE_BUILD_BF16_TRAIN=0)
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
        "${DEEPEP_TORCH_NPU}" "${library}" shmem ascendcl ascend_runtime platform tiling_api)
    target_link_directories(${target} PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_options(${target} PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
    install(TARGETS ${target} LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
    install(FILES "${library}" DESTINATION ../deep_ep_experimental/megamoe)
endfunction()
