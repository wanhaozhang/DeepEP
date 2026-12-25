# Compile the two training ABIs independently. Relative includes in common
# headers must resolve against the selected variant, never the BF16 tree.
function(megamoe_w8a8_variant variant)
    set(root "${CMAKE_CURRENT_BINARY_DIR}/w8a8/${variant}")
    set(src "${root}/csrc")
    set(kernels "${src}/kernels/mega_moe")
    # Headers with the same ABI as the main tree.
    foreach(file IN ITEMS
        csrc/check.hpp
        csrc/kernels/mega_moe/catlass_gmm/a8w4_k_plan.hpp
        csrc/kernels/mega_moe/catlass_gmm/resource.hpp
        csrc/kernels/mega_moe/common/ascend_timer_v2.hpp
        csrc/kernels/mega_moe/common/ascend_timer_v2_device.hpp
        csrc/kernels/mega_moe/common/mega_moe_bf16_peer_row_view.hpp
        csrc/kernels/mega_moe/common/mega_moe_bf16_wave_completion.hpp
        csrc/kernels/mega_moe/common/mega_moe_bf16_wave_plan.hpp
        csrc/kernels/mega_moe/common/mega_moe_block_scheduler.hpp
        csrc/kernels/mega_moe/common/mega_moe_constants.hpp
        csrc/kernels/mega_moe/common/mega_moe_exception_dump_policy.hpp
        csrc/kernels/mega_moe/common/mega_moe_forward_combine_peers.hpp
        csrc/kernels/mega_moe/common/mega_moe_replay_peer_range.hpp
        csrc/kernels/mega_moe/common/mega_moe_shared_policy.hpp
        csrc/kernels/mega_moe/common/mega_moe_weight_swizzle.hpp
        csrc/kernels/mega_moe/epilogue/activation/activation_common.hpp
        csrc/kernels/mega_moe/epilogue/activation/situglu_activation.hpp
        csrc/kernels/mega_moe/epilogue/activation/swiglu_math.hpp
        csrc/kernels/mega_moe/epilogue/activation/swigluoai_activation.hpp
        csrc/kernels/mega_moe/epilogue/block_epilogue_ub_layout.hpp
        csrc/kernels/mega_moe/epilogue/quant/mxfp4_quant.hpp
        csrc/kernels/mega_moe/epilogue/quant/mxfp8_quant.hpp
        csrc/kernels/mega_moe/epilogue/topk_grad_reduce.hpp
        csrc/kernels/mega_moe/mc2_common/mc2_exception_dump.hpp
        csrc/kernels/mega_moe/mc2_common/mc2_kernel_utils.hpp
        csrc/kernels/mega_moe/mc2_common/mc2_moe_context.hpp
        csrc/kernels/mega_moe/stage/mega_moe_combine_send.hpp
        csrc/kernels/mega_moe/stage/mega_moe_count_arrival.hpp
        csrc/kernels/mega_moe/stage/mega_moe_send_mask.hpp
        csrc/kernels/mega_moe/stage/mega_moe_shared_expert_input.hpp
        csrc/kernels/mega_moe/stage/mega_moe_workspace_reset.hpp)
        configure_file("${CMAKE_CURRENT_SOURCE_DIR}/${file}" "${root}/${file}" COPYONLY)
    endforeach()
    foreach(layer IN ITEMS common ${variant})
        set(input "${CMAKE_CURRENT_SOURCE_DIR}/csrc/w8a8/${layer}")
        file(GLOB_RECURSE files CONFIGURE_DEPENDS RELATIVE "${input}" "${input}/*.cpp" "${input}/*.hpp" "${input}/*.h")
        foreach(file IN LISTS files)
            configure_file("${input}/${file}" "${src}/${file}" COPYONLY)
        endforeach()
    endforeach()

    set(entries mega_moe_w8a8_forward mega_moe_w8a8_backward)
    set(host "${src}/bindings.cpp" "${src}/forward.cpp" "${src}/backward.cpp" "${src}/plan_quantized.cpp")
    set(symbols mega_moe_w8a8_training_forward mega_moe_w8a8_training_forward_do
        mega_moe_w8a8_backward mega_moe_w8a8_backward_do)
    if(variant STREQUAL "flexbal")
        list(APPEND entries mega_moe_balance moonep_rank)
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
    set(soname "lib${target}.so")
    set(library "${root}/${soname}")
    add_custom_command(OUTPUT "${library}"
        COMMAND "${BISHENG}" -shared --cce-fatobj-link ${objects}
        "-L${ASCEND_HOME_PATH}/lib64" "-L${SHMEM_ROOT}/lib"
        -Wl,--no-as-needed -lruntime -lascendcl -lshmem -lgraph_base -ltiling_api -lplatform -lregister -ldl
        -Wl,--as-needed -lstdc++ -lm "-Wl,-rpath,$ORIGIN" "-Wl,-soname,${soname}" -o "${library}"
        DEPENDS ${objects} VERBATIM)
    add_custom_target(${target}_device DEPENDS "${library}")
    pybind11_add_module(${target} ${host})
    add_dependencies(${target} ${target}_device)
    set_target_properties(${target} PROPERTIES OUTPUT_NAME "_${variant}_C"
        INSTALL_RPATH "$ORIGIN" INSTALL_RPATH_USE_LINK_PATH FALSE)
    target_include_directories(${target} PRIVATE ${includes} ${quantized_include_dirs} ${bf16_include_dirs}
        ${TORCH_INCLUDE_DIRS} "${TORCH_NPU_PATH}/include" "${TORCH_NPU_PATH}/..")
    separate_arguments(torch_flags NATIVE_COMMAND "${TORCH_CXX_FLAGS}")
    target_compile_options(${target} PRIVATE ${torch_flags} -O2 -fstack-protector-strong)
    target_compile_definitions(${target} PRIVATE ${megamoe_definitions} ${bf16_definitions} ${definitions}
        DEEPEP_MEGAMOE_BUILD_MODE="w8a8_train" DEEPEP_MEGAMOE_BUILD_INFERENCE=0
        DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN=1 DEEPEP_MEGAMOE_BUILD_BF16_TRAIN=0)
    target_link_libraries(${target} PRIVATE ${TORCH_LIBRARIES} "${TORCH_PYTHON_LIBRARY}"
        "${DEEPEP_TORCH_NPU}" "${library}" shmem ascendcl ascend_runtime platform tiling_api)
    target_link_directories(${target} PRIVATE "${ASCEND_HOME_PATH}/lib64")
    target_link_options(${target} PRIVATE -Wl,-z,relro,-z,now,-z,noexecstack)
    install(TARGETS ${target} LIBRARY DESTINATION ../deep_ep_experimental/megamoe)
    install(FILES "${library}" DESTINATION ../deep_ep_experimental/megamoe)
endfunction()
