// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#include <torch/extension.h>
#include <torch_npu/csrc/aten/common/from_blob.h>
#include "plan.hpp"
#include "balance.hpp"
#include "kernels/mega_moe/common/moonep_rank_layout.hpp"
#include "shmem.h"
#include "kernels/mega_moe/common/ascend_timer_v2.hpp"
#include "kernels/mega_moe/common/mega_moe_constants.hpp"
#include "kernels/mega_moe/common/mega_moe_transport.hpp"

namespace py = pybind11;

PYBIND11_MODULE(_C, module)
{
    module.attr("api_protocol") = 6;
    module.attr("build_mode") = DEEPEP_MEGAMOE_BUILD_MODE;
    module.attr("inference_enabled") = bool(DEEPEP_MEGAMOE_BUILD_INFERENCE);
    module.attr("w8a8_training_enabled") = bool(DEEPEP_MEGAMOE_BUILD_W8A8_TRAIN);
    module.attr("bf16_training_enabled") = bool(DEEPEP_MEGAMOE_BUILD_BF16_TRAIN);
#ifdef DEEPEP_MEGAMOE_TIMER_DETAIL
    module.attr("timer_detail_enabled") = true;
#else
    module.attr("timer_detail_enabled") = false;
#endif
    module.attr("quantized_enabled") = bool(DEEPEP_MEGAMOE_BUILD_INFERENCE);
    module.attr("bf16_enabled") = bool(DEEPEP_MEGAMOE_BUILD_BF16_TRAIN);
    module.def("_symmetric_weight_view", [](const torch::Tensor& like, uintptr_t address,
                                           const std::vector<int64_t>& shape, torch::ScalarType dtype,
                                           const py::capsule& capsule) {
        auto owner = *capsule.get_pointer<std::shared_ptr<void>>();
        return at_npu::native::from_blob(reinterpret_cast<void*>(address), shape,
                                        [owner = std::move(owner)](void*) {}, like.options().dtype(dtype));
    });
    module.attr("bf16_default_udma_stages") = MegaMoeTransport::kBF16Default;
    module.attr("w8a8_default_udma_stages") = MegaMoeTransport::kW8A8Default;
#ifdef DEEPEP_MEGAMOE_UDMA
    module.def("training_udma_qps", [] { return deepep::megamoe::GetPlatformInfo().aic; });
#endif
#if DEEPEP_MEGAMOE_BUILD_INFERENCE
    using deepep::megamoe::Plan;
    module.attr("small_batch_max_tokens") = MegaMoeImpl::W4A8_SMALL_BATCH_MAX_TOKENS;
    module.def("buffer_size", &deepep::megamoe::buffer_size);
    module.def("_inference_max_recv_tokens", &deepep::megamoe::InferenceMaxRecvTokens);
    py::class_<Plan>(module, "Plan")
        .def(py::init<torch::Tensor, int64_t, int64_t, int64_t, int64_t, int64_t, bool, int64_t, int64_t, uint64_t,
                      uint64_t, int64_t>())
        .def("forward", &Plan::forward)
        .def_property_readonly("workspace_bytes", &Plan::workspace_bytes);
#endif
#if DEEPEP_MEGAMOE_BUILD_BF16_TRAIN
    module.attr("rank_planner_window_bytes") = MegaMoeBalance::kRankWindowBytes;
#ifdef DEEPEP_MEGAMOE_TIMER
#define DEEPEP_RANK_LABEL(name) #name,
    module.attr("rank_timer_marks") = std::vector<std::string>{DEEPEP_RANK_MARKS(DEEPEP_RANK_LABEL)};
#undef DEEPEP_RANK_LABEL
    module.attr("rank_timer_lanes") = MegaMoeBalance::kRankBlocks;
#endif
    module.attr("balance_protocol") = 4;
    module.attr("w8a8_balance_protocol") = 5;
    module.attr("_k3_balanced_situ") = 1;
    module.def("rank_window_size", [](uint32_t world, uint32_t home) {
        return MegaMoeBalance::RankWindow(world, world == 8 ? MegaMoeBalance::kMaxHomeExperts : home).bytes;
    });
    module.def("rank_planner_window_size", &deepep::megamoe::bf16::rank_planner_window_size,
               py::arg("world"), py::arg("home_experts"));
    module.attr("max_balance_ep_ranks") = MegaMoeBalance::kMaxWorld;
    module.attr("bf16_forward_schedule") = DEEPEP_MEGAMOE_BF16_FORWARD_SCHEDULE;
    module.def("bf16_balance_buffer_size", &deepep::megamoe::bf16::balance_buffer_size, py::arg("world"),
               py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"), py::arg("replica_slots"),
               py::arg("zero_copy_weights") = false, py::arg("fp32_dw") = false);
    py::class_<MegaMoeBalance::ReplicaDescriptor>(module, "ReplicaDescriptor");
    using deepep::megamoe::bf16::BalancePlan;
    py::class_<BalancePlan>(module, "BalancePlan")
        .def(py::init<uintptr_t, int64_t, int64_t, int, int, torch::Tensor, int64_t, int64_t, int64_t, int64_t, bool, bool>(),
             py::arg("address"), py::arg("bytes"), py::arg("base_offset"), py::arg("rank"), py::arg("world"),
             py::arg("like"), py::arg("hidden"), py::arg("intermediate"), py::arg("home_experts"),
             py::arg("replica_slots"), py::arg("zero_copy_weights") = false, py::arg("fp32_dw") = false)
        .def("enable_rank_planner", &BalancePlan::enable_rank_planner,
             py::arg("cost_ns") = std::vector<int64_t>{}, py::arg("planner_mode") = 0,
             py::arg("locality_quota") = false, py::arg("fp32_dw") = true, py::arg("has_shared") = true)
        .def("set_v4_options", &BalancePlan::set_v4_options, py::arg("planner_mode"), py::arg("locality_quota"),
             py::arg("fp32_dw") = true, py::arg("has_shared") = true)
        .def("rank_control", &BalancePlan::rank_control)
        .def("rank_outputs", &BalancePlan::rank_outputs, py::arg("ids"), py::arg("capture") = false)
        .def("rank_plan", &BalancePlan::rank_plan, py::arg("ids"), py::arg("physical"), py::arg("mapping"),
             py::arg("work"), py::arg("capacity"), py::arg("proportional") = false, py::arg("fixed_owner") = false,
             py::arg("planner_mode") = -1, py::arg("locality_quota") = false, py::arg("fp32_dw") = true,
             py::arg("has_shared") = true, py::arg("signature") = c10::nullopt,
             py::arg("probabilities") = c10::nullopt, py::arg("rank_prefix") = false,
             py::arg("integrated_admission") = false, py::arg("trap_on_failure") = false)
#ifndef DEEPEP_MEGAMOE_MOONEP_ONLY
        .def("moonep_plus", &BalancePlan::moonep_plus)
#endif
        .def("publish_weights", &BalancePlan::publish_weights, py::arg("weight1"), py::arg("weight2"), py::arg("map") = c10::nullopt)
        .def("restore_replica_weights", &BalancePlan::restore_replica_weights, py::arg("weight1"), py::arg("weight2"),
             py::arg("physical_to_logical"), py::arg("output1"), py::arg("output2"))
        .def("make_forward_descriptor",
             py::overload_cast<torch::Tensor, torch::Tensor, bool, c10::optional<torch::Tensor>>(
                 &BalancePlan::make_forward_descriptor),
             py::arg("physical_to_logical"), py::arg("ready"), py::arg("stream_weights") = false,
             py::arg("peer_home_weights") = c10::nullopt)
        .def("make_forward_descriptor",
             py::overload_cast<torch::Tensor, torch::Tensor, bool, bool, const std::vector<uint64_t>&>(
                 &BalancePlan::make_forward_descriptor),
             py::arg("mapping"), py::arg("ready"), py::arg("owner_push"), py::arg("staged_udma_pull"),
             py::arg("symmetric_weights"))
        .def("reduce_gradients", &BalancePlan::reduce_gradients, py::arg("grad1"), py::arg("grad2"),
             py::arg("physical_to_logical"))
        .def_property_readonly("aic_workers", &BalancePlan::aic_workers)
        .def_property_readonly("base_offset", &BalancePlan::base_offset)
        .def_property_readonly("buffer_bytes", &BalancePlan::buffer_bytes)
        .def("close", &BalancePlan::close);
    module.def("bf16_buffer_size", &deepep::megamoe::bf16::buffer_size, py::arg("max_tokens"), py::arg("hidden"),
               py::arg("intermediate"), py::arg("topk"), py::arg("world"), py::arg("local_experts"),
               py::arg("max_recv"), py::arg("need_grad") = true);
    using deepep::megamoe::bf16::BackwardResult;
    using deepep::megamoe::bf16::BF16Plan;
    using deepep::megamoe::bf16::ForwardResult;
    py::class_<ForwardResult>(module, "ForwardResult")
        .def_readonly("y", &ForwardResult::y)
        .def_readonly("counts", &ForwardResult::counts)
        .def_readonly("saved_state", &ForwardResult::saved_state)
        .def_readonly("dispatch_output", &ForwardResult::dispatch_output)
        .def_readonly("timer", &ForwardResult::timer)
        .def_readonly("planner_min_status", &ForwardResult::planner_min_status)
        .def_readonly("planner_has_replicas", &ForwardResult::planner_has_replicas);
    py::class_<BackwardResult>(module, "BackwardResult")
        .def_readonly("dx", &BackwardResult::dx)
        .def_readonly("dtopk_weights", &BackwardResult::dtopk_weights)
        .def_readonly("dw1", &BackwardResult::dw1)
        .def_readonly("dw2", &BackwardResult::dw2)
        .def_readonly("timer", &BackwardResult::timer);
    using deepep::megamoe::bf16::BF16SessionContext;
    py::class_<BF16SessionContext, std::shared_ptr<BF16SessionContext>>(module, "_BF16SessionContext")
        .def("data_ptr", &BF16SessionContext::data_ptr)
        .def("_release", &BF16SessionContext::release);
    py::class_<BF16Plan>(module, "BF16Plan")
        .def(py::init<uintptr_t, int64_t, int, int, torch::Tensor, bool, int, uint32_t, uint32_t,
                      c10::optional<std::shared_ptr<BF16SessionContext>>>(),
             py::arg("address"), py::arg("bytes"), py::arg("rank"), py::arg("world_size"), py::arg("like"),
             py::arg("weight_before_gmm2"), py::arg("ranks_per_node") = 0, py::arg("udma_stages") = 0U,
             py::arg("udma_qps") = 0U, py::arg("context") = c10::nullopt)
        .def_property_readonly("_context", &BF16Plan::session_context)
        .def("_use_k3_situ", &BF16Plan::UseKimiSiTU)
        .def("prepare", &BF16Plan::prepare)
        .def_property_readonly("workspace_bytes", &BF16Plan::workspace_bytes)
        .def("forward", &BF16Plan::forward, py::arg("out"), py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("weight1"), py::arg("weight2"), py::arg("max_recv_tokens"), py::arg("swiglu_limit"),
             py::arg("save_gmm1_output"), py::arg("capture_timer"), py::arg("save_dispatched_x") = true,
             py::arg("replica_descriptor") = c10::nullopt, py::arg("shared") = std::vector<torch::Tensor>{},
             py::arg("home_weights") = std::vector<torch::Tensor>{}, py::arg("planner_status") = c10::nullopt,
             py::arg("compact_replica_weights") = false, py::arg("rank_planner") = nullptr,
             py::arg("planner_inputs") = std::vector<torch::Tensor>{}, py::arg("planner_signature") = 0,
             py::arg("rank_proportional") = false, py::arg("rank_prefix") = false, py::arg("async_planner") = false)
        .def("backward", &BF16Plan::backward, py::arg("grad_y"), py::arg("topk_weights"), py::arg("weight1"),
             py::arg("weight2"), py::arg("counts"), py::arg("saved_state"), py::arg("dispatch_output"),
             py::arg("max_recv_tokens"), py::arg("swiglu_limit"), py::arg("save_gmm1_output"), py::arg("capture_timer"),
             py::arg("physical_map") = c10::nullopt, py::arg("balance_offset") = 0, py::arg("home_experts") = 0,
             py::arg("shared") = std::vector<torch::Tensor>{}, py::arg("recompute_shared") = false,
             py::arg("source_replay") = false, py::arg("home_weights") = std::vector<torch::Tensor>{},
             py::arg("compact_replica_weights") = false, py::arg("restore_replicas_in_kernel") = false,
             py::arg("peer_home_weights") = c10::nullopt, py::arg("weight_grad_out") = c10::nullopt,
             py::arg("fp32_weight_grad") = false)
        .def("close", &BF16Plan::close);
#endif
    module.def("ffts_config", [] { return shmemx_get_ffts_config(); });
    module.attr("timer_numel") = AscendTimer::TOTAL_BUFFER_SIZE;
#ifdef DEEPEP_MEGAMOE_TIMER
    module.attr("timer_enabled") = true;
#else
    module.attr("timer_enabled") = false;
#endif
}
