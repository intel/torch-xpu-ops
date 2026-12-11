/*
 * Copyright 2020-2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Portions of this file are derived from PyTorch
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * SPDX-License-Identifier: BSD-3-Clause
 */

#pragma once

#ifdef USE_C10D_XCCL
// We will define those flags in XCCL backend file instead of passing to gcc
// compiler.
#define CCL_ENABLE_ZE
#define CCL_ENABLE_SYCL

#include <xccl/xccl.h>
#include <exception>
#include <future>
#include <list>
#include <mutex>
#include <tuple>
#include <unordered_map>
#include <vector>

#include <ATen/xpu/XPUEvent.h>
#include <c10/core/StreamGuard.h>
#include <c10/xpu/XPUCachingAllocator.h>
#include <c10/xpu/XPUGraphsC10Utils.h>
#include <torch/csrc/distributed/c10d/Backend.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/TraceUtils.h>
#include <torch/csrc/distributed/c10d/logger.hpp>
#include <xccl/ProcessGroupXCCLMonitor.hpp>
#include <xccl/XPUEventCache.hpp>
namespace c10d {

static std::vector<std::string> TORCH_XCCL_HIGH_PRIORITY = {
    "TORCH_XCCL_HIGH_PRIORITY"};

static std::vector<std::string> TORCH_XCCL_BLOCKING_WAIT = {
    "TORCH_XCCL_BLOCKING_WAIT",
    "XCCL_BLOCKING_WAIT"};

static std::vector<std::string> TORCH_XCCL_COORD_CHECK_MILSEC = {
    "TORCH_XCCL_COORD_CHECK_MILSEC",
    "XCCL_COORD_CHECK_MILSEC"};

static std::vector<std::string> TORCH_XCCL_XPU_EVENT_CACHE = {
    "TORCH_XCCL_XPU_EVENT_CACHE"};

static std::vector<std::string> TORCH_XCCL_ENABLE_TIMING = {
    "TORCH_XCCL_ENABLE_TIMING"};

static std::vector<std::string> TORCH_XCCL_NAN_CHECK = {"TORCH_XCCL_NAN_CHECK"};

constexpr const char* XCCL_BACKEND_NAME = "xccl";

class TensorShelf {
 public:
  void stash(std::vector<at::Tensor>& tensors);

  void stash(TensorShelf& other);

  void unstash();

  bool empty();

  void clear();

 protected:
  std::vector<at::Tensor>& get();

 private:
  std::vector<at::Tensor> tVector_;

  std::mutex mutex_;
};

struct PendingWorks;

class TORCH_API ProcessGroupXCCL : public Backend {
 public:
  class WorkXCCL : public Work {
   public:
    WorkXCCL(
        std::string pgUID,
        std::string pgDesc,
        at::Device& device,
        int rank,
        OpType opType,
        uint64_t seq,
        bool isP2P,
        const char* profilingTitle = nullptr,
        const std::optional<std::vector<at::Tensor>>& inputs = std::nullopt,
        bool enableTiming = false,
        bool xpuEventCacheEnabled = false);
    WorkXCCL(const WorkXCCL& w);
    ~WorkXCCL() override;

    bool isCompleted() override;

    void blockCurrentStream() override {
      synchronize();
    }

    void abort() override {
      TORCH_CHECK(false, "ProcessGroupXCCL::WorkXCCL::abort not implemented");
    }

    void synchronize() override;

    void synchronizeStream();

    float getDuration() const override;

    bool wait(std::chrono::milliseconds timeout = kNoTimeout) override;

    c10::intrusive_ptr<c10::ivalue::Future> getFuture() override {
      return future_;
    }

    uint64_t getSequencenumber() const override {
      return seq_;
    }

    std::vector<at::Tensor> result() override {
      return *outputs_;
    }

   protected:
    std::string pgUID_;
    std::string pgDesc_;
    at::Device device_;
    std::shared_ptr<at::xpu::XPUEvent> xcclStartEvent_;
    std::shared_ptr<at::xpu::XPUEvent> xcclEndEvent_;
    bool isBarrierOp_{false};
    bool blockingWait_{false};
    std::chrono::time_point<std::chrono::steady_clock> workStartTime_;
    uint64_t seq_;
    bool isP2P_;
    std::optional<size_t> trace_id_;
    std::optional<size_t> trace_reset_epoch_;
    size_t numelIn_ = -1;
    size_t numelOut_ = -1;

   private:
    std::shared_ptr<std::vector<at::Tensor>> outputs_;
    std::shared_ptr<TensorShelf> stashed_for_allocator_safety_;
    c10::intrusive_ptr<at::ivalue::Future> future_;
    bool timingEnabled_;
    friend class ProcessGroupXCCL;
  };

  struct Options : public Backend::Options {
    explicit Options(bool is_high_priority_stream = false);

    static c10::intrusive_ptr<Options> create(
        bool is_high_priority_stream = false) {
      return c10::make_intrusive<Options>(is_high_priority_stream);
    }

    // ProcessGroup::splitGroup() hands split() a clone of the parent's
    // options. Without this override the clone is sliced, and ProcessGroup
    // then passes the parent's own live options through instead, which
    // split() would overwrite.
    c10::intrusive_ptr<Backend::Options> clone() const override {
      return c10::make_intrusive<Options>(*this);
    }

    bool is_high_priority_stream;
  };

  ProcessGroupXCCL(
      c10::intrusive_ptr<Store> store,
      int rank,
      int size,
      c10::intrusive_ptr<Options> options = Options::create());

  ~ProcessGroupXCCL() override;

  uint64_t getUid() const noexcept {
    return static_cast<uint64_t>(local_id_);
  }

  c10::intrusive_ptr<Options> getOptions() {
    return options_;
  }

  c10::intrusive_ptr<Backend::Options> getBackendOptions() override {
    return c10::static_intrusive_pointer_cast<Backend::Options>(options_);
  }

  const std::string getBackendName() const override {
    return std::string(XCCL_BACKEND_NAME);
  }

  bool supportsCoalescing() const override {
    return true;
  }

  bool supportsSplitting() const override {
    return true;
  }

  c10::intrusive_ptr<Backend> split(
      const c10::intrusive_ptr<Store>& store,
      const std::vector<int>& ranks,
      const c10::intrusive_ptr<Backend::Options>& opts) override;

  void eagerConnectSingleDevice(at::Device device) override;

  void performNocolorSplit(at::Device device);

  uint64_t getCommSplitCounter() const;

  void startCoalescing() override;

  c10::intrusive_ptr<Work> endCoalescing() override;

  c10::intrusive_ptr<Work> endCoalescing(OpType optype);

  void setTimeout(std::chrono::milliseconds timeout) override {
    options_->timeout = timeout;
  }

  bool isInitialized() override;

  void setEnableNanCheck(bool enableNanCheck);

  std::shared_ptr<onecclComm_t> getXCCLComm(const std::string& deviceKey);

  std::shared_ptr<onecclComm_t> initXCCLComm(
      const std::string& deviceKey,
      at::Device& device,
      OpType opType,
      int p2pRank = 0,
      bool isSendRecvSelf = false);

  virtual c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL> initWork(
      at::Device& device,
      int rank,
      OpType opType,
      bool isP2P,
      const char* profilingTitle = nullptr,
      const std::vector<at::Tensor>& inputs = {},
      const std::vector<at::Tensor>& outputs = {},
      bool record = false);

 protected:
  int globalRankStart_;
  int globalRankStride_;

  template <typename Fn>
  c10::intrusive_ptr<Work> collective(
      at::Tensor& input,
      at::Tensor& output,
      Fn fn,
      OpType opType,
      bool asyncOp,
      const char* profilingTitle = nullptr,
      bool nanCheck = true) {
    return collective<Fn>(
        input,
        output,
        fn,
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {},
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {},
        opType,
        asyncOp,
        profilingTitle,
        nanCheck);
  }

  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<Work> collective(
      at::Tensor& input,
      at::Tensor& output,
      Fn fn,
      PreProcess pre,
      PostProcess post,
      OpType opType,
      bool asyncOp,
      const char* profilingTitle = nullptr,
      bool nanCheck = true) {
    auto inputs = std::vector<at::Tensor>{input};
    auto outputs = std::vector<at::Tensor>{output};
    return collective(
        inputs,
        outputs,
        fn,
        pre,
        post,
        opType,
        asyncOp,
        profilingTitle,
        nanCheck);
  }

  template <typename Fn>
  c10::intrusive_ptr<Work> collective(
      std::vector<at::Tensor>& inputs,
      std::vector<at::Tensor>& outputs,
      Fn fn,
      OpType opType,
      bool asyncOp,
      const char* profilingTitle = nullptr,
      bool nanCheck = true) {
    return collective<Fn>(
        inputs,
        outputs,
        fn,
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {},
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {},
        opType,
        asyncOp,
        profilingTitle,
        nanCheck);
  }

  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<Work> collective(
      std::vector<at::Tensor>& inputs,
      std::vector<at::Tensor>& outputs,
      Fn fn,
      PreProcess pre,
      PostProcess post,
      OpType opType,
      bool asyncOp,
      const char* profilingTitle = nullptr,
      bool nanCheck = true);

  template <typename Fn>
  c10::intrusive_ptr<Work> collectiveCoalesced(
      std::vector<at::Tensor>& input,
      std::vector<at::Tensor>& output,
      Fn fn,
      OpType opType,
      bool asyncOp,
      const char* profilingTitle = nullptr) {
    return collective<Fn>(
        input,
        output,
        fn,
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {
          // There are two types of coalesce that require `group_start/end`:
          // 1. **Fast Pass for Operations**: For example,
          // `allreduce_coalesced`. In this case, the backend has control, so
          // the initial group API `oneccl_group_start` is called.
          // 2. **User-Specified Groups**: The user specifies a series of
          // operations as a group in the frontend by calling the coalesce
          // manager. To avoid incorrect judgments of the p2p state, the
          // `xcclActiveGroupCounter_` is introduced to track group calls made
          // in the frontend. In this scenario, the `groupStart` wrap API is
          // used.
          xccl::oneccl_group_start();
        },
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {
          xccl::oneccl_group_end();
        },
        opType,
        asyncOp,
        profilingTitle,
        /*nanCheck =*/false);
  }

  template <typename Fn>
  c10::intrusive_ptr<Work> pointToPoint(
      at::Tensor& tensor,
      Fn fn,
      int peer,
      OpType opType,
      const char* profilingTitle) {
    return pointToPoint(
        tensor,
        fn,
        peer,
        opType,
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work) {},
        [](at::xpu::XPUStream&) {},
        profilingTitle);
  }

  template <typename Fn, typename PreProcess, typename PostProcess>
  c10::intrusive_ptr<Work> pointToPoint(
      at::Tensor& tensor,
      Fn fn,
      int peer,
      OpType opType,
      PreProcess pre,
      PostProcess post,
      const char* profilingTitle);

  c10::intrusive_ptr<Work> allreduce_impl(
      at::Tensor& tensor,
      const char* profilingTitle = "xccl:all_reduce",
      const AllreduceOptions& opts = AllreduceOptions());

  c10::intrusive_ptr<Work> allreduce(
      std::vector<at::Tensor>& tensors,
      const AllreduceOptions& opts = AllreduceOptions()) override;

  c10::intrusive_ptr<Work> allreduce_coalesced(
      std::vector<at::Tensor>& tensors,
      const AllreduceCoalescedOptions& opts =
          AllreduceCoalescedOptions()) override;

  c10::intrusive_ptr<Work> reduce(
      std::vector<at::Tensor>& tensors,
      const ReduceOptions& opts = ReduceOptions()) override;

  c10::intrusive_ptr<Work> _reduce_oop(
      at::Tensor& outputTensors,
      at::Tensor& inputTensors,
      const ReduceOptions& opts = ReduceOptions());

  c10::intrusive_ptr<Work> broadcast(
      std::vector<at::Tensor>& tensors,
      const BroadcastOptions& opts = BroadcastOptions()) override;

  c10::intrusive_ptr<Work> _broadcast_oop(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      const BroadcastOptions& opts);

  c10::intrusive_ptr<Work> allgather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  c10::intrusive_ptr<Work> all_gather_single(
      at::Tensor& outputbuffer,
      at::Tensor& inputbuffer,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  c10::intrusive_ptr<Work> all_gather_single_coalesced(
      std::vector<at::Tensor>& outputs,
      std::vector<at::Tensor>& inputs,
      const AllgatherOptions& opts = AllgatherOptions()) override;

  c10::intrusive_ptr<Work> reduce_scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override;

  c10::intrusive_ptr<Work> reduce_scatter_single(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override;

  c10::intrusive_ptr<Work> reduce_scatter_single_coalesced(
      std::vector<at::Tensor>& outputs,
      std::vector<at::Tensor>& inputs,
      const ReduceScatterOptions& opts = ReduceScatterOptions()) override;

  c10::intrusive_ptr<Work> barrier(
      const BarrierOptions& opts = BarrierOptions()) override;

  c10::intrusive_ptr<Work> all_to_all_single(
      at::Tensor& outputTensor,
      at::Tensor& inputTensor,
      std::vector<int64_t>& outputSplitSizes,
      std::vector<int64_t>& inputSplitSizes,
      const AllToAllOptions& opts = AllToAllOptions()) override;

  c10::intrusive_ptr<Work> alltoall(
      std::vector<at::Tensor>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const AllToAllOptions& opts = AllToAllOptions()) override;

  c10::intrusive_ptr<Work> send(
      std::vector<at::Tensor>& tensors,
      int dstRank,
      int tag) override;

  c10::intrusive_ptr<Work> recv(
      std::vector<at::Tensor>& tensors,
      int srcRank,
      int tag) override;

  void groupStart();

  void groupEnd();

  c10::intrusive_ptr<Work> gather(
      std::vector<std::vector<at::Tensor>>& outputTensors,
      std::vector<at::Tensor>& inputTensors,
      const GatherOptions& opts = GatherOptions()) override;

  c10::intrusive_ptr<Work> scatter(
      std::vector<at::Tensor>& outputTensors,
      std::vector<std::vector<at::Tensor>>& inputTensors,
      const ScatterOptions& opts = ScatterOptions()) override;

  void setSequenceNumberForGroup() override;

  uint64_t getSequenceNumberForGroup() override;

  void enableCollectivesTiming() override;

  // XCCL has no watchdog or hook thread, so a completed work's hook runs late,
  // on the thread that next enqueues work on this PG or calls
  // waitForPendingWorks() or shutdown(), possibly while that caller holds its
  // own locks and concurrently with hooks run by other threads. DDP issues its
  // backward all-reduces under the reducer lock, so a hook must not call into
  // DDP, e.g. _get_ddp_logging_data(). Each call runs the hooks it collects in
  // enqueue order. Works enqueued during XPU graph capture, and their replays,
  // get no hook. Hooks must not issue work on this PG or wait for its pending
  // works. A hook that throws is logged and does not affect the PG. Hooks not
  // yet run are dropped if the PG is destroyed without destroy_process_group().
  // WorkInfo::timeFinished is when the work was collected, not when it
  // finished on the device; use activeDuration for the device-side duration.
  void registerOnCompletionHook(
      std::function<void(std::shared_ptr<WorkInfo>)>&& hook) override;

  // Blocks until the last work enqueued on each stream this PG has used
  // completes, then retires the finished flight recorder entries, unless a
  // dump is reading; the next sweep retires them then. Runs the hooks of all
  // completed works and waits for hooks other threads are running. Callers
  // must stop submitting work to this PG first. Works enqueued during XPU
  // graph capture, and their replays, are not waited for.
  void waitForPendingWorks() override;

  // Runs the remaining hooks, as destroy_process_group() drains only the
  // group it is given and just shuts down the others.
  void shutdown() override;

  std::string createLogPrefix() const;

  const std::string& logPrefix() const;

  c10::DeviceIndex guessDeviceId() const;

  const std::vector<uint64_t>& groupRanks() const;
  const int& globalRank() const;
  void setEnqueuedPgStatus(c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL> work);
  void attachRecordFunctionEndCallback(
      c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work);
  bool dumpDebuggingInfo(bool includeStackTrace = true);

 protected:
  // Both counters advance inside collective() / pointToPoint(), after the
  // record is taken, so a record has to predict the id its own op will use.
  // The flag is the isP2P half of the pair RECORD_PARAM_COMMS_DATA expects.
  std::tuple<int64_t, bool> predictNextCollectiveSeqId() const;
  std::tuple<int64_t, bool> predictNextP2PSeqId() const;

  void enqueuePendingWork(
      const c10::intrusive_ptr<WorkXCCL>& work,
      const at::xpu::XPUStream& stream);

  void runCompletionHooks(const std::vector<std::shared_ptr<WorkInfo>>& infos);

  std::unordered_map<std::string, at::xpu::XPUStream> xcclStreamsMap_;
  std::unordered_map<std::string, at::xpu::XPUEvent> xcclEventsMap_;
  std::unordered_map<std::string, std::shared_ptr<onecclComm_t>>
      devXCCLCommMap_;
  c10::intrusive_ptr<Store> store_;
  uint64_t xcclCommCounter_{0};
  uint64_t xcclCommSplitCounter_{0};
  std::mutex mutex_;
  std::atomic<bool> xpuEventCacheEnabled_;
  std::set<int> usedDeviceIdxs_;
  int coalescing_state_ = 0;
  at::Device coalescedDevice_ = at::Device("xpu");
  std::shared_ptr<onecclComm_t> coalescedComm_ = nullptr;
  bool coalescedAsync_;
  TensorShelf coalescedTensors_;
  bool blockingWait_ = false;
  std::atomic<bool> enableTiming_;
  static thread_local uint64_t xcclActiveGroupCounter_;
  uint64_t seqCollective_{0};
  uint64_t seqP2P_{0};
  uint64_t op_id_{0};
  size_t local_id_;
  std::string logPrefix_;
  const c10::intrusive_ptr<Options> options_;
  std::shared_ptr<ProcessGroupStatus> pgStatus_ =
      std::make_shared<ProcessGroupStatus>();
  std::shared_ptr<PendingWorks> pendingWorks_;
  std::unique_ptr<HeartbeatMonitorXCCL> heartbeatMonitor_;
  int traceBufferSize_;
  bool enableNanCheck_;

  friend class HeartbeatMonitorXCCL;
};

TORCH_API void reset_xccl_trace();

// Dumps the comm traces and additional information about the ProcessGroup.
TORCH_API std::string dump_xccl_trace(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive);

TORCH_API std::string dump_xccl_trace_json(
    bool includeCollectives,
    bool onlyActive);

TORCH_API std::string getXcclVersion();
} // namespace c10d

namespace {

// Since the current profiler trace support for XCCL is unclear, wrap
// `RECORD_PARAM_COMMS_DATA` and output parameters as debug logs.
// export TORCH_CPP_LOG_LEVEL=INFO
#define RECORD_PARAM_COMMS_DATA_WITH_LOG(                                 \
    seq,                                                                  \
    pg_name_tuple,                                                        \
    inputTensors,                                                         \
    outputTensors,                                                        \
    rank,                                                                 \
    collective_name,                                                      \
    inNelems,                                                             \
    outNelems,                                                            \
    dType,                                                                \
    inSplitSizes,                                                         \
    outSplitSizes,                                                        \
    globalRankStart,                                                      \
    globalRankStride,                                                     \
    worldSize,                                                            \
    async_op,                                                             \
    reduce_op)                                                            \
  LOG(INFO) << std::boolalpha << "collective_name: " << collective_name   \
            << ", inNelems: " << inNelems << ", outNelems: " << outNelems \
            << ", dType: " << dType << ", root/src rank: " << rank        \
            << ", worldSize: " << worldSize << ", async_op: " << async_op \
            << ", reduction op: " << reduce_op;                           \
  RECORD_PARAM_COMMS_DATA(                                                \
      seq,                                                                \
      pg_name_tuple,                                                      \
      inputTensors,                                                       \
      outputTensors,                                                      \
      rank,                                                               \
      collective_name,                                                    \
      inNelems,                                                           \
      outNelems,                                                          \
      dType,                                                              \
      inSplitSizes,                                                       \
      outSplitSizes,                                                      \
      globalRankStart,                                                    \
      globalRankStride,                                                   \
      worldSize);
} // namespace
#endif // USE_C10D_XCCL
