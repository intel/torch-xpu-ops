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

#ifdef USE_C10D_XCCL

#include <torch/csrc/distributed/c10d/FlightRecorderDetail.hpp>
#include <torch/csrc/distributed/c10d/ParamCommsUtils.hpp>
#include <xccl/NanCheck_XPU.hpp>
#include <xccl/ProcessGroupXCCL.hpp>

#include <cstdlib>
#include <thread>

namespace c10d {

using FlightRecorderXCCL = FlightRecorder<at::xpu::XPUEvent>;

namespace {

bool checkSameSize(const std::vector<at::Tensor>& input_tensors) {
  for (const auto& input_tensor : input_tensors) {
    if (!input_tensors[0].is_same_size(input_tensor)) {
      return false;
    }
  }
  return true;
}

// shutdown() nulls destroyed handles; fail loudly instead of passing a null
// comm to oneCCL. Returns a copy so the handle oneCCL gets is the one that was
// checked. Best effort only: a collective racing shutdown() on another thread
// can still read the handle just before it is nulled.
onecclComm_t checkedXCCLComm(const std::shared_ptr<onecclComm_t>& comm) {
  onecclComm_t handle = comm ? *comm : nullptr;
  if (handle == nullptr) {
    C10_THROW_ERROR(
        DistBackendError,
        "ProcessGroupXCCL has been shut down or aborted; its communicators are "
        "no longer usable");
  }
  return handle;
}

// Comms still alive at process exit. ~ProcessGroupXCCL() does not run during
// interpreter exit, so the leak is reported from an atexit handler. It is
// registered when the first comm is created, i.e. after oneCCL has set up its
// own exit-time teardown (libccl.so.1 is dlopen()ed and initialized at first
// use), so it runs before that teardown dlclose()s libfabric and crashes.
std::atomic<int> liveXCCLComms{0};
std::atomic<bool> reportLeakAtExit{false}; // one rank per node
std::atomic<bool> leakReportRegistered{false};
void reportXCCLLeakAtExit() {
  if (liveXCCLComms.load() > 0 && reportLeakAtExit.load() &&
      getCvarBool(TORCH_XCCL_DESTROY_COMMS, true)) {
    LOG(WARNING) << "[XCCL] " << liveXCCLComms.load()
                 << " oneCCL communicator(s) are still alive at process exit "
                 << "(destroy_process_group() was not called, or teardown "
                 << "could not wait for them). This can crash at exit with "
                 << "the libfabric cxi provider.";
  }
}

// Bounded waits for teardown: a peer that is gone would otherwise hang
// destroy_process_group() forever, and without onecclCommAbort there is no
// abort() to recover with. Both return false on timeout or error.
bool waitStreamUntil(
    const at::xpu::XPUStream& stream,
    std::chrono::steady_clock::time_point deadline) {
  try {
    at::xpu::XPUEvent event;
    event.record(stream);
    while (!event.query()) {
      if (std::chrono::steady_clock::now() >= deadline) {
        return false;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return true;
  } catch (const std::exception& e) {
    LOG(ERROR) << "[XCCL] waiting on a stream failed: " << e.what();
    return false;
  }
}

// syncStreamsOnDevice() blocks, so it runs on a helper thread. On timeout the
// comm is leaked and the thread is abandoned inside the SYCL wait: it keeps
// running into process exit, so a timeout here moves the exit-time hazard
// rather than removing it. Best effort: the wait is device-wide only where
// SYCL >= 2026.1 provides ext_oneapi_device_wait; otherwise it covers the
// stream pools, not queues created outside them.
bool syncDeviceUntil(
    c10::DeviceIndex device,
    std::chrono::steady_clock::time_point deadline) {
  auto done = std::make_shared<std::promise<bool>>();
  auto fut = done->get_future();
  std::thread([device, done] {
    try {
      c10::xpu::syncStreamsOnDevice(device);
      done->set_value(true);
    } catch (...) {
      done->set_value(false);
    }
  }).detach();
  return fut.wait_until(deadline) == std::future_status::ready && fut.get();
}

struct OnecclGroupGuard {
  OnecclGroupGuard() {
    xccl::oneccl_group_start();
  }

  ~OnecclGroupGuard() noexcept {
    // Ensure the group is always closed, even if a prior call threw.
    // Suppress any exception here so that none can escape this noexcept
    // destructor and trigger std::terminate during stack unwinding.
    try {
      xccl::oneccl_group_end();
    } catch (...) {
    }
  }

  OnecclGroupGuard(const OnecclGroupGuard&) = delete;
  OnecclGroupGuard& operator=(const OnecclGroupGuard&) = delete;
  OnecclGroupGuard(OnecclGroupGuard&&) = delete;
  OnecclGroupGuard& operator=(OnecclGroupGuard&&) = delete;
};

void checkSingleTensor(
    const at::Tensor& tensor,
    const bool p2p = false // whether operation is a P2P operation
) {
  if (!tensor.is_xpu() || tensor.is_sparse()) {
    C10_THROW_ERROR(ValueError, "Tensors must be XPU and dense");
  }

  // Check memory format
  if (!tensor.is_contiguous(tensor.suggest_memory_format())) {
    // P2P is a bit relaxed, supporting transfer of a transposed tensor
    if (p2p) {
      // But must be dense still
      if (!tensor.is_non_overlapping_and_dense()) {
        C10_THROW_ERROR(
            ValueError, "Tensors for P2P must be non-overlapping and dense");
      }
      TORCH_WARN_ONCE(
          "Detected non-contiguous tensor in P2P operations. It is user "
          "responsibility to guarantee that source and destination tensors have "
          "the same contiguity format.");
    } else {
      C10_THROW_ERROR(ValueError, "Tensors must be contiguous");
    }
  }
}

ReduceOp applyPreMulSumIfNeeded(
    const at::Tensor& input,
    const ReduceOp& reduceOp) {
  // Although premul_sum is supported in oneCCL, it is only for scale-up,
  // not scale-out, and there is no foolproof way to detect scale-out scenario,
  // so we always apply premul sum here to be safe.
  bool applyScaleoutPreMulSum = reduceOp == ReduceOp::PREMUL_SUM;
  auto newOp = applyScaleoutPreMulSum ? ReduceOp(ReduceOp::SUM) : reduceOp;
  if (applyScaleoutPreMulSum) {
    const auto* preMulSupplement =
        reinterpret_cast<NCCLPreMulSumSupplement*>(reduceOp.supplement_.get());
    if (preMulSupplement->tensor_factor.defined()) {
      input.mul_(preMulSupplement->tensor_factor);
    } else {
      input.mul_(preMulSupplement->double_factor);
    }
  }
  return newOp;
}

int64_t checkTensorOnSameDevice(const std::vector<at::Tensor>& tensors) {
  TORCH_CHECK_WITH(
      ValueError, !tensors.empty(), "Tensor list must be nonempty");

  const auto& first = tensors.front();

  int64_t total_numel = 0;
  for (const auto& t : tensors) {
    if (!t.is_xpu() || t.is_sparse()) {
      C10_THROW_ERROR(ValueError, "Tensors must be XPU and dense");
    }
    if (t.scalar_type() != first.scalar_type()) {
      C10_THROW_ERROR(TypeError, "Tensors must have identical type");
    }
    TORCH_CHECK_WITH(
        ValueError,
        t.get_device() == tensors[0].get_device(),
        "Expected list of tensors on the same device");
    total_numel += t.numel();
  }

  return total_numel;
}

bool complexViewAsRealAllowed(const ReduceOp& reduceOp) {
  return reduceOp == ReduceOp::SUM || reduceOp == ReduceOp::AVG ||
      reduceOp == ReduceOp::UNUSED;
}

void syncStream(
    at::Device& device,
    at::xpu::XPUEvent& xcclEvent,
    at::xpu::XPUStream& xcclStream) {
  xcclEvent.record(at::xpu::getCurrentXPUStream(device.index()));
  xcclEvent.block(xcclStream);
}

inline void errorIfCapturingNonCapturableXCCL(c10::xpu::CaptureStatus status) {
  // oneCCL graph capture support requires version >= 2022.0.0
  static const bool is_capturable = []() -> bool {
    const std::string& ver = getXcclVersion();
    int major = 0, minor = 0, patch = 0;
    if (std::sscanf(ver.c_str(), "%d.%d.%d", &major, &minor, &patch) >= 2) {
      return major > 2022 ||
          (major == 2022 && (minor > 0 || (minor == 0 && patch >= 0)));
    }
    return false;
  }();
  if (!is_capturable) {
    TORCH_CHECK_WITH(
        NotImplementedError,
        status == c10::xpu::CaptureStatus::Executing,
        "Capturing XCCL collectives is only allowed with oneCCL >= 2022.0.0");
  }
}

} // namespace

std::string dump_xccl_trace(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive) {
  auto xcclDumpMap = std::unordered_map<
      std::string,
      std::unordered_map<std::string, std::string>>();
  return FlightRecorderXCCL::get()->dump(
      xcclDumpMap, includeCollectives, includeStackTraces, onlyActive);
}

std::string dump_xccl_trace_json(bool includeCollectives, bool onlyActive) {
  auto xcclDumpMap = std::unordered_map<
      std::string,
      std::unordered_map<std::string, std::string>>();
  return FlightRecorderXCCL::get()->dump_json(
      xcclDumpMap, includeCollectives, onlyActive);
}

void reset_xccl_trace() {
  FlightRecorderXCCL::get()->reset_all();
}

constexpr int64_t kSynchronizeBusyWaitMillis = 10;
thread_local uint64_t ProcessGroupXCCL::xcclActiveGroupCounter_ = 0;

void TensorShelf::stash(std::vector<at::Tensor>& tensors) {
  std::lock_guard<std::mutex> lock(mutex_);
  tVector_.insert(tVector_.end(), tensors.begin(), tensors.end());
}

void TensorShelf::stash(TensorShelf& other) {
  std::vector<at::Tensor>& otherVec = other.get();
  this->stash(otherVec);
}

void TensorShelf::unstash() {
  this->clear();
}

bool TensorShelf::empty() {
  std::lock_guard<std::mutex> lock(mutex_);
  return tVector_.empty();
}

void TensorShelf::clear() {
  std::lock_guard<std::mutex> lock(mutex_);
  tVector_.clear();
}

std::vector<at::Tensor>& TensorShelf::get() {
  return tVector_;
}

ProcessGroupXCCL::WorkXCCL::WorkXCCL(
    std::string pgUID,
    std::string pgDesc,
    at::Device& device,
    int rank,
    OpType opType,
    uint64_t seq,
    bool isP2P,
    const char* profilingTitle,
    const std::optional<std::vector<at::Tensor>>& inputs,
    bool enableTiming,
    bool xpuEventCacheEnabled)
    : Work(rank, opType, profilingTitle, inputs),
      pgUID_(pgUID),
      pgDesc_(pgDesc),
      device_(device),
      workStartTime_(std::chrono::steady_clock::now()),
      seq_(seq),
      isP2P_(isP2P),
      timingEnabled_(enableTiming) {
  if (xpuEventCacheEnabled) {
    xcclStartEvent_ = enableTiming
        ? XPUEventCache::get(device.index())->create(enableTiming)
        : nullptr;
    xcclEndEvent_ = XPUEventCache::get(device.index())->create(enableTiming);
  } else {
    xcclStartEvent_ = enableTiming
        ? std::make_shared<at::xpu::XPUEvent>(enableTiming)
        : nullptr;
    xcclEndEvent_ = std::make_shared<at::xpu::XPUEvent>(enableTiming);
  }
  stashed_for_allocator_safety_ = std::make_shared<TensorShelf>();
}

ProcessGroupXCCL::WorkXCCL::WorkXCCL(const WorkXCCL& w)
    : Work(w.rank_, w.opType_),
      pgUID_(w.pgUID_),
      pgDesc_(w.pgDesc_),
      device_(w.device_),
      xcclStartEvent_(w.xcclStartEvent_),
      xcclEndEvent_(w.xcclEndEvent_),
      blockingWait_(w.blockingWait_),
      workStartTime_(w.workStartTime_),
      seq_(w.seq_),
      isP2P_(w.isP2P_),
      stashed_for_allocator_safety_(w.stashed_for_allocator_safety_),
      timingEnabled_(w.timingEnabled_) {}

ProcessGroupXCCL::WorkXCCL::~WorkXCCL() = default;

bool ProcessGroupXCCL::WorkXCCL::isCompleted() {
  if (xcclEndEvent_ && xcclEndEvent_->query()) {
    return true;
  }
  return false;
}

void ProcessGroupXCCL::WorkXCCL::synchronize() {
  synchronizeStream();
  if (c10d::allow_inflight_collective_as_graph_input()) {
    c10d::unregister_work(
        c10::intrusive_ptr<
            ProcessGroupXCCL::WorkXCCL>::unsafe_reclaim_from_nonowning(this));
  }
}

void ProcessGroupXCCL::WorkXCCL::synchronizeStream() {
  auto currentStream = at::xpu::getCurrentXPUStream(device_.index());
  xcclEndEvent_->block(currentStream);
  stashed_for_allocator_safety_->unstash();
}

bool ProcessGroupXCCL::WorkXCCL::wait(std::chrono::milliseconds timeout) {
  RECORD_PARAM_COMMS(
      std::make_tuple(static_cast<int64_t>(this->seq_), this->isP2P_), // seq
      std::make_tuple(pgUID_, pgDesc_), // PG name tuple
      rank_, // rank
      "wait", // collective name
      0, // inNelems
      0, // outNelems
      at::kByte, // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      -1,
      -1,
      static_cast<int>(1)); // number of device?

  synchronize();

  if (blockingWait_ || timeout != kNoTimeout) {
    while (!isCompleted()) {
      auto currentTimepoint = std::chrono::steady_clock::now();
      auto timeElapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
          currentTimepoint - workStartTime_);
      if (timeout != kNoTimeout && timeElapsed >= timeout) {
        std::string exceptionMsg = c10::str(
            "Work timed out after ", timeElapsed.count(), " milliseconds.");
        LOG(ERROR) << exceptionMsg;
        // todo: abort comm and exit
        C10_THROW_ERROR(DistBackendError, exceptionMsg);
      }
      std::this_thread::sleep_for(
          std::chrono::milliseconds(kSynchronizeBusyWaitMillis));
    }
  } else if (isBarrierOp_ && !isCompleted()) {
    auto currentStream = at::xpu::getCurrentXPUStream(device_.index());
    currentStream.synchronize();
  }

  return true;
}

ProcessGroupXCCL::Options::Options(bool is_high_priority_stream)
    : Backend::Options(XCCL_BACKEND_NAME),
      is_high_priority_stream(is_high_priority_stream) {}

static std::atomic<size_t> process_group_id = 0;

constexpr const char* MULTI_DEVICE_ERROR_MSG =
    "Expecting one tensor only but got multiple";

std::string ProcessGroupXCCL::createLogPrefix() const {
  if (!pg_desc_.empty() && pg_desc_ != "undefined") {
    return c10::str(
        "[PG ID ",
        local_id_,
        " PG GUID ",
        pg_uid_,
        "(",
        pg_desc_,
        ") Rank ",
        rank_,
        "] ");
  }
  return c10::str(
      "[PG ID ", local_id_, " PG GUID ", pg_uid_, " Rank ", rank_, "] ");
}

const std::string& ProcessGroupXCCL::logPrefix() const {
  return logPrefix_;
}

const int& ProcessGroupXCCL::globalRank() const {
  static int globalRank = rank_;
  return globalRank;
}

ProcessGroupXCCL::ProcessGroupXCCL(
    c10::intrusive_ptr<Store> store,
    int rank,
    int size,
    c10::intrusive_ptr<Options> options)
    : Backend(rank, size),
      store_(std::move(store)),
      xcclCommCounter_(0),
      local_id_(process_group_id++),
      options_(std::move(options)) {
  this->setGroupUid(options_->group_name);
  logPrefix_ = createLogPrefix();
  blockingWait_ = getCvarBool(TORCH_XCCL_BLOCKING_WAIT, false);
  xpuEventCacheEnabled_.store(getCvarBool(TORCH_XCCL_XPU_EVENT_CACHE, true));
  traceBufferSize_ = getCvarInt({"TORCH_FR_BUFFER_SIZE"}, 0);
  FlightRecorderXCCL::get()->enabled_ = traceBufferSize_ > 0;
  enableTiming_.store(getCvarBool(TORCH_XCCL_ENABLE_TIMING, false));

  // In PGNCCL, the pg ranks are recorded on comm setup in each op, but we just
  // do it here.
  const auto XcclVersion = getXcclVersion();
  FlightRecorderXCCL::get()->record_pg_ranks(
      std::make_tuple(pg_uid_, pg_desc_), groupRanks());
  FlightRecorderXCCL::get()->record_accelerator_version(XcclVersion);
  enableNanCheck_ = getCvarBool(TORCH_XCCL_NAN_CHECK, false);
  init();
  const std::string OFF = "OFF";
  std::string torch_distributed_debug =
      getCvarString({"TORCH_DISTRIBUTED_DEBUG"}, OFF.c_str());
  LOG(INFO) << logPrefix() << "ProcessGroupXCCL initialization options: "
            << "size: " << size << ", global rank: " << globalRank()
            << ", USE_HIGH_PRIORITY_STREAM: "
            << options_->is_high_priority_stream
            << ", PG Name: " << options_->group_name;

  LOG(INFO) << logPrefix() << "ProcessGroupXCCL environments: "
            << "XCCL version: " << XcclVersion
            << ", TORCH_XCCL_ENABLE_TIMING: " << enableTiming_.load()
            << ", TORCH_XCCL_BLOCKING_WAIT: " << blockingWait_
            << ", TORCH_DISTRIBUTED_DEBUG: " << torch_distributed_debug
            << ", TORCH_FR_BUFFER_SIZE: " << traceBufferSize_
            << ", TORCH_XCCL_NAN_CHECK: " << enableNanCheck_
            << ", TORCH_XCCL_XPU_EVENT_CACHE: " << xpuEventCacheEnabled_;

  getGlobalRankStartAndStride(
      options_->global_ranks_in_group,
      this->globalRankStart_,
      this->globalRankStride_);

  // Heartbeat monitor thread dumps debug info on write to pipe
  heartbeatMonitor_ = std::make_unique<HeartbeatMonitorXCCL>(this);
  heartbeatMonitor_->start();
}

ProcessGroupXCCL::~ProcessGroupXCCL() {
  // Once per process and from one rank per node, as ProcessGroupNCCL does.
  // C10_LOG_FIRST_N only rate-limits with glog, so guard explicitly.
  static std::atomic<bool> warned{false};
  const auto ndev = at::xpu::device_count();
  if (!terminated_ && !devXCCLCommMap_.empty() &&
      getCvarBool(TORCH_XCCL_DESTROY_COMMS, true) &&
      (ndev <= 0 || globalRank() % ndev == 0) && !warned.exchange(true)) {
    LOG(WARNING)
        << logPrefix() << "ProcessGroupXCCL destroyed with live oneCCL "
        << "communicators; they are leaked until process exit, which can "
        << "crash with the libfabric cxi provider. destroy_process_group() "
        << "releases them.";
  }
  heartbeatMonitor_->stop();
  // Wait for all threads to finish before returning
  heartbeatMonitor_->join();
}

void ProcessGroupXCCL::abort() {
  // oneCCL has no comm abort (onecclCommAbort is not implemented), so the comms
  // cannot be torn down without waiting for outstanding operations. Like
  // ProcessGroupNCCL, later use of the PG fails; the comms themselves leak.
  // LOG rather than TORCH_WARN: _abort_process_group() has no try around this
  // call, and a warnings-as-errors filter would mask the failure being handled.
  static std::atomic<bool> warned{false};
  if (!warned.exchange(true)) {
    LOG(WARNING) << logPrefix()
                 << "ProcessGroupXCCL cannot abort its oneCCL communicators; "
                 << "they stay alive until process exit, which can crash with "
                 << "the libfabric cxi provider. Use destroy_process_group() "
                 << "to release them.";
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    terminated_ = true;
  }
  // Upstream drops the PG after abort(); nothing is left to watch.
  heartbeatMonitor_->stop();
}

void ProcessGroupXCCL::shutdown() {
  if (!getCvarBool(TORCH_XCCL_DESTROY_COMMS, true)) {
    LOG(INFO) << logPrefix()
              << "TORCH_XCCL_DESTROY_COMMS=0: leaving the oneCCL communicators "
              << "alive.";
    heartbeatMonitor_->stop();
    return;
  }
  // Failures are logged, never thrown: destroy_process_group() loops over all
  // PGs without a try/except, so a throw here would leave the remaining PGs'
  // comms alive. The nccl2 shutdown() likewise logs a failing finalize().
  try {
    shutdownImpl();
  } catch (const std::exception& e) {
    LOG(ERROR) << logPrefix()
               << "ProcessGroupXCCL::shutdown failed: " << e.what();
  } catch (...) {
    LOG(ERROR) << logPrefix() << "ProcessGroupXCCL::shutdown failed";
  }
}

void ProcessGroupXCCL::shutdownImpl() {
  // Waiting for outstanding operations blocks forever if a peer is gone, and
  // without onecclCommAbort there is no abort() to recover with.
  struct CommToDestroy {
    std::string key;
    std::shared_ptr<onecclComm_t> comm;
    at::xpu::XPUStream stream; // the comm's own stream
    std::vector<at::xpu::XPUStream> userStreams; // "<key>_<stream id>" entries
    bool drained = true;
  };
  std::vector<CommToDestroy> comms;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (terminated_) {
      return;
    }
    // Set before releasing mutex_ so getXCCLComm() and initXCCLComm() fail
    // fast instead of waiting for the teardown below. The comm map entries are
    // kept: removing them would let a later collective silently create a new
    // comm that no peer joins. The stream and event maps are kept too: a
    // collective already past getXCCLComm() reads them without mutex_ (a
    // pre-existing, unsynchronized access), and erasing entries would turn
    // that read into a use-after-erase.
    terminated_ = true;
    for (auto& [key, comm] : devXCCLCommMap_) {
      // initXCCLComm() stores each comm's own stream under the same key;
      // collective() stores the user streams of blocking ops as "<key>_<id>".
      CommToDestroy c{key, comm, xcclStreamsMap_.at(key)};
      const std::string prefix = key + "_";
      for (auto& [streamKey, stream] : xcclStreamsMap_) {
        if (streamKey.compare(0, prefix.size(), prefix) == 0) {
          c.userStreams.push_back(stream);
        }
      }
      comms.push_back(std::move(c));
    }
  }
  LOG(INFO) << logPrefix()
            << "Starting to destroy process group, flushing operations.";

  // Ops queued in an open coalescing block sit in the open oneCCL group, and
  // oneCCL rejects finalize inside a group. As initXCCLComm() does, close every
  // open level so they are submitted on the still-live comms, and reopen them
  // afterwards so the caller's endCoalescing() calls stay balanced. The
  // counter is per thread and shared by all PGs: this sees only blocks opened
  // on the calling thread, and also submits other PGs' queued ops early.
  const auto groupDepth = xcclActiveGroupCounter_;
  bool flushFailed = false;
  for (const auto i : c10::irange(groupDepth)) {
    (void)i;
    onecclResult_t res = onecclGroupEnd();
    if (res != onecclSuccess) {
      flushFailed = true;
      LOG(ERROR) << logPrefix()
                 << "onecclGroupEnd failed while flushing coalesced ops with "
                 << "code " << static_cast<int>(res);
    }
  }
  if (flushFailed) {
    // Queued ops may have been dropped; destroying the comms would hide that.
    for (auto& c : comms) {
      c.drained = false;
    }
  }

  // Wait, with a deadline, on every stream the comm's ops ran on. A comm used
  // during graph capture may be replayed on any stream, so wait for its whole
  // device (once per device); oneCCL's finalize is a no-op for such comms.
  const auto deadline = std::chrono::steady_clock::now() + options_->timeout;
  std::unordered_map<c10::DeviceIndex, bool> deviceDrained;
  for (auto& c : comms) {
    if (!c.drained) {
      continue;
    }
    auto streams = c.userStreams;
    streams.push_back(c.stream);
    for (auto& stream : streams) {
      if (!waitStreamUntil(stream, deadline)) {
        c.drained = false;
        LOG(ERROR) << logPrefix() << "Timed out or failed waiting for the "
                   << "operations of comm key " << c.key;
        break;
      }
    }
    if (c.drained && usedDuringCapture_.load()) {
      const auto device = c.stream.device_index();
      auto it = deviceDrained.find(device);
      if (it == deviceDrained.end()) {
        it = deviceDrained.emplace(device, syncDeviceUntil(device, deadline))
                 .first;
      }
      if (!it->second) {
        c.drained = false;
        LOG(ERROR) << logPrefix() << "Timed out or failed waiting for the "
                   << "device of graph-captured comm key " << c.key;
      }
    }
  }

  // Not under the deadline: ccl_comm::finalize() (oneCCL ccde48f4f,
  // deps/libccl/src/comm/comm.cpp) waits only on the events of this comm's
  // ops on the streams drained above, and on a barrier of its own serializing
  // queue whose work those events already depend on, so it has nothing left to
  // wait for; it does no cross-rank communication. The same holds for
  // onecclCommDestroy below. Running them on a helper thread would not bound
  // them either (oneCCL keeps per-thread device state, and an abandoned thread
  // inside oneCCL is the exit-time hazard this teardown exists to remove).
  // Finalize is rejected inside a group, so unlike NCCL there is no
  // onecclGroupStart/End.
  for (auto& c : comms) {
    if (c.drained && c.comm && *c.comm) {
      c10::DeviceGuard gpuGuard(c.stream.device());
      onecclResult_t res = onecclCommFinalize(*c.comm);
      // Every shipped oneCCL plugin implements finalize. One without it
      // (onecclNotImplemented) gives no way to wait, so its comm is leaked
      // below like any other failure rather than destroyed undrained.
      if (res != onecclSuccess) {
        c.drained = false;
        LOG(ERROR) << logPrefix() << "onecclCommFinalize failed for comm key "
                   << c.key << " with code " << static_cast<int>(res);
      }
    }
  }
  // Stopped only now, so a dump can still be triggered during the waits above.
  heartbeatMonitor_->stop();
  // Destroying the comm also closes oneCCL's libfabric domains. Leaking them
  // until exit crashes with the cxi provider: oneCCL dlclose()s libfabric
  // while its memhooks are still installed.
  for (auto& c : comms) {
    if (!c.drained) {
      // Destroying a comm whose operations may still be running is worse than
      // leaking it.
      LOG(ERROR) << logPrefix() << "Leaking comm key " << c.key
                 << ": its outstanding operations could not be waited for";
      continue;
    }
    if (c.comm && *c.comm) {
      c10::DeviceGuard gpuGuard(c.stream.device());
      onecclResult_t res = onecclCommDestroy(*c.comm);
      if (res != onecclSuccess) {
        LOG(ERROR) << logPrefix() << "onecclCommDestroy failed for comm key "
                   << c.key << " with code " << static_cast<int>(res);
      } else {
        --liveXCCLComms;
      }
      *c.comm = nullptr;
    }
  }

  for (const auto i : c10::irange(groupDepth)) {
    (void)i;
    onecclResult_t res = onecclGroupStart();
    if (res != onecclSuccess) {
      LOG(ERROR) << logPrefix()
                 << "onecclGroupStart failed while reopening coalescing "
                 << "groups with code " << static_cast<int>(res);
    }
  }
  LOG(INFO) << logPrefix() << "Destroy complete.";
}

bool ProcessGroupXCCL::dumpDebuggingInfo(bool includeStackTrace /*=true*/) {
  STATIC_SCOPED_WAIT_COUNTER(pytorch.ProcessGroupXCCL__dumpDebuggingInfo);
  LOG(ERROR)
      << logPrefix()
      << "ProcessGroupXCCL preparing to dump debug info. Include stack trace: "
      << includeStackTrace;
  if (traceBufferSize_ > 0) {
    // TODO: dump_xccl_trace
    auto xcclTrace = dump_xccl_trace(true, includeStackTrace, false);
    DebugInfoWriter& writer = DebugInfoWriter::getWriter(globalRank());
    LOG(INFO) << logPrefix() << "ProcessGroupXCCL dumping xccl trace to "
              << writer.getWriterTarget();
    writer.write(xcclTrace);
    LOG(INFO) << logPrefix() << "Flight Recorder trace successfully dumped.";
    return true;
  }
  return false;
}

const std::vector<uint64_t>& ProcessGroupXCCL::groupRanks() const {
  if (options_->global_ranks_in_group.empty() && local_id_ == 0) {
    static std::vector<uint64_t> globalRanks(size_);
    std::iota(globalRanks.begin(), globalRanks.end(), 0);
    return globalRanks;
  }
  return options_->global_ranks_in_group;
}

bool ProcessGroupXCCL::isInitialized() {
  std::lock_guard<std::mutex> lock(mutex_);
  // Unlike PGNCCL, all comms are initialized (or we fail)
  return !devXCCLCommMap_.empty();
}

void ProcessGroupXCCL::setEnqueuedPgStatus(
    c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL> work) {
  pgStatus_->lastEnqueuedSeq = static_cast<int64_t>(work->getSequencenumber());
  pgStatus_->lastEnqueuedWorkName = opTypeToString(work->opType_);
  pgStatus_->lastEnqueuedNumelIn = work->numelIn_;
  pgStatus_->lastEnqueuedNumelOut = work->numelOut_;
}

void ProcessGroupXCCL::attachRetireAndStatusCallback(
    c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work,
    std::shared_ptr<ProcessGroupStatus> pgStatus) {
  auto id = work->trace_id_;
  auto reset_epoch = work->trace_reset_epoch_;
  int64_t seq = static_cast<int64_t>(work->getSequencenumber());
  std::string workName = opTypeToString(work->opType_);
  size_t numelIn = work->numelIn_;
  size_t numelOut = work->numelOut_;
  work->future_->addCallback(
      [id, reset_epoch, pgStatus, seq, workName, numelIn, numelOut](
          at::ivalue::Future&) {
        FlightRecorderXCCL::get()->retire_id(
            id, reset_epoch, /*compute_duration*/ true);
        pgStatus->lastCompletedSeq = seq;
        pgStatus->lastCompletedWorkName = workName;
        pgStatus->lastCompletedNumelIn = numelIn;
        pgStatus->lastCompletedNumelOut = numelOut;
      },
      /*use_future*/ false);
}

void ProcessGroupXCCL::attachRecordFunctionEndCallback(
    c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work) {
  if (!work->recordFunctionEndCallback_) {
    return;
  }
  work->future_->addCallback(
      [work](at::ivalue::Future&) { work->recordFunctionEndCallback_(); },
      /*use_future*/ false);
}

void ProcessGroupXCCL::setSequenceNumberForGroup() {}

uint64_t ProcessGroupXCCL::getSequenceNumberForGroup() {
  return seqCollective_;
}

void ProcessGroupXCCL::enableCollectivesTiming() {
  enableTiming_.store(true);
}

void ProcessGroupXCCL::setEnableNanCheck(bool enableNanCheck) {
  enableNanCheck_ = enableNanCheck;
}

c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL> ProcessGroupXCCL::initWork(
    at::Device& device,
    int rank,
    OpType opType,
    bool isP2P,
    const char* profilingTitle,
    const std::vector<at::Tensor>& inputs,
    const std::vector<at::Tensor>& outputs,
    bool record) {
  auto r = c10::make_intrusive<ProcessGroupXCCL::WorkXCCL>(
      pg_uid_,
      pg_desc_,
      device,
      rank,
      opType,
      isP2P ? seqP2P_ : seqCollective_,
      isP2P,
      profilingTitle,
      profilingTitle != nullptr ? std::optional<std::vector<at::Tensor>>(inputs)
                                : std::nullopt,
      enableTiming_.load(),
      xpuEventCacheEnabled_.load());

  if (record) {
    auto traceId = FlightRecorderXCCL::get()->recordWithResetEnabled(
        local_id_,
        std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
        seqCollective_,
        seqP2P_,
        op_id_,
        profilingTitle ? profilingTitle : "",
        inputs,
        outputs,
        r->xcclStartEvent_.get(),
        r->xcclEndEvent_.get(),
        options_->timeout,
        pgStatus_,
        isP2P);

    r->trace_id_ = traceId.id;
    r->trace_reset_epoch_ = traceId.reset_epoch;
  }
  return r;
}

float ProcessGroupXCCL::WorkXCCL::getDuration() const {
  TORCH_CHECK(timingEnabled_, "getDuration only works if timing was enabled");
  TORCH_CHECK(
      xcclStartEvent_,
      "getDuration only works if xcclStartEvents_ is populated, true if timing enabled");
  TORCH_CHECK(
      xcclEndEvent_,
      "getDuration only works if xcclEndEvents_ is populated, which should always be true");
  return xcclStartEvent_->elapsed_time(*xcclEndEvent_);
}

std::shared_ptr<onecclComm_t> ProcessGroupXCCL::getXCCLComm(
    const std::string& deviceKey) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (terminated_) {
    C10_THROW_ERROR(
        DistBackendError,
        "ProcessGroupXCCL has been shut down or aborted; its communicators are "
        "no longer usable");
  }
  auto it = devXCCLCommMap_.find(deviceKey);
  if (it != devXCCLCommMap_.end()) {
    // Reuse the cached communicator if there is one.
    return it->second;
  }
  return nullptr;
}

std::shared_ptr<onecclComm_t> ProcessGroupXCCL::initXCCLComm(
    const std::string& deviceKey,
    at::Device& device,
    OpType opType,
    int p2pRank,
    bool isSendRecvSelf) {
  if (deviceKey.empty()) {
    C10_THROW_ERROR(
        DistBackendError,
        "Not able to create/get the XCCL Communicator since "
        "the devices are empty ");
  }
  {
    // Checked before the store rendezvous below, which no peer would join.
    std::lock_guard<std::mutex> lock(mutex_);
    if (terminated_) {
      C10_THROW_ERROR(
          DistBackendError,
          "ProcessGroupXCCL has been shut down or aborted; cannot create a new "
          "communicator");
    }
  }

  usedDeviceIdxs_.insert(device.index());

  std::shared_ptr<onecclComm_t> XCCLComm;

  bool batchP2P = xcclActiveGroupCounter_ > 0;
  bool singleP2POp = isP2POp(opType, batchP2P);

  c10::OptionalDeviceGuard gpuGuard(device);

  for (const auto i : c10::irange(xcclActiveGroupCounter_)) {
    (void)i;
    xccl::oneccl_group_end();
  }

  int numRanks, rank;
  if (!singleP2POp) {
    numRanks = getSize();
    rank = getRank();
  } else if (isSendRecvSelf) {
    numRanks = 1;
    rank = 0;
  } else {
    numRanks = 2;
    rank = p2pRank;
  }

  bool force_high = getCvarBool(TORCH_XCCL_HIGH_PRIORITY, false);
  c10::Stream stream = at::xpu::getStreamFromPool(
      options_->is_high_priority_stream || force_high);

  onecclUniqueId xcclID;
  if (rank_ == 0 || (singleP2POp && p2pRank == 0)) {
    onecclGetUniqueId(&xcclID);
  }
  broadcastUniqueXCCLID(
      &xcclID,
      singleP2POp,
      deviceKey,
      p2pRank,
      xcclCommCounter_,
      rank_,
      store_.get());
  onecclComm_t comm = nullptr;
  TORCH_CHECK(
      onecclSetDevice(device.index()) == onecclSuccess,
      "xccl: onecclSetDevice(",
      (int)device.index(),
      ") failed");
  auto initR = onecclCommInitRank(&comm, numRanks, xcclID, rank);
  TORCH_CHECK(
      initR == onecclSuccess,
      "xccl: onecclCommInitRank failed with code ",
      (int)initR);
  XCCLComm = std::make_shared<onecclComm_t>(comm);

  RECORD_PARAM_COMMS(
      0, // seq
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      rank, // rank
      "init", // collective name
      0, // inNelems
      0, // outNelems
      at::kByte, // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      size_); // worldSize

  // The XPU stream is stored in a map alongside the communicator so that its
  // lifetime extends until the communicator is destroyed. Otherwise the stream
  // used for issuing collectives could be destroyed before pending work
  // completes.
  bool inserted = false;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    // Teardown may have run during the rendezvous above; it would never
    // destroy a comm inserted after its snapshot of the map.
    if (!terminated_) {
      devXCCLCommMap_.emplace(deviceKey, XCCLComm);
      xcclStreamsMap_.emplace(deviceKey, at::xpu::XPUStream(stream));
      xcclEventsMap_.emplace(deviceKey, at::xpu::XPUEvent());
      inserted = true;
      ++liveXCCLComms;
      const auto ndev = at::xpu::device_count();
      if (ndev <= 0 || globalRank() % ndev == 0) {
        reportLeakAtExit = true;
      }
      if (!leakReportRegistered.exchange(true)) {
        std::atexit(reportXCCLLeakAtExit);
      }
    }
  }
  if (!inserted) {
    onecclResult_t res = onecclCommDestroy(comm);
    if (res != onecclSuccess) {
      LOG(ERROR) << logPrefix() << "onecclCommDestroy failed for comm key "
                 << deviceKey << " with code " << static_cast<int>(res);
    }
  }

  for (const auto i : c10::irange(xcclActiveGroupCounter_)) {
    (void)i;
    xccl::oneccl_group_start();
  }

  if (!inserted) {
    C10_THROW_ERROR(
        DistBackendError,
        "ProcessGroupXCCL was shut down while creating a communicator");
  }
  LOG(INFO) << logPrefix()
            << "Created XCCL communicator with Key: " << deviceKey;

  return XCCLComm;
}

void ProcessGroupXCCL::eagerConnectSingleDevice(at::Device device) {
  const auto key = std::to_string(device.index());
  LOG(INFO) << logPrefix() << "Eagerly connecting xccl backend with device "
            << device;
  initXCCLComm(key, device, OpType::ALLREDUCE);
}

// Nothing to do: split() below builds the child communicator from a
// members-only Store rendezvous, not from `onecclCommSplit`, so there is no
// collective on the parent for a non-member rank to join. The method exists
// because c10d calls it on non-members of a new_group() whenever the parent
// backend reports supportsSplitting().
void ProcessGroupXCCL::performNocolorSplit(at::Device device) {}

c10::intrusive_ptr<Backend> ProcessGroupXCCL::split(
    const c10::intrusive_ptr<Store>& store,
    const std::vector<int>& ranks,
    const c10::intrusive_ptr<Backend::Options>& opts) {
  auto it = std::find(ranks.begin(), ranks.end(), rank_);
  if (it == ranks.end()) {
    return nullptr;
  }
  auto groupRank = static_cast<int>(std::distance(ranks.begin(), it));

  auto xcclOpts = c10::dynamic_intrusive_pointer_cast<Options>(opts);
  TORCH_CHECK(xcclOpts != nullptr, "opts not a ProcessGroupXCCL::Options.");

  // groupRanks() is empty for a default group that is not the first XCCL
  // process group built in this process; its group ranks are the global ones.
  const auto& parentRanks = groupRanks();
  std::vector<uint64_t> globalRanksInGroup;
  globalRanksInGroup.reserve(ranks.size());
  for (auto rank : ranks) {
    globalRanksInGroup.emplace_back(
        parentRanks.empty() ? static_cast<uint64_t>(rank) : parentRanks[rank]);
  }
  xcclOpts->global_ranks_in_group = std::move(globalRanksInGroup);

  // `ranks` is ordered: position in it is the rank in the child group, which
  // `onecclCommSplit` cannot express -- it ignores its `key` argument and
  // orders the child by parent rank, so any other order would leave c10d and
  // oneCCL disagreeing about who is who. The child is therefore built like
  // new_group() does, by rendezvous on the Store the caller prefixed for it.
  // The communicator itself is created lazily on the child's first operation.
  auto pg = c10::make_intrusive<ProcessGroupXCCL>(
      store, groupRank, static_cast<int>(ranks.size()), xcclOpts);
  pg->setGroupDesc(xcclOpts->group_desc);
  ++xcclCommSplitCounter_;
  return c10::static_intrusive_pointer_cast<Backend>(pg);
}

uint64_t ProcessGroupXCCL::getCommSplitCounter() const {
  return xcclCommSplitCounter_;
}

void ProcessGroupXCCL::groupStart() {
  xccl::oneccl_group_start();
  ++xcclActiveGroupCounter_;
}

void ProcessGroupXCCL::groupEnd() {
  xccl::oneccl_group_end();
  --xcclActiveGroupCounter_;
}

static constexpr int CoalActive = 0x01, CoalColl = 0x02, CoalP2P = 0x04;

std::tuple<int64_t, bool> ProcessGroupXCCL::predictNextCollectiveSeqId() const {
  return std::make_tuple(static_cast<int64_t>(seqCollective_ + 1), false);
}

std::tuple<int64_t, bool> ProcessGroupXCCL::predictNextP2PSeqId() const {
  return std::make_tuple(
      static_cast<int64_t>(seqP2P_ + (coalescing_state_ & CoalP2P ? 0 : 1)),
      true);
}
void ProcessGroupXCCL::startCoalescing() {
  coalescedDevice_.set_index(-1);
  coalescedComm_ = nullptr;
  coalescedTensors_.clear();
  coalescing_state_ |= CoalActive;
  groupStart();
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::endCoalescing(OpType optype) {
  if (coalescedComm_ == nullptr) {
    // There is no actual work being coalesced, return here
    groupEnd();
    coalescing_state_ = 0;
    return nullptr;
  }
  TORCH_CHECK(
      coalescedDevice_.index() >= 0,
      "Somthing went wrong. Did you call end_coalescing before start_coalescing?");

  auto comm = coalescedComm_;
  auto device = coalescedDevice_;

  const auto key = std::to_string(device.index());
  auto stream = xcclStreamsMap_.at(key);
  auto opProfilerTitle = optype != OpType::COALESCED
      ? "xccl:" + opTypeToString(optype) + "_coalesced"
      : "xccl:coalesced";

  c10::xpu::CaptureStatus capture_status =
      c10::xpu::currentStreamCaptureStatusMayInitCtx();
  if (capture_status == c10::xpu::CaptureStatus::Recording) {
    usedDuringCapture_ = true;
  }

  auto work = initWork(
      device,
      rank_,
      optype,
      coalescing_state_ & CoalP2P,
      opProfilerTitle.c_str(),
      {},
      {},
      coalescing_state_);

  work->blockingWait_ = blockingWait_;

  work->stashed_for_allocator_safety_->stash(coalescedTensors_);

  if (work->timingEnabled_) {
    work->xcclStartEvent_->record(stream);
  }

  groupEnd();

  work->xcclEndEvent_->record(stream);

  {
    std::vector<c10::Stream> streams = {stream.unwrap()};
    c10::MultiStreamGuard streamGuard(streams);
    std::vector<at::Device> devices{device};
    work->future_ = c10::make_intrusive<at::ivalue::Future>(
        c10::ListType::create(c10::TensorType::get()), devices);
    // Add a callback that runs profiling end callbacks.
    attachRecordFunctionEndCallback(work);
    work->future_->markCompleted(at::IValue(std::vector<at::Tensor>{}));
  }

  // Skip PG status update during graph capture
  if (capture_status == c10::xpu::CaptureStatus::Executing) {
    attachRetireAndStatusCallback(work, pgStatus_);
    setEnqueuedPgStatus(work);
  }

  coalescing_state_ = 0;
  coalescedComm_ = nullptr;
  coalescedTensors_.clear();

  return coalescedAsync_ ? work : nullptr;
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::endCoalescing() {
  // Default OpType to COALESCED if not specified
  return endCoalescing(OpType::COALESCED);
}

template <typename Fn, typename PreProcess, typename PostProcess>
c10::intrusive_ptr<Work> ProcessGroupXCCL::collective(
    std::vector<at::Tensor>& inputs,
    std::vector<at::Tensor>& outputs,
    Fn fn,
    PreProcess pre,
    PostProcess post,
    OpType opType,
    bool asyncOp,
    const char* profilingTitle,
    bool nanCheck) {
  nanCheck &= enableNanCheck_;
  auto device = inputs[0].device();
  c10::OptionalDeviceGuard gpuGuard(device);

  c10::xpu::CaptureStatus capture_status =
      c10::xpu::currentStreamCaptureStatusMayInitCtx();
  if (capture_status == c10::xpu::CaptureStatus::Recording) {
    usedDuringCapture_ = true;
  }
  errorIfCapturingNonCapturableXCCL(capture_status);

  const auto key = std::to_string(device.index());
  std::shared_ptr<onecclComm_t> comm = getXCCLComm(key);
  if (comm == nullptr) {
    comm = initXCCLComm(key, device, opType);
  }

  if (!coalescing_state_) {
    seqCollective_++;
  }
  op_id_++;

  if (coalescing_state_ & CoalActive) {
    if ((coalescing_state_ & CoalColl) == 0) {
      seqCollective_++;
    }
    coalescing_state_ |= CoalColl;
    if (coalescedDevice_.index() < 0) {
      coalescedDevice_ = device;
    } else {
      TORCH_CHECK(
          coalescedDevice_.index() == device.index(), MULTI_DEVICE_ERROR_MSG);
    }
    if (coalescedComm_ == nullptr) {
      coalescedComm_ = comm;
    } else {
      TORCH_CHECK(coalescedComm_ == comm, MULTI_DEVICE_ERROR_MSG);
    }
    coalescedAsync_ = asyncOp;
  }

  auto stream = asyncOp ? xcclStreamsMap_.at(key)
                        : at::xpu::getCurrentXPUStream(device.index());
  if (asyncOp) {
    syncStream(device, xcclEventsMap_[key], stream);
  } else {
    auto StreamKey = key + "_" +
        std::to_string(at::xpu::getCurrentXPUStream(device.index()).id());
    auto it = xcclStreamsMap_.find(StreamKey);
    if (it == xcclStreamsMap_.end()) {
      LOG(INFO) << "Current stream id changed, register new xpu stream";
      std::lock_guard<std::mutex> lock(mutex_);
      // A stream registered after shutdown() took its snapshot would never be
      // waited on, and the comm would be destroyed under this op.
      if (terminated_) {
        C10_THROW_ERROR(
            DistBackendError,
            "ProcessGroupXCCL has been shut down or aborted; its communicators "
            "are no longer usable");
      }
      xcclStreamsMap_.emplace(StreamKey, at::xpu::XPUStream(stream));
    }
  }

  bool enqueue = !coalescing_state_ &&
      capture_status == c10::xpu::CaptureStatus::Executing;

  c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL> work;
  work = initWork(
      device, rank_, opType, false, profilingTitle, inputs, outputs, enqueue);
  if (coalescing_state_) {
    FlightRecorderXCCL::get()->record(
        local_id_,
        std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
        seqCollective_,
        seqP2P_,
        op_id_,
        profilingTitle ? profilingTitle : "",
        inputs,
        outputs,
        nullptr,
        nullptr,
        options_->timeout,
        pgStatus_,
        false);
  }

  work->outputs_ = std::make_shared<std::vector<at::Tensor>>(outputs);

  if (asyncOp) {
    if (coalescing_state_) {
      coalescedTensors_.stash(inputs);
      coalescedTensors_.stash(outputs);
    } else {
      work->stashed_for_allocator_safety_->stash(inputs);
      work->stashed_for_allocator_safety_->stash(outputs);
    }
  }

  if (nanCheck) {
    for (const auto& input : inputs) {
      checkForNan(input, stream);
    }
  }

  pre(stream, work);

  if (work->timingEnabled_ && !coalescing_state_) {
    work->xcclStartEvent_->record(stream);
  }

  for (const auto i : c10::irange(inputs.size())) {
    onecclComm_t handle = checkedXCCLComm(comm);
    fn(inputs[i], outputs[i], handle, stream);
  }

  post(stream, work);

  if (!coalescing_state_) {
    work->xcclEndEvent_->record(stream);
  }

  {
    std::vector<c10::Stream> streams = {stream.unwrap()};
    c10::MultiStreamGuard streamGuard(streams);
    std::vector<at::Device> devices{device};
    work->future_ = c10::make_intrusive<at::ivalue::Future>(
        c10::ListType::create(c10::TensorType::get()), devices);
    // Add a callback that runs profiling end callbacks.
    attachRecordFunctionEndCallback(work);
    work->future_->markCompleted(at::IValue(*work->outputs_));
  }
  work->blockingWait_ = blockingWait_;

  work->numelIn_ = 0;
  work->numelOut_ = 0;
  for (const auto& input : inputs) {
    work->numelIn_ += input.numel();
  }
  for (const auto& output : outputs) {
    work->numelOut_ += output.numel();
  }

  /* Note [xpu graph capture and setEnqueuedPgStatus]

  Similar to NCCL's workEnqueue behavior, we should not update PG status
  during graph capture as event queries are disallowed during capture.
  See Note [cuda graph capture and workEnqueue] in ProcessGroupNCCL.cpp.
  */
  if (capture_status == c10::xpu::CaptureStatus::Executing) {
    setEnqueuedPgStatus(work);
    attachRetireAndStatusCallback(work, pgStatus_);
  }

  return asyncOp ? work : nullptr;
}

template <typename Fn, typename PreProcess, typename PostProcess>
c10::intrusive_ptr<Work> ProcessGroupXCCL::pointToPoint(
    at::Tensor& tensor,
    Fn fn,
    int peer,
    OpType opType,
    PreProcess pre,
    PostProcess post,
    const char* profilingTitle) {
  auto device = tensor.device();
  std::string key;
  int p2pRank = 0, p2pTargetRank = 0;
  bool isSendRecvSelf = false;

  c10::xpu::CaptureStatus capture_status =
      c10::xpu::currentStreamCaptureStatusMayInitCtx();
  if (capture_status == c10::xpu::CaptureStatus::Recording) {
    usedDuringCapture_ = true;
  }
  errorIfCapturingNonCapturableXCCL(capture_status);

  bool batchP2P = xcclActiveGroupCounter_ > 0;
  if (batchP2P) {
    key = std::to_string(device.index());
    p2pRank = rank_;
    p2pTargetRank = peer;
  } else {
    int lowRank = rank_ < peer ? rank_ : peer;
    int highRank = rank_ < peer ? peer : rank_;
    key = std::to_string(lowRank) + ":" + std::to_string(highRank);
    p2pRank = rank_ <= peer ? 0 : 1;
    isSendRecvSelf = rank_ == peer;
    p2pTargetRank = isSendRecvSelf ? 0 : 1 - p2pRank;
    if (!coalescing_state_) {
      seqP2P_++;
    }
  }

  op_id_++;
  std::shared_ptr<onecclComm_t> comm = getXCCLComm(key);
  if (comm == nullptr) {
    comm = initXCCLComm(key, device, opType, p2pRank, isSendRecvSelf);
  }

  if (coalescing_state_ & CoalActive) {
    if ((coalescing_state_ & CoalP2P) == 0) {
      seqP2P_++;
    }
    coalescing_state_ |= CoalP2P;
    if (coalescedDevice_.index() < 0) {
      coalescedDevice_ = device;
    } else {
      TORCH_CHECK(
          coalescedDevice_.index() == device.index(), MULTI_DEVICE_ERROR_MSG);
    }
    if (coalescedComm_ == nullptr) {
      coalescedComm_ = comm;
    } else {
      TORCH_CHECK(coalescedComm_ == comm, MULTI_DEVICE_ERROR_MSG);
    }
    coalescedAsync_ = true;
  }

  auto stream = xcclStreamsMap_.at(key);
  syncStream(device, xcclEventsMap_[key], stream);

  c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL> work;
  if (coalescing_state_) {
    FlightRecorderXCCL::get()->recordWithResetEnabled(
        local_id_,
        std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
        seqCollective_,
        seqP2P_,
        op_id_,
        profilingTitle,
        {tensor},
        {tensor},
        nullptr,
        nullptr,
        options_->timeout,
        pgStatus_,
        true);
  } else {
    work = initWork(device, rank_, opType, true, profilingTitle, {tensor}, {});
    work->outputs_ = std::make_shared<std::vector<at::Tensor>>();
    work->outputs_->push_back(tensor);

    auto traceId = FlightRecorderXCCL::get()->recordWithResetEnabled(
        local_id_,
        std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
        seqCollective_,
        seqP2P_,
        op_id_,
        profilingTitle,
        {tensor},
        {tensor},
        work->xcclStartEvent_.get(),
        work->xcclEndEvent_.get(),
        options_->timeout,
        pgStatus_,
        true);

    work->trace_id_ = traceId.id;
    work->trace_reset_epoch_ = traceId.reset_epoch;
  }

  if (enableNanCheck_ && opType == OpType::SEND) {
    checkForNan(tensor, stream);
  }
  if (!coalescing_state_) {
    if (work->timingEnabled_) {
      work->xcclStartEvent_->record(stream);
    }

    pre(stream, work);
  }
  c10::OptionalDeviceGuard gpuGuard(device);

  c10::xpu::XPUCachingAllocator::recordStream(
      tensor.storage().data_ptr(), stream);

  if (!batchP2P) {
    OnecclGroupGuard group_guard;
    onecclComm_t handle = checkedXCCLComm(comm);
    fn(tensor, handle, stream, p2pTargetRank);
  } else {
    onecclComm_t handle = checkedXCCLComm(comm);
    fn(tensor, handle, stream, p2pTargetRank);
  }

  if (!coalescing_state_) {
    post(stream);

    work->xcclEndEvent_->record(stream);
    work->blockingWait_ = blockingWait_;
    work->numelIn_ = work->numelOut_ = tensor.numel();
    {
      std::vector<c10::Stream> streams = {stream.unwrap()};
      c10::MultiStreamGuard streamGuard(streams);
      std::vector<at::Device> devices{device};
      work->future_ = c10::make_intrusive<at::ivalue::Future>(
          c10::ListType::create(c10::TensorType::get()), devices);
      // Add a callback that runs profiling end callbacks.
      attachRecordFunctionEndCallback(work);
      work->future_->markCompleted(at::IValue(*work->outputs_));
    }

    // Skip PG status update during graph capture
    if (capture_status == c10::xpu::CaptureStatus::Executing) {
      setEnqueuedPgStatus(work);
      attachRetireAndStatusCallback(work, pgStatus_);
    }
  }

  return work;
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::send(
    std::vector<at::Tensor>& tensors,
    int dstRank,
    int /* unused */) {
  TORCH_CHECK(tensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  // @lint-ignore CLANGTIDY
  auto tensor = tensors.back();
  checkSingleTensor(tensor, true);

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextP2PSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      tensors, // inputTensors
      tensors, // outputTensors
      dstRank, // dst rank
      "send", // collective name
      tensor.numel(), // inNelems
      tensor.numel(), // outNelems
      tensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      "N/A", // async_op
      "N/A"); // reductionOp

  auto ret = pointToPoint(
      tensor,
      [&](at::Tensor& input,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream,
          int dst) {
        xccl::onecclSend(input, comm, dst, stream);
        return;
      },
      dstRank,
      OpType::SEND,
      c10::str("xccl:send ", rank_, "->", dstRank).c_str());
  return ret;
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::recv(
    std::vector<at::Tensor>& tensors,
    int srcRank,
    int /* unused */) {
  TORCH_CHECK(tensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  // @lint-ignore CLANGTIDY
  auto tensor = tensors.back();
  checkSingleTensor(tensor, true);

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextP2PSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      tensors, // inputTensors
      tensors, // outputTensors
      srcRank, // src rank
      "recv", // collective name
      tensor.numel(), // inNelems
      tensor.numel(), // outNelems
      tensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      "N/A", // async_op
      "N/A"); // reductionOp

  auto ret = pointToPoint(
      tensor,
      [&](at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream,
          int src) {
        xccl::onecclRecv(output, comm, src, stream);
        return;
      },
      srcRank,
      OpType::RECV,
      c10::str("xccl:recv ", rank_, "<-", srcRank).c_str());
  return ret;
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::gather(
    std::vector<std::vector<at::Tensor>>& outputTensors,
    std::vector<at::Tensor>& inputTensors,
    const GatherOptions& opts) {
  static auto invalidArgument = [](const std::string& msg) {
    C10_THROW_ERROR(ValueError, "ProcessGroupXCCL::gather: " + msg);
  };

  assertRootRank(invalidArgument, opts.rootRank, size_);

  TORCH_CHECK(inputTensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  // @lint-ignore CLANGTIDY
  auto inputTensor = inputTensors.back();
  checkSingleTensor(inputTensor);
  std::vector<at::Tensor> outputs;

  if (getRank() == opts.rootRank) {
    if (outputTensors.size() != 1) {
      std::stringstream ss;
      ss << "requires a single-element output list containing a list with "
         << getSize() << " tensors.";
      invalidArgument(ss.str());
    } else if (outputTensors[0].size() != static_cast<size_t>(getSize())) {
      std::stringstream ss;
      ss << "Incorrect output list size " << outputTensors[0].size()
         << ". Output list size should be " << getSize()
         << ", same as size of the process group.";
      invalidArgument(ss.str());
    }

    const auto& options = inputTensor.options();
    const auto& sizes = inputTensor.sizes();
    assertTypeAndSizesMatch(invalidArgument, outputTensors[0], options, sizes);
    outputs = outputTensors[0];
  } else {
    // if not in the root rank, initialize outputs as empty list
    if (!outputTensors.empty()) {
      invalidArgument("requires empty output on non-root");
    }
    outputs = {};
    // append a empty tensor to the list, we don't use it but the
    // `collective` template function requires it to invoke its function
    outputs.emplace_back();
  }

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensors, // inputTensors
      outputTensors, // outputTensors
      opts.rootRank, // root rank
      "gather", // collective name
      inputTensor.numel(), // inNelems
      inputTensor.numel() * this->getSize(), // outNelems
      inputTensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSize
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  auto inputs = std::vector<at::Tensor>{inputTensor};
  return collective(
      inputs,
      outputs, // just to fit the collective interface
      [&](at::Tensor& /* unused */,
          at::Tensor& /* unused */,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        const auto root = opts.rootRank;
        xccl::onecclGather(inputTensor, outputs, comm, root, stream);
        return;
      },
      OpType::GATHER,
      opts.asyncOp,
      "xccl:gather");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::scatter(
    std::vector<at::Tensor>& outputTensors,
    std::vector<std::vector<at::Tensor>>& inputTensors,
    const ScatterOptions& opts) {
  static auto invalidArgument = [](const std::string& msg) {
    C10_THROW_ERROR(ValueError, "ProcessGroupXCCL::scatter: " + msg);
  };

  assertRootRank(invalidArgument, opts.rootRank, size_);

  TORCH_CHECK(outputTensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  auto outputTensor = outputTensors.back();

  std::vector<at::Tensor> inputs;

  if (getRank() == opts.rootRank) {
    if (inputTensors.size() != 1) {
      std::stringstream ss;
      ss << "requires a single-element input list containing a list with "
         << getSize() << " tensors.";
      invalidArgument(ss.str());
    } else if (inputTensors[0].size() != static_cast<size_t>(getSize())) {
      std::stringstream ss;
      ss << "Incorrect input list size " << inputTensors[0].size()
         << ". Input list size should be " << getSize()
         << ", same as size of the process group.";
      invalidArgument(ss.str());
    }

    const auto& options = outputTensor.options();
    const auto& sizes = outputTensor.sizes();
    assertTypeAndSizesMatch(invalidArgument, inputTensors[0], options, sizes);
    inputs = inputTensors[0];
  } else {
    // if not in the root rank, initialize inputTensors as empty place holder
    // with an empty list
    if (!inputTensors.empty()) {
      invalidArgument("requires empty input on non-root");
    }
    inputs = {};
    // append a empty tensor to the list, we don't use it but the
    // `collective` template function requires it to invoke its function
    inputs.emplace_back();
  }

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensors, // inputTensors
      outputTensors, // outputTensors
      opts.rootRank, // root rank
      "scatter", // collective name
      outputTensor.numel() * this->getSize(), // inNelems
      outputTensor.numel(), // outNelems
      outputTensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSize
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  const auto root = opts.rootRank;
  bool nanCheck = (rank_ == root);

  auto outputs = std::vector<at::Tensor>{outputTensor};
  return collective(
      outputs,
      inputs, // just to fit the collective interface
      [&](at::Tensor& /* unused */,
          at::Tensor& /* unused */,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        if (getRank() == root) {
          for (const auto& input : inputs) {
            c10::xpu::XPUCachingAllocator::recordStream(
                input.storage().data_ptr(), stream);
          }
        }
        xccl::onecclScatter(inputs, outputTensor, comm, root, stream);
      },
      OpType::SCATTER,
      opts.asyncOp,
      "xccl:scatter",
      nanCheck);
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::allreduce_impl(
    at::Tensor& tensor,
    const char* profilingTitle,
    const AllreduceOptions& opts) {
  return collective(
      tensor,
      tensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        auto actualReduceOp = applyPreMulSumIfNeeded(input, opts.reduceOp);
        xccl::onecclAllReduce(input, output, comm, actualReduceOp, stream);
        return;
      },
      OpType::ALLREDUCE,
      opts.asyncOp,
      profilingTitle);
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::allreduce(
    std::vector<at::Tensor>& tensors,
    const AllreduceOptions& opts) {
  TORCH_CHECK(tensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  auto tensor = tensors.back();
  if (tensor.is_complex()) {
    TORCH_CHECK(
        complexViewAsRealAllowed(opts.reduceOp),
        "all_reduce does not support",
        opts.reduceOp,
        "on complex tensors");
    tensor = at::view_as_real(tensor);
  }
  checkSingleTensor(tensor);

  // @lint-ignore CLANGTIDY
  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      tensors, // inputTensors
      tensors, // outputTensors
      rank_, // rank
      "allreduce", // collective name
      tensor.numel(), // inNelems
      tensor.numel(), // outNelems
      tensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      size_, // worldSize
      opts.asyncOp, // async_op
      reduceOpToString(opts.reduceOp)); // reductionOp

  return allreduce_impl(tensor, "xccl:all_reduce", opts);
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::allreduce_coalesced(
    std::vector<at::Tensor>& tensors,
    const AllreduceCoalescedOptions& opts) {
  auto total_numel = checkTensorOnSameDevice(tensors);

  // @lint-ignore CLANGTIDY
  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      tensors, // inputTensors
      tensors, // outputTensors
      rank_, // rank
      "allreduce_coalesced", // collective name
      total_numel, // inNelems
      total_numel, // outNelems
      tensors[0].scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      reduceOpToString(opts.reduceOp)); // reductionOp

  return collectiveCoalesced(
      tensors,
      tensors,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        auto actualReduceOp = applyPreMulSumIfNeeded(input, opts.reduceOp);
        xccl::onecclAllReduce(input, output, comm, actualReduceOp, stream);
        return;
      },
      OpType::COALESCED,
      opts.asyncOp,
      "xccl:allreduce_coalesced");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::broadcast(
    std::vector<at::Tensor>& tensors,
    const BroadcastOptions& opts) {
  static auto invalidArgument = [](const std::string& msg) {
    C10_THROW_ERROR(ValueError, "ProcessGroupXCCL::broadcast: " + msg);
  };
  assertRootRank(invalidArgument, opts.rootRank, size_);
  TORCH_CHECK(tensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  auto tensor = tensors.back();
  if (tensor.is_complex()) {
    tensor = at::view_as_real(tensor);
  }
  checkSingleTensor(tensor);

  // @lint-ignore CLANGTIDY
  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      tensors, // inputTensors
      tensors, // outputTensors
      opts.rootRank, // root rank
      "broadcast", // collective name
      tensor.numel(), // inNelems
      tensor.numel(), // outNelems
      tensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  const auto root = opts.rootRank + opts.rootTensor;
  bool nanCheck = (root == rank_);

  return collective(
      tensor,
      tensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        xccl::onecclBroadcast(input, output, comm, root, stream);
        return;
      },
      OpType::BROADCAST,
      opts.asyncOp,
      "xccl:broadcast",
      nanCheck);
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::_broadcast_oop(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    const BroadcastOptions& opts) {
  if (outputTensor.numel() != inputTensor.numel()) {
    C10_THROW_ERROR(
        ValueError,
        "Tensor input and output of _broadcast_oop must have the same number of elements ");
  }
  const auto root = opts.rootRank + opts.rootTensor;
  bool nanCheck = (root == rank_);
  return collective(
      inputTensor,
      outputTensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        xccl::onecclBroadcast(input, output, comm, root, stream);
        return;
      },
      OpType::BROADCAST,
      opts.asyncOp,
      "xccl:_broadcast_oop",
      nanCheck);
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::reduce(
    std::vector<at::Tensor>& tensors,
    const ReduceOptions& opts) {
  TORCH_CHECK(tensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  auto tensor = tensors.back();
  if (tensor.is_complex()) {
    TORCH_CHECK(
        complexViewAsRealAllowed(opts.reduceOp),
        "reduce does not support",
        opts.reduceOp,
        "on complex tensors");
    tensor = at::view_as_real(tensor);
  }
  checkSingleTensor(tensor);

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      tensors, // inputTensors
      tensors, // outputTensors
      opts.rootRank, // root rank
      "reduce", // collective name
      tensor.numel(), // inNelems
      tensor.numel(), // outNelems
      tensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      reduceOpToString(opts.reduceOp)); // reductionOp

  return collective(
      tensor,
      tensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        const int root = opts.rootRank + opts.rootTensor;
        xccl::onecclReduce(input, output, comm, opts.reduceOp, root, stream);
        return;
      },
      OpType::REDUCE,
      opts.asyncOp,
      "xccl:reduce");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::_reduce_oop(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    const ReduceOptions& opts) {
  TORCH_CHECK_WITH(
      ValueError,
      outputTensor.numel() == inputTensor.numel(),
      "Tensor input and output of _reduce_oop must have the same number of elements");
  return collective(
      inputTensor,
      outputTensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        const int root = opts.rootRank + opts.rootTensor;
        xccl::onecclReduce(input, output, comm, opts.reduceOp, root, stream);
        return;
      },
      OpType::REDUCE,
      opts.asyncOp,
      "xccl:_reduce_oop");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::allgather(
    std::vector<std::vector<at::Tensor>>& outputTensors,
    std::vector<at::Tensor>& inputTensors,
    const AllgatherOptions& opts) {
  TORCH_CHECK(inputTensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  // @lint-ignore CLANGTIDY
  auto inputTensor = inputTensors.back();
  checkSingleTensor(inputTensor);
  // @lint-ignore CLANGTIDY
  std::vector<at::Tensor>& outputTensors_ = outputTensors.back();

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensors, // inputTensors
      outputTensors, // outputTensors
      rank_, // rank
      "all_gather", // collective name
      inputTensor.numel(), // inNelems
      inputTensor.numel() * // outNelems
          this->getSize(),
      inputTensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSize
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  bool same_size = checkSameSize(outputTensors_);
  if (same_size) {
    // Flatten a vector of tensors into a single, stacked tensor.
    at::Tensor outputFlattened = newLikeFlat(outputTensors_);

    return collective(
        inputTensor,
        outputFlattened,
        [&](at::Tensor& input,
            at::Tensor& output,
            onecclComm_t& comm,
            at::xpu::XPUStream& stream) {
          xccl::onecclAllGather(input, output, comm, stream);
          return;
        },
        [](at::xpu::XPUStream&,
           c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work) {},
        [&](at::xpu::XPUStream& Stream,
            c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work) {
          if (opts.asyncOp) {
            work->stashed_for_allocator_safety_->stash(outputTensors_);
          }
          // Copy the flattened output tensors to the outputs.
          c10::StreamGuard guard(Stream);
          for (const auto j : c10::irange(outputTensors_.size())) {
            outputTensors_[j].copy_(outputFlattened[j], true);
          }
        },
        OpType::ALLGATHER,
        opts.asyncOp,
        "xccl:all_gather");
  } else {
    const auto num_reduces = outputTensors_.size();
    startCoalescing();
    for (const int i : c10::irange(num_reduces)) {
      auto& output = outputTensors_[i];
      auto& input = (i == rank_) ? inputTensor : output;
      auto broadcastOpts = BroadcastOptions{
          static_cast<int64_t>(i), static_cast<int64_t>(0), opts.timeout};
      _broadcast_oop(output, input, broadcastOpts);
    }
    auto work = endCoalescing(OpType::ALLGATHER);
    return work;
  }
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::all_gather_single(
    at::Tensor& output_tensor,
    at::Tensor& input_tensor,
    const AllgatherOptions& opts) {
  checkSingleTensor(input_tensor);
  checkSingleTensor(output_tensor);

  TORCH_CHECK_WITH(
      TypeError,
      input_tensor.dtype() == output_tensor.dtype(),
      "output tensor must have the same type as input tensor");
  TORCH_CHECK_WITH(
      ValueError,
      input_tensor.numel() * size_ == output_tensor.numel(),
      "output tensor size must be equal to world_size times input tensor size");

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      input_tensor, // inputTensors
      output_tensor, // outputTensors
      rank_, // rank
      "_allgather_base", // collective name
      input_tensor.numel(), // inNelems
      output_tensor.numel(), // outNelems
      output_tensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSize
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  return collective(
      input_tensor,
      output_tensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        xccl::onecclAllGather(input, output, comm, stream);
        return;
      },
      OpType::_ALLGATHER_BASE,
      opts.asyncOp,
      "xccl:_all_gather_base");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::all_gather_single_coalesced(
    std::vector<at::Tensor>& outputs,
    std::vector<at::Tensor>& inputs,
    const AllgatherOptions& opts) {
  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      std::make_tuple(
          static_cast<int64_t>(seqCollective_) + 1,
          false), // seq + 1 to match collective and assume only one collective
                  // in coalesed range
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputs, // inputTensors
      outputs, // outputTensors
      rank_, // rank
      "allgather_into_tensor_coalesced", // collective name
      getTensorsNumel(inputs), // inNelems
      getTensorsNumel(outputs), // outNelems
      inputs[0].scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  return collectiveCoalesced(
      inputs,
      outputs,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        xccl::onecclAllGather(input, output, comm, stream);
        return;
      },
      OpType::COALESCED,
      opts.asyncOp,
      "xccl:all_gather_into_tensor_coalesced");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::reduce_scatter(
    std::vector<at::Tensor>& outputTensors,
    std::vector<std::vector<at::Tensor>>& inputTensors,
    const ReduceScatterOptions& opts) {
  TORCH_CHECK(outputTensors.size() == 1, MULTI_DEVICE_ERROR_MSG);
  // @lint-ignore CLANGTIDY
  auto outputTensor = outputTensors.back();
  checkSingleTensor(outputTensor);
  // @lint-ignore CLANGTIDY
  auto inputTensors_ = inputTensors.back();

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensors, // inputTensors
      outputTensors, // outputTensors
      rank_, // rank
      "reduce_scatter", // collective name
      outputTensor.numel() * this->getSize(), // inNelems
      outputTensor.numel(), // outNelems
      outputTensor.scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      reduceOpToString(opts.reduceOp)); // reductionOp

  bool same_size = checkSameSize(inputTensors_);
  if (same_size) {
    // Flatten a vector of tensors into a single, stacked tensor.
    at::Tensor inputFlattened = newLikeFlat(inputTensors_);
    return collective(
        inputFlattened,
        outputTensor,
        [&](at::Tensor& input,
            at::Tensor& output,
            onecclComm_t& comm,
            at::xpu::XPUStream& stream) {
          auto actualReduceOp = applyPreMulSumIfNeeded(input, opts.reduceOp);
          xccl::onecclReduceScatter(
              input, output, comm, actualReduceOp, stream);
          return;
        },
        [&](at::xpu::XPUStream& Stream,
            c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work) {
          if (opts.asyncOp) {
            work->stashed_for_allocator_safety_->stash(inputTensors_);
          }
          // Copy the input tensors to the flattened inputs.
          c10::StreamGuard guard(Stream);
          for (const auto j : c10::irange(inputTensors_.size())) {
            inputFlattened[j].copy_(inputTensors_[j], true);
          }
        },
        [&](at::xpu::XPUStream&,
            c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>&) {},
        OpType::REDUCE_SCATTER,
        opts.asyncOp,
        "xccl:reduce_scatter");
  } else {
    const auto num_reduces = inputTensors_.size();
    startCoalescing();
    for (const int i : c10::irange(num_reduces)) {
      auto& input = inputTensors_[i];
      auto& output = (i == rank_) ? outputTensor : input;
      auto reduceOpts = ReduceOptions{
          opts.reduceOp,
          static_cast<int64_t>(i),
          static_cast<int64_t>(0),
          opts.timeout};
      _reduce_oop(output, input, reduceOpts);
    }
    auto work = endCoalescing(OpType::REDUCE_SCATTER);
    return work;
  }
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::reduce_scatter_single(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    const ReduceScatterOptions& opts) {
  TORCH_CHECK_WITH(
      TypeError,
      inputTensor.dtype() == outputTensor.dtype(),
      "input tensor must be the same type as the output tensor.");
  TORCH_CHECK_WITH(
      ValueError,
      inputTensor.numel() == outputTensor.numel() * size_,
      "input tensor must be the same size as output size times world size");

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensor, // inputTensor
      outputTensor, // outputTensor
      rank_, // rank
      "_reduce_scatter_base", // collective name
      inputTensor.numel(), // inNelems
      outputTensor.numel(), // outNelems
      outputTensor.scalar_type(), // dtype
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      reduceOpToString(opts.reduceOp)); // reductionOp

  return collective(
      inputTensor,
      outputTensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        auto actualReduceOp = applyPreMulSumIfNeeded(input, opts.reduceOp);
        xccl::onecclReduceScatter(input, output, comm, actualReduceOp, stream);
        return;
      },
      OpType::_REDUCE_SCATTER_BASE,
      opts.asyncOp,
      "xccl:_reduce_scatter_base");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::reduce_scatter_single_coalesced(
    std::vector<at::Tensor>& outputs,
    std::vector<at::Tensor>& inputs,
    const ReduceScatterOptions& opts) {
  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      std::make_tuple(
          static_cast<int64_t>(seqCollective_) + 1,
          false), // seq + 1 to match collective and assume only one collective
                  // in coalesced range
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputs, // inputTensors
      outputs, // outputTensors
      rank_, // rank
      "reduce_scatter_tensor_coalesced", // collective name
      getTensorsNumel(inputs), // inNelems
      getTensorsNumel(outputs), // outNelems
      inputs[0].scalar_type(), // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      reduceOpToString(opts.reduceOp)); // reductionOp

  return collectiveCoalesced(
      inputs,
      outputs,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        auto actualReduceOp = applyPreMulSumIfNeeded(input, opts.reduceOp);
        xccl::onecclReduceScatter(input, output, comm, actualReduceOp, stream);
        return;
      },
      OpType::COALESCED,
      opts.asyncOp,
      "xccl:reduce_scatter_tensor_coalesced");
}

c10::DeviceIndex ProcessGroupXCCL::guessDeviceId() const {
  if (getBoundDeviceId().has_value()) {
    return getBoundDeviceId().value().index();
  } else if (!usedDeviceIdxs_.empty()) {
    return *usedDeviceIdxs_.begin();
  }
  int devIdx = static_cast<int16_t>(globalRank() % at::xpu::device_count());
  LOG(WARNING)
      << logPrefix()
      << c10::str(
             " using GPU ",
             devIdx,
             " as device used by this process is currently unknown. ",
             "This can potentially cause a hang if this rank to GPU mapping is incorrect. ",
             "You can specify device_id in init_process_group() to force use of a particular device.");
  return static_cast<c10::DeviceIndex>(devIdx);
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::barrier(const BarrierOptions& opts) {
  RECORD_PARAM_COMMS(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      rank_, // rank
      "barrier", // collective name
      0, // inNelems
      0, // outNelems
      at::kByte, // dType
      std::vector<int64_t>(), // inSplitSizes
      std::vector<int64_t>(), // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize()); // worldSize
  // Device to use for barrier
  c10::DeviceIndex barDevIdx = -1;

  // See nccl barrier comments
  if (!opts.device_ids.empty()) {
    barDevIdx = static_cast<c10::DeviceIndex>(opts.device_ids[0]);
  } else {
    barDevIdx = guessDeviceId();
  }

  TORCH_CHECK_WITH(
      ValueError,
      barDevIdx >= 0,
      "Failed to infer a GPU device id to perform barrier. ");
  auto barDevice = at::Device(at::DeviceType::XPU, barDevIdx);

  at::Tensor barrierTensor =
      at::zeros({1}, at::TensorOptions().device(barDevice).dtype(at::kFloat));

  AllreduceOptions arOpts = AllreduceOptions();
  arOpts.asyncOp = opts.asyncOp;
  auto work = allreduce_impl(barrierTensor, "xccl:all_reduce_barrier", arOpts);

  if (opts.asyncOp) {
    auto xcclWork = dynamic_cast<ProcessGroupXCCL::WorkXCCL*>(work.get());
    TORCH_CHECK(xcclWork);
    xcclWork->isBarrierOp_ = true;
    return work;
  }

  auto currentStream = at::xpu::getCurrentXPUStream(barDevIdx);
  currentStream.synchronize();
  return nullptr;
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::all_to_all_single(
    at::Tensor& outputTensor,
    at::Tensor& inputTensor,
    std::vector<int64_t>& outputSplitSizes,
    std::vector<int64_t>& inputSplitSizes,
    const AllToAllOptions& opts) {
  checkSingleTensor(outputTensor);
  checkSingleTensor(inputTensor);
  // The record macro declares RAII objects that must outlive the launch below,
  // so it has to sit at function scope rather than inside a branch.
  const bool equalSplit = outputSplitSizes.empty() && inputSplitSizes.empty();
  // Named rather than inlined as a ternary: the macro does not parenthesise its
  // parameters, and `<<` binds tighter than `?:` inside its LOG(INFO) line.
  const char* const collName = equalSplit ? "all_to_all" : "all_to_allv";
  if (!equalSplit) {
    c10d::checkSplitSizes(inputSplitSizes, inputTensor, size_);
    c10d::checkSplitSizes(outputSplitSizes, outputTensor, size_);
  }
  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensor, // inputTensor
      outputTensor, // outputTensor
      rank_, // rank
      collName, // collective name
      inputTensor.numel(), // inNelems
      outputTensor.numel(), // outNelems
      inputTensor.scalar_type(), // dType
      inputSplitSizes, // inSplitSizes, empty exactly when equalSplit
      outputSplitSizes, // outSplitSizes, empty exactly when equalSplit
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp
  if (equalSplit) {
    TORCH_CHECK(
        outputTensor.numel() == inputTensor.numel() &&
            outputTensor.scalar_type() == inputTensor.scalar_type(),
        "xpu_alltoall_base: tensors are not equal in size or data type");
    TORCH_CHECK(
        outputTensor.size(0) % size_ == 0,
        "xpu_alltoall_base: tensor's dim 0 does not divide equally across group size");
  }
  return collective(
      inputTensor,
      outputTensor,
      [&](at::Tensor& input,
          at::Tensor& output,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        std::vector<size_t> send_lengths(size_);
        std::vector<size_t> recv_lengths(size_);
        std::vector<size_t> send_offsets(size_);
        std::vector<size_t> recv_offsets(size_);
        c10d::computeLengthsAndOffsets(
            inputSplitSizes, input, &send_lengths, &send_offsets);
        c10d::computeLengthsAndOffsets(
            outputSplitSizes, output, &recv_lengths, &recv_offsets);
        c10::xpu::XPUCachingAllocator::recordStream(
            output.storage().data_ptr(), stream);
        xccl::onecclAllToAll(
            input.data_ptr(),
            send_lengths.data(),
            send_offsets.data(),
            output.data_ptr(),
            recv_lengths.data(),
            recv_offsets.data(),
            input.element_size(),
            input.scalar_type(),
            comm,
            stream);

        return;
      },
      OpType::ALLTOALL_BASE,
      opts.asyncOp,
      "xccl:all_to_all");
}

c10::intrusive_ptr<Work> ProcessGroupXCCL::alltoall(
    std::vector<at::Tensor>& outputTensors,
    std::vector<at::Tensor>& inputTensors,
    const AllToAllOptions& opts) {
  auto device = outputTensors[0].device();
  int64_t input_total_numel = 0;
  int64_t output_total_numel = 0;
  std::vector<int64_t> inSplitSizes;
  std::vector<int64_t> outSplitSizes;

  for (const auto r : c10::irange(outputTensors.size())) {
    checkSingleTensor(outputTensors[r], true);
    checkSingleTensor(inputTensors[r], true);
    TORCH_CHECK(
        device == outputTensors[r].device() &&
            device == inputTensors[r].device(),
        "Tensors must be on the same device")
    input_total_numel += inputTensors[r].numel();
    output_total_numel += outputTensors[r].numel();
    inSplitSizes.push_back(inputTensors[r].numel());
    outSplitSizes.push_back(outputTensors[r].numel());
  }

  RECORD_PARAM_COMMS_DATA_WITH_LOG(
      predictNextCollectiveSeqId(),
      std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
      inputTensors, // inputTensors
      outputTensors, // outputTensors
      rank_, // rank
      "all_to_all", // collective name
      input_total_numel, // inNelems
      output_total_numel, // outNelems
      inputTensors.front().scalar_type(), // dType
      inSplitSizes, // inSplitSizes
      outSplitSizes, // outSplitSizes
      globalRankStart_, // globalRankStart_
      globalRankStride_, // globalRankStride_
      this->getSize(), // worldSize
      opts.asyncOp, // async_op
      "N/A"); // reductionOp

  return collective(
      inputTensors.front(),
      outputTensors.front(),
      [&](at::Tensor& /* unused */,
          at::Tensor& /* unused */,
          onecclComm_t& comm,
          at::xpu::XPUStream& stream) {
        xccl::oneccl_group_start();
        for (const int r :
             c10::irange(static_cast<int>(outputTensors.size()))) {
          at::Tensor& input = inputTensors[r];
          at::Tensor& output = outputTensors[r];
          if (input.numel() != 0) {
            xccl::onecclSend(input, comm, r, stream);
          }
          if (output.numel() != 0) {
            xccl::onecclRecv(output, comm, r, stream);
          }
        }
        xccl::oneccl_group_end();
        return;
      },
      OpType::ALLTOALL,
      opts.asyncOp,
      "xccl:all_to_all");
}

std::string getXcclVersion() {
  return getVersionString();
}

} // namespace c10d

#endif // USE_C10D_XCCL
