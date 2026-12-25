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

#include <deque>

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
    const ReduceOp& reduceOp,
    at::xpu::XPUStream& stream) {
  // Although premul_sum is supported in oneCCL, it is only for scale-up,
  // not scale-out, and there is no foolproof way to detect scale-out scenario,
  // so we always apply premul sum here to be safe.
  bool applyScaleoutPreMulSum = reduceOp == ReduceOp::PREMUL_SUM;
  auto newOp = applyScaleoutPreMulSum ? ReduceOp(ReduceOp::SUM) : reduceOp;
  if (applyScaleoutPreMulSum) {
    // Run the multiply on the collective (XCCL) stream so it is ordered
    // against any preceding pre-collective copy and the collective call
    // itself. Without this guard, the multiply runs on the caller's current
    // stream, which is not synchronized with the XCCL stream and races with
    // the surrounding copy/collective, silently dropping the factor.
    c10::StreamGuard guard(stream);
    const auto* preMulSupplement =
        reinterpret_cast<NCCLPreMulSumSupplement*>(reduceOp.supplement_.get());
    if (preMulSupplement->tensor_factor.defined()) {
      // The factor tensor may have been allocated/used on another stream;
      // record the XCCL stream with the caching allocator so its memory
      // isn't reused by the allocator while this multiply is still running.
      if (preMulSupplement->tensor_factor.is_xpu()) {
        c10::xpu::XPUCachingAllocator::recordStream(
            preMulSupplement->tensor_factor.storage().data_ptr(), stream);
      }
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

// Note [XCCL async collective recordStream]
// ProcessGroupXCCL has no watchdog thread and PendingWorks holds only
// XPUEvent objects, not the WorkXCCL or its stashed_for_allocator_safety_
// TensorShelf (see Note [XCCL flight recorder retirement]). If a caller runs an
// async collective on the internal XCCL stream and drops the returned Work
// handle without calling wait(), the WorkXCCL and its stashed tensors are
// destroyed immediately while the collective is still executing on the XCCL
// stream. Without XPUCachingAllocator::recordStream(), the caching allocator
// is unaware of the XCCL stream's use and may reuse those storage blocks for
// subsequent allocations on the caller's stream, causing data corruption.
//
// Performance & efficiency: Calling recordStream() on every async
// collective tensor adds allocator event-tracking overhead and can delay block
// reuse (increasing peak memory pressure) compared to TensorShelf-only
// lifetime tracking when callers properly call wait(). We intentionally keep
// this simple fix for now and will only consider a more sophisticated solution
// here if we encounter performance or memory issues before migrating to xccl2.
//
// Long-term solution (enqueueWork) & when to remove: The better long-term
// design is an enqueueWork-based pending queue + watchdog (mirroring
// ProcessGroupNCCL::workEnqueue()) that keeps in-flight tensor references alive
// until the end XPUEvent completes and releases them on the user thread.
// PyTorch's xccl2 backend already implements this via
// WorkXCCLQueue::enqueueWork() and its watchdog thread, so no further rework is
// needed here and this workaround can be removed once we migrate to xccl2.
void recordStreamOnTensor(
    const at::Tensor& tensor,
    const at::xpu::XPUStream& stream) {
  if (tensor.defined() && tensor.has_storage()) {
    c10::xpu::XPUCachingAllocator::recordStream(
        tensor.storage().data_ptr(), stream);
  }
}

void recordStreamOnTensors(
    const std::vector<at::Tensor>& tensors,
    const at::xpu::XPUStream& stream) {
  for (const auto& tensor : tensors) {
    recordStreamOnTensor(tensor, stream);
  }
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

// Map each communicator to the memory pools registered with it, mirroring
// ProcessGroupNCCL. When a MemPool is registered with a ProcessGroup, all its
// segments (current and future) are registered as oneCCL communication
// windows. A window makes oneCCL exchange the L0 IPC handles once instead of
// on every collective: ccl_comm::get_registered_ptrs() then returns the peer
// pointers directly and the per-call do_ipc_exchange() is skipped.
//
// oneCCL's C API operates on a raw onecclComm_t rather than a wrapper class,
// so the window handles live in a side table keyed by communicator.
//
// This state has to be global because the allocator hooks are called outside
// the scope of any ProcessGroup.
static std::mutex xcclCommMemPoolMapMutex;
static std::unordered_map<onecclComm_t, std::set<c10::MempoolId_t>>
    xcclCommMemPoolMap;
static std::unordered_map<onecclComm_t, c10::DeviceIndex> xcclCommDeviceMap;
static std::
    unordered_map<onecclComm_t, std::unordered_map<void*, onecclWindow_t>>
        xcclRegisteredSegments;

// Caller must hold xcclCommMemPoolMapMutex.
static void registerSegment(onecclComm_t comm, void* ptr, size_t size) {
  auto& segments = xcclRegisteredSegments[comm];
  if (segments.find(ptr) != segments.end()) {
    return;
  }
  onecclWindow_t window = nullptr;
  const auto result = onecclCommWindowRegister(
      comm, ptr, size, &window, ONECCL_WINDOW_COLL_SYMMETRIC);
  // oneCCL ignores the request on platforms where windows are unsupported and
  // still reports success, so the handle has to be checked as well.
  if (result != onecclSuccess || window == nullptr) {
    LOG(WARNING) << "xccl: onecclCommWindowRegister failed for segment " << ptr
                 << " of size " << size << " with code " << (int)result
                 << "; collectives will fall back to per-call IPC exchange";
    return;
  }
  segments.emplace(ptr, window);
}

// Caller must hold xcclCommMemPoolMapMutex.
static void deregisterSegment(onecclComm_t comm, void* ptr) {
  auto commIt = xcclRegisteredSegments.find(comm);
  if (commIt == xcclRegisteredSegments.end()) {
    return;
  }
  auto segmentIt = commIt->second.find(ptr);
  if (segmentIt == commIt->second.end()) {
    return;
  }
  const auto result = onecclCommWindowDeregister(comm, segmentIt->second);
  if (result != onecclSuccess) {
    LOG(WARNING) << "xccl: onecclCommWindowDeregister failed for segment "
                 << ptr << " with code " << (int)result;
  }
  commIt->second.erase(segmentIt);
}

static bool isSegmentInRegisteredPool(
    const c10::CachingDeviceAllocator::TraceEntry& te,
    const std::set<c10::MempoolId_t>& memPools) {
  return memPools.find(te.mempool_) != memPools.end();
}

static void cacheAllocatorRegisterHook(
    const c10::CachingDeviceAllocator::TraceEntry& te) {
  if (te.action_ !=
      c10::CachingDeviceAllocator::TraceEntry::Action::SEGMENT_ALLOC) {
    return;
  }

  std::lock_guard<std::mutex> lock(xcclCommMemPoolMapMutex);
  for (auto& [comm, memPools] : xcclCommMemPoolMap) {
    const auto deviceIt = xcclCommDeviceMap.find(comm);
    if (deviceIt == xcclCommDeviceMap.end() || te.device_ != deviceIt->second) {
      continue;
    }
    if (isSegmentInRegisteredPool(te, memPools)) {
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      registerSegment(comm, reinterpret_cast<void*>(te.addr_), te.size_);
    }
  }
}

// Note [XCCL flight recorder retirement]
// XCCL has no watchdog, so a traced work's completion is discovered by a sweep
// (on the next traced enqueue, a dump, or waitForPendingWorks) that queries
// its end event and then retires its flight recorder entry with
// retire_completed(). FR itself is given no events to query: XPUEvent::record()
// replaces the event that a concurrent dump would be reading, and querying an
// event recorded ahead of a oneCCL collective that waits for its peer blocks
// until the collective completes. In-flight works therefore show as scheduled,
// never as started. The events are held here, not the Work, so the outputs and
// stashed tensors are released as soon as the caller drops the Work; allocator
// safety for in-flight async collectives therefore relies on
// XPUCachingAllocator::recordStream() (see Note [XCCL async collective
// recordStream]). A timed work's duration is read once its end event has
// completed: the start event is on the same in-order stream, so it has
// completed too.
struct PendingWorks {
  struct FrEntry {
    uint64_t order;
    size_t traceId;
    size_t resetEpoch;
    int64_t seq;
    std::string opName;
    size_t numelIn;
    size_t numelOut;
    std::shared_ptr<at::xpu::XPUEvent> end;
    // Null unless timing was enabled for the work.
    std::shared_ptr<at::xpu::XPUEvent> timingStart;
  };

  void sweep() {
    std::lock_guard<std::mutex> lock(mutex);
    sweepLocked(/*inDump*/ false);
  }

  // Streams are in order, so retiring the completed prefix of every stream
  // retires all completed entries, and a stuck stream holds back only its own.
  void sweepLocked(bool inDump);

  std::mutex mutex;
  // End event of the last work on each stream, traced or not.
  std::unordered_map<c10::Stream, std::shared_ptr<at::xpu::XPUEvent>> lastEnd;
  std::unordered_map<c10::Stream, std::deque<FrEntry>> frEntries;
  uint64_t nextOrder = 0;
  // Status only moves forward in enqueue order, which also orders works whose
  // seq comes from different counters (collective vs p2p).
  uint64_t lastStartedOrder = 0;
  uint64_t lastCompletedOrder = 0;
  // Status is written to latest under mutex and copied to published, which
  // FR reads unlocked during a dump; see DumpState.
  ProcessGroupStatus latest;
  std::shared_ptr<ProcessGroupStatus> published;
  // Set once the PG is gone and its last status still awaits publishing.
  bool destroyed = false;
};

namespace {

// published is copied only while no dump is reading it. The mutex is never
// held across FR's dump itself, which takes the GIL to symbolize tracebacks.
struct DumpState {
  std::mutex mutex;
  std::atomic<int> readers{0};
};

DumpState& dumpState() {
  static auto* state = new DumpState();
  return *state;
}

// dump_xccl_trace*() are free functions, so they reach the pending works of
// every PG through this registry. Leaked, so that exit-time destruction never
// frees XPU events after the SYCL runtime is gone.
struct PendingWorksRegistry {
  std::mutex mutex;
  std::unordered_map<size_t, std::shared_ptr<PendingWorks>> byPgId;
};

PendingWorksRegistry& pendingWorksRegistry() {
  static auto* registry = new PendingWorksRegistry();
  return *registry;
}

// Counts the caller as a reader of published status until destroyed; the
// first of overlapping readers sweeps and publishes every PG.
class DumpReader {
 public:
  DumpReader() {
    auto& state = dumpState();
    std::lock_guard<std::mutex> stateLock(state.mutex);
    // Counted before sweeping, so that sweeps outside a dump back off until
    // the last reader is done; see PendingWorks::sweepLocked().
    if (state.readers++ == 0) {
      // As at enqueue, no events are queried while the current stream captures.
      const bool capturing = c10::xpu::currentStreamCaptureStatusMayInitCtx() !=
          c10::xpu::CaptureStatus::Executing;
      auto& registry = pendingWorksRegistry();
      std::vector<std::pair<size_t, std::shared_ptr<PendingWorks>>> all;
      {
        std::lock_guard<std::mutex> lock(registry.mutex);
        all.assign(registry.byPgId.begin(), registry.byPgId.end());
      }
      std::vector<size_t> published;
      for (const auto& [pgId, pending] : all) {
        std::lock_guard<std::mutex> lock(pending->mutex);
        if (!capturing) {
          pending->sweepLocked(/*inDump*/ true);
        }
        *pending->published = pending->latest;
        if (pending->destroyed) {
          published.push_back(pgId);
        }
      }
      {
        std::lock_guard<std::mutex> lock(registry.mutex);
        for (const auto pgId : published) {
          registry.byPgId.erase(pgId);
        }
      }
    }
  }

  ~DumpReader() {
    auto& state = dumpState();
    std::lock_guard<std::mutex> lock(state.mutex);
    --state.readers;
  }

  DumpReader(const DumpReader&) = delete;
  DumpReader& operator=(const DumpReader&) = delete;
};

} // namespace

void PendingWorks::sweepLocked(bool inDump) {
  // Retiring while a dump reads would show entries that the status it already
  // published doesn't reflect; the next sweep retires them instead.
  if (!inDump && dumpState().readers.load() > 0) {
    return;
  }
  for (auto& [stream, entries] : frEntries) {
    while (!entries.empty()) {
      const auto& entry = entries.front();
      try {
        if (!entry.end->query()) {
          break;
        }
        std::optional<float> duration;
        if (entry.timingStart) {
          duration =
              static_cast<float>(entry.timingStart->elapsed_time(*entry.end));
        }
        FlightRecorderXCCL::get()->retire_completed(
            entry.traceId, entry.resetEpoch, duration);
      } catch (const std::exception& e) {
        // Sweeps run inside unrelated collectives, so a failing entry is
        // dropped instead of propagating; FR keeps showing it as scheduled.
        LOG(ERROR) << "Dropping flight recorder entry " << entry.traceId << ": "
                   << e.what();
        entries.pop_front();
        continue;
      }
      if (entry.timingStart && lastStartedOrder < entry.order) {
        lastStartedOrder = entry.order;
        latest.lastStartedSeq = entry.seq;
        latest.lastStartedWorkName = entry.opName;
        latest.lastStartedNumelIn = entry.numelIn;
        latest.lastStartedNumelOut = entry.numelOut;
      }
      if (lastCompletedOrder < entry.order) {
        lastCompletedOrder = entry.order;
        latest.lastCompletedSeq = entry.seq;
        latest.lastCompletedWorkName = entry.opName;
        latest.lastCompletedNumelIn = entry.numelIn;
        latest.lastCompletedNumelOut = entry.numelOut;
      }
      entries.pop_front();
    }
  }
}

static void cacheAllocatorDeregisterHook(
    const c10::CachingDeviceAllocator::TraceEntry& te) {
  if (te.action_ !=
      c10::CachingDeviceAllocator::TraceEntry::Action::SEGMENT_FREE) {
    return;
  }

  std::lock_guard<std::mutex> lock(xcclCommMemPoolMapMutex);
  for (auto& [comm, memPools] : xcclCommMemPoolMap) {
    const auto deviceIt = xcclCommDeviceMap.find(comm);
    if (deviceIt == xcclCommDeviceMap.end() || te.device_ != deviceIt->second) {
      continue;
    }
    if (isSegmentInRegisteredPool(te, memPools)) {
      // NOLINTNEXTLINE(performance-no-int-to-ptr)
      deregisterSegment(comm, reinterpret_cast<void*>(te.addr_));
    }
  }
}

static void attachAllocatorHooks() {
  static auto flag [[maybe_unused]] = [] {
    at::globalContext().lazyInitDevice(c10::DeviceType::XPU);
    c10::xpu::XPUCachingAllocator::attachAllocatorTraceTracker(
        &cacheAllocatorRegisterHook);
    c10::xpu::XPUCachingAllocator::attachAllocatorTraceTracker(
        &cacheAllocatorDeregisterHook);
    return true;
  }();
}

std::string dump_xccl_trace(
    bool includeCollectives,
    bool includeStackTraces,
    bool onlyActive) {
  DumpReader reader;
  auto xcclDumpMap = std::unordered_map<
      std::string,
      std::unordered_map<std::string, std::string>>();
  return FlightRecorderXCCL::get()->dump(
      xcclDumpMap, includeCollectives, includeStackTraces, onlyActive);
}

std::string dump_xccl_trace_json(bool includeCollectives, bool onlyActive) {
  DumpReader reader;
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
  pendingWorks_ = std::make_shared<PendingWorks>();
  pendingWorks_->published = pgStatus_;
  {
    auto& registry = pendingWorksRegistry();
    std::lock_guard<std::mutex> lock(registry.mutex);
    registry.byPgId.emplace(local_id_, pendingWorks_);
  }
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
  heartbeatMonitor_->stop();
  // Wait for all threads to finish before returning
  heartbeatMonitor_->join();
  {
    std::lock_guard<std::mutex> lock(xcclCommMemPoolMapMutex);
    for (const auto& [key, comm] : devXCCLCommMap_) {
      (void)key;
      // The windows themselves are owned by the communicator, which this PG
      // does not destroy; only drop the bookkeeping so the hooks stop looking
      // at it.
      xcclRegisteredSegments.erase(*comm);
      xcclCommMemPoolMap.erase(*comm);
      xcclCommDeviceMap.erase(*comm);
    }
  }
  // No events are queried here, as this can run after the SYCL runtime is
  // gone at exit. FR borrows none of them, so pending works are dropped and
  // stay scheduled. The final status is published now, or by the next dump if
  // one is reading.
  auto& state = dumpState();
  std::lock_guard<std::mutex> stateLock(state.mutex);
  {
    std::lock_guard<std::mutex> lock(pendingWorks_->mutex);
    pendingWorks_->frEntries.clear();
    pendingWorks_->lastEnd.clear();
    if (state.readers > 0) {
      pendingWorks_->destroyed = true;
      return;
    }
    *pendingWorks_->published = pendingWorks_->latest;
  }
  auto& registry = pendingWorksRegistry();
  std::lock_guard<std::mutex> lock(registry.mutex);
  registry.byPgId.erase(local_id_);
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
  std::lock_guard<std::mutex> lock(pendingWorks_->mutex);
  auto& status = pendingWorks_->latest;
  status.lastEnqueuedSeq = static_cast<int64_t>(work->getSequencenumber());
  status.lastEnqueuedWorkName = opTypeToString(work->opType_);
  status.lastEnqueuedNumelIn = work->numelIn_;
  status.lastEnqueuedNumelOut = work->numelOut_;
}

void ProcessGroupXCCL::enqueuePendingWork(
    const c10::intrusive_ptr<WorkXCCL>& work,
    const at::xpu::XPUStream& stream) {
  std::lock_guard<std::mutex> lock(pendingWorks_->mutex);
  pendingWorks_->lastEnd[stream.unwrap()] = work->xcclEndEvent_;
  // Untraced works (FR is off) have no flight recorder entry to retire.
  if (!work->trace_id_ || !work->trace_reset_epoch_) {
    return;
  }
  pendingWorks_->frEntries[stream.unwrap()].push_back(
      {++pendingWorks_->nextOrder,
       *work->trace_id_,
       *work->trace_reset_epoch_,
       static_cast<int64_t>(work->getSequencenumber()),
       opTypeToString(work->opType_),
       work->numelIn_,
       work->numelOut_,
       work->xcclEndEvent_,
       work->xcclStartEvent_});
  pendingWorks_->sweepLocked(/*inDump*/ false);
}

void ProcessGroupXCCL::waitForPendingWorks() {
  TORCH_CHECK(
      coalescing_state_ == 0,
      "waitForPendingWorks() cannot be called inside a coalescing block");
  TORCH_CHECK(
      c10::xpu::currentStreamCaptureStatusMayInitCtx() ==
          c10::xpu::CaptureStatus::Executing,
      "waitForPendingWorks() cannot be called while capturing an XPU graph");
  std::vector<std::shared_ptr<at::xpu::XPUEvent>> lastEnds;
  {
    std::lock_guard<std::mutex> lock(pendingWorks_->mutex);
    for (const auto& [stream, end] : pendingWorks_->lastEnd) {
      lastEnds.push_back(end);
    }
  }
  for (const auto& end : lastEnds) {
    end->synchronize();
  }
  pendingWorks_->sweep();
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

void ProcessGroupXCCL::registerMemPool(at::xpu::MemPool* pool) {
  const auto key = std::to_string(pool->device());
  LOG(INFO) << logPrefix()
            << "Performing oneCCL window registration for all buffers in "
            << "MemPool: " << pool->id().first << ":" << pool->id().second
            << ", device index: " << key;
  auto comm = getXCCLComm(key);
  if (comm == nullptr) {
    // Creating a communicator is collective, and so is registerMemPool, so it
    // is safe to establish it here rather than making the caller arrange for
    // eager initialization. Note that `device_id` on init_process_group does
    // not help: PyTorch only eagerly connects backends that support splitting.
    at::Device device(at::kXPU, pool->device());
    comm = initXCCLComm(key, device, OpType::ALLREDUCE);
  }
  TORCH_CHECK(
      comm != nullptr,
      "Failed to create an XCCL communicator for mem pool registration");

  {
    std::lock_guard<std::mutex> lock(xcclCommMemPoolMapMutex);
    xcclCommMemPoolMap[*comm].insert(pool->id());
  }

  // Listen for allocator trace events so that future segments allocated in
  // this pool get registered too (idempotent).
  attachAllocatorHooks();

  auto snapshot = c10::xpu::XPUCachingAllocator::snapshot(pool->id());
  std::lock_guard<std::mutex> lock(xcclCommMemPoolMapMutex);
  for (const auto& segmentInfo : snapshot.segments) {
    TORCH_INTERNAL_ASSERT(
        segmentInfo.device == pool->device(),
        "Mismatch between XPU memory segment device and pool's device");
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    registerSegment(
        *comm,
        reinterpret_cast<void*>(segmentInfo.address),
        segmentInfo.total_size);
  }
}

void ProcessGroupXCCL::deregisterMemPool(at::xpu::MemPool* pool) {
  const auto key = std::to_string(pool->device());
  LOG(INFO) << logPrefix()
            << "Performing oneCCL window deregistration for all buffers in "
            << "MemPool: " << pool->id().first << ":" << pool->id().second
            << ", device index: " << key;
  auto comm = getXCCLComm(key);
  TORCH_CHECK(
      comm != nullptr,
      "XCCL communicator has not been initialized before mem pool deregistration");

  auto snapshot = c10::xpu::XPUCachingAllocator::snapshot(pool->id());
  std::lock_guard<std::mutex> lock(xcclCommMemPoolMapMutex);
  auto it = xcclCommMemPoolMap.find(*comm);
  TORCH_CHECK(
      it != xcclCommMemPoolMap.end() && it->second.erase(pool->id()) == 1,
      "Trying to deregister a pool that was not previously registered");
  for (const auto& segmentInfo : snapshot.segments) {
    TORCH_INTERNAL_ASSERT(
        segmentInfo.device == pool->device(),
        "Mismatch between XPU memory segment device and pool's device");
    // NOLINTNEXTLINE(performance-no-int-to-ptr)
    deregisterSegment(*comm, reinterpret_cast<void*>(segmentInfo.address));
  }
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
        // See Note [XCCL flight recorder retirement].
        nullptr,
        nullptr,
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

  {
    std::lock_guard<std::mutex> poolLock(xcclCommMemPoolMapMutex);
    xcclCommMemPoolMap.emplace(comm, std::set<c10::MempoolId_t>());
    xcclCommDeviceMap.emplace(comm, device.index());
  }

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

  for (const auto i : c10::irange(xcclActiveGroupCounter_)) {
    (void)i;
    xccl::oneccl_group_start();
  }

  // The XPU stream is stored in a map alongside the communicator so that its
  // lifetime extends until the communicator is destroyed. Otherwise the stream
  // used for issuing collectives could be destroyed before pending work
  // completes.
  std::lock_guard<std::mutex> lock(mutex_);
  devXCCLCommMap_.emplace(deviceKey, XCCLComm);
  xcclStreamsMap_.emplace(deviceKey, at::xpu::XPUStream(stream));
  xcclEventsMap_.emplace(deviceKey, at::xpu::XPUEvent());

  LOG(INFO) << logPrefix()
            << "Created XCCL communicator with Key: " << deviceKey;

  return XCCLComm;
}

void ProcessGroupXCCL::eagerConnectSingleDevice(at::Device device) {
  const auto key = std::to_string(device.index());
  // This is reachable from init_process_group/new_group, split() and the
  // public eager_connect_single_device binding, and a collective may already
  // have created the comm. initXCCLComm would run another collective init and
  // emplace() would keep the old entry, leaking the new comm.
  if (getXCCLComm(key) != nullptr) {
    return;
  }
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
  auto pg = c10::make_intrusive<ProcessGroupXCCL>(
      store, groupRank, static_cast<int>(ranks.size()), xcclOpts);
  pg->setGroupDesc(xcclOpts->group_desc);
  // A child of an initialized parent connects eagerly on the parent's device,
  // as in ProcessGroupNCCL/nccl2. ProcessGroup::splitGroup() requires the
  // parent to be initialized, so a lazy child could not be split before its
  // first op. All members are inside this split() call, so the members-only
  // rendezvous cannot deadlock.
  if (isInitialized()) {
    auto device = at::Device(at::DeviceType::XPU, guessDeviceId());
    pg->setBoundDeviceId(device);
    pg->eagerConnectSingleDevice(device);
  }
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

  auto work = initWork(
      device,
      rank_,
      optype,
      coalescing_state_ & CoalP2P,
      opProfilerTitle.c_str(),
      {},
      {},
      coalescing_state_ &&
          capture_status == c10::xpu::CaptureStatus::Executing);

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
    setEnqueuedPgStatus(work);
    enqueuePendingWork(work, stream);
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
    // See Note [XCCL async collective recordStream].
    recordStreamOnTensors(inputs, stream);
    recordStreamOnTensors(outputs, stream);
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
    fn(inputs[i], outputs[i], *comm, stream);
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
    // Coalesced children record no end event; endCoalescing() enqueues.
    if (!coalescing_state_) {
      enqueuePendingWork(work, stream);
    }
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

    // The retire path skips captured works, so FR must not see their events.
    if (capture_status == c10::xpu::CaptureStatus::Executing) {
      auto traceId = FlightRecorderXCCL::get()->recordWithResetEnabled(
          local_id_,
          std::make_tuple(pg_uid_, pg_desc_), // PG name tuple
          seqCollective_,
          seqP2P_,
          op_id_,
          profilingTitle,
          {tensor},
          {tensor},
          // See Note [XCCL flight recorder retirement].
          nullptr,
          nullptr,
          options_->timeout,
          pgStatus_,
          true);

      work->trace_id_ = traceId.id;
      work->trace_reset_epoch_ = traceId.reset_epoch;
    }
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
    xccl::oneccl_group([&] { fn(tensor, *comm, stream, p2pTargetRank); });
  } else {
    fn(tensor, *comm, stream, p2pTargetRank);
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
      enqueuePendingWork(work, stream);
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
        auto actualReduceOp =
            applyPreMulSumIfNeeded(input, opts.reduceOp, stream);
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
        auto actualReduceOp =
            applyPreMulSumIfNeeded(input, opts.reduceOp, stream);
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
            // See Note [XCCL async collective recordStream].
            recordStreamOnTensors(outputTensors_, Stream);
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
          auto actualReduceOp =
              applyPreMulSumIfNeeded(input, opts.reduceOp, stream);
          xccl::onecclReduceScatter(
              input, output, comm, actualReduceOp, stream);
          return;
        },
        [&](at::xpu::XPUStream& Stream,
            c10::intrusive_ptr<ProcessGroupXCCL::WorkXCCL>& work) {
          if (opts.asyncOp) {
            // See Note [XCCL async collective recordStream].
            recordStreamOnTensors(inputTensors_, Stream);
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
        auto actualReduceOp =
            applyPreMulSumIfNeeded(input, opts.reduceOp, stream);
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
        auto actualReduceOp =
            applyPreMulSumIfNeeded(input, opts.reduceOp, stream);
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
        xccl::oneccl_group([&] {
          for (const int r :
               c10::irange(static_cast<int>(outputTensors.size()))) {
            at::Tensor& input = inputTensors[r];
            at::Tensor& output = outputTensors[r];
            if (opts.asyncOp) {
              // See Note [XCCL async collective recordStream].
              recordStreamOnTensor(input, stream);
              recordStreamOnTensor(output, stream);
            }
            if (input.numel() != 0) {
              xccl::onecclSend(input, comm, r, stream);
            }
            if (output.numel() != 0) {
              xccl::onecclRecv(output, comm, r, stream);
            }
          }
        });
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
