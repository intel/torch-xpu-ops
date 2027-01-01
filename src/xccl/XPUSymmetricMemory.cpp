#include <xccl/XPUSymmetricMemory.hpp>
#include <xccl/XPUSymmetricMemoryUtils.hpp>

#include <c10/util/Exception.h>
#include <torch/csrc/distributed/c10d/GroupRegistry.hpp>

#include <xccl/ProcessGroupXCCL.hpp>

#include <ATen/ceil_div.h>
#include <ATen/xpu/XPUContext.h>
#include <c10/core/DeviceGuard.h>
#include <c10/util/error.h>
#include <c10/xpu/XPUCachingAllocator.h>

#include <dlfcn.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <mutex>

#if __has_include(<level_zero/ze_api.h>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define XPU_SYMM_MEM_FD_IPC 1
#endif

namespace c10d {
namespace symmetric_memory {

namespace {

std::atomic<uint64_t> store_exchange_nonce{0};

thread_local StoreExchange storeExchange = []() {
  const auto nonce =
      store_exchange_nonce.fetch_add(1, std::memory_order_relaxed);
  return StoreExchange("XPUSymmetricMemory_" + std::to_string(nonce));
}();

// Imports of SYCL IPC handles go through `pidfd_getfd`, which container seccomp
// profiles block without CAP_SYS_PTRACE.
bool pidfd_getfd_available() {
  static const bool available = [] {
    int pidfd = static_cast<int>(syscall(SYS_pidfd_open, getpid(), 0));
    if (pidfd < 0) {
      return false;
    }
    int fd = static_cast<int>(syscall(SYS_pidfd_getfd, pidfd, pidfd, 0));
    close(pidfd);
    if (fd >= 0) {
      close(fd);
    }
    return fd >= 0;
  }();
  return available;
}

#ifdef XPU_SYMM_MEM_FD_IPC
#define ZE_CHECK(call)                                                      \
  TORCH_CHECK(                                                              \
      (call) == ZE_RESULT_SUCCESS, "Level Zero call failed: ", #call)

// Level Zero entry points are resolved at runtime from the loader that SYCL
// already loaded, so torch-xpu-ops does not link against it.
struct ZeIpcApi {
  decltype(&zeMemGetIpcHandle) get_handle;
  decltype(&zeMemPutIpcHandle) put_handle;
  decltype(&zeMemOpenIpcHandle) open_handle;

  static const ZeIpcApi& instance() {
    static const ZeIpcApi api = [] {
      void* lib = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_GLOBAL);
      TORCH_CHECK(lib != nullptr, "Failed to load libze_loader.so.1");
      auto sym = [&](const char* name) {
        void* fn = dlsym(lib, name);
        TORCH_CHECK(fn != nullptr, "Level Zero symbol not found: ", name);
        return fn;
      };
      return ZeIpcApi{
          reinterpret_cast<decltype(&zeMemGetIpcHandle)>(
              sym("zeMemGetIpcHandle")),
          reinterpret_cast<decltype(&zeMemPutIpcHandle)>(
              sym("zeMemPutIpcHandle")),
          reinterpret_cast<decltype(&zeMemOpenIpcHandle)>(
              sym("zeMemOpenIpcHandle"))};
    }();
    return api;
  }
};
#endif

} // namespace

AllocationRef::AllocationRef(
    void* ptr,
    HandleType handle,
    size_t block_size,
    int device_idx,
    bool local_allocation)
    : ptr(ptr),
      handle(handle),
      block_size(block_size),
      device_idx(device_idx),
      local_allocation(local_allocation) {}

AllocationRef::~AllocationRef() {
  if (is_finalizing()) {
    return;
  }
  // Currently, we cannot free virtual memory exchanged from other device.
  // (SYCL `ipc_memory::close` is available but calling it during teardown
  // has been observed to hang on this stack; match the original L0 path
  // which also skips remote unmap.)
  if (!local_allocation) {
    return;
  }
  c10::Device local_device(c10::DeviceType::XPU, device_idx);
  c10::DeviceGuard guard(local_device);
  c10::xpu::syncStreamsOnDevice();
  auto stream = at::xpu::getCurrentXPUStream();
  auto& queue = stream.queue();
  sycl::free(ptr, queue);
}

XPUPeerAllocInfo::XPUPeerAllocInfo(
    std::vector<c10::intrusive_ptr<AllocationRef>> alloc_refs,
    std::vector<void*> buffers,
    std::vector<void*> signal_pads,
    size_t buffer_size,
    int local_device_idx,
    int rank,
    int world_size,
    std::string group_name)
    : alloc_refs_(std::move(alloc_refs)),
      buffers_(std::move(buffers)),
      signal_pads_(std::move(signal_pads)),
      buffer_size_(buffer_size),
      local_device_idx_(local_device_idx),
      rank_(rank),
      world_size_(world_size),
      group_name_(std::move(group_name)) {
  const size_t arr_size = sizeof(void*) * world_size_;
  buffers_dev_ = reinterpret_cast<void**>(
      c10::xpu::XPUCachingAllocator::raw_alloc(arr_size));
  signal_pads_dev_ = reinterpret_cast<void**>(
      c10::xpu::XPUCachingAllocator::raw_alloc(arr_size));

  c10::Device local_device(c10::DeviceType::XPU, local_device_idx);
  c10::DeviceGuard guard(local_device);

  auto& queue = at::xpu::getCurrentXPUStream().queue();
  queue.memcpy(buffers_dev_, buffers_.data(), arr_size);
  queue.memcpy(signal_pads_dev_, signal_pads_.data(), arr_size);
  queue.wait();
}

// This is mostly a shallow copy that shares the pointer to `XPUPeerAllocInfo`
// which corresponds to the base Block. The XPUSymmetricMemory handle is
// specified by the offset to the base ptr.
XPUSymmetricMemory::XPUSymmetricMemory(
    const c10::intrusive_ptr<XPUPeerAllocInfo>& pai,
    size_t offset)
    : local_device_idx_(pai->local_device_idx_),
      rank_(pai->rank_),
      world_size_(pai->world_size_),
      pai_(pai),
      offset_(offset) {
  // offset is specific per symm_mem handle
  TORCH_INTERNAL_ASSERT(offset_ < pai_->buffer_size_, "offset out of range");
}

std::vector<void*> XPUSymmetricMemory::get_buffer_ptrs() {
  return pai_->buffers_;
}

std::vector<void*> XPUSymmetricMemory::get_signal_pad_ptrs() {
  return pai_->signal_pads_;
}

void** XPUSymmetricMemory::get_buffer_ptrs_dev() {
  return pai_->buffers_dev_;
}

void** XPUSymmetricMemory::get_signal_pad_ptrs_dev() {
  return pai_->signal_pads_dev_;
}

size_t XPUSymmetricMemory::get_buffer_size() {
  return pai_->buffer_size_;
}

size_t XPUSymmetricMemory::get_offset() {
  return offset_;
}

bool XPUSymmetricMemory::has_multicast_support() {
  return false;
}

void* XPUSymmetricMemory::get_multicast_ptr() {
  return nullptr;
}

void check_channel(int channel, int world_size) {
  TORCH_CHECK(
      channel >= 0,
      "channel for barrier(), put_signal() and wait_signal() ",
      "must be greater than or equal to 0 (got ",
      channel,
      ")");
  const size_t num_channels =
      get_signal_pad_size() / sizeof(uint32_t) / world_size;
  TORCH_CHECK(
      static_cast<size_t>(channel) < num_channels,
      "The maximum supported channel for barrier(), put_signal() and wait_signal() is ",
      num_channels - 1,
      " (got ",
      channel,
      ")");
}

void XPUSymmetricMemory::barrier(int channel, size_t timeout_ms) {
  check_channel(channel, world_size_);

  c10::Device local_device(c10::DeviceType::XPU, local_device_idx_);
  c10::DeviceGuard guard(local_device);

  auto stream = at::xpu::getCurrentXPUStream();
  barrier_impl_xpu(
      reinterpret_cast<uint32_t**>(pai_->signal_pads_dev_),
      channel,
      rank_,
      world_size_,
      timeout_ms,
      stream);
  return;
}

void XPUSymmetricMemory::put_signal(
    int dst_rank,
    int channel,
    size_t timeout_ms) {
  check_channel(channel, world_size_);

  c10::Device local_device(c10::DeviceType::XPU, local_device_idx_);
  c10::DeviceGuard guard(local_device);
  auto stream = at::xpu::getCurrentXPUStream();

  put_signal_impl_xpu(
      reinterpret_cast<uint32_t**>(pai_->signal_pads_dev_),
      dst_rank,
      channel,
      rank_,
      world_size_,
      timeout_ms,
      stream);
}

void XPUSymmetricMemory::wait_signal(
    int src_rank,
    int channel,
    size_t timeout_ms) {
  check_channel(channel, world_size_);

  c10::Device local_device(c10::DeviceType::XPU, local_device_idx_);
  c10::DeviceGuard guard(local_device);
  auto stream = at::xpu::getCurrentXPUStream();

  wait_signal_impl_xpu(
      reinterpret_cast<uint32_t**>(pai_->signal_pads_dev_),
      src_rank,
      channel,
      rank_,
      world_size_,
      timeout_ms,
      stream);
}

int XPUSymmetricMemory::get_rank() {
  return rank_;
}

std::string XPUSymmetricMemory::get_group_name() {
  return pai_->group_name_;
}

int XPUSymmetricMemory::get_world_size() {
  return world_size_;
}

c10::Device XPUSymmetricMemory::get_device() {
  return c10::Device(c10::DeviceType::XPU, local_device_idx_);
}

Block::Block(
    c10::intrusive_ptr<AllocationRef> alloc_ref,
    int device_idx,
    size_t block_size,
    size_t buffer_size,
    size_t signal_pad_offset,
    const std::optional<std::string>& group_name)
    : alloc_ref(std::move(alloc_ref)),
      device_idx(device_idx),
      block_size(block_size),
      buffer_size(buffer_size),
      signal_pad_offset(signal_pad_offset),
      default_group_name(std::move(group_name)) {}

void* XPUSymmetricMemoryAllocator::alloc(
    size_t size,
    int device_idx,
    const std::optional<std::string>& group_name) {
  size_t signal_pad_offset = at::round_up(size, 16UL);
  size_t block_size = signal_pad_offset + get_signal_pad_size();

  c10::DeviceGuard device_guard(c10::Device(c10::DeviceType::XPU, device_idx));
  sycl::queue& current_queue = at::xpu::getCurrentXPUStream().queue();
  // Allocate directly from SYCL runtime instead of XPUCachingAllocator:
  // 1) keep behavior aligned with CUDA symmetric-memory implementation;
  // 2) avoid allocator-level expandable-memory remapping side effects on
  //    exchanged IPC handles/addresses;
  // 3) preserve flexibility for future handle-based features (for example,
  //    reconstructing multicast objects from physical/shared handles).
  void* ptr = sycl::malloc_device(block_size, current_queue);
  current_queue.memset(ptr, 0, block_size).wait();
  auto alloc_ref = c10::make_intrusive<AllocationRef>(
      ptr, ptr, block_size, device_idx, true);
  auto block = c10::make_intrusive<Block>(
      std::move(alloc_ref),
      device_idx,
      block_size,
      size,
      signal_pad_offset,
      group_name);

  {
    std::unique_lock lock(mutex_);
    ptr_to_block_.emplace(ptr, std::move(block));
  }
  return ptr;
}

void XPUSymmetricMemoryAllocator::free(void* ptr) {
  std::unique_lock lock(mutex_);
  ptr_to_block_.erase(ptr);
}

size_t XPUSymmetricMemoryAllocator::get_alloc_size(void* ptr) {
  auto block = find_block(ptr);
  TORCH_CHECK(
      block != nullptr,
      "XPUSymmetricMemoryAllocator::get_alloc_size: input must be allocated ",
      "via XPUSymmetricMemoryAllocator::alloc");
  return block->buffer_size;
}

struct RendezvousRequest {
  int device_idx;
  int pid;
  size_t block_size;
  size_t buffer_size;
  size_t signal_pad_offset;
  bool has_multicast_support;
  bool pidfd_getfd_available;
};

void validate_rendezvous_requests(
    const std::vector<RendezvousRequest>& reqs,
    int world_size) {
  TORCH_CHECK(reqs.size() == (size_t)world_size);

  std::unordered_set<int> device_indices;
  device_indices.reserve(world_size);
  for (const auto& req : reqs) {
    device_indices.insert(req.device_idx);
  }

  for (int r = 1; r < world_size; ++r) {
    TORCH_CHECK(reqs[r].block_size == reqs[0].block_size);
    TORCH_CHECK(reqs[r].buffer_size == reqs[0].buffer_size);
    TORCH_CHECK(reqs[r].signal_pad_offset == reqs[0].signal_pad_offset);
  }
}

c10::intrusive_ptr<SymmetricMemory> XPUSymmetricMemoryAllocator::rendezvous(
    void* ptr,
    const std::optional<std::string>& group_name) {
  // In case of MemPool, the `ptr` passed in (i.e. tensor storage ptr) may not
  // be the same as the allocation base pointer, so we need to find the block
  // that covers the `ptr`
  size_t offset = 0;
  auto block = find_block_covering(ptr, offset);
  if (block == nullptr) {
    TORCH_WARN(
        "Pointer not within any SymmetricMemory allocation, "
        "is the tensor allocated from SymmetricMemory?");
    return nullptr;
  }

  // The group_name passed to rendezvous() takes precedence over
  // the default group_name specified during allocation.
  std::string group_name_;
  // Treat empty string and std::nullopt the same as empty string seems to be
  // implicitly used that way
  if (group_name.has_value() && group_name != "") {
    group_name_ = *group_name;
  } else {
    if (!block->default_group_name.has_value()) {
      TORCH_CHECK(
          false,
          "XPUSymmetricMemory::rendezvous: `group_name` is neither "
          "specified during allocation nor passed to rendezvous().");
    }
    group_name_ = *block->default_group_name;
  }

  // If found, this block has been rendezvous'd by the given group
  auto it = block->symm_mems.find(group_name_);
  if (it != block->symm_mems.end()) {
    // Create symm mem handle for this tensor, specified by its offset
    return c10::make_intrusive<XPUSymmetricMemory>(it->second, offset);
  }

  c10::Device local_device(c10::DeviceType::XPU, block->device_idx);
  c10::DeviceGuard guard(local_device);

  auto group = resolve_process_group(group_name_);
  TORCH_CHECK(
      group != nullptr,
      "XPUSymmetricMemory::rendezvous: Could not resolve process group '",
      group_name_,
      "'. This can happen if rendezvous() is called before the process "
      "group is initialized or if the group name is incorrect.");
  auto rank = group->getRank();
  auto world_size = group->getSize();
  auto store = group->getStore();
  sycl::queue& current_queue = at::xpu::getCurrentXPUStream().queue();

  // SYCL/L0 IPC import uses `pidfd_getfd` between peer processes, which
  // requires PTRACE_MODE_ATTACH_REALCREDS on the target pid. With Yama
  // (/proc/sys/kernel/yama/ptrace_scope >= 1, the default on most distros),
  // only ancestor processes or those explicitly whitelisted via
  // PR_SET_PTRACER can attach. Sibling ranks spawned by a launcher are
  // neither ancestors nor descendants of each other, so
  // PR_SET_PTRACER(getppid()) is NOT sufficient -- it only authorizes the
  // launcher. We need PR_SET_PTRACER_ANY so any peer rank can import our
  // IPC handles. This is scoped to the lifetime of this process.
  static c10::once_flag prctl_once;
  c10::call_once(prctl_once, []() {
    (void)::prctl(PR_SET_PTRACER, PR_SET_PTRACER_ANY, 0, 0, 0);
  });

  auto local_req = RendezvousRequest{
      .device_idx = block->device_idx,
      .pid = getpid(),
      .block_size = block->block_size,
      .buffer_size = block->buffer_size,
      .signal_pad_offset = block->signal_pad_offset,
      .has_multicast_support = false,
      .pidfd_getfd_available = pidfd_getfd_available()};
  auto reqs = storeExchange.all_gather(store, rank, world_size, local_req);
  validate_rendezvous_requests(reqs, world_size);

  // `ptr` may point into the middle of the block (MemPool case), so the handle
  // and all peer pointers are derived from the block's base address; the
  // per-tensor offset is carried by the XPUSymmetricMemory handle instead.
  void* base_ptr = block->alloc_ref->ptr;
  sycl::context ctx = current_queue.get_context();
  sycl::device dev = current_queue.get_device();

  // Ranks must agree on the import mechanism, so use the fd-passing path as
  // soon as one rank cannot use `pidfd_getfd`.
  const bool use_fd_ipc = std::any_of(
      reqs.begin(), reqs.end(), [](const RendezvousRequest& req) {
        return !req.pidfd_getfd_available;
      });

  std::vector<HandleType> handles(world_size);
  std::vector<void*> buffers(world_size, nullptr);
  std::vector<void*> signal_pads(world_size, nullptr);
  auto set_peer = [&](int r, void* base) {
    handles[r] = base;
    buffers[r] = base;
    signal_pads[r] = (void*)((uintptr_t)base + block->signal_pad_offset);
  };

#ifdef XPU_SYMM_MEM_FD_IPC
  // Level Zero IPC handles are file descriptors. When `pidfd_getfd` is
  // blocked, pass them between processes over Unix domain sockets instead.
  ze_context_handle_t l0_ctx = nullptr;
  ze_ipc_mem_handle_t local_ipc_handle = {};
  if (use_fd_ipc) {
    const auto& ze = ZeIpcApi::instance();
    l0_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctx);
    auto l0_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
    ZE_CHECK(ze.get_handle(l0_ctx, base_ptr, &local_ipc_handle));
    std::vector<int> pids(world_size);
    for (int r = 0; r < world_size; ++r) {
      pids[r] = reqs[r].pid;
    }
    IpcChannel ipc_channel;
    auto fds = ipc_channel.all_gather_fds(
        rank, pids, *reinterpret_cast<int*>(&local_ipc_handle));
    for (int r = 0; r < world_size; ++r) {
      if (r == rank) {
        set_peer(r, base_ptr);
        continue;
      }
      ze_ipc_mem_handle_t peer_handle = local_ipc_handle;
      *reinterpret_cast<int*>(&peer_handle) = fds[r];
      void* remote_base = nullptr;
      ZE_CHECK(ze.open_handle(l0_ctx, l0_dev, peer_handle, 0, &remote_base));
      close(fds[r]);
      set_peer(r, remote_base);
    }
  }
#else
  TORCH_CHECK(
      !use_fd_ipc,
      "XPUSymmetricMemory::rendezvous: pidfd_getfd is not permitted (for "
      "example in a container without CAP_SYS_PTRACE) and this build has no "
      "Level Zero support for the fd-passing fallback.");
#endif

  // ipc_memory is deprecated in favor of ipc::memory since oneAPI 2026.2,
  // which older toolchains lack; keep ipc_memory until 2026.1 is dropped.
  C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED("-Wdeprecated-declarations")
  namespace syclexp = sycl::ext::oneapi::experimental;
  if (!use_fd_ipc) {
    syclexp::ipc_memory::handle local_handle =
        syclexp::ipc_memory::get(base_ptr, ctx);
    syclexp::ipc_memory::handle_data_t local_handle_bytes =
        local_handle.data();
    std::vector<uint8_t> local_payload(
        reinterpret_cast<const uint8_t*>(local_handle_bytes.data()),
        reinterpret_cast<const uint8_t*>(local_handle_bytes.data()) +
            local_handle_bytes.size());

    // Exchange IPC-handle bytes via store (variable-length payload).
    auto peer_handle_payloads =
        storeExchange.all_gather_bytes(store, rank, world_size, local_payload);

    for (int r = 0; r < world_size; ++r) {
      if (r == rank) {
        set_peer(r, base_ptr);
        continue;
      }
      const auto& payload = peer_handle_payloads[r];
      syclexp::ipc_memory::handle_data_t peer_bytes(
          reinterpret_cast<const std::byte*>(payload.data()),
          reinterpret_cast<const std::byte*>(payload.data()) + payload.size());
      set_peer(r, syclexp::ipc_memory::open(peer_bytes, ctx, dev));
    }
  }
  C10_DIAGNOSTIC_POP()
  storeExchange.barrier(store, rank, world_size);
#ifdef XPU_SYMM_MEM_FD_IPC
  // Peers have imported the handle; release the exported fd.
  if (use_fd_ipc) {
    ZE_CHECK(ZeIpcApi::instance().put_handle(l0_ctx, local_ipc_handle));
  }
#endif

  std::vector<c10::intrusive_ptr<AllocationRef>> alloc_refs;
  for (int r = 0; r < world_size; ++r) {
    if (r == rank) {
      alloc_refs.emplace_back(block->alloc_ref);
      continue;
    }
    alloc_refs.push_back(c10::make_intrusive<AllocationRef>(
        buffers[r], handles[r], block->block_size, block->device_idx, false));
  }

  auto pai = c10::make_intrusive<XPUPeerAllocInfo>(
      std::move(alloc_refs),
      std::move(buffers),
      std::move(signal_pads),
      block->buffer_size,
      block->device_idx,
      rank,
      world_size,
      group_name_);
  // Cache it with the group name
  block->symm_mems[group_name_] = pai;
  // Create symm mem handle for this tensor, specified by its offset
  return c10::make_intrusive<XPUSymmetricMemory>(pai, offset);
}

bool XPUSymmetricMemoryAllocator::has_multicast_support(int device_idx) {
  return false;
}

c10::DeviceType XPUSymmetricMemoryAllocator::supported_device_type() {
  return c10::DeviceType::XPU;
}

std::string XPUSymmetricMemoryAllocator::name() {
  return "XPU";
}

bool XPUSymmetricMemoryAllocator::has_allocation(void* ptr) {
  size_t offset = 0;
  return find_block_covering(ptr, offset) != nullptr;
}

c10::intrusive_ptr<Block> XPUSymmetricMemoryAllocator::find_block(void* ptr) {
  std::shared_lock lock(mutex_);
  auto it = ptr_to_block_.find(ptr);
  if (it == ptr_to_block_.end()) {
    return nullptr;
  }
  return it->second;
}

/* Search for a block that covers the given ptr, and write back the offset to
 * the base ptr; return nullptr if not found */
c10::intrusive_ptr<Block> XPUSymmetricMemoryAllocator::find_block_covering(
    void* ptr,
    size_t& offset) {
  std::shared_lock lock(mutex_);
  // In case of MemPool, tensor.storage().data_ptr() may not match exactly an
  // allocation's base address. Thus we perform the search by testing if the
  // former is within an allocation's range.
  auto ptr_int = reinterpret_cast<uintptr_t>(ptr);
  for (const auto& pair : ptr_to_block_) {
    // pair.first is the allocation base, which on XPU is also the start of the
    // user buffer (the signal pad sits at the end of the block).
    auto base_int = reinterpret_cast<uintptr_t>(pair.first);
    if (ptr_int < base_int) {
      continue;
    }
    auto candidate = ptr_int - base_int;
    if (candidate < pair.second->buffer_size) {
      offset = candidate;
      return pair.second;
    }
  }
  return nullptr;
}

struct RegisterXPUSymmetricMemoryAllocator {
  RegisterXPUSymmetricMemoryAllocator() {
    auto allocator = c10::make_intrusive<XPUSymmetricMemoryAllocator>();
    // Always register availability to support dynamic backend switching
    register_availability("XPU", allocator);
    // If this is the preferred backend, also set it as default
    if (getSymmMemBackendXPU() == "XPU") {
      register_allocator(c10::DeviceType::XPU, allocator);
    }
  }
};
static RegisterXPUSymmetricMemoryAllocator register_allocator_;

} // namespace symmetric_memory
} // namespace c10d
