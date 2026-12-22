#pragma once

#include <xccl/Signal.hpp>

#include <sycl/sycl.hpp>
#include <torch/csrc/distributed/c10d/Store.hpp>
#include <torch/csrc/distributed/c10d/symm_mem/SymmetricMemory.hpp>
#include <xccl/XPUSymmetricMemoryTypes.hpp>

#include <optional>
#include <shared_mutex>

namespace c10d::symmetric_memory {

// Physical memory shared through ipc::physical_memory needs oneAPI 2026.2.
#if defined(SYCL_COMPILER_VERSION) && SYCL_COMPILER_VERSION >= 20260200
#define XPU_SYMM_MEM_PHYSICAL_IPC 1
#else
#define XPU_SYMM_MEM_PHYSICAL_IPC 0
#endif

// Resource wrapper that owns a (vaddr, allocation handle) pair. Upon
// destruction, it unmaps the vaddr and releases the allocation handle.
struct AllocationRef : public c10::intrusive_ptr_target {
  void* ptr;
  HandleType handle;
  size_t block_size;
  int device_idx;
  bool local_allocation;
#if XPU_SYMM_MEM_PHYSICAL_IPC
  // Set when `ptr` is this process's mapping of a physical memory object,
  // local or imported from a peer; the mapping is released on destruction.
  std::optional<sycl::ext::oneapi::experimental::physical_mem> physmem;
#endif

  AllocationRef(
      void* ptr,
      HandleType handle,
      size_t block_size,
      int device_idx,
      bool local_allocation);
#if XPU_SYMM_MEM_PHYSICAL_IPC
  AllocationRef(
      void* ptr,
      size_t block_size,
      int device_idx,
      bool local_allocation,
      sycl::ext::oneapi::experimental::physical_mem physmem);
#endif

  ~AllocationRef();
};

// Forward declaration of XPUPeerAllocInfo
class XPUPeerAllocInfo;

class XPUSymmetricMemory : public SymmetricMemory {
 public:
  // This is mostly a shallow copy that shares the pointer to
  // `XPUPeerAllocInfo` which corresponds to the base Block. The
  // XPUSymmetricMemory handle is specified by the offset to the base ptr.
  XPUSymmetricMemory(
      const c10::intrusive_ptr<XPUPeerAllocInfo>& pai,
      size_t offset);

  ~XPUSymmetricMemory() override{};

  std::vector<void*> get_buffer_ptrs() override;
  std::vector<void*> get_signal_pad_ptrs() override;
  void** get_buffer_ptrs_dev() override;
  void** get_signal_pad_ptrs_dev() override;
  size_t get_buffer_size() override;

  size_t get_offset() override;

  bool has_multicast_support() override;
  void* get_multicast_ptr() override;

  void barrier(int channel, size_t timeout_ms) override;
  void put_signal(int dst_rank, int channel, size_t timeout_ms) override;
  void wait_signal(int src_rank, int channel, size_t timeout_ms) override;

  int get_rank() override;
  int get_world_size() override;
  c10::Device get_device() override;

 private:
  int local_device_idx_;
  int rank_;
  int world_size_;
  c10::intrusive_ptr<XPUPeerAllocInfo> pai_;
  size_t offset_{0}; // in byte
};

// A class to hold the base pointers and signal pad pointers for a group of
// peers. One `XPUPeerAllocInfo` object can be shared by multiple
// `XPUSymmetricMemory` objects when the latter reside on the same allocation
// and rendezvous over the same group. (The `XPUSymmetricMemory` objects may
// have different offsets compared to the base address.)
class XPUPeerAllocInfo : public c10::intrusive_ptr_target {
 public:
  // `buffers` are the peers' blocks as imported for each peer's own device,
  // `kernel_buffers` the same blocks as imported for the local device (see
  // rendezvous()).
  XPUPeerAllocInfo(
      std::vector<c10::intrusive_ptr<AllocationRef>> alloc_refs,
      std::vector<void*> buffers,
      std::vector<void*> kernel_buffers,
      std::vector<void*> signal_pads,
      size_t buffer_size,
      int local_device_idx,
      int rank,
      int world_size,
      std::string group_name);

 private:
  std::vector<c10::intrusive_ptr<AllocationRef>> alloc_refs_;
  std::vector<void*> buffers_;
  std::vector<void*> signal_pads_;
  size_t buffer_size_;
  int local_device_idx_;
  int rank_;
  int world_size_;
  void** buffers_dev_;
  void** signal_pads_dev_;
  std::string group_name_;

  friend class XPUSymmetricMemory;
};

struct Block : public c10::intrusive_ptr_target {
  c10::intrusive_ptr<AllocationRef> alloc_ref;
  int device_idx;
  size_t block_size;
  size_t buffer_size;
  // Byte offset from the allocation base (alloc_ref->ptr) to the start of the
  // signal pad; the user buffer occupies [0, signal_pad_offset).
  size_t signal_pad_offset;
  std::optional<std::string> default_group_name;
  std::map<std::string, c10::intrusive_ptr<XPUPeerAllocInfo>> symm_mems;
#if XPU_SYMM_MEM_PHYSICAL_IPC
  // IPC handle of a physical memory block, exported by the first rendezvous
  // and shared by every later one, then released with the block. Exporting
  // again after ipc::physical_memory::put returns the released handle, which
  // peers cannot open (SYCL runtime bug, CMPLRLLVM-80058).
  std::optional<sycl::ext::oneapi::experimental::ipc::handle> exported_handle;
#endif

  Block(
      c10::intrusive_ptr<AllocationRef> alloc_ref,
      int device_idx,
      size_t block_size,
      size_t buffer_size,
      size_t signal_pad_offset,
      const std::optional<std::string>& group_name);
#if XPU_SYMM_MEM_PHYSICAL_IPC
  ~Block() override;
#endif
};

class XPUSymmetricMemoryAllocator : public SymmetricMemoryAllocator {
 public:
  void* alloc(
      size_t size,
      int device_idx,
      const std::optional<std::string>& group_name) override;

  void free(void* ptr) override;
  size_t get_alloc_size(void* ptr) override;
  c10::intrusive_ptr<SymmetricMemory> rendezvous(
      void* ptr,
      const std::optional<std::string>& group_name) override;
  bool has_multicast_support(int device_idx) override;
  c10::DeviceType supported_device_type() override;
  std::string name() override;
  bool has_allocation(void* ptr) override;

 private:
  c10::intrusive_ptr<Block> find_block(void* ptr);
  c10::intrusive_ptr<Block> find_block_covering(void* ptr, size_t& offset);

  std::shared_mutex mutex_;
  std::unordered_map<void*, c10::intrusive_ptr<Block>> ptr_to_block_;
};

} // namespace c10d::symmetric_memory
