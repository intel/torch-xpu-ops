#include <xccl/XPUSymmetricMemoryUtils.hpp>

#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

#include <c10/util/error.h>

#include <algorithm>
#include <cstring>
#include <sstream>

namespace c10d::symmetric_memory {

std::string getSymmMemBackendXPU() {
  // TORCH_SYMMMEM environment variable can be used to indicate the preferred
  // backend.
  static auto val = c10::utils::get_env("TORCH_SYMMMEM");
  if (val.has_value()) {
    TORCH_CHECK(
        val.value() == "XPU",
        "TORCH_SYMMMEM environment variable must be 'XPU'.");
    return val.value();
  }
  return "XPU";
}

IpcChannel::IpcChannel()
    : socket_name_(get_socket_name(getpid())),
      socket_(socket(AF_UNIX, SOCK_DGRAM, 0)) {
  TORCH_CHECK(
      socket_ != -1, "Failed to create socket: ", c10::utils::str_error(errno));
  sockaddr_un addr = {.sun_family = AF_UNIX};
  TORCH_CHECK(socket_name_.size() < sizeof(addr.sun_path));
  std::copy(socket_name_.begin(), socket_name_.end(), addr.sun_path);
  TORCH_CHECK(
      bind(socket_, (sockaddr*)&addr, SUN_LEN(&addr)) == 0,
      "Failed to bind socket: ",
      c10::utils::str_error(errno));
}

IpcChannel::~IpcChannel() {
  close(socket_);
  unlink(socket_name_.c_str());
}

void IpcChannel::send_fd(int dst_pid, int fd) {
  sockaddr_un addr = {.sun_family = AF_UNIX};
  auto dst_name = get_socket_name(dst_pid);
  std::copy(dst_name.begin(), dst_name.end(), addr.sun_path);

  char payload[] = "fd";
  iovec io = {.iov_base = payload, .iov_len = sizeof(payload)};
  char cbuf[CMSG_SPACE(sizeof(int))] = {};
  msghdr msg = {};
  msg.msg_name = &addr;
  msg.msg_namelen = sizeof(addr);
  msg.msg_iov = &io;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);
  auto cmsg = CMSG_FIRSTHDR(&msg);
  cmsg->cmsg_len = CMSG_LEN(sizeof(int));
  cmsg->cmsg_level = SOL_SOCKET;
  cmsg->cmsg_type = SCM_RIGHTS;
  std::memcpy(CMSG_DATA(cmsg), &fd, sizeof(fd));

  // The peer may not have bound its socket yet.
  constexpr int max_retries = 100;
  ssize_t result = -1;
  for (int retry = 0; retry < max_retries; ++retry) {
    result = sendmsg(socket_, &msg, 0);
    if (result > 0 || (errno != ENOENT && errno != ECONNREFUSED)) {
      break;
    }
    usleep(std::min(1 << retry, 100) * 1000);
  }
  TORCH_CHECK(result > 0, "Failed to send fd: ", c10::utils::str_error(errno));
}

int IpcChannel::recv_fd() {
  char payload[sizeof("fd")];
  iovec io = {.iov_base = payload, .iov_len = sizeof(payload)};
  char cbuf[CMSG_SPACE(sizeof(int))] = {};
  msghdr msg = {};
  msg.msg_iov = &io;
  msg.msg_iovlen = 1;
  msg.msg_control = cbuf;
  msg.msg_controllen = sizeof(cbuf);
  TORCH_CHECK(
      recvmsg(socket_, &msg, 0) > 0,
      "Failed to receive fd: ",
      c10::utils::str_error(errno));
  auto cmsg = CMSG_FIRSTHDR(&msg);
  TORCH_CHECK(
      cmsg != nullptr && cmsg->cmsg_len == CMSG_LEN(sizeof(int)) &&
      cmsg->cmsg_level == SOL_SOCKET && cmsg->cmsg_type == SCM_RIGHTS);
  int fd;
  std::memcpy(&fd, CMSG_DATA(cmsg), sizeof(fd));
  return fd;
}

// Ring exchange: in step i, send our fd to rank + 1 and receive the fd that
// started at rank - i. The caller owns the returned fds of other ranks.
std::vector<int> IpcChannel::all_gather_fds(
    int rank,
    const std::vector<int>& pids,
    int fd) {
  const int world_size = static_cast<int>(pids.size());
  std::vector<int> fds(world_size);
  fds[rank] = fd;
  for (int step = 1; step < world_size; ++step) {
    send_fd(pids[(rank + 1) % world_size], fd);
    fd = recv_fd();
    fds[(rank + world_size - step) % world_size] = fd;
  }
  return fds;
}

std::string IpcChannel::get_socket_name(int pid) {
  const char* tmp_dir = "/tmp";
  for (const char* env_var : {"TMPDIR", "TMP", "TEMP", "TEMPDIR"}) {
    if (const char* path = getenv(env_var)) {
      tmp_dir = path;
      break;
    }
  }
  std::ostringstream oss;
  oss << tmp_dir << "/xpu_symm_mem-" << pid;
  return oss.str();
}

} // namespace c10d::symmetric_memory
