// SPDX-License-Identifier: GPL-3.0-only
// SPDX-FileCopyrightText: 2026 FrameDepth contributors
#include "npu_depth.hpp"

#include <cerrno>
#include <cstring>
#include <stdexcept>
#include <string>

#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace {
constexpr uint32_t kIpcMagic = 0x5A444950u;  // 'ZDIP'
constexpr uint32_t kIpcVersion = 1u;

struct IpcHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t width;
    uint32_t height;
    uint32_t rgbOffset;
    uint32_t depthOffset;
    float lastDspMs;
    float lastTotalMs;
    uint64_t frames;
    uint8_t pad[24];
};
static_assert(sizeof(IpcHeader) == 64, "IpcHeader must be 64 bytes");

bool writeAll(int fd, const void* buf, size_t n) {
    const auto* p = static_cast<const uint8_t*>(buf);
    while (n > 0) {
        const ssize_t rc = ::send(fd, p, n, MSG_NOSIGNAL);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        p += rc;
        n -= static_cast<size_t>(rc);
    }
    return true;
}

bool readAll(int fd, void* buf, size_t n) {
    auto* p = static_cast<uint8_t*>(buf);
    while (n > 0) {
        const ssize_t rc = ::recv(fd, p, n, 0);
        if (rc < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (rc == 0) return false;
        p += rc;
        n -= static_cast<size_t>(rc);
    }
    return true;
}
}  // namespace

NpuDepth::NpuDepth(const char* sockPath) {
    if (!sockPath || !*sockPath)
        throw std::runtime_error("Empty framedepth-npud socket path");
    std::string path = sockPath;
    if (path.rfind("npu://", 0) == 0) path.erase(0, 6);

    sock_ = ::socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
    if (sock_ < 0) throw std::runtime_error("socket(AF_UNIX) failed");

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (path.size() >= sizeof(addr.sun_path)) {
        ::close(sock_);
        sock_ = -1;
        throw std::runtime_error("framedepth-npud socket path too long");
    }
    std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
    if (::connect(sock_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        const std::string err = std::strerror(errno);
        ::close(sock_);
        sock_ = -1;
        throw std::runtime_error("Cannot connect to framedepth-npud at " + path + ": " + err);
    }

    IpcHeader hdr{};
    iovec iov{&hdr, sizeof(hdr)};
    alignas(cmsghdr) char cbuf[CMSG_SPACE(sizeof(int))] = {};
    msghdr msg{};
    msg.msg_iov = &iov;
    msg.msg_iovlen = 1;
    msg.msg_control = cbuf;
    msg.msg_controllen = sizeof(cbuf);

    ssize_t rc = -1;
    do {
        rc = ::recvmsg(sock_, &msg, MSG_CMSG_CLOEXEC);
    } while (rc < 0 && errno == EINTR);
    if (rc != static_cast<ssize_t>(sizeof(hdr))) {
        ::close(sock_);
        sock_ = -1;
        throw std::runtime_error("Short handshake from framedepth-npud");
    }

    for (cmsghdr* c = CMSG_FIRSTHDR(&msg); c != nullptr; c = CMSG_NXTHDR(&msg, c)) {
        if (c->cmsg_level == SOL_SOCKET && c->cmsg_type == SCM_RIGHTS &&
            c->cmsg_len >= CMSG_LEN(sizeof(int))) {
            std::memcpy(&memfd_, CMSG_DATA(c), sizeof(int));
            break;
        }
    }
    if (memfd_ < 0 || hdr.magic != kIpcMagic || hdr.version != kIpcVersion ||
        hdr.width == 0 || hdr.height == 0) {
        if (memfd_ >= 0) ::close(memfd_);
        ::close(sock_);
        memfd_ = sock_ = -1;
        throw std::runtime_error("Invalid handshake header or memfd from framedepth-npud");
    }

    struct stat st{};
    if (::fstat(memfd_, &st) != 0 || st.st_size <= 0) {
        ::close(memfd_);
        ::close(sock_);
        memfd_ = sock_ = -1;
        throw std::runtime_error("fstat on framedepth-npud memfd failed");
    }
    shmSize_ = static_cast<size_t>(st.st_size);
    const size_t rgbBytes = static_cast<size_t>(hdr.width) * hdr.height * 3u * sizeof(float);
    const size_t depthBytes = static_cast<size_t>(hdr.width) * hdr.height * sizeof(float);
    if (hdr.rgbOffset + rgbBytes > shmSize_ || hdr.depthOffset + depthBytes > shmSize_) {
        ::close(memfd_);
        ::close(sock_);
        memfd_ = sock_ = -1;
        throw std::runtime_error("framedepth-npud shm bounds invalid");
    }

    shm_ = ::mmap(nullptr, shmSize_, PROT_READ | PROT_WRITE, MAP_SHARED, memfd_, 0);
    if (shm_ == MAP_FAILED) {
        shm_ = nullptr;
        ::close(memfd_);
        ::close(sock_);
        memfd_ = sock_ = -1;
        throw std::runtime_error("mmap of framedepth-npud shm failed");
    }

    width_ = static_cast<int>(hdr.width);
    height_ = static_cast<int>(hdr.height);
    rgb_ = reinterpret_cast<float*>(static_cast<uint8_t*>(shm_) + hdr.rgbOffset);
    depth_ = reinterpret_cast<const float*>(static_cast<const uint8_t*>(shm_) + hdr.depthOffset);
}

NpuDepth::~NpuDepth() {
    if (shm_) ::munmap(shm_, shmSize_);
    if (memfd_ >= 0) ::close(memfd_);
    if (sock_ >= 0) ::close(sock_);
}

void NpuDepth::run() {
    const uint8_t req = 1;
    uint8_t reply = 1;
    if (!writeAll(sock_, &req, 1) || !readAll(sock_, &reply, 1))
        throw std::runtime_error("framedepth-npud IPC disconnected");
    if (reply != 0)
        throw std::runtime_error("framedepth-npud reported inference error");
}
