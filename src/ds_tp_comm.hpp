#pragma once
#include "win32_compat.hpp"
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#ifndef _WIN32
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#ifdef __linux__
#include <pthread.h>
#include <sched.h>
#endif
#include <vector>

#if !defined(WARPGRID_METAL) && !defined(WARPGRID_NO_CUDA)
#if defined(WARPGRID_ROCM)
#include <hip/hip_runtime.h>
using DsGpuStream = hipStream_t;
#else
#include <cuda_runtime.h>
using DsGpuStream = cudaStream_t;
#endif
#include <dlfcn.h>
#ifdef WARPGRID_USE_IBVERBS
#include <infiniband/verbs.h>
#endif
#endif

namespace ink {

struct DsEpPlan {
    int tp_size = 1;
    int tp_rank = 0;
    uint32_t e_start = 0;
    uint32_t e_count = 0;

    static DsEpPlan make(int n_experts, int tp_size, int tp_rank) {
        if (tp_size < 1) throw std::runtime_error("tp_size must be >= 1");
        if (tp_rank < 0 || tp_rank >= tp_size) throw std::runtime_error("tp_rank out of range");
        if (n_experts < 0) throw std::runtime_error("n_experts must be >= 0");
        DsEpPlan p;
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;
        int base = n_experts / tp_size;
        int rem = n_experts % tp_size;
        p.e_count = (uint32_t)(base + (tp_rank < rem ? 1 : 0));
        p.e_start = (uint32_t)(tp_rank * base + std::min(tp_rank, rem));
        return p;
    }
};

enum class DsTpOp : int32_t {
    Shutdown = 0,
    ResetCache = 1,
    ForwardGreedy = 2,
    ForwardLogits = 3,
    ForwardBatchDecode = 4,
    LmHead = 5,
    ForwardSkipLm = 6,
    ForwardVerify = 7,
    DsparkCommit = 8,
    DsparkCommitBatch = 9,
    DsparkDraft = 10,
    DsparkDraftBatch = 11,
    DsparkSyncTaps = 12,
    ForwardBatchPrefill = 13,
    ForwardVerifyCommitDraft = 14,
    CompactTreeKv = 15,
    ResetDsparkCache = 16,
    ImportSlotState = 17,
    SampledExtract = 18,
    ForwardBatchVerifyCommitDraft = 19,
    PrepareSlotVision = 20,
    ClearSlotVision = 21,
    SetSlotBlockTable = 22,
    SaveBoundarySnapshot = 23,
    RestoreBoundarySnapshot = 24,
    ForwardVerifyCommitDraftSampled = 25,
    DsparkDraftTree = 26,
    ForwardVerifyTree = 27,
    CommitTreePath = 28,
    DumpReapProfile = 29,
};

struct DsTpStepCmd {
    DsTpOp op = DsTpOp::Shutdown;
    int32_t T = 0;
    int32_t start_pos = 0;
    int32_t slot_id = 0;
    int32_t n_toks = 0;
    uint8_t encoder_only = 0;
    int32_t suffix_origin = 0;
    uint64_t step_seed = 0;
    float temp = 0.0f;
    float top_p = 1.0f;
    int32_t top_k = 0;
};

inline bool ds_parse_host_port(const std::string& spec, std::string& host, int& port) {
    auto colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
    host = spec.substr(0, colon);
    const std::string port_s = spec.substr(colon + 1);
    char* end = nullptr;
    long v = std::strtol(port_s.c_str(), &end, 10);
    if (end == port_s.c_str() || *end != '\0' || v <= 0 || v > 65535) return false;
    port = (int)v;
    return true;
}

class DsTpControlLink {
    socket_t listen_fd_ = kInvalidSocket;
    std::vector<socket_t> peer_fds_;
    socket_t master_fd_ = kInvalidSocket;

    static void set_nodelay(socket_t fd) {
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
    }

    static void send_all(socket_t fd, const void* buf, size_t n) {
        const uint8_t* p = static_cast<const uint8_t*>(buf);
        size_t sent = 0;
        int flags = 0;
#ifdef MSG_NOSIGNAL
        flags = MSG_NOSIGNAL;
#endif
        while (sent < n) {
#ifdef _WIN32
            int chunk = static_cast<int>(std::min<size_t>(n - sent, 0x7fffffffULL));
            int r = ::send(fd, reinterpret_cast<const char*>(p + sent), chunk, flags);
            if (r < 0) {
                if (WSAGetLastError() == WSAEINTR) continue;
                throw std::runtime_error("DsTpControlLink send failed");
            }
#else
            ssize_t r = ::send(fd, p + sent, n - sent, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("DsTpControlLink send failed: " + std::string(std::strerror(errno)));
            }
#endif
            if (r == 0) throw std::runtime_error("DsTpControlLink peer closed during send");
            sent += (size_t)r;
        }
    }

    static void recv_all(socket_t fd, void* buf, size_t n) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < n) {
#ifdef _WIN32
            int chunk = static_cast<int>(std::min<size_t>(n - got, 0x7fffffffULL));
            int r = ::recv(fd, reinterpret_cast<char*>(p + got), chunk, 0);
            if (r < 0) {
                if (WSAGetLastError() == WSAEINTR) continue;
                throw std::runtime_error("DsTpControlLink recv failed");
            }
#else
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("DsTpControlLink recv failed: " + std::string(std::strerror(errno)));
            }
#endif
            if (r == 0) throw std::runtime_error("DsTpControlLink peer closed during recv");
            got += (size_t)r;
        }
    }

public:
    ~DsTpControlLink() { close_all(); }

    void close_all() {
        for (socket_t fd : peer_fds_) {
            if (fd != kInvalidSocket) ink::win32::close_socket(fd);
        }
        peer_fds_.clear();
        if (master_fd_ != kInvalidSocket) {
            ink::win32::close_socket(master_fd_);
            master_fd_ = kInvalidSocket;
        }
        if (listen_fd_ != kInvalidSocket) {
            ink::win32::close_socket(listen_fd_);
            listen_fd_ = kInvalidSocket;
        }
    }

    static sockaddr_in resolve_ipv4(const std::string& host, int port) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = INADDR_ANY;
            return addr;
        }
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) == 1) {
            return addr;
        }
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_STREAM;
        addrinfo* res = nullptr;
        std::string port_s = std::to_string(port);
        if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) {
            throw std::runtime_error("Failed to resolve TP host: " + host);
        }
        addr = *reinterpret_cast<sockaddr_in*>(res->ai_addr);
        ::freeaddrinfo(res);
        return addr;
    }

    void listen_on(const std::string& bind_host, int port) {
        sockaddr_in addr = resolve_ipv4(bind_host, port);
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ == kInvalidSocket) throw std::runtime_error("DsTpControlLink socket failed");
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            std::string msg = std::strerror(errno);
            close_all();
            throw std::runtime_error("DsTpControlLink bind failed: " + msg);
        }
        if (::listen(listen_fd_, 16) != 0) {
            std::string msg = std::strerror(errno);
            close_all();
            throw std::runtime_error("DsTpControlLink listen failed: " + msg);
        }
    }

    void accept_workers(int tp_size) {
        peer_fds_.assign((size_t)(tp_size - 1), kInvalidSocket);
        for (int i = 0; i < tp_size - 1; ++i) {
            socket_t fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd == kInvalidSocket) throw std::runtime_error("DsTpControlLink accept failed");
            set_nodelay(fd);
            int32_t wrank = -1;
            recv_all(fd, &wrank, sizeof(wrank));
            if (wrank < 1 || wrank >= tp_size || peer_fds_[(size_t)(wrank - 1)] != kInvalidSocket) {
                ink::win32::close_socket(fd);
                throw std::runtime_error("Invalid or duplicate TP worker rank: " + std::to_string(wrank));
            }
            peer_fds_[(size_t)(wrank - 1)] = fd;
        }
    }

    void connect_to(const std::string& host, int port, int tp_rank, int timeout_sec = 300) {
        sockaddr_in addr = resolve_ipv4(host, port);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_sec);
        while (true) {
            socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd == kInvalidSocket) throw std::runtime_error("DsTpControlLink socket failed");
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                set_nodelay(fd);
                master_fd_ = fd;
                int32_t r = tp_rank;
                send_all(master_fd_, &r, sizeof(r));
                return;
            }
            ink::win32::close_socket(fd);
            if (std::chrono::steady_clock::now() >= deadline) {
                throw std::runtime_error("Timed out connecting to TP master " + host + ":" + std::to_string(port));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }

    void broadcast_bytes(const void* buf, size_t n) {
        for (socket_t fd : peer_fds_) send_all(fd, buf, n);
    }

    void recv_bytes(void* buf, size_t n) {
        recv_all(master_fd_, buf, n);
    }

    void send_to_master(const void* buf, size_t n) {
        send_all(master_fd_, buf, n);
    }

    void recv_from_peer(size_t peer_idx, void* buf, size_t n) {
        recv_all(peer_fds_.at(peer_idx), buf, n);
    }

    size_t peer_count() const {
        return peer_fds_.size();
    }

    void exchange_peer(const void* send_buf, void* recv_buf, size_t n, int tp_rank) {
        if (tp_rank == 0) {
            send_all(peer_fds_[0], send_buf, n);
            recv_all(peer_fds_[0], recv_buf, n);
        } else {
            recv_all(master_fd_, recv_buf, n);
            send_all(master_fd_, send_buf, n);
        }
    }

    uint8_t allreduce_and_u8(uint8_t local_val, int tp_rank) {
        if (tp_rank == 0) {
            uint8_t acc = local_val ? 1u : 0u;
            for (socket_t fd : peer_fds_) {
                uint8_t v = 0;
                recv_all(fd, &v, 1);
                acc = (acc && v) ? 1u : 0u;
            }
            broadcast_bytes(&acc, 1);
            return acc;
        } else {
            uint8_t v = local_val ? 1u : 0u;
            send_all(master_fd_, &v, 1);
            uint8_t acc = 0;
            recv_all(master_fd_, &acc, 1);
            return acc;
        }
    }

    uint8_t allreduce_or_u8(uint8_t local_val, int tp_rank) {
        if (tp_rank == 0) {
            uint8_t acc = local_val ? 1u : 0u;
            for (socket_t fd : peer_fds_) {
                uint8_t v = 0;
                recv_all(fd, &v, 1);
                acc = (acc || v) ? 1u : 0u;
            }
            broadcast_bytes(&acc, 1);
            return acc;
        } else {
            uint8_t v = local_val ? 1u : 0u;
            send_all(master_fd_, &v, 1);
            uint8_t acc = 0;
            recv_all(master_fd_, &acc, 1);
            return acc;
        }
    }

    uint32_t allreduce_min_u32(uint32_t local_val, int tp_rank) {
        if (tp_rank == 0) {
            uint32_t acc = local_val;
            for (socket_t fd : peer_fds_) {
                uint32_t v = 0u;
                recv_all(fd, &v, sizeof(v));
                if (v < acc) acc = v;
            }
            broadcast_bytes(&acc, sizeof(acc));
            return acc;
        } else {
            uint32_t v = local_val;
            send_all(master_fd_, &v, sizeof(v));
            uint32_t acc = 0u;
            recv_all(master_fd_, &acc, sizeof(acc));
            return acc;
        }
    }

    void sync_startup_int_min(int tp_size, int tp_rank, int32_t local_val, int32_t& out_min) {
        if (tp_size <= 1) {
            out_min = local_val;
            return;
        }
        uint32_t clamped = (local_val > 0) ? static_cast<uint32_t>(local_val) : 0u;
        out_min = static_cast<int32_t>(allreduce_min_u32(clamped, tp_rank));
    }

    void broadcast_cmd(const DsTpStepCmd& cmd, const int32_t* toks = nullptr, size_t n_toks = 0) {
        DsTpStepCmd wire = cmd;
        wire.n_toks = (int32_t)n_toks;
        for (int fd : peer_fds_) {
            send_all(fd, &wire, sizeof(wire));
            if (toks && n_toks > 0) send_all(fd, toks, n_toks * sizeof(int32_t));
        }
    }

    static bool recv_all_interruptible(socket_t fd, void* buf, size_t n, const std::atomic<int>* abort_signal) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < n) {
            if (abort_signal && abort_signal->load(std::memory_order_acquire) != 0) {
                return false;
            }
#ifndef _WIN32
            if (abort_signal) {
                pollfd pfd{};
                pfd.fd = fd;
                pfd.events = POLLIN;
                int pr = ::poll(&pfd, 1, 200);
                if (pr == 0) continue;
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    return false;
                }
                if ((pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) && !(pfd.revents & POLLIN)) {
                    return false;
                }
            }
#endif
            ssize_t r = ::recv(fd, reinterpret_cast<char*>(p + got), static_cast<int>(n - got), 0);
            if (r == 0) return false;
            if (r < 0) {
#ifndef _WIN32
                if (errno == EINTR) continue;
#endif
                return false;
            }
            got += static_cast<size_t>(r);
        }
        return true;
    }

    bool recv_cmd(DsTpStepCmd& cmd, std::vector<int32_t>& toks, const std::atomic<int>* abort_signal = nullptr) {
        if (abort_signal) {
            if (!recv_all_interruptible(master_fd_, &cmd, sizeof(cmd), abort_signal)) {
                cmd.op = DsTpOp::Shutdown;
                toks.clear();
                return false;
            }
            toks.resize((size_t)std::max(0, cmd.n_toks));
            if (!toks.empty() && !recv_all_interruptible(master_fd_, toks.data(), toks.size() * sizeof(int32_t), abort_signal)) {
                cmd.op = DsTpOp::Shutdown;
                toks.clear();
                return false;
            }
            return true;
        }
        recv_all(master_fd_, &cmd, sizeof(cmd));
        toks.resize((size_t)std::max(0, cmd.n_toks));
        if (!toks.empty()) recv_all(master_fd_, toks.data(), toks.size() * sizeof(int32_t));
        return true;
    }

    int primary_peer_fd() const {
        if (!peer_fds_.empty()) return peer_fds_[0];
        return master_fd_;
    }
};

#if !defined(WARPGRID_METAL) && !defined(WARPGRID_NO_CUDA)
#ifdef WARPGRID_USE_IBVERBS
class DsTpRdmaAllReduce {
public:
    static constexpr uint32_t kSlots = 4;
    static constexpr uint32_t kSlotMask = kSlots - 1;
    static constexpr uint32_t kSlotElems = 262144;
    static constexpr size_t kSlotBytes = (size_t)kSlotElems * sizeof(uint16_t);
    static constexpr size_t kArenaBytes = (size_t)kSlots * kSlotBytes;
    static constexpr uint32_t kBigBufs = 2;
    static constexpr uint32_t kBigBufElems = 4096u * 5120u;
    static constexpr size_t kBigBufBytes = (size_t)kBigBufElems * sizeof(uint16_t);
    static constexpr size_t kBigArenaBytes = (size_t)kBigBufs * kBigBufBytes;
    static constexpr uint32_t kBigJobSlots = 8;
    static constexpr uint32_t kBigJobMask = kBigJobSlots - 1;
    static constexpr uint32_t kImmBigFlag = 0x40000000u;
    static constexpr uint32_t kImmSeqMask = 0x3FFFFFFFu;
    static constexpr int kRqDepth = 64;
    static constexpr int kCqDepth = 128;

    struct alignas(64) CtrlBlock {
        alignas(64) std::atomic<uint32_t> doorbell_seq;
        alignas(64) std::atomic<uint32_t> doorbell_elems;
        alignas(64) std::atomic<uint32_t> done_seq;
        alignas(64) std::atomic<uint32_t> abort_flag;
        alignas(64) std::atomic<uint32_t> big_doorbell_seq;
        alignas(64) std::atomic<uint32_t> big_done_seq;
        alignas(64) uint32_t big_jobs[kBigJobSlots * 2]; // [slot*2+0]=byte_off, [slot*2+1]=bytes
    };

private:
    static constexpr int kMaxRails = 2;
    static constexpr uint32_t kDualRailMinBytes = 98304u;
    static constexpr uint32_t kSignalInterval = 16u;

    struct RailInfo {
        uint64_t recv_addr;
        uint32_t rkey;
        uint64_t big_recv_addr;
        uint32_t big_rkey;
        uint32_t qpn;
        uint32_t psn;
        uint16_t lid;
        uint8_t gid[16];
        uint8_t ok;
        uint8_t big_ok;
        uint8_t mtu;
    };

    struct Handshake {
        uint8_t num_rails;
        uint8_t pad[7];
        RailInfo rails[kMaxRails];
    };

    struct Rail {
        ibv_context* ctx = nullptr;
        ibv_pd* pd = nullptr;
        ibv_cq* cq = nullptr;
        ibv_qp* qp = nullptr;
        ibv_mr* send_mr = nullptr;
        ibv_mr* recv_mr = nullptr;
        ibv_mr* big_send_mr = nullptr;
        ibv_mr* big_recv_mr = nullptr;
        uint64_t peer_recv_addr = 0;
        uint32_t peer_rkey = 0;
        uint64_t peer_big_recv_addr = 0;
        uint32_t peer_big_rkey = 0;
        uint32_t max_inline = 0;
        int gid_idx = -1;
        uint8_t negotiated_mtu = 0;
        std::string dev_name;
    };

    bool active_ = false;
    bool big_active_ = false;
    int num_rails_ = 0;
    Rail rails_[kMaxRails]{};

    uint16_t* send_host_ = nullptr;
    uint16_t* send_dev_ = nullptr;
    uint16_t* recv_host_ = nullptr;
    uint16_t* recv_dev_ = nullptr;
    uint16_t* big_send_host_ = nullptr;
    uint16_t* big_send_dev_ = nullptr;
    uint16_t* big_recv_host_ = nullptr;
    uint16_t* big_recv_dev_ = nullptr;
    CtrlBlock* ctrl_host_ = nullptr;
    CtrlBlock* ctrl_dev_ = nullptr;
    uint32_t* d_seq_ = nullptr;
    uint32_t* d_big_seq_ = nullptr;

    std::atomic<bool> stop_{false};
    std::atomic<bool> fault_{false};
    int watch_fd_ = -1;
    std::thread poller_;

    static bool is_roce_v2_gid(const char* dev_name, int idx) {
        std::string path = std::string("/sys/class/infiniband/") + dev_name +
                           "/ports/1/gid_attrs/types/" + std::to_string(idx);
        std::ifstream f(path);
        if (!f) return false;
        std::string line;
        std::getline(f, line);
        return line.find("RoCE v2") != std::string::npos || line.find("V2") != std::string::npos;
    }

    static bool is_ipv4_mapped_gid(const ibv_gid& g) {
        for (int i = 0; i < 10; ++i) {
            if (g.raw[i] != 0) return false;
        }
        return g.raw[10] == 0xff && g.raw[11] == 0xff &&
               (g.raw[12] | g.raw[13] | g.raw[14] | g.raw[15]) != 0;
    }

    static bool same_ipv4_subnet(const uint8_t a[16], const uint8_t b[16]) {
        return a[12] == b[12] && a[13] == b[13] && a[14] == b[14];
    }

    void set_fault() {
        fault_.store(true, std::memory_order_release);
        if (ctrl_host_) ctrl_host_->abort_flag.store(1u, std::memory_order_release);
    }

    void poll_loop() {
        uint32_t sent_seq = 0;
        uint32_t peer_seq = 0;
        uint32_t done_seq = 0;
        uint32_t big_sent_seq = 0;
        uint32_t big_peer_seq = 0;
        uint32_t big_done_seq = 0;
        uint32_t unsignaled[kMaxRails] = {0, 0};
        uint8_t recv_mask[kSlots] = {};
        uint8_t big_recv_mask[kBigJobSlots] = {};
        const uint8_t full_mask = (uint8_t)((1u << num_rails_) - 1u);
        uint64_t idle_iters = 0;
        ibv_wc wcs[32];
        ibv_recv_wr rwr_batch[32];

        while (!stop_.load(std::memory_order_relaxed)) {
            bool busy = false;
            int recv_cnt[kMaxRails] = {0, 0};

            for (int r = 0; r < num_rails_; ++r) {
                int n = ibv_poll_cq(rails_[r].cq, 32, wcs);
                if (n < 0) {
                    fprintf(stderr, "[warpgrid-rdma] ibv_poll_cq failed on rail %d\n", r);
                    set_fault();
                    return;
                }
                for (int i = 0; i < n; ++i) {
                    busy = true;
                    if (wcs[i].status != IBV_WC_SUCCESS) {
                        fprintf(stderr, "[warpgrid-rdma] WC error rail=%d status=%d opcode=%d\n",
                                r, (int)wcs[i].status, (int)wcs[i].opcode);
                        set_fault();
                        return;
                    }
                    if (wcs[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                        uint32_t raw_imm = ntohl(wcs[i].imm_data);
                        bool single = (raw_imm & 0x80000000u) != 0u;
                        bool is_big = (raw_imm & kImmBigFlag) != 0u;
                        uint32_t rseq = raw_imm & kImmSeqMask;
                        if (is_big) {
                            big_recv_mask[rseq & kBigJobMask] |= single ? full_mask : (uint8_t)(1u << r);
                        } else {
                            recv_mask[rseq & kSlotMask] |= single ? full_mask : (uint8_t)(1u << r);
                        }
                        recv_cnt[r]++;
                    }
                }
            }

            while (recv_mask[(peer_seq + 1u) & kSlotMask] == full_mask) {
                peer_seq++;
                recv_mask[peer_seq & kSlotMask] = 0u;
            }
            while (big_recv_mask[(big_peer_seq + 1u) & kBigJobMask] == full_mask) {
                big_peer_seq++;
                big_recv_mask[big_peer_seq & kBigJobMask] = 0u;
            }

            uint32_t db = ctrl_host_->doorbell_seq.load(std::memory_order_acquire);
            if ((int32_t)(db - sent_seq) > 0) {
                busy = true;
                uint32_t next_seq = sent_seq + 1u;
                uint32_t imm_seq = next_seq & kImmSeqMask;
                uint32_t elems = ctrl_host_->doorbell_elems.load(std::memory_order_relaxed);
                uint32_t slot = next_seq & kSlotMask;
                size_t offset = (size_t)slot * kSlotBytes;
                uint32_t bytes = elems * (uint32_t)sizeof(uint16_t);

                if (num_rails_ == 2 && bytes >= kDualRailMinBytes) {
                    uint32_t half = (bytes >> 1) & ~63u;
                    uint32_t lens[2] = {half, bytes - half};
                    size_t offs[2] = {offset, offset + half};
                    for (int r = 0; r < 2; ++r) {
                        ibv_sge sge{};
                        sge.addr = reinterpret_cast<uintptr_t>(send_host_) + offs[r];
                        sge.length = lens[r];
                        sge.lkey = rails_[r].send_mr->lkey;
                        ibv_send_wr swr{};
                        swr.wr_id = next_seq;
                        swr.sg_list = &sge;
                        swr.num_sge = 1;
                        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                        bool do_sig = (++unsignaled[r] >= kSignalInterval);
                        if (do_sig) unsignaled[r] = 0;
                        swr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0u) |
                                         ((lens[r] <= rails_[r].max_inline) ? IBV_SEND_INLINE : 0u);
                        swr.imm_data = htonl(imm_seq);
                        swr.wr.rdma.remote_addr = rails_[r].peer_recv_addr + offs[r];
                        swr.wr.rdma.rkey = rails_[r].peer_rkey;
                        ibv_send_wr* bad_swr = nullptr;
                        if (ibv_post_send(rails_[r].qp, &swr, &bad_swr) != 0) {
                            fprintf(stderr, "[warpgrid-rdma] ibv_post_send failed on rail %d\n", r);
                            set_fault();
                            return;
                        }
                    }
                } else {
                    ibv_sge sge{};
                    sge.addr = reinterpret_cast<uintptr_t>(send_host_) + offset;
                    sge.length = bytes;
                    sge.lkey = rails_[0].send_mr->lkey;
                    ibv_send_wr swr{};
                    swr.wr_id = next_seq;
                    swr.sg_list = &sge;
                    swr.num_sge = 1;
                    swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                    bool do_sig = (++unsignaled[0] >= kSignalInterval);
                    if (do_sig) unsignaled[0] = 0;
                    swr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0u) |
                                     ((bytes <= rails_[0].max_inline) ? IBV_SEND_INLINE : 0u);
                    swr.imm_data = htonl(imm_seq | 0x80000000u);
                    swr.wr.rdma.remote_addr = rails_[0].peer_recv_addr + offset;
                    swr.wr.rdma.rkey = rails_[0].peer_rkey;
                    ibv_send_wr* bad_swr = nullptr;
                    if (ibv_post_send(rails_[0].qp, &swr, &bad_swr) != 0) {
                        fprintf(stderr, "[warpgrid-rdma] ibv_post_send failed on rail 0\n");
                        set_fault();
                        return;
                    }
                }
                sent_seq = next_seq;
            }

            if (big_active_) {
                uint32_t bdb = ctrl_host_->big_doorbell_seq.load(std::memory_order_acquire);
                while ((int32_t)(bdb - big_sent_seq) > 0) {
                    busy = true;
                    uint32_t next_seq = big_sent_seq + 1u;
                    uint32_t imm_seq = (next_seq & kImmSeqMask) | kImmBigFlag;
                    uint32_t jslot = next_seq & kBigJobMask;
                    uint32_t byte_off = ctrl_host_->big_jobs[jslot * 2u];
                    uint32_t bytes = ctrl_host_->big_jobs[jslot * 2u + 1u];
                    if (num_rails_ == 2 && bytes >= kDualRailMinBytes) {
                        uint32_t half = (bytes >> 1) & ~63u;
                        uint32_t lens[2] = {half, bytes - half};
                        size_t offs[2] = {(size_t)byte_off, (size_t)byte_off + half};
                        for (int r = 0; r < 2; ++r) {
                            ibv_sge sge{};
                            sge.addr = reinterpret_cast<uintptr_t>(big_send_host_) + offs[r];
                            sge.length = lens[r];
                            sge.lkey = rails_[r].big_send_mr->lkey;
                            ibv_send_wr swr{};
                            swr.wr_id = next_seq;
                            swr.sg_list = &sge;
                            swr.num_sge = 1;
                            swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                            swr.send_flags = IBV_SEND_SIGNALED;
                            unsignaled[r] = 0;
                            swr.imm_data = htonl(imm_seq);
                            swr.wr.rdma.remote_addr = rails_[r].peer_big_recv_addr + offs[r];
                            swr.wr.rdma.rkey = rails_[r].peer_big_rkey;
                            ibv_send_wr* bad_swr = nullptr;
                            if (ibv_post_send(rails_[r].qp, &swr, &bad_swr) != 0) {
                                fprintf(stderr, "[warpgrid-rdma] big ibv_post_send failed on rail %d\n", r);
                                set_fault();
                                return;
                            }
                        }
                    } else {
                        ibv_sge sge{};
                        sge.addr = reinterpret_cast<uintptr_t>(big_send_host_) + (size_t)byte_off;
                        sge.length = bytes;
                        sge.lkey = rails_[0].big_send_mr->lkey;
                        ibv_send_wr swr{};
                        swr.wr_id = next_seq;
                        swr.sg_list = &sge;
                        swr.num_sge = 1;
                        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                        swr.send_flags = IBV_SEND_SIGNALED;
                        unsignaled[0] = 0;
                        swr.imm_data = htonl(imm_seq | 0x80000000u);
                        swr.wr.rdma.remote_addr = rails_[0].peer_big_recv_addr + (size_t)byte_off;
                        swr.wr.rdma.rkey = rails_[0].peer_big_rkey;
                        ibv_send_wr* bad_swr = nullptr;
                        if (ibv_post_send(rails_[0].qp, &swr, &bad_swr) != 0) {
                            fprintf(stderr, "[warpgrid-rdma] big ibv_post_send failed on rail 0\n");
                            set_fault();
                            return;
                        }
                    }
                    big_sent_seq = next_seq;
                }
            }

            if ((int32_t)(sent_seq - done_seq) > 0 && (int32_t)(peer_seq - done_seq) > 0) {
                uint32_t target = ((int32_t)(sent_seq - peer_seq) <= 0) ? sent_seq : peer_seq;
                done_seq = target;
                ctrl_host_->done_seq.store(done_seq, std::memory_order_release);
                busy = true;
            }
            if ((int32_t)(big_sent_seq - big_done_seq) > 0 && (int32_t)(big_peer_seq - big_done_seq) > 0) {
                uint32_t target = ((int32_t)(big_sent_seq - big_peer_seq) <= 0) ? big_sent_seq : big_peer_seq;
                big_done_seq = target;
                ctrl_host_->big_done_seq.store(big_done_seq, std::memory_order_release);
                busy = true;
            }

            // Replenish receive queues AFTER releasing done_seq to the GPU.
            for (int r = 0; r < num_rails_; ++r) {
                int cnt = recv_cnt[r];
                if (cnt <= 0) continue;
                for (int i = 0; i < cnt; ++i) {
                    rwr_batch[i] = {};
                    rwr_batch[i].next = (i + 1 < cnt) ? &rwr_batch[i + 1] : nullptr;
                }
                ibv_recv_wr* bad_rwr = nullptr;
                if (ibv_post_recv(rails_[r].qp, &rwr_batch[0], &bad_rwr) != 0) {
                    fprintf(stderr, "[warpgrid-rdma] ibv_post_recv replenish failed on rail %d\n", r);
                    set_fault();
                    return;
                }
            }

            if (busy) {
                idle_iters = 0;
            } else {
                ++idle_iters;
#ifndef _WIN32
                if ((idle_iters & 4095ull) == 0ull && watch_fd_ >= 0) {
                    struct pollfd pfd{};
                    pfd.fd = watch_fd_;
                    pfd.events = POLLIN | POLLERR | POLLHUP;
                    if (::poll(&pfd, 1, 0) > 0) {
                        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                            fprintf(stderr, "[warpgrid-rdma] peer control socket closed/errored; aborting RDMA\n");
                            set_fault();
                            return;
                        }
                        if (pfd.revents & POLLIN) {
                            char peek = 0;
                            ssize_t pr = ::recv(watch_fd_, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
                            if (pr == 0) {
                                fprintf(stderr, "[warpgrid-rdma] peer control socket EOF; aborting RDMA\n");
                                set_fault();
                                return;
                            }
                        }
                    }
                }
#endif
                if (idle_iters < 2000000) {
#if defined(__aarch64__)
                    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
                    asm volatile("pause" ::: "memory");
#endif
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(50));
                }
            }
        }
    }

    static void destroy_rail(Rail& rl) {
        if (rl.qp) { ibv_destroy_qp(rl.qp); rl.qp = nullptr; }
        if (rl.cq) { ibv_destroy_cq(rl.cq); rl.cq = nullptr; }
        if (rl.send_mr) { ibv_dereg_mr(rl.send_mr); rl.send_mr = nullptr; }
        if (rl.recv_mr) { ibv_dereg_mr(rl.recv_mr); rl.recv_mr = nullptr; }
        if (rl.big_send_mr) { ibv_dereg_mr(rl.big_send_mr); rl.big_send_mr = nullptr; }
        if (rl.big_recv_mr) { ibv_dereg_mr(rl.big_recv_mr); rl.big_recv_mr = nullptr; }
        if (rl.pd) { ibv_dealloc_pd(rl.pd); rl.pd = nullptr; }
        if (rl.ctx) { ibv_close_device(rl.ctx); rl.ctx = nullptr; }
    }

public:
    ~DsTpRdmaAllReduce() { shutdown(); }

    bool active() const { return active_; }
    bool big_active() const { return active_ && big_active_; }
    bool faulted() const { return fault_.load(std::memory_order_acquire); }
    uint32_t max_elems() const { return kSlotElems; }
    uint32_t big_max_elems() const { return kBigBufElems; }
    uint16_t* send_dev() const { return send_dev_; }
    uint16_t* recv_dev() const { return recv_dev_; }
    uint16_t* big_send_dev(int buf) const { return big_send_dev_ + (size_t)buf * kBigBufElems; }
    uint16_t* big_recv_dev(int buf) const { return big_recv_dev_ + (size_t)buf * kBigBufElems; }
    uint32_t big_buf_byte_off(int buf) const { return (uint32_t)((size_t)buf * kBigBufBytes); }
    uint32_t* seq_dev() const { return d_seq_; }
    uint32_t* big_seq_dev() const { return d_big_seq_; }
    uint32_t* ctrl_elems_dev() const { return reinterpret_cast<uint32_t*>(&ctrl_dev_->doorbell_elems); }
    uint32_t* ctrl_doorbell_dev() const { return reinterpret_cast<uint32_t*>(&ctrl_dev_->doorbell_seq); }
    uint32_t* ctrl_done_dev() const { return reinterpret_cast<uint32_t*>(&ctrl_dev_->done_seq); }
    uint32_t* ctrl_abort_dev() const { return reinterpret_cast<uint32_t*>(&ctrl_dev_->abort_flag); }
    uint32_t* ctrl_big_doorbell_dev() const { return reinterpret_cast<uint32_t*>(&ctrl_dev_->big_doorbell_seq); }
    uint32_t* ctrl_big_done_dev() const { return reinterpret_cast<uint32_t*>(&ctrl_dev_->big_done_seq); }
    uint32_t* ctrl_big_jobs_dev() const { return ctrl_dev_->big_jobs; }

    void signal_abort() {
        if (ctrl_host_) ctrl_host_->abort_flag.store(1u, std::memory_order_release);
    }

    void shutdown() {
        if (ctrl_host_) ctrl_host_->abort_flag.store(1u, std::memory_order_release);
        stop_.store(true, std::memory_order_release);
        if (poller_.joinable()) poller_.join();
        active_ = false;
        big_active_ = false;
        num_rails_ = 0;
        for (int r = 0; r < kMaxRails; ++r) destroy_rail(rails_[r]);
        if (d_seq_) { cudaFree(d_seq_); d_seq_ = nullptr; }
        if (d_big_seq_) { cudaFree(d_big_seq_); d_big_seq_ = nullptr; }
        if (send_host_) { cudaFreeHost(send_host_); send_host_ = nullptr; send_dev_ = nullptr; }
        if (recv_host_) { cudaFreeHost(recv_host_); recv_host_ = nullptr; recv_dev_ = nullptr; }
        if (big_send_host_) { cudaFreeHost(big_send_host_); big_send_host_ = nullptr; big_send_dev_ = nullptr; }
        if (big_recv_host_) { cudaFreeHost(big_recv_host_); big_recv_host_ = nullptr; big_recv_dev_ = nullptr; }
        if (ctrl_host_) { cudaFreeHost(ctrl_host_); ctrl_host_ = nullptr; ctrl_dev_ = nullptr; }
    }

    bool init(DsTpControlLink& ctrl, int tp_size, int tp_rank) {
        if (tp_size != 2) return false;
        const char* env_en = std::getenv("WARPGRID_RDMA");
        bool disabled = (env_en && env_en[0] == '0');
        const char* env_single = std::getenv("WARPGRID_RDMA_SINGLE_RAIL");
        int max_rails = (env_single && env_single[0] == '1') ? 1 : kMaxRails;

        Handshake local_hs{};
        ibv_port_attr port_attrs[kMaxRails]{};
        int found_rails = 0;

        if (!disabled) {
            int num_devs = 0;
            ibv_device** dev_list = ibv_get_device_list(&num_devs);
            const char* want_dev = std::getenv("WARPGRID_IB_DEV");
            const char* env_gid = std::getenv("WARPGRID_IB_GID_IDX");
            for (int i = 0; dev_list && i < num_devs && found_rails < max_rails; ++i) {
                const char* name = ibv_get_device_name(dev_list[i]);
                if (want_dev && want_dev[0] && std::strcmp(want_dev, name) != 0) continue;
                ibv_context* c = ibv_open_device(dev_list[i]);
                if (!c) continue;
                ibv_port_attr pa{};
                if (ibv_query_port(c, 1, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) {
                    ibv_close_device(c);
                    continue;
                }
                int gid_idx = -1;
                if (env_gid && env_gid[0]) {
                    gid_idx = std::atoi(env_gid);
                } else {
                    int fallback_v4 = -1;
                    int limit = std::min<int>(pa.gid_tbl_len, 32);
                    for (int idx = 0; idx < limit; ++idx) {
                        ibv_gid g{};
                        if (ibv_query_gid(c, 1, idx, &g) != 0) continue;
                        if (!is_ipv4_mapped_gid(g)) continue;
                        fallback_v4 = idx;
                        if (is_roce_v2_gid(name, idx)) {
                            gid_idx = idx;
                            break;
                        }
                    }
                    if (gid_idx < 0) gid_idx = fallback_v4;
                }
                ibv_gid g{};
                if (gid_idx < 0 || ibv_query_gid(c, 1, gid_idx, &g) != 0) {
                    ibv_close_device(c);
                    continue;
                }
                rails_[found_rails].ctx = c;
                rails_[found_rails].gid_idx = gid_idx;
                rails_[found_rails].dev_name = name;
                port_attrs[found_rails] = pa;
                std::memcpy(local_hs.rails[found_rails].gid, g.raw, 16);
                found_rails++;
            }
            if (dev_list) ibv_free_device_list(dev_list);
        }

        if (found_rails > 0) {
            cudaError_t e1 = cudaHostAlloc(&send_host_, kArenaBytes, cudaHostAllocMapped);
            cudaError_t e2 = cudaHostAlloc(&recv_host_, kArenaBytes, cudaHostAllocMapped);
            cudaError_t e3 = cudaHostAlloc(&ctrl_host_, sizeof(CtrlBlock), cudaHostAllocMapped);
            cudaError_t e4 = cudaMalloc(&d_seq_, 2u * sizeof(uint32_t));
            if (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess && e4 == cudaSuccess) {
                std::memset(send_host_, 0, kArenaBytes);
                std::memset(recv_host_, 0, kArenaBytes);
                ctrl_host_->doorbell_seq.store(0, std::memory_order_relaxed);
                ctrl_host_->doorbell_elems.store(0, std::memory_order_relaxed);
                ctrl_host_->done_seq.store(0, std::memory_order_relaxed);
                ctrl_host_->abort_flag.store(0, std::memory_order_relaxed);
                ctrl_host_->big_doorbell_seq.store(0, std::memory_order_relaxed);
                ctrl_host_->big_done_seq.store(0, std::memory_order_relaxed);
                std::memset(ctrl_host_->big_jobs, 0, sizeof(ctrl_host_->big_jobs));
                cudaMemset(d_seq_, 0, 2u * sizeof(uint32_t));
                cudaHostGetDevicePointer(&send_dev_, send_host_, 0);
                cudaHostGetDevicePointer(&recv_dev_, recv_host_, 0);
                cudaHostGetDevicePointer(&ctrl_dev_, ctrl_host_, 0);

                const char* env_big = std::getenv("WARPGRID_RDMA_BIG");
                bool want_big = !(env_big && env_big[0] == '0');
                bool big_alloc_ok = false;
                if (want_big) {
                    cudaError_t eb1 = cudaHostAlloc(&big_send_host_, kBigArenaBytes, cudaHostAllocMapped);
                    cudaError_t eb2 = cudaHostAlloc(&big_recv_host_, kBigArenaBytes, cudaHostAllocMapped);
                    cudaError_t eb3 = cudaMalloc(&d_big_seq_, sizeof(uint32_t));
                    if (eb1 == cudaSuccess && eb2 == cudaSuccess && eb3 == cudaSuccess) {
                        std::memset(big_send_host_, 0, kBigArenaBytes);
                        std::memset(big_recv_host_, 0, kBigArenaBytes);
                        cudaMemset(d_big_seq_, 0, sizeof(uint32_t));
                        cudaHostGetDevicePointer(&big_send_dev_, big_send_host_, 0);
                        cudaHostGetDevicePointer(&big_recv_dev_, big_recv_host_, 0);
                        big_alloc_ok = true;
                    } else {
                        if (big_send_host_) { cudaFreeHost(big_send_host_); big_send_host_ = nullptr; }
                        if (big_recv_host_) { cudaFreeHost(big_recv_host_); big_recv_host_ = nullptr; }
                        if (d_big_seq_) { cudaFree(d_big_seq_); d_big_seq_ = nullptr; }
                    }
                }

                int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                int ready_rails = 0;
                for (int r = 0; r < found_rails; ++r) {
                    Rail& rl = rails_[r];
                    rl.pd = ibv_alloc_pd(rl.ctx);
                    rl.cq = rl.pd ? ibv_create_cq(rl.ctx, kCqDepth, nullptr, nullptr, 0) : nullptr;
                    rl.send_mr = rl.pd ? ibv_reg_mr(rl.pd, send_host_, kArenaBytes, access) : nullptr;
                    rl.recv_mr = rl.pd ? ibv_reg_mr(rl.pd, recv_host_, kArenaBytes, access) : nullptr;
                    if (rl.pd && big_alloc_ok) {
                        rl.big_send_mr = ibv_reg_mr(rl.pd, big_send_host_, kBigArenaBytes, access);
                        rl.big_recv_mr = ibv_reg_mr(rl.pd, big_recv_host_, kBigArenaBytes, access);
                    }
                    if (rl.pd && rl.cq && rl.send_mr && rl.recv_mr) {
                        ibv_qp_init_attr qia{};
                        qia.send_cq = rl.cq;
                        qia.recv_cq = rl.cq;
                        qia.qp_type = IBV_QPT_RC;
                        qia.cap.max_send_wr = 64;
                        qia.cap.max_recv_wr = kRqDepth;
                        qia.cap.max_send_sge = 1;
                        qia.cap.max_recv_sge = 1;
                        qia.cap.max_inline_data = 256;
                        rl.qp = ibv_create_qp(rl.pd, &qia);
                        if (rl.qp) {
                            rl.max_inline = qia.cap.max_inline_data;
                            local_hs.rails[r].recv_addr = reinterpret_cast<uint64_t>(recv_host_);
                            local_hs.rails[r].rkey = rl.recv_mr->rkey;
                            if (rl.big_send_mr && rl.big_recv_mr) {
                                local_hs.rails[r].big_recv_addr = reinterpret_cast<uint64_t>(big_recv_host_);
                                local_hs.rails[r].big_rkey = rl.big_recv_mr->rkey;
                                local_hs.rails[r].big_ok = 1;
                            }
                            local_hs.rails[r].qpn = rl.qp->qp_num;
                            local_hs.rails[r].psn = (uint32_t)(0x123456u + (uint32_t)tp_rank + (uint32_t)(r * 16));
                            local_hs.rails[r].lid = port_attrs[r].lid;
                            local_hs.rails[r].ok = 1;
                            local_hs.rails[r].mtu = (uint8_t)port_attrs[r].active_mtu;
                            ready_rails++;
                        }
                    }
                    if (!local_hs.rails[r].ok) break;
                }
                local_hs.num_rails = (uint8_t)ready_rails;
            }
        }

        Handshake peer_hs{};
        ctrl.exchange_peer(&local_hs, &peer_hs, sizeof(Handshake), tp_rank);
        int active_rails = std::min<int>((int)local_hs.num_rails, (int)peer_hs.num_rails);
        if (active_rails <= 0 || !local_hs.rails[0].ok || !peer_hs.rails[0].ok) {
            shutdown();
            return false;
        }
        // Only enable rail 1 if its IPv4 /24 subnet matches peer rail 1.
        if (active_rails == 2 && (!local_hs.rails[1].ok || !peer_hs.rails[1].ok ||
                                  !same_ipv4_subnet(local_hs.rails[1].gid, peer_hs.rails[1].gid))) {
            destroy_rail(rails_[1]);
            active_rails = 1;
        }
        for (int r = active_rails; r < kMaxRails; ++r) destroy_rail(rails_[r]);

        bool qp_ok = true;
        bool all_big_ok = true;
        for (int r = 0; r < active_rails && qp_ok; ++r) {
            Rail& rl = rails_[r];
            const RailInfo& lhs = local_hs.rails[r];
            const RailInfo& phs = peer_hs.rails[r];
            rl.peer_recv_addr = phs.recv_addr;
            rl.peer_rkey = phs.rkey;
            rl.peer_big_recv_addr = phs.big_recv_addr;
            rl.peer_big_rkey = phs.big_rkey;
            if (!lhs.big_ok || !phs.big_ok) all_big_ok = false;
            {
                ibv_qp_attr attr{};
                attr.qp_state = IBV_QPS_INIT;
                attr.pkey_index = 0;
                attr.port_num = 1;
                attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                int flags = IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS;
                if (ibv_modify_qp(rl.qp, &attr, flags) != 0) qp_ok = false;
            }
            if (qp_ok) {
                uint8_t negotiated_mtu = std::min<uint8_t>(lhs.mtu, phs.mtu);
                if (negotiated_mtu < (uint8_t)IBV_MTU_256 || negotiated_mtu > (uint8_t)IBV_MTU_4096) {
                    qp_ok = false;
                } else {
                    rl.negotiated_mtu = negotiated_mtu;
                    ibv_qp_attr attr{};
                    attr.qp_state = IBV_QPS_RTR;
                    attr.path_mtu = (ibv_mtu)negotiated_mtu;
                    attr.dest_qp_num = phs.qpn;
                    attr.rq_psn = phs.psn;
                    attr.max_dest_rd_atomic = 1;
                    attr.min_rnr_timer = 12;
                    attr.ah_attr.is_global = 1;
                    attr.ah_attr.dlid = phs.lid;
                    attr.ah_attr.sl = 0;
                    attr.ah_attr.src_path_bits = 0;
                    attr.ah_attr.port_num = 1;
                    std::memcpy(attr.ah_attr.grh.dgid.raw, phs.gid, 16);
                    attr.ah_attr.grh.sgid_index = (uint8_t)rl.gid_idx;
                    attr.ah_attr.grh.hop_limit = 64;
                    attr.ah_attr.grh.traffic_class = 0;
                    int flags = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
                    if (ibv_modify_qp(rl.qp, &attr, flags) != 0) qp_ok = false;
                }
            }
            if (qp_ok) {
                ibv_qp_attr attr{};
                attr.qp_state = IBV_QPS_RTS;
                attr.sq_psn = lhs.psn;
                attr.timeout = 14;
                attr.retry_cnt = 7;
                attr.rnr_retry = 7;
                attr.max_rd_atomic = 1;
                int flags = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                            IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
                if (ibv_modify_qp(rl.qp, &attr, flags) != 0) qp_ok = false;
            }
            if (qp_ok) {
                for (int i = 0; i < kRqDepth; ++i) {
                    ibv_recv_wr rwr{};
                    ibv_recv_wr* bad_rwr = nullptr;
                    if (ibv_post_recv(rl.qp, &rwr, &bad_rwr) != 0) { qp_ok = false; break; }
                }
            }
        }

        uint8_t local_rdy = qp_ok ? 1 : 0;
        uint8_t peer_rdy = 0;
        ctrl.exchange_peer(&local_rdy, &peer_rdy, 1, tp_rank);
        if (!local_rdy || !peer_rdy) {
            shutdown();
            return false;
        }

        num_rails_ = active_rails;
        big_active_ = all_big_ok && (big_send_dev_ != nullptr) && (big_recv_dev_ != nullptr) && (d_big_seq_ != nullptr);
        watch_fd_ = ctrl.primary_peer_fd();
        stop_.store(false, std::memory_order_relaxed);
        fault_.store(false, std::memory_order_relaxed);
        poller_ = std::thread([this]() {
#ifdef __linux__
            long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
            if (ncpu >= 2) {
                cpu_set_t cs;
                CPU_ZERO(&cs);
                CPU_SET((int)(ncpu - 1), &cs);
                pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
            }
#endif
            poll_loop();
        });
        active_ = true;
        if (num_rails_ == 2) {
            fprintf(stderr, "[warpgrid-ds-ep] Direct ibverbs Dual-Rail RDMA RC AllReduce active on %s (GID %d, MTU %d) + %s (GID %d, MTU %d), max_elems=%u\n",
                    rails_[0].dev_name.c_str(), rails_[0].gid_idx, (int)rails_[0].negotiated_mtu,
                    rails_[1].dev_name.c_str(), rails_[1].gid_idx, (int)rails_[1].negotiated_mtu, kSlotElems);
        } else {
            fprintf(stderr, "[warpgrid-ds-ep] Direct ibverbs RDMA RC AllReduce active on %s (GID %d, MTU %d, max_elems=%u)\n",
                    rails_[0].dev_name.c_str(), rails_[0].gid_idx, (int)rails_[0].negotiated_mtu, kSlotElems);
        }
        return true;
    }
};
#endif

class DsTpNcclComm {
    struct UniqueId { char internal[128]; };
    using CommHandle = void*;
    using Result = int;
    static constexpr int kNcclUint8 = 1;
    static constexpr int kNcclFloat32 = 7;
    static constexpr int kNcclBfloat16 = 9;
    static constexpr int kNcclSum = 0;

    using FnGetUniqueId = Result (*)(UniqueId*);
    using FnCommInitRank = Result (*)(CommHandle*, int, UniqueId, int);
    using FnCommDestroy = Result (*)(CommHandle);
    using FnCommAbort = Result (*)(CommHandle);
    using FnAllReduce = Result (*)(const void*, void*, size_t, int, int, CommHandle, DsGpuStream);
    using FnBroadcast = Result (*)(const void*, void*, size_t, int, int, CommHandle, DsGpuStream);
    using FnAllGather = Result (*)(const void*, void*, size_t, int, CommHandle, DsGpuStream);
    using FnGetErrorString = const char* (*)(Result);

    void* dl_ = nullptr;
    CommHandle comm_ = nullptr;
    FnGetUniqueId fn_get_uid_ = nullptr;
    FnCommInitRank fn_init_rank_ = nullptr;
    FnCommDestroy fn_destroy_ = nullptr;
    FnCommAbort fn_abort_ = nullptr;
    FnAllReduce fn_allreduce_ = nullptr;
    FnBroadcast fn_broadcast_ = nullptr;
    FnAllGather fn_allgather_ = nullptr;
    FnGetErrorString fn_err_str_ = nullptr;

    void check(Result r, const char* what) const {
        if (r != 0) {
            const char* msg = fn_err_str_ ? fn_err_str_(r) : "unknown NCCL error";
            throw std::runtime_error(std::string("NCCL ") + what + " failed: " + msg);
        }
    }

public:
    DsTpControlLink ctrl;
#ifdef WARPGRID_USE_IBVERBS
    DsTpRdmaAllReduce rdma;
#endif
    int tp_size = 1;
    int tp_rank = 0;

    ~DsTpNcclComm() { shutdown(); }

    bool is_faulted() const {
#ifdef WARPGRID_USE_IBVERBS
        return rdma.faulted();
#else
        return false;
#endif
    }

    void signal_abort() {
#ifdef WARPGRID_USE_IBVERBS
        rdma.signal_abort();
#endif
        if (comm_ && fn_abort_) {
            fn_abort_(comm_);
            comm_ = nullptr;
        }
    }

    void abort() {
        ctrl.close_all();
#ifdef WARPGRID_USE_IBVERBS
        rdma.shutdown();
#endif
        if (comm_) {
            if (fn_abort_) {
                fn_abort_(comm_);
            } else if (fn_destroy_) {
                fn_destroy_(comm_);
            }
            comm_ = nullptr;
        }
        if (dl_) {
            ::dlclose(dl_);
            dl_ = nullptr;
        }
    }

    void shutdown() {
        bool rdma_err = false;
#ifdef WARPGRID_USE_IBVERBS
        rdma_err = rdma.faulted();
        rdma.shutdown();
#endif
        if (comm_) {
            if (rdma_err && fn_abort_) {
                fn_abort_(comm_);
            } else if (fn_destroy_) {
                fn_destroy_(comm_);
            }
            comm_ = nullptr;
        }
        ctrl.close_all();
        if (dl_) {
            ::dlclose(dl_);
            dl_ = nullptr;
        }
    }

    void init(int size, int rank, const std::string& master_addr) {
        tp_size = size;
        tp_rank = rank;
        if (tp_size <= 1) return;

        std::string host;
        int port = 29500;
        if (!ds_parse_host_port(master_addr, host, port)) {
            throw std::runtime_error("Invalid --tp-master (expected HOST:PORT): " + master_addr);
        }

#if defined(WARPGRID_ROCM)
        const char* env_rccl = std::getenv("WARPGRID_RCCL_LIB");
        const char* env_lib = std::getenv("WARPGRID_NCCL_LIB");
        const char* candidates[] = {env_rccl, env_lib, "librccl.so.1", "librccl.so", "/opt/rocm/lib/librccl.so.1", "/opt/rocm/lib/librccl.so"};
#else
        const char* env_lib = std::getenv("WARPGRID_NCCL_LIB");
        const char* candidates[] = {env_lib, "libnccl.so.2", "libnccl.so"};
#endif
        for (const char* path : candidates) {
            if (!path || !path[0]) continue;
            dl_ = ::dlopen(path, RTLD_NOW | RTLD_GLOBAL);
            if (dl_) break;
        }
        if (!dl_) {
            throw std::runtime_error("Failed to dlopen libnccl.so.2 (set LD_LIBRARY_PATH or WARPGRID_NCCL_LIB)");
        }

        fn_get_uid_ = reinterpret_cast<FnGetUniqueId>(::dlsym(dl_, "ncclGetUniqueId"));
        fn_init_rank_ = reinterpret_cast<FnCommInitRank>(::dlsym(dl_, "ncclCommInitRank"));
        fn_destroy_ = reinterpret_cast<FnCommDestroy>(::dlsym(dl_, "ncclCommDestroy"));
        fn_abort_ = reinterpret_cast<FnCommAbort>(::dlsym(dl_, "ncclCommAbort"));
        fn_allreduce_ = reinterpret_cast<FnAllReduce>(::dlsym(dl_, "ncclAllReduce"));
        fn_broadcast_ = reinterpret_cast<FnBroadcast>(::dlsym(dl_, "ncclBroadcast"));
        fn_allgather_ = reinterpret_cast<FnAllGather>(::dlsym(dl_, "ncclAllGather"));
        fn_err_str_ = reinterpret_cast<FnGetErrorString>(::dlsym(dl_, "ncclGetErrorString"));
        if (!fn_get_uid_ || !fn_init_rank_ || !fn_destroy_ || !fn_allreduce_ || !fn_broadcast_ || !fn_allgather_) {
            throw std::runtime_error("Loaded libnccl is missing required NCCL symbols");
        }

        UniqueId uid{};
        if (tp_rank == 0) {
            check(fn_get_uid_(&uid), "ncclGetUniqueId");
            ctrl.listen_on(host, port);
            fprintf(stderr, "[warpgrid-ds-ep] Rank 0 listening on %s:%d for %d worker(s)...\n", host.c_str(), port, tp_size - 1);
            ctrl.accept_workers(tp_size);
            ctrl.broadcast_bytes(uid.internal, sizeof(uid.internal));
        } else {
            fprintf(stderr, "[warpgrid-ds-ep] Rank %d connecting to %s:%d...\n", tp_rank, host.c_str(), port);
            ctrl.connect_to(host, port, tp_rank);
            ctrl.recv_bytes(uid.internal, sizeof(uid.internal));
        }
        check(fn_init_rank_(&comm_, tp_size, uid, tp_rank), "ncclCommInitRank");
        fprintf(stderr, "[warpgrid-ds-ep] NCCL communicator initialized (rank %d/%d)\n", tp_rank, tp_size);
        if (tp_size == 2) {
#ifdef WARPGRID_USE_IBVERBS
            uint8_t local_cap = 1;
#else
            uint8_t local_cap = 0;
#endif
            uint8_t peer_cap = 0;
            ctrl.exchange_peer(&local_cap, &peer_cap, 1, tp_rank);
#ifdef WARPGRID_USE_IBVERBS
            if (local_cap && peer_cap) {
                if (!rdma.init(ctrl, tp_size, tp_rank)) {
                    fprintf(stderr, "[warpgrid-ds-ep] Direct ibverbs RDMA unavailable; using NCCL AllReduce\n");
                }
            } else {
                fprintf(stderr, "[warpgrid-ds-ep] Peer built without ibverbs; using NCCL AllReduce\n");
            }
#endif
        }
    }

    void allreduce_sum_f32(float* dev_buf, size_t count, DsGpuStream stream) const {
        if (tp_size <= 1 || count == 0) return;
        check(fn_allreduce_(dev_buf, dev_buf, count, kNcclFloat32, kNcclSum, comm_, stream), "ncclAllReduce");
    }

    void allreduce_sum_bf16(uint16_t* dev_buf, size_t count, DsGpuStream stream) const {
        if (tp_size <= 1 || count == 0) return;
        check(fn_allreduce_(dev_buf, dev_buf, count, kNcclBfloat16, kNcclSum, comm_, stream), "ncclAllReduce_bf16");
    }

    void broadcast_f32(float* dev_buf, size_t count, int root, DsGpuStream stream) const {
        if (tp_size <= 1 || count == 0) return;
        check(fn_broadcast_(dev_buf, dev_buf, count, kNcclFloat32, root, comm_, stream), "ncclBroadcast(f32)");
    }

    void broadcast_u8(void* dev_buf, size_t bytes, int root, DsGpuStream stream) const {
        if (tp_size <= 1 || bytes == 0) return;
        check(fn_broadcast_(dev_buf, dev_buf, bytes, kNcclUint8, root, comm_, stream), "ncclBroadcast(u8)");
    }

    void allgather_f32(const float* send_buf, float* recv_buf, size_t send_count, DsGpuStream stream) const {
        if (tp_size <= 1 || send_count == 0) return;
        check(fn_allgather_(send_buf, recv_buf, send_count, kNcclFloat32, comm_, stream), "ncclAllGather(f32)");
    }

    void allgather_u8(const void* send_buf, void* recv_buf, size_t send_bytes, DsGpuStream stream) const {
        if (tp_size <= 1 || send_bytes == 0) return;
        check(fn_allgather_(send_buf, recv_buf, send_bytes, kNcclUint8, comm_, stream), "ncclAllGather(u8)");
    }
};
#endif

template <typename BroadcastFn, typename SignalAbortFn, typename SyncFn, typename DestroyGraphsFn, typename ShutdownFn, typename AbortFn>
inline void teardown_tp_resources(
    bool should_broadcast,
    bool force_abort,
    BroadcastFn&& broadcast_shutdown,
    SignalAbortFn&& signal_abort,
    SyncFn&& sync_streams,
    DestroyGraphsFn&& destroy_graphs,
    ShutdownFn&& comm_shutdown,
    AbortFn&& comm_abort) {
    bool peer_gone = force_abort;
    if (should_broadcast) {
        try {
            broadcast_shutdown();
        } catch (...) {
            peer_gone = true;
        }
    }
    if (peer_gone) {
        signal_abort();
    }
    sync_streams();
    destroy_graphs();
    if (peer_gone) {
        comm_abort();
    } else {
        comm_shutdown();
    }
}

}
