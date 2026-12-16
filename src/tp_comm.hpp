#pragma once
#include "models/inkling/config.hpp"
#include "win32_compat.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifndef _WIN32
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

#ifndef WARPGRID_METAL
#include <cuda_runtime.h>
#include <dlfcn.h>
#if defined(__linux__) && __has_include(<infiniband/verbs.h>)
#include <infiniband/verbs.h>
#define WARPGRID_HAS_IBVERBS 1
#endif
#endif

namespace ink {

struct TpShardPlan {
    int tp_size = 1;
    int tp_rank = 0;
    int q_head_start = 0;
    int q_heads = 0;
    int kv_head_start = 0;
    int kv_heads = 0;
    int inter_start = 0;
    int inter_local = 0;

    static TpShardPlan make(const InklingConfig& cfg, int tp_size, int tp_rank) {
        if (tp_size < 1) throw std::runtime_error("tp_size must be >= 1");
        if (tp_rank < 0 || tp_rank >= tp_size) throw std::runtime_error("tp_rank out of range");
        if (cfg.num_attention_heads % tp_size != 0) {
            throw std::runtime_error("num_attention_heads not divisible by tp_size");
        }
        if (cfg.num_key_value_heads % tp_size != 0) {
            throw std::runtime_error("num_key_value_heads not divisible by tp_size");
        }
        if (cfg.intermediate_size % tp_size != 0) {
            throw std::runtime_error("intermediate_size not divisible by tp_size");
        }
        int inter_loc = cfg.intermediate_size / tp_size;
        if (tp_size > 1 && (inter_loc % 64 != 0)) {
            throw std::runtime_error("sharded intermediate_size must be divisible by 64 for NVFP4/MXFP8 alignment");
        }
        TpShardPlan p;
        p.tp_size = tp_size;
        p.tp_rank = tp_rank;
        p.q_heads = cfg.num_attention_heads / tp_size;
        p.q_head_start = tp_rank * p.q_heads;
        p.kv_heads = cfg.num_key_value_heads / tp_size;
        p.kv_head_start = tp_rank * p.kv_heads;
        p.inter_local = inter_loc;
        p.inter_start = tp_rank * p.inter_local;
        return p;
    }
};

enum class TpOp : int32_t {
    Shutdown = 0,
    ResetCache = 1,
    SetBlockTable = 2,
    SaveSnapshot = 3,
    RestoreSnapshot = 4,
    ForwardGreedy = 5,
    ForwardLogits = 6,
    ForwardVerifyGreedy = 7,
    ForwardBatchDecode = 8,
    ForwardBatchVerify = 9,
    RollbackConv = 10,
    CommitDspark = 11,
    PrepareSlotVision = 12,
    ClearSlotVision = 13,
    ForwardVerifySampled = 14,
    ForwardBatchVerifySampled = 15,
    ExportPrefixSsd = 16,
    ImportPrefixSsd = 17,
};

struct TpStepCmd {
    TpOp op = TpOp::Shutdown;
    int32_t T = 0;
    int32_t start_pos = 0;
    int32_t slot_id = 0;
    int32_t B = 0;
    int32_t L = 0;
    int32_t extra = 0;
    int32_t n_toks = 0;
    int32_t n_slots = 0;
    int32_t n_pos = 0;
};

class TpControlLink {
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
                throw std::runtime_error("TpControlLink send failed");
            }
#else
            ssize_t r = ::send(fd, p + sent, n - sent, flags);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("TpControlLink send failed");
            }
#endif
            if (r == 0) throw std::runtime_error("TpControlLink peer closed during send");
            sent += static_cast<size_t>(r);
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
                throw std::runtime_error("TpControlLink recv failed");
            }
#else
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("TpControlLink recv failed");
            }
#endif
            if (r == 0) throw std::runtime_error("TpControlLink peer closed during recv");
            got += static_cast<size_t>(r);
        }
    }

    static bool recv_all_until(socket_t fd, void* buf, size_t n,
                               std::chrono::steady_clock::time_point deadline) {
        uint8_t* p = static_cast<uint8_t*>(buf);
        size_t got = 0;
        while (got < n) {
            int rem_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(
                deadline - std::chrono::steady_clock::now()).count();
            if (rem_ms <= 0 || !wait_readable(fd, rem_ms)) return false;
#ifdef _WIN32
            int chunk = static_cast<int>(std::min<size_t>(n - got, 0x7fffffffULL));
            int r = ::recv(fd, reinterpret_cast<char*>(p + got), chunk, 0);
            if (r < 0) {
                if (WSAGetLastError() == WSAEINTR) continue;
                throw std::runtime_error("TpControlLink recv failed");
            }
#else
            ssize_t r = ::recv(fd, p + got, n - got, 0);
            if (r < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("TpControlLink recv failed");
            }
#endif
            if (r == 0) throw std::runtime_error("TpControlLink peer closed during recv");
            got += static_cast<size_t>(r);
        }
        return true;
    }

public:
    ~TpControlLink() { close_all(); }

    void close_all() {
        for (socket_t fd : peer_fds_) {
            if (fd != kInvalidSocket) ink::win32::close_socket(fd);
        }
        peer_fds_.clear();
        if (master_fd_ != kInvalidSocket) { ink::win32::close_socket(master_fd_); master_fd_ = kInvalidSocket; }
        if (listen_fd_ != kInvalidSocket) { ink::win32::close_socket(listen_fd_); listen_fd_ = kInvalidSocket; }
    }

    int listen_on(const std::string& host, int port) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (listen_fd_ == kInvalidSocket) throw std::runtime_error("TpControlLink socket failed");
        int one = 1;
        ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (host.empty() || host == "0.0.0.0") {
            addr.sin_addr.s_addr = htonl(INADDR_ANY);
        } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("TpControlLink invalid bind host: " + host);
        }
        if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error("TpControlLink bind failed on port " + std::to_string(port));
        }
        if (::listen(listen_fd_, 16) != 0) throw std::runtime_error("TpControlLink listen failed");
        socklen_t len = sizeof(addr);
        if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &len) != 0) {
            throw std::runtime_error("TpControlLink getsockname failed");
        }
        return ntohs(addr.sin_port);
    }

    int listen_ephemeral(const std::string& host = "127.0.0.1") {
        return listen_on(host, 0);
    }

    struct TpHello {
        int32_t rank = -1;
        int32_t tp_size = 0;
    };

    static int default_accept_timeout_ms() {
        if (const char* ev = std::getenv("WARPGRID_TP_ACCEPT_TIMEOUT_MS"); ev && ev[0] != '\0') {
            int v = std::atoi(ev);
            if (v > 0) return v;
        }
        return 60000;
    }

    static int default_startup_timeout_ms() {
        if (const char* ev = std::getenv("WARPGRID_TP_STARTUP_TIMEOUT_MS"); ev && ev[0] != '\0') {
            int v = std::atoi(ev);
            if (v > 0) return v;
        }
        return 600000;
    }

    static bool wait_readable(socket_t fd, int timeout_ms) {
        if (timeout_ms < 0) return true;
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        while (true) {
            auto now = std::chrono::steady_clock::now();
            int rem = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            if (rem < 0) rem = 0;
#ifdef _WIN32
            int r = ::WSAPoll(&pfd, 1, rem);
#else
            int r = ::poll(&pfd, 1, rem);
#endif
            if (r > 0) return true;
            if (r == 0) return false;
#ifndef _WIN32
            if (errno == EINTR) continue;
#endif
            return false;
        }
    }

    void accept_workers(int tp_size, int accept_timeout_ms = -1) {
        const int timeout_ms = (accept_timeout_ms > 0) ? accept_timeout_ms : default_accept_timeout_ms();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        peer_fds_.assign(static_cast<size_t>(tp_size - 1), kInvalidSocket);
        for (int i = 0; i < tp_size - 1; ++i) {
            auto now = std::chrono::steady_clock::now();
            int rem_ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
            if (rem_ms <= 0 || !wait_readable(listen_fd_, rem_ms)) {
                close_all();
                throw std::runtime_error("TpControlLink timed out waiting for worker " +
                                         std::to_string(i + 1) + "/" + std::to_string(tp_size - 1));
            }
            socket_t fd = ::accept(listen_fd_, nullptr, nullptr);
            if (fd == kInvalidSocket) {
                close_all();
                throw std::runtime_error("TpControlLink accept failed");
            }
            set_nodelay(fd);
            auto now_h = std::chrono::steady_clock::now();
            auto hello_deadline = std::min(deadline, now_h + std::chrono::milliseconds(5000));
            TpHello hello{};
            try {
                if (!recv_all_until(fd, &hello, sizeof(hello), hello_deadline)) {
                    throw std::runtime_error("TpControlLink timed out waiting for worker hello");
                }
                int32_t master_tp = tp_size;
                send_all(fd, &master_tp, sizeof(master_tp));
            } catch (...) {
                ink::win32::close_socket(fd);
                close_all();
                throw;
            }
            if (hello.tp_size > 0 && hello.tp_size != tp_size) {
                ink::win32::close_socket(fd);
                close_all();
                throw std::runtime_error("TpControlLink world-size mismatch: master tp_size=" +
                                         std::to_string(tp_size) + " vs worker tp_size=" +
                                         std::to_string(hello.tp_size));
            }
            if (hello.rank < 1 || hello.rank >= tp_size ||
                peer_fds_[static_cast<size_t>(hello.rank - 1)] != kInvalidSocket) {
                ink::win32::close_socket(fd);
                close_all();
                throw std::runtime_error("TpControlLink invalid worker rank " + std::to_string(hello.rank) +
                                         " for tp_size=" + std::to_string(tp_size));
            }
            peer_fds_[static_cast<size_t>(hello.rank - 1)] = fd;
        }
    }

    void connect_to(const std::string& host, int port, int32_t rank,
                    int max_retries = 300, int expected_tp_size = 0, int handshake_timeout_ms = -1) {
#ifdef _WIN32
        ink::win32::ensure_winsock();
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(port));
        if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("TpControlLink invalid master host: " + host);
        }
        const int hs_timeout = (handshake_timeout_ms > 0) ? handshake_timeout_ms : default_accept_timeout_ms();
        for (int attempt = 0; attempt < max_retries; ++attempt) {
            socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
            if (fd == kInvalidSocket) throw std::runtime_error("TpControlLink worker socket failed");
            if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
                set_nodelay(fd);
                master_fd_ = fd;
                TpHello hello{rank, expected_tp_size};
                send_all(master_fd_, &hello, sizeof(hello));
                auto hs_deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(hs_timeout);
                int32_t master_tp = 0;
                if (!recv_all_until(master_fd_, &master_tp, sizeof(master_tp), hs_deadline)) {
                    close_all();
                    throw std::runtime_error("TpControlLink timed out waiting for master world-size handshake");
                }
                if (expected_tp_size > 0 && master_tp != expected_tp_size) {
                    close_all();
                    throw std::runtime_error("TpControlLink world-size mismatch: worker tp_size=" +
                                             std::to_string(expected_tp_size) + " vs master tp_size=" +
                                             std::to_string(master_tp));
                }
                return;
            }
            ink::win32::close_socket(fd);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        throw std::runtime_error("TpControlLink timed out connecting to " + host + ":" + std::to_string(port));
    }

    // Dedicated startup boolean OR negotiation across all ranks with model-load-appropriate deadline.
    // Throws and closes control link on timeout or disconnect (never conflates error with out_any=true).
    void sync_startup_bool_or(int tp_size, int tp_rank, bool local_val, bool& out_any, int timeout_ms = -1) {
        if (tp_size <= 1) {
            out_any = local_val;
            return;
        }
        const int eff_timeout = (timeout_ms > 0) ? timeout_ms : default_startup_timeout_ms();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout);
        if (tp_rank == 0) {
            uint8_t any = local_val ? 1u : 0u;
            for (size_t i = 0; i < peer_fds_.size(); ++i) {
                socket_t fd = peer_fds_[i];
                uint8_t peer_val = 0;
                try {
                    if (fd == kInvalidSocket || !recv_all_until(fd, &peer_val, 1, deadline)) {
                        close_all();
                        throw std::runtime_error("TpControlLink startup bool OR timed out waiting for worker " +
                                                 std::to_string(i + 1));
                    }
                } catch (...) {
                    close_all();
                    throw;
                }
                if (peer_val != 0u) any = 1u;
            }
            for (socket_t fd : peer_fds_) {
                try {
                    send_all(fd, &any, 1);
                } catch (...) {
                    close_all();
                    throw;
                }
            }
            for (size_t i = 0; i < peer_fds_.size(); ++i) {
                socket_t fd = peer_fds_[i];
                uint8_t ack = 0u;
                try {
                    if (fd == kInvalidSocket || !recv_all_until(fd, &ack, 1, deadline) || ack != 1u) {
                        throw std::runtime_error("TpControlLink startup bool OR missing ack from worker " +
                                                 std::to_string(i + 1));
                    }
                } catch (...) {
                    close_all();
                    throw;
                }
            }
            out_any = (any != 0u);
        } else {
            uint8_t my_val = local_val ? 1u : 0u;
            uint8_t any = 0u;
            uint8_t ack = 1u;
            try {
                send_all(master_fd_, &my_val, 1);
                if (!recv_all_until(master_fd_, &any, 1, deadline)) {
                    throw std::runtime_error("TpControlLink startup bool OR timed out waiting for master");
                }
                send_all(master_fd_, &ack, 1);
            } catch (...) {
                close_all();
                throw;
            }
            out_any = (any != 0u);
        }
    }

    // Dedicated startup integer MIN negotiation across all ranks (e.g. prefix-cache snapshot
    // capacity so heterogeneous or unequally loaded TP GPUs agree on the same snapshot count).
    void sync_startup_int_min(int tp_size, int tp_rank, int32_t local_val, int32_t& out_min, int timeout_ms = -1) {
        if (tp_size <= 1) {
            out_min = local_val;
            return;
        }
        const int eff_timeout = (timeout_ms > 0) ? timeout_ms : default_startup_timeout_ms();
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(eff_timeout);
        if (tp_rank == 0) {
            int32_t agreed = local_val;
            for (size_t i = 0; i < peer_fds_.size(); ++i) {
                socket_t fd = peer_fds_[i];
                int32_t peer_val = 0;
                try {
                    if (fd == kInvalidSocket || !recv_all_until(fd, &peer_val, sizeof(peer_val), deadline)) {
                        close_all();
                        throw std::runtime_error("TpControlLink startup int MIN timed out waiting for worker " +
                                                 std::to_string(i + 1));
                    }
                } catch (...) {
                    close_all();
                    throw;
                }
                if (peer_val < agreed) agreed = peer_val;
            }
            for (socket_t fd : peer_fds_) {
                try {
                    send_all(fd, &agreed, sizeof(agreed));
                } catch (...) {
                    close_all();
                    throw;
                }
            }
            for (size_t i = 0; i < peer_fds_.size(); ++i) {
                socket_t fd = peer_fds_[i];
                uint8_t ack = 0u;
                try {
                    if (fd == kInvalidSocket || !recv_all_until(fd, &ack, 1, deadline) || ack != 1u) {
                        throw std::runtime_error("TpControlLink startup int MIN missing ack from worker " +
                                                 std::to_string(i + 1));
                    }
                } catch (...) {
                    close_all();
                    throw;
                }
            }
            out_min = agreed;
        } else {
            int32_t agreed = 0;
            uint8_t ack = 1u;
            try {
                send_all(master_fd_, &local_val, sizeof(local_val));
                if (!recv_all_until(master_fd_, &agreed, sizeof(agreed), deadline)) {
                    throw std::runtime_error("TpControlLink startup int MIN timed out waiting for master");
                }
                send_all(master_fd_, &ack, 1);
            } catch (...) {
                close_all();
                throw;
            }
            out_min = agreed;
        }
    }

    // Bounded all-ranks status barrier before entering blocking GPU collectives.
    // Returns true iff every rank reported local_ok == true within timeout_ms.
    bool sync_step_status(int tp_size, int tp_rank, bool local_ok, int timeout_ms = 5000) {
        if (tp_size <= 1) return local_ok;
        if (tp_rank == 0) {
            bool all_ok = local_ok;
            for (size_t i = 0; i < peer_fds_.size(); ++i) {
                socket_t fd = peer_fds_[i];
                if (fd == kInvalidSocket || !wait_readable(fd, timeout_ms)) {
                    all_ok = false;
                    continue;
                }
                uint8_t peer_ok = 0;
                try {
                    recv_all(fd, &peer_ok, 1);
                    if (peer_ok == 0) all_ok = false;
                } catch (...) {
                    all_ok = false;
                }
            }
            uint8_t verdict = all_ok ? 1u : 0u;
            for (socket_t fd : peer_fds_) {
                if (fd == kInvalidSocket) continue;
                try {
                    send_all(fd, &verdict, 1);
                } catch (...) {
                    all_ok = false;
                }
            }
            return all_ok;
        } else {
            uint8_t my_ok = local_ok ? 1u : 0u;
            try {
                send_all(master_fd_, &my_ok, 1);
            } catch (...) {
                return false;
            }
            if (!wait_readable(master_fd_, timeout_ms)) return false;
            uint8_t verdict = 0;
            try {
                recv_all(master_fd_, &verdict, 1);
            } catch (...) {
                return false;
            }
            return verdict != 0u;
        }
    }

    void sync_bool_and(int tp_size, int tp_rank, bool local_ok, bool& out_all_ok) {
        if (tp_size <= 1) {
            out_all_ok = local_ok;
            return;
        }
        if (tp_rank == 0) {
            bool all_ok = local_ok;
            for (socket_t fd : peer_fds_) {
                uint8_t peer_ok = 0;
                recv_all(fd, &peer_ok, 1);
                if (peer_ok == 0u) all_ok = false;
            }
            uint8_t verdict = all_ok ? 1u : 0u;
            for (socket_t fd : peer_fds_) {
                send_all(fd, &verdict, 1);
            }
            out_all_ok = all_ok;
        } else {
            uint8_t my_ok = local_ok ? 1u : 0u;
            send_all(master_fd_, &my_ok, 1);
            uint8_t verdict = 0;
            recv_all(master_fd_, &verdict, 1);
            out_all_ok = (verdict != 0u);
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

    void recv_from_worker(int worker_idx, void* buf, size_t n) {
        recv_all(peer_fds_[static_cast<size_t>(worker_idx)], buf, n);
    }

    socket_t primary_peer_fd() const {
        if (!peer_fds_.empty()) return peer_fds_[0];
        return master_fd_;
    }

    void broadcast_cmd(const TpStepCmd& cmd,
                       const std::vector<int32_t>& toks,
                       const std::vector<int32_t>& slots,
                       const std::vector<int32_t>& pos,
                       const void* extra = nullptr,
                       size_t extra_bytes = 0) {
        TpStepCmd wire = cmd;
        wire.n_toks = static_cast<int32_t>(toks.size());
        wire.n_slots = static_cast<int32_t>(slots.size());
        wire.n_pos = static_cast<int32_t>(pos.size());
        size_t total = sizeof(wire) + toks.size() * sizeof(int32_t) +
                       slots.size() * sizeof(int32_t) + pos.size() * sizeof(int32_t) + extra_bytes;
        std::vector<uint8_t> pkt(total);
        size_t off = 0;
        std::memcpy(pkt.data() + off, &wire, sizeof(wire)); off += sizeof(wire);
        if (!toks.empty()) { std::memcpy(pkt.data() + off, toks.data(), toks.size() * sizeof(int32_t)); off += toks.size() * sizeof(int32_t); }
        if (!slots.empty()) { std::memcpy(pkt.data() + off, slots.data(), slots.size() * sizeof(int32_t)); off += slots.size() * sizeof(int32_t); }
        if (!pos.empty()) { std::memcpy(pkt.data() + off, pos.data(), pos.size() * sizeof(int32_t)); off += pos.size() * sizeof(int32_t); }
        if (extra && extra_bytes > 0) { std::memcpy(pkt.data() + off, extra, extra_bytes); }
        for (socket_t fd : peer_fds_) {
            send_all(fd, pkt.data(), pkt.size());
        }
    }

    void recv_cmd(TpStepCmd& cmd,
                  std::vector<int32_t>& toks,
                  std::vector<int32_t>& slots,
                  std::vector<int32_t>& pos) {
        recv_all(master_fd_, &cmd, sizeof(cmd));
        toks.resize(static_cast<size_t>(std::max(0, cmd.n_toks)));
        slots.resize(static_cast<size_t>(std::max(0, cmd.n_slots)));
        pos.resize(static_cast<size_t>(std::max(0, cmd.n_pos)));
        if (!toks.empty()) recv_all(master_fd_, toks.data(), toks.size() * sizeof(int32_t));
        if (!slots.empty()) recv_all(master_fd_, slots.data(), slots.size() * sizeof(int32_t));
        if (!pos.empty()) recv_all(master_fd_, pos.data(), pos.size() * sizeof(int32_t));
    }
};

inline bool parse_host_port(const std::string& spec, std::string& host, int& port) {
    auto colon = spec.rfind(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 >= spec.size()) return false;
    host = spec.substr(0, colon);
    try {
        port = std::stoi(spec.substr(colon + 1));
    } catch (...) {
        return false;
    }
    return port > 0 && port <= 65535;
}

struct alignas(64) RdmaCtrlBlock {
    uint32_t req_tag;
    uint32_t bytes;
    uint32_t slot;
    uint32_t pad0[13];
    uint32_t done_tag;
    uint32_t error_flag;
    uint32_t pad1[14];
    uint32_t gpu_seq;
    uint32_t pad2[15];
};

inline bool tp_can_capture_graph(int tp_size, bool has_gpu_rdma, int tokens, int hidden_size, size_t max_bytes) {
    if (tp_size <= 1) return true;
    if (tp_size != 2 || !has_gpu_rdma) return false;
    if (tokens <= 0 || hidden_size <= 0) return false;
    return static_cast<size_t>(tokens) * static_cast<size_t>(hidden_size) * 2 <= max_bytes;
}

#ifndef WARPGRID_METAL
void launch_rdma_allreduce_bf16(
    void* buf,
    void* d_send_buf,
    const void* d_recv_buf,
    RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream);

void launch_rdma_allreduce_f32(
    void* buf,
    void* d_send_buf,
    const void* d_recv_buf,
    RdmaCtrlBlock* d_ctrl,
    size_t count,
    size_t slot_bytes,
    cudaStream_t stream);
#endif

#ifdef WARPGRID_HAS_IBVERBS
class TpRdmaDirect {
    static constexpr size_t kSlotBytes = 524288;

    struct Endpoint {
        uint64_t recv_addr;
        uint32_t recv_rkey;
        uint32_t qpn;
        uint16_t lid;
        uint8_t active_mtu;
        uint8_t pad;
        uint8_t gid[16];
    };

    using FnGetDevList = ibv_device** (*)(int*);
    using FnFreeDevList = void (*)(ibv_device**);
    using FnGetDevName = const char* (*)(ibv_device*);
    using FnOpenDev = ibv_context* (*)(ibv_device*);
    using FnCloseDev = int (*)(ibv_context*);
    using FnAllocPd = ibv_pd* (*)(ibv_context*);
    using FnDeallocPd = int (*)(ibv_pd*);
    using FnCreateCq = ibv_cq* (*)(ibv_context*, int, void*, ibv_comp_channel*, int);
    using FnDestroyCq = int (*)(ibv_cq*);
    using FnCreateQp = ibv_qp* (*)(ibv_pd*, ibv_qp_init_attr*);
    using FnModifyQp = int (*)(ibv_qp*, ibv_qp_attr*, int);
    using FnDestroyQp = int (*)(ibv_qp*);
    using FnRegMr = ibv_mr* (*)(ibv_pd*, void*, size_t, int);
    using FnDeregMr = int (*)(ibv_mr*);
    using FnQueryGid = int (*)(ibv_context*, uint8_t, int, ibv_gid*);
    using FnQueryPortCompat = int (*)(ibv_context*, uint8_t, void*, size_t);
    using FnQueryPortLegacy = int (*)(ibv_context*, uint8_t, ibv_port_attr*);

    void* dl_ = nullptr;
    ibv_context* ctx_ = nullptr;
    ibv_pd* pd_ = nullptr;
    ibv_cq* cq_ = nullptr;
    ibv_qp* qp_ = nullptr;
    ibv_mr* send_mr_ = nullptr;
    ibv_mr* recv_mr_ = nullptr;
    uint8_t* send_buf_ = nullptr;
    uint8_t* recv_buf_ = nullptr;
    void* d_send_buf_ = nullptr;
    void* d_recv_buf_ = nullptr;
    RdmaCtrlBlock* ctrl_host_ = nullptr;
    RdmaCtrlBlock* ctrl_dev_ = nullptr;
    uint64_t peer_recv_addr_ = 0;
    uint32_t peer_recv_rkey_ = 0;
    uint32_t seq_ = 0;
    uint32_t max_send_tag_ = 0;
    uint32_t max_recv_tag_ = 0;
    bool ready_ = false;
    bool gpu_driven_ = false;
    int watch_fd_ = -1;
    std::atomic<bool> stop_{false};
    std::thread poller_;

    static bool exchange_agree(int tp_rank, TpControlLink& ctrl, uint8_t local_ok) {
        uint8_t peer_ok = 0;
        if (tp_rank == 0) {
            ctrl.broadcast_bytes(&local_ok, 1);
            ctrl.recv_from_worker(0, &peer_ok, 1);
        } else {
            ctrl.recv_bytes(&peer_ok, 1);
            ctrl.send_to_master(&local_ok, 1);
        }
        return (local_ok != 0) && (peer_ok != 0);
    }

    FnCloseDev fn_close_dev_ = nullptr;
    FnDeallocPd fn_dealloc_pd_ = nullptr;
    FnDestroyCq fn_destroy_cq_ = nullptr;
    FnDestroyQp fn_destroy_qp_ = nullptr;
    FnDeregMr fn_dereg_mr_ = nullptr;

    static inline float bf16_to_f32(uint16_t b) {
        uint32_t u = static_cast<uint32_t>(b) << 16;
        float f;
        std::memcpy(&f, &u, 4);
        return f;
    }

    static inline uint16_t f32_to_bf16_rne(float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        uint32_t lsb = (u >> 16) & 1u;
        u += 0x7FFFu + lsb;
        return static_cast<uint16_t>(u >> 16);
    }

    void post_recv_one() {
        ibv_recv_wr wr{};
        ibv_recv_wr* bad = nullptr;
        wr.wr_id = 0x2000;
        ibv_post_recv(qp_, &wr, &bad);
    }

    static inline void cpu_relax() {
#if defined(__aarch64__)
        asm volatile("yield" ::: "memory");
#elif defined(__x86_64__)
        asm volatile("pause" ::: "memory");
#else
        std::this_thread::yield();
#endif
    }

    void poller_loop() {
        uint32_t expected = 1;
        uint32_t idle_spins = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            uint32_t req = __atomic_load_n(&ctrl_host_->req_tag, __ATOMIC_ACQUIRE);
            if (static_cast<int32_t>(req - expected) < 0) {
                if (idle_spins < 2000000u) {
                    ++idle_spins;
                    cpu_relax();
                } else {
                    std::this_thread::sleep_for(std::chrono::microseconds(100));
                }
                continue;
            }
            idle_spins = 0;
            uint32_t bytes = ctrl_host_->bytes;
            uint32_t slot = ctrl_host_->slot & 1u;
            uint32_t tag = expected;
            uint8_t* sptr = send_buf_ + static_cast<size_t>(slot) * kSlotBytes;

            ibv_sge sge{};
            sge.addr = reinterpret_cast<uint64_t>(sptr);
            sge.length = bytes;
            sge.lkey = send_mr_->lkey;

            ibv_send_wr wr{};
            wr.wr_id = static_cast<uint64_t>(tag);
            wr.sg_list = &sge;
            wr.num_sge = 1;
            wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
            wr.send_flags = IBV_SEND_SIGNALED;
            wr.imm_data = htonl(tag);
            wr.wr.rdma.remote_addr = peer_recv_addr_ + static_cast<size_t>(slot) * kSlotBytes;
            wr.wr.rdma.rkey = peer_recv_rkey_;
            ibv_send_wr* bad = nullptr;
            if (ibv_post_send(qp_, &wr, &bad) != 0) {
                __atomic_store_n(&ctrl_host_->error_flag, 1u, __ATOMIC_RELEASE);
                return;
            }

            ibv_wc wcs[4];
            uint32_t req_send_tag = tag - 1u;
            uint32_t idle_polls = 0u;
            while (static_cast<int32_t>(max_send_tag_ - req_send_tag) < 0 ||
                   static_cast<int32_t>(max_recv_tag_ - tag) < 0) {
                if (stop_.load(std::memory_order_acquire)) {
                    __atomic_store_n(&ctrl_host_->error_flag, 4u, __ATOMIC_RELEASE);
                    return;
                }
                int n = ibv_poll_cq(cq_, 4, wcs);
                if (n < 0) {
                    __atomic_store_n(&ctrl_host_->error_flag, 2u, __ATOMIC_RELEASE);
                    return;
                }
                if (n == 0) {
                    if ((++idle_polls & 4095u) == 0u && watch_fd_ >= 0) {
                        struct pollfd pfd{};
                        pfd.fd = watch_fd_;
                        pfd.events = POLLIN | POLLERR | POLLHUP;
                        if (::poll(&pfd, 1, 0) > 0) {
                            if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
                                __atomic_store_n(&ctrl_host_->error_flag, 5u, __ATOMIC_RELEASE);
                                return;
                            }
                            if (pfd.revents & POLLIN) {
                                char peek = 0;
                                ssize_t pr = ::recv(watch_fd_, &peek, 1, MSG_PEEK | MSG_DONTWAIT);
                                if (pr == 0) {
                                    __atomic_store_n(&ctrl_host_->error_flag, 5u, __ATOMIC_RELEASE);
                                    return;
                                }
                            }
                        }
                    }
                    continue;
                }
                idle_polls = 0u;
                for (int i = 0; i < n; ++i) {
                    if (wcs[i].status != IBV_WC_SUCCESS) {
                        __atomic_store_n(&ctrl_host_->error_flag, 3u, __ATOMIC_RELEASE);
                        return;
                    }
                    if (wcs[i].opcode == IBV_WC_RDMA_WRITE) {
                        uint32_t stag = static_cast<uint32_t>(wcs[i].wr_id);
                        if (static_cast<int32_t>(stag - max_send_tag_) > 0) max_send_tag_ = stag;
                    } else if (wcs[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                        uint32_t rtag = ntohl(wcs[i].imm_data);
                        if (static_cast<int32_t>(rtag - max_recv_tag_) > 0) max_recv_tag_ = rtag;
                        post_recv_one();
                    }
                }
            }

            __atomic_store_n(&ctrl_host_->done_tag, tag, __ATOMIC_RELEASE);
            expected++;
        }
    }

public:
    bool active() const { return ready_; }
    bool gpu_driven() const { return ready_ && gpu_driven_; }
    static constexpr size_t max_bytes() { return kSlotBytes; }
    void* d_send_buf() const { return d_send_buf_; }
    const void* d_recv_buf() const { return d_recv_buf_; }
    RdmaCtrlBlock* ctrl_dev() const { return ctrl_dev_; }

    void check_health() const {
        if (gpu_driven_ && ctrl_host_ &&
            __atomic_load_n(&ctrl_host_->error_flag, __ATOMIC_ACQUIRE) != 0u) {
            throw std::runtime_error("Direct RDMA poller error");
        }
    }

    void shutdown() {
        ready_ = false;
        gpu_driven_ = false;
        stop_.store(true, std::memory_order_release);
        if (poller_.joinable()) poller_.join();
        if (qp_ && fn_destroy_qp_) { fn_destroy_qp_(qp_); qp_ = nullptr; }
        if (send_mr_ && fn_dereg_mr_) { fn_dereg_mr_(send_mr_); send_mr_ = nullptr; }
        if (recv_mr_ && fn_dereg_mr_) { fn_dereg_mr_(recv_mr_); recv_mr_ = nullptr; }
        if (cq_ && fn_destroy_cq_) { fn_destroy_cq_(cq_); cq_ = nullptr; }
        if (pd_ && fn_dealloc_pd_) { fn_dealloc_pd_(pd_); pd_ = nullptr; }
        if (ctx_ && fn_close_dev_) { fn_close_dev_(ctx_); ctx_ = nullptr; }
        if (ctrl_host_) { cudaFreeHost(ctrl_host_); ctrl_host_ = nullptr; ctrl_dev_ = nullptr; }
        if (send_buf_) { cudaFreeHost(send_buf_); send_buf_ = nullptr; d_send_buf_ = nullptr; }
        if (recv_buf_) { cudaFreeHost(recv_buf_); recv_buf_ = nullptr; d_recv_buf_ = nullptr; }
        if (dl_) { ::dlclose(dl_); dl_ = nullptr; }
    }

    bool init(int tp_rank, TpControlLink& ctrl) {
        const char* env_en = std::getenv("WARPGRID_RDMA_DIRECT");
        uint8_t local_ready = 1;
        if (env_en && env_en[0] == '0') local_ready = 0;

        FnGetDevList fn_get_devs = nullptr;
        FnFreeDevList fn_free_devs = nullptr;
        FnGetDevName fn_dev_name = nullptr;
        FnOpenDev fn_open = nullptr;
        FnAllocPd fn_alloc_pd = nullptr;
        FnCreateCq fn_create_cq = nullptr;
        FnCreateQp fn_create_qp = nullptr;
        FnModifyQp fn_modify_qp = nullptr;
        FnRegMr fn_reg_mr = nullptr;
        FnQueryGid fn_query_gid = nullptr;
        FnQueryPortCompat fn_query_port_compat = nullptr;
        FnQueryPortLegacy fn_query_port_legacy = nullptr;

        if (local_ready) {
            dl_ = ::dlopen("libibverbs.so.1", RTLD_NOW);
            if (!dl_) local_ready = 0;
        }
        if (local_ready) {
            fn_get_devs = reinterpret_cast<FnGetDevList>(::dlsym(dl_, "ibv_get_device_list"));
            fn_free_devs = reinterpret_cast<FnFreeDevList>(::dlsym(dl_, "ibv_free_device_list"));
            fn_dev_name = reinterpret_cast<FnGetDevName>(::dlsym(dl_, "ibv_get_device_name"));
            fn_open = reinterpret_cast<FnOpenDev>(::dlsym(dl_, "ibv_open_device"));
            fn_close_dev_ = reinterpret_cast<FnCloseDev>(::dlsym(dl_, "ibv_close_device"));
            fn_alloc_pd = reinterpret_cast<FnAllocPd>(::dlsym(dl_, "ibv_alloc_pd"));
            fn_dealloc_pd_ = reinterpret_cast<FnDeallocPd>(::dlsym(dl_, "ibv_dealloc_pd"));
            fn_create_cq = reinterpret_cast<FnCreateCq>(::dlsym(dl_, "ibv_create_cq"));
            fn_destroy_cq_ = reinterpret_cast<FnDestroyCq>(::dlsym(dl_, "ibv_destroy_cq"));
            fn_create_qp = reinterpret_cast<FnCreateQp>(::dlsym(dl_, "ibv_create_qp"));
            fn_modify_qp = reinterpret_cast<FnModifyQp>(::dlsym(dl_, "ibv_modify_qp"));
            fn_destroy_qp_ = reinterpret_cast<FnDestroyQp>(::dlsym(dl_, "ibv_destroy_qp"));
            fn_reg_mr = reinterpret_cast<FnRegMr>(::dlsym(dl_, "ibv_reg_mr"));
            fn_dereg_mr_ = reinterpret_cast<FnDeregMr>(::dlsym(dl_, "ibv_dereg_mr"));
            fn_query_gid = reinterpret_cast<FnQueryGid>(::dlsym(dl_, "ibv_query_gid"));
            fn_query_port_compat = reinterpret_cast<FnQueryPortCompat>(::dlsym(dl_, "___ibv_query_port"));
            if (!fn_query_port_compat) {
                fn_query_port_legacy = reinterpret_cast<FnQueryPortLegacy>(::dlsym(dl_, "ibv_query_port"));
            }
            if (!fn_get_devs || !fn_free_devs || !fn_dev_name || !fn_open || !fn_alloc_pd ||
                !fn_create_cq || !fn_create_qp || !fn_modify_qp || !fn_reg_mr || !fn_query_gid) {
                local_ready = 0;
            }
        }

        const char* picked_name = nullptr;
        int gid_idx = 3;
        if (const char* env_gid = std::getenv("NCCL_IB_GID_INDEX")) gid_idx = std::atoi(env_gid);
        ibv_gid local_gid{};
        ibv_port_attr pattr{};
        ibv_mtu mtu = IBV_MTU_4096;

        if (local_ready) {
            int n_devs = 0;
            ibv_device** devs = fn_get_devs(&n_devs);
            if (!devs || n_devs <= 0) {
                if (devs) fn_free_devs(devs);
                local_ready = 0;
            } else {
                const char* want_hca = std::getenv("NCCL_IB_HCA");
                ibv_device* picked = nullptr;
                if (want_hca && want_hca[0]) {
                    std::string spec(want_hca);
                    if (spec[0] == '=') spec.erase(0, 1);
                    auto comma = spec.find(',');
                    if (comma != std::string::npos) spec.resize(comma);
                    auto colon = spec.find(':');
                    if (colon != std::string::npos) spec.resize(colon);
                    for (int i = 0; i < n_devs; ++i) {
                        const char* nm = fn_dev_name(devs[i]);
                        if (nm && spec == nm) { picked = devs[i]; break; }
                    }
                } else {
                    picked = devs[0];
                }
                if (!picked) {
                    fn_free_devs(devs);
                    local_ready = 0;
                } else {
                    picked_name = fn_dev_name(picked);
                    ctx_ = fn_open(picked);
                    fn_free_devs(devs);
                    if (!ctx_) local_ready = 0;
                }
            }
        }

        if (local_ready) {
            if (fn_query_gid(ctx_, 1, gid_idx, &local_gid) != 0) local_ready = 0;
            if (local_ready) {
                int prc = -1;
                if (fn_query_port_compat) prc = fn_query_port_compat(ctx_, 1, &pattr, sizeof(pattr));
                else if (fn_query_port_legacy) prc = fn_query_port_legacy(ctx_, 1, &pattr);
                if (prc == 0) mtu = pattr.active_mtu;
            }
        }
        if (local_ready) {
            pd_ = fn_alloc_pd(ctx_);
            cq_ = pd_ ? fn_create_cq(ctx_, 32, nullptr, nullptr, 0) : nullptr;
            if (!pd_ || !cq_) local_ready = 0;
        }
        if (local_ready) {
            if (cudaHostAlloc(&send_buf_, 2 * kSlotBytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc(&recv_buf_, 2 * kSlotBytes, cudaHostAllocMapped) != cudaSuccess ||
                cudaHostAlloc(&ctrl_host_, sizeof(RdmaCtrlBlock), cudaHostAllocMapped) != cudaSuccess) {
                local_ready = 0;
            } else {
                std::memset(send_buf_, 0, 2 * kSlotBytes);
                std::memset(recv_buf_, 0, 2 * kSlotBytes);
                std::memset(ctrl_host_, 0, sizeof(RdmaCtrlBlock));
                int access = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
                send_mr_ = fn_reg_mr(pd_, send_buf_, 2 * kSlotBytes, access);
                recv_mr_ = fn_reg_mr(pd_, recv_buf_, 2 * kSlotBytes, access);
                if (!send_mr_ || !recv_mr_) local_ready = 0;
            }
        }
        if (local_ready) {
            ibv_qp_init_attr qinit{};
            qinit.send_cq = cq_;
            qinit.recv_cq = cq_;
            qinit.qp_type = IBV_QPT_RC;
            qinit.cap.max_send_wr = 16;
            qinit.cap.max_recv_wr = 16;
            qinit.cap.max_send_sge = 1;
            qinit.cap.max_recv_sge = 1;
            qinit.cap.max_inline_data = 256;
            qp_ = fn_create_qp(pd_, &qinit);
            if (!qp_) local_ready = 0;
        }
        if (local_ready) {
            ibv_qp_attr attr{};
            attr.qp_state = IBV_QPS_INIT;
            attr.pkey_index = 0;
            attr.port_num = 1;
            attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE;
            if (fn_modify_qp(qp_, &attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                local_ready = 0;
            }
        }

        if (!exchange_agree(tp_rank, ctrl, local_ready)) {
            shutdown();
            return false;
        }

        for (int i = 0; i < 8; ++i) post_recv_one();

        Endpoint local_ep{};
        local_ep.recv_addr = reinterpret_cast<uint64_t>(recv_buf_);
        local_ep.recv_rkey = recv_mr_->rkey;
        local_ep.qpn = qp_->qp_num;
        local_ep.lid = pattr.lid;
        local_ep.active_mtu = static_cast<uint8_t>(mtu);
        std::memcpy(local_ep.gid, local_gid.raw, 16);

        Endpoint peer_ep{};
        if (tp_rank == 0) {
            ctrl.broadcast_bytes(&local_ep, sizeof(local_ep));
            ctrl.recv_from_worker(0, &peer_ep, sizeof(peer_ep));
        } else {
            ctrl.recv_bytes(&peer_ep, sizeof(peer_ep));
            ctrl.send_to_master(&local_ep, sizeof(local_ep));
        }

        uint8_t rts_ok = 1;
        ibv_mtu path_mtu = (peer_ep.active_mtu > 0 && peer_ep.active_mtu < static_cast<uint8_t>(mtu))
            ? static_cast<ibv_mtu>(peer_ep.active_mtu) : mtu;
        ibv_qp_attr attr{};
        attr.qp_state = IBV_QPS_RTR;
        attr.path_mtu = path_mtu;
        attr.dest_qp_num = peer_ep.qpn;
        attr.rq_psn = 0;
        attr.max_dest_rd_atomic = 1;
        attr.min_rnr_timer = 12;
        attr.ah_attr.is_global = 1;
        attr.ah_attr.port_num = 1;
        attr.ah_attr.dlid = peer_ep.lid;
        attr.ah_attr.grh.sgid_index = static_cast<uint8_t>(gid_idx);
        attr.ah_attr.grh.hop_limit = 64;
        std::memcpy(attr.ah_attr.grh.dgid.raw, peer_ep.gid, 16);
        int rtr_mask = IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                       IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER;
        if (fn_modify_qp(qp_, &attr, rtr_mask) != 0) rts_ok = 0;

        if (rts_ok) {
            std::memset(&attr, 0, sizeof(attr));
            attr.qp_state = IBV_QPS_RTS;
            attr.timeout = 14;
            attr.retry_cnt = 7;
            attr.rnr_retry = 7;
            attr.sq_psn = 0;
            attr.max_rd_atomic = 1;
            int rts_mask = IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                           IBV_QP_RNR_RETRY | IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC;
            if (fn_modify_qp(qp_, &attr, rts_mask) != 0) rts_ok = 0;
        }

        if (!exchange_agree(tp_rank, ctrl, rts_ok)) {
            shutdown();
            return false;
        }

        peer_recv_addr_ = peer_ep.recv_addr;
        peer_recv_rkey_ = peer_ep.recv_rkey;
        max_send_tag_ = 0;
        max_recv_tag_ = 0;
        seq_ = 0;
        gpu_driven_ = false;
        const char* env_gd = std::getenv("WARPGRID_RDMA_GPU_DRIVEN");
        bool want_gd = !(env_gd && env_gd[0] == '0');
        if (want_gd &&
            cudaHostGetDevicePointer(&d_send_buf_, send_buf_, 0) == cudaSuccess &&
            cudaHostGetDevicePointer(&d_recv_buf_, recv_buf_, 0) == cudaSuccess &&
            cudaHostGetDevicePointer(&ctrl_dev_, ctrl_host_, 0) == cudaSuccess) {
            watch_fd_ = static_cast<int>(ctrl.primary_peer_fd());
            stop_.store(false, std::memory_order_release);
            poller_ = std::thread(&TpRdmaDirect::poller_loop, this);
            gpu_driven_ = true;
        }
        ready_ = true;
        fprintf(stderr, "[warpgrid-tp] Direct RoCE RDMA AllReduce active on %s (gid=%d, rank=%d, gpu_driven=%d)\n",
                picked_name ? picked_name : "ib0", gid_idx, tp_rank, gpu_driven_ ? 1 : 0);
        return true;
    }

    void allreduce_bf16_sum(void* buf, size_t count, cudaStream_t stream) {
        if (gpu_driven_) {
            if (__atomic_load_n(&ctrl_host_->error_flag, __ATOMIC_ACQUIRE) != 0) {
                throw std::runtime_error("Direct RDMA poller error");
            }
            launch_rdma_allreduce_bf16(buf, d_send_buf_, d_recv_buf_, ctrl_dev_, count, kSlotBytes, stream);
            return;
        }
        size_t bytes = count * 2;
        size_t slot = static_cast<size_t>(seq_ & 1u);
        uint32_t tag = ++seq_;
        uint8_t* sptr = send_buf_ + slot * kSlotBytes;
        uint8_t* rptr = recv_buf_ + slot * kSlotBytes;

        cudaMemcpyAsync(sptr, buf, bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(sptr);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = send_mr_->lkey;

        ibv_send_wr wr{};
        wr.wr_id = static_cast<uint64_t>(tag);
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.imm_data = htonl(tag);
        wr.wr.rdma.remote_addr = peer_recv_addr_ + slot * kSlotBytes;
        wr.wr.rdma.rkey = peer_recv_rkey_;
        ibv_send_wr* bad = nullptr;
        if (ibv_post_send(qp_, &wr, &bad) != 0) {
            throw std::runtime_error("Direct RDMA ibv_post_send failed");
        }

        ibv_wc wcs[4];
        while (static_cast<int32_t>(max_send_tag_ - tag) < 0 ||
               static_cast<int32_t>(max_recv_tag_ - tag) < 0) {
            int n = ibv_poll_cq(cq_, 4, wcs);
            if (n < 0) throw std::runtime_error("Direct RDMA ibv_poll_cq failed");
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    throw std::runtime_error("Direct RDMA WC error: " + std::to_string(wcs[i].status));
                }
                if (wcs[i].opcode == IBV_WC_RDMA_WRITE) {
                    uint32_t stag = static_cast<uint32_t>(wcs[i].wr_id);
                    if (static_cast<int32_t>(stag - max_send_tag_) > 0) max_send_tag_ = stag;
                } else if (wcs[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                    uint32_t rtag = ntohl(wcs[i].imm_data);
                    if (static_cast<int32_t>(rtag - max_recv_tag_) > 0) max_recv_tag_ = rtag;
                    post_recv_one();
                }
            }
        }

        uint16_t* s16 = reinterpret_cast<uint16_t*>(sptr);
        const uint16_t* r16 = reinterpret_cast<const uint16_t*>(rptr);
        for (size_t i = 0; i < count; ++i) {
            s16[i] = f32_to_bf16_rne(bf16_to_f32(s16[i]) + bf16_to_f32(r16[i]));
        }
        cudaMemcpyAsync(buf, sptr, bytes, cudaMemcpyHostToDevice, stream);
    }

    void allreduce_f32_sum(void* buf, size_t count, cudaStream_t stream) {
        if (gpu_driven_) {
            if (__atomic_load_n(&ctrl_host_->error_flag, __ATOMIC_ACQUIRE) != 0) {
                throw std::runtime_error("Direct RDMA poller error");
            }
            launch_rdma_allreduce_f32(buf, d_send_buf_, d_recv_buf_, ctrl_dev_, count, kSlotBytes, stream);
            return;
        }
        size_t bytes = count * 4;
        size_t slot = static_cast<size_t>(seq_ & 1u);
        uint32_t tag = ++seq_;
        uint8_t* sptr = send_buf_ + slot * kSlotBytes;
        uint8_t* rptr = recv_buf_ + slot * kSlotBytes;

        cudaMemcpyAsync(sptr, buf, bytes, cudaMemcpyDeviceToHost, stream);
        cudaStreamSynchronize(stream);

        ibv_sge sge{};
        sge.addr = reinterpret_cast<uint64_t>(sptr);
        sge.length = static_cast<uint32_t>(bytes);
        sge.lkey = send_mr_->lkey;

        ibv_send_wr wr{};
        wr.wr_id = static_cast<uint64_t>(tag);
        wr.sg_list = &sge;
        wr.num_sge = 1;
        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
        wr.send_flags = IBV_SEND_SIGNALED;
        wr.imm_data = htonl(tag);
        wr.wr.rdma.remote_addr = peer_recv_addr_ + slot * kSlotBytes;
        wr.wr.rdma.rkey = peer_recv_rkey_;
        ibv_send_wr* bad = nullptr;
        if (ibv_post_send(qp_, &wr, &bad) != 0) {
            throw std::runtime_error("Direct RDMA ibv_post_send failed");
        }

        ibv_wc wcs[4];
        while (static_cast<int32_t>(max_send_tag_ - tag) < 0 ||
               static_cast<int32_t>(max_recv_tag_ - tag) < 0) {
            int n = ibv_poll_cq(cq_, 4, wcs);
            if (n < 0) throw std::runtime_error("Direct RDMA ibv_poll_cq failed");
            for (int i = 0; i < n; ++i) {
                if (wcs[i].status != IBV_WC_SUCCESS) {
                    throw std::runtime_error("Direct RDMA WC error: " + std::to_string(wcs[i].status));
                }
                if (wcs[i].opcode == IBV_WC_RDMA_WRITE) {
                    uint32_t stag = static_cast<uint32_t>(wcs[i].wr_id);
                    if (static_cast<int32_t>(stag - max_send_tag_) > 0) max_send_tag_ = stag;
                } else if (wcs[i].opcode == IBV_WC_RECV_RDMA_WITH_IMM) {
                    uint32_t rtag = ntohl(wcs[i].imm_data);
                    if (static_cast<int32_t>(rtag - max_recv_tag_) > 0) max_recv_tag_ = rtag;
                    post_recv_one();
                }
            }
        }

        float* sf = reinterpret_cast<float*>(sptr);
        const float* rf = reinterpret_cast<const float*>(rptr);
        for (size_t i = 0; i < count; ++i) {
            sf[i] += rf[i];
        }
        cudaMemcpyAsync(buf, sptr, bytes, cudaMemcpyHostToDevice, stream);
    }
};
#endif

#ifndef WARPGRID_METAL
class TpNcclComm {
    struct UniqueId { char internal[128]; };
    using CommHandle = void*;
    using Result = int;
    static constexpr int kNcclFloat32 = 7;
    static constexpr int kNcclBfloat16 = 9;
    static constexpr int kNcclSum = 0;

    using FnGetUniqueId = Result (*)(UniqueId*);
    using FnCommInitRank = Result (*)(CommHandle*, int, UniqueId, int);
    using FnCommDestroy = Result (*)(CommHandle);
    using FnCommAbort = Result (*)(CommHandle);
    using FnAllReduce = Result (*)(const void*, void*, size_t, int, int, CommHandle, cudaStream_t);
    using FnAllGather = Result (*)(const void*, void*, size_t, int, CommHandle, cudaStream_t);
    using FnGroupOp = Result (*)();
    using FnGetErrorString = const char* (*)(Result);

    void* dl_ = nullptr;
    CommHandle comm_ = nullptr;
    FnGetUniqueId fn_get_uid_ = nullptr;
    FnCommInitRank fn_init_rank_ = nullptr;
    FnCommDestroy fn_destroy_ = nullptr;
    FnCommAbort fn_abort_ = nullptr;
    FnAllReduce fn_allreduce_ = nullptr;
    FnAllGather fn_allgather_ = nullptr;
    FnGroupOp fn_group_start_ = nullptr;
    FnGroupOp fn_group_end_ = nullptr;
    FnGetErrorString fn_err_str_ = nullptr;
#ifdef WARPGRID_HAS_IBVERBS
    mutable TpRdmaDirect rdma_;
#endif

    void check(Result r, const char* what) const {
        if (r != 0) {
            const char* msg = fn_err_str_ ? fn_err_str_(r) : "unknown NCCL error";
            throw std::runtime_error(std::string("NCCL ") + what + " failed: " + msg);
        }
    }

public:
    TpControlLink ctrl;
    int tp_size = 1;
    int tp_rank = 0;

    ~TpNcclComm() { shutdown(); }

    void abort() {
        ctrl.close_all();
#ifdef WARPGRID_HAS_IBVERBS
        rdma_.shutdown();
#endif
        if (comm_) {
            if (fn_abort_) fn_abort_(comm_);
            else if (fn_destroy_) fn_destroy_(comm_);
            comm_ = nullptr;
        }
    }

    void shutdown() {
#ifdef WARPGRID_HAS_IBVERBS
        rdma_.shutdown();
#endif
        if (comm_ && fn_destroy_) {
            fn_destroy_(comm_);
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
        if (!parse_host_port(master_addr, host, port)) {
            throw std::runtime_error("Invalid --tp-master (expected HOST:PORT): " + master_addr);
        }

        const char* env_lib = std::getenv("WARPGRID_NCCL_LIB");
        const char* candidates[] = {env_lib, "libnccl.so.2", "libnccl.so"};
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
        fn_allgather_ = reinterpret_cast<FnAllGather>(::dlsym(dl_, "ncclAllGather"));
        fn_group_start_ = reinterpret_cast<FnGroupOp>(::dlsym(dl_, "ncclGroupStart"));
        fn_group_end_ = reinterpret_cast<FnGroupOp>(::dlsym(dl_, "ncclGroupEnd"));
        fn_err_str_ = reinterpret_cast<FnGetErrorString>(::dlsym(dl_, "ncclGetErrorString"));
        if (!fn_get_uid_ || !fn_init_rank_ || !fn_destroy_ || !fn_allreduce_ || !fn_allgather_) {
            throw std::runtime_error("Loaded libnccl is missing required NCCL symbols");
        }

        UniqueId uid{};
        if (tp_rank == 0) {
            check(fn_get_uid_(&uid), "ncclGetUniqueId");
            ctrl.listen_on(host, port);
            fprintf(stderr, "[warpgrid-tp] Rank 0 listening on %s:%d for %d worker(s)...\n", host.c_str(), port, tp_size - 1);
            ctrl.accept_workers(tp_size);
            ctrl.broadcast_bytes(uid.internal, sizeof(uid.internal));
        } else {
            fprintf(stderr, "[warpgrid-tp] Rank %d connecting to %s:%d...\n", tp_rank, host.c_str(), port);
            ctrl.connect_to(host, port, tp_rank, 300, tp_size);
            ctrl.recv_bytes(uid.internal, sizeof(uid.internal));
        }

        ::setenv("NCCL_MAX_NCHANNELS", "4", 0);
        ::setenv("NCCL_ASYNC_ERROR_HANDLING", "1", 0);
        check(fn_init_rank_(&comm_, tp_size, uid, tp_rank), "ncclCommInitRank");
        void* d_warm = nullptr;
        if (cudaMalloc(&d_warm, 64) == cudaSuccess && d_warm) {
            cudaMemset(d_warm, 0, 64);
            allreduce_bf16_sum(d_warm, 16, nullptr);
            cudaDeviceSynchronize();
            cudaFree(d_warm);
        }
        fprintf(stderr, "[warpgrid-tp] NCCL communicator initialized (rank %d / %d)\n", tp_rank, tp_size);
        if (tp_size == 2) {
#ifdef WARPGRID_HAS_IBVERBS
            rdma_.init(tp_rank, ctrl);
#else
            uint8_t local_ok = 0, peer_ok = 0;
            if (tp_rank == 0) {
                ctrl.broadcast_bytes(&local_ok, 1);
                ctrl.recv_from_worker(0, &peer_ok, 1);
            } else {
                ctrl.recv_bytes(&peer_ok, 1);
                ctrl.send_to_master(&local_ok, 1);
            }
#endif
        }
    }

    bool has_gpu_rdma() const {
#ifdef WARPGRID_HAS_IBVERBS
        return rdma_.gpu_driven();
#else
        return false;
#endif
    }

    bool get_gpu_rdma_ptrs(void*& d_send, const void*& d_recv, RdmaCtrlBlock*& d_ctrl, size_t& slot_bytes) const {
#ifdef WARPGRID_HAS_IBVERBS
        if (tp_size == 2 && rdma_.gpu_driven()) {
            rdma_.check_health();
            d_send = rdma_.d_send_buf();
            d_recv = rdma_.d_recv_buf();
            d_ctrl = rdma_.ctrl_dev();
            slot_bytes = TpRdmaDirect::max_bytes();
            return true;
        }
#endif
        (void)d_send; (void)d_recv; (void)d_ctrl; (void)slot_bytes;
        return false;
    }

    bool can_capture_graph(int tokens, int hidden_size) const {
#ifdef WARPGRID_HAS_IBVERBS
        return tp_can_capture_graph(tp_size, rdma_.gpu_driven(), tokens, hidden_size, TpRdmaDirect::max_bytes());
#else
        return tp_can_capture_graph(tp_size, false, tokens, hidden_size, 0);
#endif
    }

    void check_health() const {
#ifdef WARPGRID_HAS_IBVERBS
        rdma_.check_health();
#endif
    }

    void allreduce_bf16_sum(void* buf, size_t count, cudaStream_t stream) const {
        if (tp_size <= 1 || !comm_) return;
#ifdef WARPGRID_HAS_IBVERBS
        if (rdma_.active() && count * 2 <= TpRdmaDirect::max_bytes()) {
            rdma_.allreduce_bf16_sum(buf, count, stream);
            return;
        }
#endif
        check(fn_allreduce_(buf, buf, count, kNcclBfloat16, kNcclSum, comm_, stream), "ncclAllReduce");
    }

    void allreduce_f32_sum(void* buf, size_t count, cudaStream_t stream) const {
        if (tp_size <= 1 || !comm_) return;
#ifdef WARPGRID_HAS_IBVERBS
        if (rdma_.active() && count * 4 <= TpRdmaDirect::max_bytes()) {
            rdma_.allreduce_f32_sum(buf, count, stream);
            return;
        }
#endif
        check(fn_allreduce_(buf, buf, count, kNcclFloat32, kNcclSum, comm_, stream), "ncclAllReduce(f32)");
    }

    void allgather_bf16(const void* sendbuf, void* recvbuf, size_t send_count, cudaStream_t stream) const {
        if (tp_size <= 1 || !comm_) return;
        check(fn_allgather_(sendbuf, recvbuf, send_count, kNcclBfloat16, comm_, stream), "ncclAllGather(bf16)");
    }

    void allgather_bf16_rows(const void* sendbuf, void* recvbuf, int rows, size_t local_cols, cudaStream_t stream) const {
        if (tp_size <= 1 || !comm_ || rows <= 0) return;
        if (rows == 1) {
            allgather_bf16(sendbuf, recvbuf, local_cols, stream);
            return;
        }
        const auto* src = static_cast<const uint16_t*>(sendbuf);
        auto* dst = static_cast<uint16_t*>(recvbuf);
        const size_t full_cols = local_cols * static_cast<size_t>(tp_size);
        if (fn_group_start_ && fn_group_end_) check(fn_group_start_(), "ncclGroupStart");
        for (int r = 0; r < rows; ++r) {
            check(fn_allgather_(src + static_cast<size_t>(r) * local_cols,
                                dst + static_cast<size_t>(r) * full_cols,
                                local_cols, kNcclBfloat16, comm_, stream), "ncclAllGather(bf16 row)");
        }
        if (fn_group_start_ && fn_group_end_) check(fn_group_end_(), "ncclGroupEnd");
    }
};
#endif

}
