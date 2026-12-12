#pragma once
#include "json.hpp"
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <limits>
#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <io.h>
#include <process.h>
#include <fcntl.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/file.h>
#include <sys/types.h>
#include <unistd.h>
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#endif
#if defined(__APPLE__)
#include <sys/sysctl.h>
#include <sys/types.h>
#endif

namespace ink {

inline std::string sanitize_instance(const std::string& s) {
    std::string out;
    for (unsigned char c : s) {
        if (std::isalnum(c) || c == '-' || c == '_' || c == '.') out.push_back((char)c);
        else out.push_back('_');
    }
    if (out.empty()) out = "default";
    return out;
}

struct LifecyclePaths {
    std::string dir;
    std::string instance;
    LifecyclePaths(std::string d, std::string i) : dir(std::move(d)), instance(sanitize_instance(i)) {}
    std::string pid_file() const { return dir + "/" + instance + ".pid"; }
    std::string log_file() const { return dir + "/" + instance + ".log"; }
    std::string state_file() const { return dir + "/" + instance + ".state.json"; }
};

inline std::string default_state_dir() {
    const char* home = std::getenv("HOME");
    if (home && home[0] != '\0') return std::string(home) + "/.warpgrid";
#if defined(_WIN32)
    const char* profile = std::getenv("USERPROFILE");
    if (profile && profile[0] != '\0') return std::string(profile) + "/.warpgrid";
    const char* local_app = std::getenv("LOCALAPPDATA");
    if (local_app && local_app[0] != '\0') return std::string(local_app) + "/warpgrid";
#endif
    return ".warpgrid";
}

inline void ensure_state_dir(const std::string& dir) {
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
#if !defined(_WIN32)
    ::chmod(dir.c_str(), 0700);
#endif
}

inline bool pid_alive(int pid) {
    if (pid <= 0) return false;
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return GetLastError() == ERROR_ACCESS_DENIED;
    DWORD code = 0;
    bool alive = (GetExitCodeProcess(h, &code) != 0) && (code == STILL_ACTIVE);
    CloseHandle(h);
    return alive;
#else
    if (::kill(pid, 0) == 0) return true;
    return errno == EPERM;
#endif
}

inline bool terminate_pid(int pid, bool force = false) {
    if (pid <= 0) return false;
#if defined(_WIN32)
    (void)force;
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD)pid);
    if (!h) return false;
    bool ok = TerminateProcess(h, 1) != 0;
    CloseHandle(h);
    return ok;
#else
    return ::kill(pid, force ? SIGKILL : SIGTERM) == 0;
#endif
}

inline long long process_start_epoch(int pid) {
#if defined(__linux__)
    // /proc/<pid>/stat: field 22 is starttime in clock ticks since boot; unique per process
    // instance and stable for the process lifetime, unlike epoch which only has 1s resolution.
    std::ifstream f(std::string("/proc/") + std::to_string(pid) + "/stat");
    if (!f) return 0;
    std::string line;
    if (!std::getline(f, line)) return 0;
    size_t rparen = line.rfind(')');
    if (rparen == std::string::npos || rparen + 2 >= line.size()) return 0;
    // fields after ')' start at field 3; starttime is field 22, so index 19
    std::stringstream ss(line.substr(rparen + 2));
    std::string tok;
    long long starttime = 0;
    for (int i = 3; i <= 22; ++i) {
        if (!(ss >> tok)) return 0;
        if (i == 22) {
            try { starttime = std::atoll(tok.c_str()); } catch (...) { return 0; }
        }
    }
    return starttime;
#elif defined(__APPLE__)
    int mib[4] = {CTL_KERN, KERN_PROC, KERN_PROC_PID, pid};
    struct kinfo_proc kp{};
    size_t len = sizeof(kp);
    if (::sysctl(mib, 4, &kp, &len, nullptr, 0) == 0 && len > 0) {
        return (long long)kp.kp_proc.p_starttime.tv_sec;
    }
#elif defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, (DWORD)pid);
    if (!h) return 0;
    FILETIME ft_create{}, ft_exit{}, ft_kernel{}, ft_user{};
    long long out = 0;
    if (GetProcessTimes(h, &ft_create, &ft_exit, &ft_kernel, &ft_user)) {
        ULARGE_INTEGER ui{};
        ui.LowPart = ft_create.dwLowDateTime;
        ui.HighPart = ft_create.dwHighDateTime;
        out = (long long)(ui.QuadPart / 10000000ULL); // seconds since 1601-01-01
    }
    CloseHandle(h);
    return out;
#endif
    return 0;
}

inline bool process_matches(int pid, long long expected_start_epoch) {
    if (pid <= 0 || expected_start_epoch <= 0) return false;
    long long actual = process_start_epoch(pid);
    if (actual <= 0) return false; // cannot verify identity; refuse to match
    // On Linux, process_start_epoch returns clock ticks since boot which is not
    // epoch-compatible; the stored value must have been recorded with the same
    // method (see start path). Compare exactly. On Darwin, fall back to a 5s window.
#if defined(__linux__)
    return actual == expected_start_epoch;
#else
    long long diff = actual - expected_start_epoch;
    if (diff < 0) diff = -diff;
    return diff <= 5;
#endif
}

inline bool read_pid_file(const std::string& path, int& out_pid) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    std::getline(f, line);
    try {
        out_pid = std::stoi(line);
    } catch (...) {
        return false;
    }
    return out_pid > 0;
}

inline bool write_pid_file(const std::string& path, int pid) {
    std::ofstream f(path);
    if (!f) return false;
    f << pid << "\n";
    if (!f.good()) return false;
#if !defined(_WIN32)
    ::chmod(path.c_str(), 0600);
#endif
    return true;
}

inline void remove_file_quiet(const std::string& path) {
    std::error_code ec;
    std::filesystem::remove(path, ec);
}

// RAII lock on <instance>.lock; serializes lifecycle operations per instance.
#if defined(_WIN32)
struct InstanceLock {
    HANDLE handle = INVALID_HANDLE_VALUE;
    InstanceLock() = default;
    InstanceLock(const std::string& dir, const std::string& instance) {
        const std::string lock_path = dir + "/" + instance + ".lock";
        handle = CreateFileA(lock_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                             FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                             OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (handle != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            if (!LockFileEx(handle, LOCKFILE_EXCLUSIVE_LOCK, 0, MAXDWORD, MAXDWORD, &ov)) {
                CloseHandle(handle);
                handle = INVALID_HANDLE_VALUE;
            }
        }
    }
    ~InstanceLock() { release(); }
    InstanceLock(const InstanceLock&) = delete;
    InstanceLock& operator=(const InstanceLock&) = delete;
    InstanceLock(InstanceLock&& o) noexcept : handle(o.handle) { o.handle = INVALID_HANDLE_VALUE; }
    InstanceLock& operator=(InstanceLock&& o) noexcept {
        if (this != &o) { release(); handle = o.handle; o.handle = INVALID_HANDLE_VALUE; }
        return *this;
    }
    bool valid() const { return handle != INVALID_HANDLE_VALUE; }
    void close_child() { release(); }
    void release() {
        if (handle != INVALID_HANDLE_VALUE) {
            OVERLAPPED ov{};
            UnlockFileEx(handle, 0, MAXDWORD, MAXDWORD, &ov);
            CloseHandle(handle);
            handle = INVALID_HANDLE_VALUE;
        }
    }
};
#else
inline int acquire_instance_lock(const std::string& dir, const std::string& instance) {
    const std::string lock_path = dir + "/" + instance + ".lock";
    int fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0600);
    if (fd < 0) return -1;
    if (::flock(fd, LOCK_EX) != 0) { ::close(fd); return -1; }
    return fd;
}

inline void release_instance_lock(int fd) {
    if (fd < 0) return;
    ::flock(fd, LOCK_UN);
    ::close(fd);
}

struct InstanceLock {
    int fd = -1;
    InstanceLock() = default;
    InstanceLock(const std::string& dir, const std::string& instance) {
        fd = acquire_instance_lock(dir, instance);
    }
    ~InstanceLock() { release_instance_lock(fd); }
    InstanceLock(const InstanceLock&) = delete;
    InstanceLock& operator=(const InstanceLock&) = delete;
    InstanceLock(InstanceLock&& o) noexcept : fd(o.fd) { o.fd = -1; }
    InstanceLock& operator=(InstanceLock&& o) noexcept { if (this != &o) { release_instance_lock(fd); fd = o.fd; o.fd = -1; } return *this; }
    bool valid() const { return fd >= 0; }
    void close_child() { if (fd >= 0) { ::close(fd); fd = -1; } }
};
#endif

inline long long file_size(const std::string& path) {
    std::error_code ec;
    auto sz = std::filesystem::file_size(path, ec);
    if (ec) return 0;
    return (long long)sz;
}

inline bool read_state(const std::string& path, std::vector<std::string>& argv, std::string& model_dir, int* out_pid = nullptr, long long* out_start_epoch = nullptr, bool* out_has_api_key = nullptr) {
    std::ifstream f(path);
    if (!f) return false;
    std::stringstream ss; ss << f.rdbuf();
    try {
        auto v = json::parse(ss.str());
        model_dir = v["model_dir"].as_str();
        argv.clear();
        for (const auto& a : v["argv"].arr) argv.push_back(a.as_str());
        if (out_pid) *out_pid = v["pid"].as_int();
        if (out_start_epoch) *out_start_epoch = (long long)v["start_epoch"].as_i64();
        if (out_has_api_key) *out_has_api_key = v["has_api_key"].as_bool(false);
        return !argv.empty();
    } catch (...) {
        return false;
    }
}

inline std::string make_absolute(const std::string& p) {
    if (p.empty()) return p;
    if (p[0] == '/' || std::filesystem::path(p).is_absolute()) return p;
    std::error_code ec;
    auto abs = std::filesystem::absolute(p, ec);
    if (ec) return p;
    return abs.lexically_normal().string();
}

inline bool write_state(const std::string& path, const std::string& model_dir, const std::vector<std::string>& argv, int pid = 0, long long start_epoch = 0, bool has_api_key = false) {
    json::Value v;
    v["model_dir"] = json::Value{json::Value::String, false, 0, model_dir};
    v["pid"] = json::Value{json::Value::Number, false, (double)pid, ""};
    v["start_epoch"] = json::Value{json::Value::Number, false, (double)start_epoch, ""};
    v["has_api_key"] = json::Value{json::Value::Bool, has_api_key, 0, ""};
    v["argv"].type = json::Value::Array;
    for (const auto& a : argv) {
        json::Value item;
        item.type = json::Value::String;
        item.str = a;
        v["argv"].arr.push_back(item);
    }
    {
        std::ofstream f(path, std::ios::out | std::ios::trunc);
        if (!f) return false;
        f << json::dump(v);
        if (!f.good()) return false;
    }
#if !defined(_WIN32)
    ::chmod(path.c_str(), 0600);
#endif
    return true;
}

inline bool daemonize(const std::string& log_file, int& child_pid) {
#if defined(_WIN32)
    (void)log_file;
    child_pid = 0;
    return false;
#else
    pid_t pid = ::fork();
    if (pid < 0) return false;
    if (pid > 0) {
        child_pid = (int)pid;
        return false;
    }
    ::setsid();
    pid = ::fork();
    if (pid < 0) _exit(1);
    if (pid > 0) _exit(0);
    int log_fd = ::open(log_file.c_str(), O_CREAT | O_WRONLY | O_APPEND, 0644);
    if (log_fd < 0) log_fd = ::open("/dev/null", O_WRONLY);
    ::dup2(log_fd, STDOUT_FILENO);
    ::dup2(log_fd, STDERR_FILENO);
    if (log_fd > STDERR_FILENO) ::close(log_fd);
    int null_in = ::open("/dev/null", O_RDONLY);
    if (null_in >= 0) {
        ::dup2(null_in, STDIN_FILENO);
        if (null_in > STDIN_FILENO) ::close(null_in);
    }
    return true;
#endif
}

inline bool wait_for_log_line(const std::string& log_file, const std::string& needle, int timeout_ms, long long start_offset = 0, int pid = 0) {
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    long long pos = start_offset;
    std::string carry;
    while (std::chrono::steady_clock::now() < deadline) {
        if (pid > 0 && !pid_alive(pid)) return false;
        std::ifstream f(log_file);
        if (f) {
            f.seekg(pos);
            std::string data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (!data.empty()) {
                std::string window = carry + data;
                if (window.find(needle) != std::string::npos) return true;
                // keep trailing partial line as carry for next read
                size_t last_nl = window.rfind('\n');
                carry = (last_nl == std::string::npos) ? window : window.substr(last_nl + 1);
                pos += (long long)data.size();
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    // final check on what has been read
    if (pid > 0 && !pid_alive(pid)) return false;
    return false;
}

// Read the last `max_lines` lines of `path` without loading the whole file.
// Reads backwards from EOF in chunks (bounded memory: O(max_lines + chunk)).
inline std::vector<std::string> read_tail_lines(const std::string& path, int max_lines) {
    std::vector<std::string> out;
    if (max_lines <= 0) return out;
    std::ifstream f(path, std::ios::in | std::ios::binary | std::ios::ate);
    if (!f) return out;
    auto size = f.tellg();
    if (size <= 0) return out;
    const size_t chunk = 4096;
    // Collect chunks from EOF backwards until we have enough newlines (or hit the start).
    std::vector<std::string> chunks; // newest-first
    int newlines = 0;
    while (size > 0) {
        size_t to_read = (size > (long long)chunk) ? chunk : (size_t)size;
        size_t pos = (size_t)size - to_read;
        f.seekg((long long)pos);
        std::string piece(to_read, '\0');
        if (!f.read(piece.data(), (std::streamsize)to_read)) break;
        newlines += (int)std::count(piece.begin(), piece.end(), '\n');
        chunks.push_back(piece);
        size = (long long)pos;
        if (newlines >= max_lines + 1) break;
        if (size == 0) break;
    }
    // Reverse chunks and assemble file order (only the parts we need).
    std::string buf_all;
    for (auto it = chunks.rbegin(); it != chunks.rend(); ++it) buf_all += *it;
    // Split and take last max_lines, preserving a trailing partial line.
    std::vector<std::string> lines;
    std::string cur;
    for (size_t i = 0; i < buf_all.size(); ++i) {
        char c = buf_all[i];
        if (c == '\n') {
            if (!cur.empty() && cur.back() == '\r') cur.pop_back();
            lines.push_back(cur);
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) lines.push_back(cur);
    if ((int)lines.size() > max_lines) lines.erase(lines.begin(), lines.begin() + ((int)lines.size() - max_lines));
    return lines;
}

// Best-effort zombie detection: a zombie's resources are released and it can never
// change again, so treat it as exited. Linux reads /proc/<pid>/stat field 3; other
// platforms conservatively return false.
inline bool is_zombie(int pid) {
#if defined(__linux__)
    if (pid <= 0) return false;
    std::ifstream f(std::string("/proc/") + std::to_string(pid) + "/stat");
    if (!f) return false;
    std::string line;
    if (!std::getline(f, line)) return false;
    size_t rparen = line.rfind(')');
    if (rparen == std::string::npos || rparen + 2 >= line.size()) return false;
    return line[rparen + 2] == 'Z';
#else
    (void)pid;
    return false;
#endif
}

// Poll pid until it exits and no longer matches `expected_start_epoch`.
// Returns true if the process is confirmed gone within timeout_ms; false otherwise.
inline bool wait_for_confirmed_exit(int pid, long long expected_start_epoch, int timeout_ms) {
    if (pid <= 0) return true;
    auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!pid_alive(pid)) return true;
        if (is_zombie(pid)) return true;
        if (expected_start_epoch > 0 && !process_matches(pid, expected_start_epoch)) return true; // identity lost = gone
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return !pid_alive(pid);
}

struct InstanceSummary {
    std::string name;
    bool running = false;
    int pid = 0;
    std::string port;
    std::string model;
};

inline std::vector<std::string> list_instances(const std::string& dir) {
    std::vector<std::string> names;
    std::error_code ec;
    if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
        return names;
    }
    const std::string state_suffix = ".state.json";
    const std::string pid_suffix = ".pid";
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) continue;
        std::string fname = entry.path().filename().string();
        std::string inst;
        if (fname.size() > state_suffix.size() &&
            fname.compare(fname.size() - state_suffix.size(), state_suffix.size(), state_suffix) == 0) {
            inst = fname.substr(0, fname.size() - state_suffix.size());
        } else if (fname.size() > pid_suffix.size() &&
                   fname.compare(fname.size() - pid_suffix.size(), pid_suffix.size(), pid_suffix) == 0) {
            inst = fname.substr(0, fname.size() - pid_suffix.size());
        }
        if (!inst.empty()) names.push_back(inst);
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    return names;
}

inline InstanceSummary inspect_instance(const std::string& dir, const std::string& name) {
    InstanceSummary out;
    out.name = sanitize_instance(name);
    LifecyclePaths paths(dir, out.name);
    int pid = 0;
    long long start_epoch = 0;
    std::vector<std::string> argv_state;
    std::string model_dir;
    bool has_state = read_state(paths.state_file(), argv_state, model_dir, nullptr, &start_epoch);
    if (has_state) {
        out.model = model_dir;
        for (size_t i = 0; i < argv_state.size(); ++i) {
            if (argv_state[i] == "--port" && i + 1 < argv_state.size()) out.port = argv_state[i + 1];
            if (argv_state[i] == "--model" && i + 1 < argv_state.size() && out.model.empty()) out.model = argv_state[i + 1];
        }
    }
    if (read_pid_file(paths.pid_file(), pid) && pid > 0 && start_epoch > 0 &&
        pid_alive(pid) && !is_zombie(pid) && process_matches(pid, start_epoch)) {
        out.running = true;
        out.pid = pid;
    }
    return out;
}

}
