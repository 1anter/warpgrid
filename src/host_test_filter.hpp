#pragma once
#include <cstring>
#include <string>

namespace ink {

struct HostTestCli {
    bool list = false;
    bool help = false;
    std::string filter;
};

inline int parse_host_test_cli_flag(int argc, const char* const* argv, int& i,
                                    HostTestCli& cfg, std::string& err) {
    if (i < 0 || i >= argc || !argv[i]) return 0;
    std::string a(argv[i]);
    if (a == "--filter") {
        if (i + 1 >= argc || !argv[i + 1] || argv[i + 1][0] == '\0') {
            err = "--filter requires a non-empty substring";
            return -1;
        }
        cfg.filter = argv[++i];
        return 1;
    }
    if (a == "--list") {
        cfg.list = true;
        return 1;
    }
    if (a == "--help" || a == "-h") {
        cfg.help = true;
        return 1;
    }
    return 0;
}

inline bool host_test_name_matches(const char* name, const std::string& filter) {
    if (!name) return false;
    if (filter.empty()) return true;
    return std::strstr(name, filter.c_str()) != nullptr;
}

inline int host_test_exit_code(int matched, int failed, bool list_only) {
    if (matched == 0) return 2;
    if (list_only) return 0;
    return failed == 0 ? 0 : 1;
}

}
