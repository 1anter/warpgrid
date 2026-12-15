// WarpGrid Opt-In Ultralight Terminal Dashboard (`warpgrid-tui`).
// Pure C++20, zero external dependencies, <2 MiB RSS, works over SSH/Collie/headless Linux & macOS.
// Browser dashboard (src/dashboard_html.hpp) remains completely untouched.

#include "ultralight_dash.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace {

volatile sig_atomic_t g_stop = 0;

void on_signal(int) {
    g_stop = 1;
}

struct TermGuard {
    bool active = false;
    struct termios orig{};
    void enter() {
        if (!::isatty(STDIN_FILENO) || !::isatty(STDOUT_FILENO)) return;
        if (::tcgetattr(STDIN_FILENO, &orig) != 0) return;
        struct termios raw = orig;
        raw.c_lflag &= static_cast<tcflag_t>(~(ICANON | ECHO));
        raw.c_cc[VMIN] = 0;
        raw.c_cc[VTIME] = 0;
        if (::tcsetattr(STDIN_FILENO, TCSANOW, &raw) == 0) {
            active = true;
            std::fputs("\x1b[?1049h\x1b[?25l", stdout);
            std::fflush(stdout);
        }
    }
    ~TermGuard() {
        if (active) {
            std::fputs("\x1b[?25h\x1b[?1049l", stdout);
            std::fflush(stdout);
            ::tcsetattr(STDIN_FILENO, TCSANOW, &orig);
        }
    }
};

void print_usage(const char* prog) {
    std::fprintf(stderr,
                 "Usage: %s [options]\n"
                 "  --url <http://host:port>   WarpGrid server base URL (default: http://127.0.0.1:8888 or $WARPGRID_URL)\n"
                 "  --api-key <key>            Optional Bearer API key (or $WARPGRID_API_KEY)\n"
                 "  --interval <ms>            Poll interval in ms (100..10000, default: 500)\n"
                 "  --once                     Fetch once, print frame to stdout, and exit (0 if OK, 1 if offline)\n"
                 "  --plain                    Disable ANSI colors and UTF-8 box/bar characters\n"
                 "  -h, --help                 Show this help\n",
                 prog);
}

} // namespace

int main(int argc, char** argv) {
    warpgrid::dash::RenderOptions opt;
    if (const char* env_url = std::getenv("WARPGRID_URL"); env_url && env_url[0] != '\0') {
        opt.endpoint = env_url;
    }
    std::string api_key;
    if (const char* env_key = std::getenv("WARPGRID_API_KEY"); env_key && env_key[0] != '\0') {
        api_key = env_key;
    }
    bool once = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--url" || a == "-u") && i + 1 < argc) {
            opt.endpoint = argv[++i];
        } else if (a == "--api-key" && i + 1 < argc) {
            api_key = argv[++i];
        } else if (a == "--interval" && i + 1 < argc) {
            opt.interval_ms = std::clamp(std::atoi(argv[++i]), 100, 10000);
        } else if (a == "--once") {
            once = true;
        } else if (a == "--plain") {
            opt.color = false;
            opt.unicode = false;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str());
            print_usage(argv[0]);
            return 2;
        }
    }

    if (once || !::isatty(STDOUT_FILENO)) {
        opt.interactive_footer = false;
        if (!::isatty(STDOUT_FILENO)) opt.color = false;
        auto snap = warpgrid::dash::fetch_status(opt.endpoint, api_key);
        std::vector<double> ring;
        for (const auto& h : snap.history) ring.push_back(h.tok_per_sec);
        if (ring.empty() && snap.ok) ring.push_back(snap.live_tok_per_sec);
        std::string frame = warpgrid::dash::render_tui_frame(snap, ring, opt);
        std::fwrite(frame.data(), 1, frame.size(), stdout);
        std::fflush(stdout);
        return snap.ok ? 0 : 1;
    }

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    TermGuard term;
    term.enter();

    std::vector<double> ring;
    constexpr size_t kMaxRing = 60;
    bool stdin_open = true;

    while (!g_stop) {
        auto snap = warpgrid::dash::fetch_status(opt.endpoint, api_key);
        if (snap.ok) {
            if (!snap.history.empty() && ring.empty()) {
                for (const auto& h : snap.history) ring.push_back(h.tok_per_sec);
            } else {
                ring.push_back(snap.live_tok_per_sec);
            }
            if (ring.size() > kMaxRing) {
                ring.erase(ring.begin(), ring.begin() + static_cast<std::ptrdiff_t>(ring.size() - kMaxRing));
            }
        }

        std::string frame = warpgrid::dash::render_tui_frame(snap, ring, opt);
        int max_rows = 0;
        struct winsize ws{};
        if (::ioctl(STDOUT_FILENO, TIOCGWINSZ, &ws) == 0 && ws.ws_row > 0) {
            max_rows = static_cast<int>(ws.ws_row);
        }
        std::fputs("\x1b[H", stdout);
        // Clear each line end to avoid leftover characters without full-screen flicker,
        // and bound rows to terminal height (no trailing newline on final row) so an
        // 80x24 alternate screen never scrolls the header off-screen.
        size_t pos = 0;
        int row = 0;
        while (pos < frame.size()) {
            if (max_rows > 0 && row >= max_rows) break;
            size_t nl = frame.find('\n', pos);
            bool has_more = (nl != std::string::npos) && (nl + 1 < frame.size());
            bool last_visible = (max_rows > 0 && row + 1 >= max_rows);
            size_t len = (nl == std::string::npos) ? (frame.size() - pos) : (nl - pos);
            std::fwrite(frame.data() + pos, 1, len, stdout);
            if (!has_more || last_visible) {
                std::fputs("\x1b[K", stdout);
                break;
            }
            std::fputs("\x1b[K\n", stdout);
            pos = nl + 1;
            ++row;
        }
        std::fputs("\x1b[J", stdout);
        std::fflush(stdout);

        // Wait up to interval_ms while handling interactive keys (zero CPU spin if stdin is EOF/closed).
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(opt.interval_ms);
        while (!g_stop) {
            auto now = std::chrono::steady_clock::now();
            if (now >= deadline) break;
            int rem_ms = static_cast<int>(
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count());
            if (!stdin_open) {
                (void)::poll(nullptr, 0, std::max(1, rem_ms));
                continue;
            }
            struct pollfd pfd{STDIN_FILENO, POLLIN, 0};
            int pr = ::poll(&pfd, 1, std::max(1, rem_ms));
            if (pr > 0) {
                if (pfd.revents & POLLIN) {
                    char ch = 0;
                    ssize_t nr = ::read(STDIN_FILENO, &ch, 1);
                    if (nr == 0 || (nr < 0 && errno != EINTR && errno != EAGAIN)) {
                        stdin_open = false;
                        continue;
                    }
                    if (nr == 1) {
                        if (ch == 'q' || ch == 'Q' || ch == 3) {
                            g_stop = 1;
                            break;
                        }
                        if (ch == 'r' || ch == 'R') break;
                        if (ch == '+' || ch == '=') {
                            opt.interval_ms = std::max(100, opt.interval_ms - 100);
                            break;
                        }
                        if (ch == '-' || ch == '_') {
                            opt.interval_ms = std::min(10000, opt.interval_ms + 100);
                            break;
                        }
                    }
                } else if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) {
                    stdin_open = false;
                    continue;
                }
            }
        }
    }
    return 0;
}
