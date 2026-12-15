// WarpGrid Opt-In Native GTK4 Ultralight Dashboard (`warpgrid-dash`).
// Separate optional binary (~100 KiB, zero Electron/browser overhead).
// Automatically falls back via execvp() to `warpgrid-tui` when headless
// ($DISPLAY and $WAYLAND_DISPLAY both unset) or when `--tui` is passed.
// Browser dashboard (src/dashboard_html.hpp) remains completely untouched.

#include "ultralight_dash.hpp"

#include <gtk/gtk.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace {

struct AppState {
    std::string endpoint = "http://127.0.0.1:8888";
    std::string api_key;
    int interval_ms = 500;

    std::mutex mu;
    warpgrid::dash::StatusSnapshot latest;
    std::vector<double> tps_ring;
    std::atomic<bool> running{true};
    std::thread poller;
    guint timer_id = 0;

    GtkWidget* lbl_header = nullptr;
    GtkWidget* lbl_device = nullptr;
    GtkWidget* lbl_perf = nullptr;
    GtkWidget* lbl_cache = nullptr;
    GtkWidget* bar_kv = nullptr;
    GtkWidget* bar_ram = nullptr;
    GtkWidget* draw_spark = nullptr;
    GtkWidget* draw_prefill = nullptr;
    GtkWidget* lbl_recent = nullptr;
};

void draw_series_chart(cairo_t* cr, int width, int height,
                       const std::vector<double>& samples,
                       const char* title,
                       double r, double g, double b,
                       bool bar_mode) {
    // Dark subtle background
    cairo_set_source_rgb(cr, 0.08, 0.10, 0.14);
    cairo_rectangle(cr, 0, 0, width, height);
    cairo_fill(cr);

    // Subtle horizontal midline
    cairo_set_source_rgba(cr, 0.35, 0.45, 0.58, 0.25);
    cairo_set_line_width(cr, 1.0);
    cairo_move_to(cr, 0, height * 0.5);
    cairo_line_to(cr, width, height * 0.5);
    cairo_stroke(cr);

    double max_v = 1.0;
    for (double v : samples) {
        if (std::isfinite(v) && v > max_v) max_v = v;
    }
    auto sample_ratio = [max_v](double v) {
        double clean = (std::isfinite(v) && v > 0.0) ? v : 0.0;
        return std::clamp(clean / max_v, 0.0, 1.0);
    };

    // Corner label
    if (title && title[0] != '\0') {
        cairo_set_source_rgba(cr, 0.78, 0.85, 0.94, 0.85);
        cairo_select_font_face(cr, "monospace", CAIRO_FONT_SLANT_NORMAL, CAIRO_FONT_WEIGHT_BOLD);
        cairo_set_font_size(cr, 11.0);
        cairo_move_to(cr, 8.0, 14.0);
        cairo_show_text(cr, title);
    }

    if (samples.empty() || width <= 8 || height <= 22) return;

    const double pad_x = 8.0;
    const double top_pad = 18.0;
    const double bot_pad = 6.0;
    const double usable_w = std::max(1.0, width - 2.0 * pad_x);
    const double usable_h = std::max(1.0, height - top_pad - bot_pad);

    if (bar_mode || samples.size() == 1) {
        const double slot_w = usable_w / static_cast<double>(std::max<size_t>(samples.size(), 1));
        const double bar_w = std::max(3.0, std::min(22.0, slot_w * 0.65));
        cairo_set_source_rgba(cr, r, g, b, 0.35);
        for (size_t i = 0; i < samples.size(); ++i) {
            double cx = pad_x + (static_cast<double>(i) + 0.5) * slot_w;
            double bh = sample_ratio(samples[i]) * usable_h;
            cairo_rectangle(cr, cx - bar_w * 0.5, height - bot_pad - bh, bar_w, bh);
            cairo_fill(cr);
        }
        if (samples.size() >= 2) {
            cairo_set_source_rgb(cr, r, g, b);
            cairo_set_line_width(cr, 2.0);
            for (size_t i = 0; i < samples.size(); ++i) {
                double cx = pad_x + (static_cast<double>(i) + 0.5) * slot_w;
                double y = height - bot_pad - (sample_ratio(samples[i]) * usable_h);
                if (i == 0) cairo_move_to(cr, cx, y);
                else cairo_line_to(cr, cx, y);
            }
            cairo_stroke(cr);
        }
        return;
    }

    cairo_set_source_rgb(cr, r, g, b);
    cairo_set_line_width(cr, 2.0);
    for (size_t i = 0; i < samples.size(); ++i) {
        double x = pad_x + (usable_w * static_cast<double>(i)) / static_cast<double>(samples.size() - 1);
        double y = height - bot_pad - (sample_ratio(samples[i]) * usable_h);
        if (i == 0) cairo_move_to(cr, x, y);
        else cairo_line_to(cr, x, y);
    }
    cairo_stroke(cr);
}

void draw_sparkline_cb(GtkDrawingArea*, cairo_t* cr, int width, int height, gpointer user_data) {
    auto* st = static_cast<AppState*>(user_data);
    std::vector<double> samples;
    double live = 0.0, dec_avg = 0.0;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        samples = st->tps_ring;
        live = st->latest.live_tok_per_sec;
        dec_avg = st->latest.decode_tok_per_sec;
    }
    char title[256];
    auto clamp_disp = [](double v) { return (std::isfinite(v) && v > 0.0) ? std::min(v, 1e9) : 0.0; };
    std::snprintf(title, sizeof(title), "Decode tok/s  (live %.1f | avg %.1f)",
                  clamp_disp(live), clamp_disp(dec_avg));
    draw_series_chart(cr, width, height, samples, title, 0.22, 0.82, 0.96, false);
}

void draw_prefill_cb(GtkDrawingArea*, cairo_t* cr, int width, int height, gpointer user_data) {
    auto* st = static_cast<AppState*>(user_data);
    std::vector<double> samples;
    double pf_last = 0.0, pf_avg = 0.0, pf_peak = 0.0;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        samples = st->latest.prefill_series;
        pf_last = st->latest.prefill_last_tok_per_sec;
        pf_avg = st->latest.prefill_avg_tok_per_sec;
        pf_peak = st->latest.prefill_peak_tok_per_sec;
    }
    char title[256];
    auto clamp_disp = [](double v) { return (std::isfinite(v) && v > 0.0) ? std::min(v, 1e9) : 0.0; };
    std::snprintf(title, sizeof(title), "Prefill tok/s  (last %.1f | avg %.1f | peak %.1f)",
                  clamp_disp(pf_last), clamp_disp(pf_avg), clamp_disp(pf_peak));
    draw_series_chart(cr, width, height, samples, title, 0.98, 0.72, 0.20, true);
}

gboolean ui_tick(gpointer user_data) {
    auto* st = static_cast<AppState*>(user_data);
    if (!st->running.load() || !st->lbl_header) {
        st->timer_id = 0;
        return G_SOURCE_REMOVE;
    }
    warpgrid::dash::StatusSnapshot s;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        s = st->latest;
    }

    if (!s.ok) {
        std::string msg = "OFFLINE — " + (s.error.empty() ? "connecting..." : s.error);
        gtk_label_set_text(GTK_LABEL(st->lbl_header), msg.c_str());
        gtk_label_set_text(GTK_LABEL(st->lbl_device), st->endpoint.c_str());
        gtk_label_set_text(GTK_LABEL(st->lbl_perf), "Live: -- tok/s | TTFT P50/P95: --");
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(st->bar_kv), 0.0);
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(st->bar_kv), "KV Pool: --");
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(st->bar_ram), 0.0);
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(st->bar_ram), "Host RAM: --");
        gtk_widget_queue_draw(st->draw_spark);
        gtk_widget_queue_draw(st->draw_prefill);
        return G_SOURCE_CONTINUE;
    }

    std::ostringstream hdr;
    hdr << (s.model.empty() ? "WarpGrid" : s.model)
        << "  (" << (s.backend.empty() ? "?" : s.backend)
        << " · " << (s.version.empty() ? "dev" : s.version)
        << " · up " << warpgrid::dash::format_uptime(s.uptime_s) << ")";
    gtk_label_set_text(GTK_LABEL(st->lbl_header), hdr.str().c_str());

    std::ostringstream dev;
    dev << std::fixed << std::setprecision(1);
    dev << (s.gpu_name.empty() ? st->endpoint : s.gpu_name);
    if (s.vram_total_mib > 0.0) dev << " · " << (s.vram_total_mib / 1024.0) << " GiB VRAM";
    if (!s.weight_format.empty()) dev << " · W=" << s.weight_format;
    if (!s.kv_format.empty()) dev << " · KV=" << s.kv_format;
    if (s.hybrid_moe) dev << " · MoE " << s.vram_expert_slots << "/" << s.total_experts;
    gtk_label_set_text(GTK_LABEL(st->lbl_device), dev.str().c_str());

    std::ostringstream perf;
    perf << std::fixed << std::setprecision(2)
         << "Live: " << s.live_tok_per_sec << " tok/s  |  Decode avg: " << s.decode_tok_per_sec
         << " tok/s  |  Prefill avg: " << std::setprecision(1) << s.prefill_avg_tok_per_sec
         << " tok/s  |  TTFT P50/P95: " << s.ttft_p50_ms << "/" << s.ttft_p95_ms << " ms";
    gtk_label_set_text(GTK_LABEL(st->lbl_perf), perf.str().c_str());

    std::ostringstream cache;
    cache << std::fixed << std::setprecision(1)
          << "Prefix Hit: " << (s.cache_hit_ratio * 100.0) << "%  |  Active: "
          << s.req_active << "/" << s.max_slots << "  |  Pending: " << s.req_pending
          << "  |  Total: " << s.req_total << "  |  Gen: " << s.generated_tokens_total << " tok";
    gtk_label_set_text(GTK_LABEL(st->lbl_cache), cache.str().c_str());

    gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(st->bar_kv), std::clamp(s.kv_util_pct / 100.0, 0.0, 1.0));
    std::ostringstream kv_txt;
    kv_txt << std::fixed << std::setprecision(1)
           << "KV Pool: " << s.kv_util_pct << "% (" << s.kv_blocks_used << "/" << s.kv_blocks_total << " blocks)";
    gtk_progress_bar_set_text(GTK_PROGRESS_BAR(st->bar_kv), kv_txt.str().c_str());

    if (s.host_mem_total_mib > 0.0) {
        double used_mib = std::max(0.0, s.host_mem_total_mib - s.host_mem_avail_mib);
        double frac = std::clamp(used_mib / s.host_mem_total_mib, 0.0, 1.0);
        gtk_progress_bar_set_fraction(GTK_PROGRESS_BAR(st->bar_ram), frac);
        std::ostringstream ram_txt;
        ram_txt << std::fixed << std::setprecision(1)
                << "Host RAM: " << (used_mib / 1024.0) << " / " << (s.host_mem_total_mib / 1024.0)
                << " GiB (" << (frac * 100.0) << "%)";
        gtk_progress_bar_set_text(GTK_PROGRESS_BAR(st->bar_ram), ram_txt.str().c_str());
    }

    std::ostringstream rec;
    rec << std::fixed << std::setprecision(1);
    if (s.recent_requests.empty()) {
        rec << "No requests recorded yet.";
    } else {
        const size_t show_n = std::min<size_t>(4, s.recent_requests.size());
        for (size_t k = 0; k < show_n; ++k) {
            const auto& r = s.recent_requests[k];
            rec << (r.req_id.empty() ? "-" : r.req_id)
                << "  p=" << r.prompt_tokens << "(c=" << r.cached_tokens << ")"
                << "  g=" << r.completion_tokens
                << "  ttft=" << r.ttft_ms << "ms  pf=" << r.prefill_tps << "t/s  dec=" << r.decode_tps << "t/s  ["
                << (r.finish_reason.empty() ? "ok" : r.finish_reason) << "]\n";
        }
    }
    gtk_label_set_text(GTK_LABEL(st->lbl_recent), rec.str().c_str());
    gtk_widget_queue_draw(st->draw_spark);
    gtk_widget_queue_draw(st->draw_prefill);
    return G_SOURCE_CONTINUE;
}

void on_window_destroy(GtkWidget*, gpointer user_data) {
    auto* st = static_cast<AppState*>(user_data);
    st->running.store(false);
    if (st->timer_id != 0) {
        g_source_remove(st->timer_id);
        st->timer_id = 0;
    }
    st->lbl_header = nullptr;
    st->lbl_device = nullptr;
    st->lbl_perf = nullptr;
    st->lbl_cache = nullptr;
    st->bar_kv = nullptr;
    st->bar_ram = nullptr;
    st->draw_spark = nullptr;
    st->draw_prefill = nullptr;
    st->lbl_recent = nullptr;
}

void on_activate(GtkApplication* app, gpointer user_data) {
    auto* st = static_cast<AppState*>(user_data);
    if (st->timer_id != 0) {
        g_source_remove(st->timer_id);
        st->timer_id = 0;
    }
    GtkWidget* win = gtk_application_window_new(app);
    gtk_window_set_title(GTK_WINDOW(win), "WarpGrid Ultralight Dashboard");
    gtk_window_set_default_size(GTK_WINDOW(win), 660, 480);

    GtkWidget* box = gtk_box_new(GTK_ORIENTATION_VERTICAL, 8);
    gtk_widget_set_margin_top(box, 12);
    gtk_widget_set_margin_bottom(box, 12);
    gtk_widget_set_margin_start(box, 14);
    gtk_widget_set_margin_end(box, 14);
    gtk_window_set_child(GTK_WINDOW(win), box);

    st->lbl_header = gtk_label_new("Connecting to WarpGrid...");
    gtk_widget_set_halign(st->lbl_header, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(box), st->lbl_header);

    st->lbl_device = gtk_label_new(st->endpoint.c_str());
    gtk_widget_set_halign(st->lbl_device, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(box), st->lbl_device);

    st->lbl_perf = gtk_label_new("Live: -- tok/s");
    gtk_widget_set_halign(st->lbl_perf, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(box), st->lbl_perf);

    st->draw_spark = gtk_drawing_area_new();
    gtk_widget_set_size_request(st->draw_spark, -1, 78);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(st->draw_spark), draw_sparkline_cb, st, nullptr);
    gtk_box_append(GTK_BOX(box), st->draw_spark);

    st->draw_prefill = gtk_drawing_area_new();
    gtk_widget_set_size_request(st->draw_prefill, -1, 78);
    gtk_drawing_area_set_draw_func(GTK_DRAWING_AREA(st->draw_prefill), draw_prefill_cb, st, nullptr);
    gtk_box_append(GTK_BOX(box), st->draw_prefill);

    st->bar_kv = gtk_progress_bar_new();
    gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(st->bar_kv), TRUE);
    gtk_box_append(GTK_BOX(box), st->bar_kv);

    st->bar_ram = gtk_progress_bar_new();
    gtk_progress_bar_set_show_text(GTK_PROGRESS_BAR(st->bar_ram), TRUE);
    gtk_box_append(GTK_BOX(box), st->bar_ram);

    st->lbl_cache = gtk_label_new("Prefix Hit: --");
    gtk_widget_set_halign(st->lbl_cache, GTK_ALIGN_START);
    gtk_box_append(GTK_BOX(box), st->lbl_cache);

    st->lbl_recent = gtk_label_new("Waiting for requests...");
    gtk_widget_set_halign(st->lbl_recent, GTK_ALIGN_START);
    gtk_label_set_selectable(GTK_LABEL(st->lbl_recent), TRUE);
    gtk_box_append(GTK_BOX(box), st->lbl_recent);

    g_signal_connect(win, "destroy", G_CALLBACK(on_window_destroy), st);
    st->timer_id = g_timeout_add(static_cast<guint>(std::clamp(st->interval_ms, 100, 10000)), ui_tick, st);
    gtk_window_present(GTK_WINDOW(win));
}

void exec_tui_fallback(const std::string& self_argv0, const std::string& url,
                       const std::string& api_key, int interval_ms, bool once) {
    std::string tui_bin = "warpgrid-tui";
    size_t slash = self_argv0.rfind('/');
    if (slash != std::string::npos) {
        std::string sibling = self_argv0.substr(0, slash + 1) + "warpgrid-tui";
        if (::access(sibling.c_str(), X_OK) == 0) tui_bin = sibling;
    }
    // Pass API key via environment (not argv) so it is never exposed in `ps`.
    if (!api_key.empty()) {
        if (::setenv("WARPGRID_API_KEY", api_key.c_str(), 1) != 0) {
            std::fprintf(stderr, "Failed to set WARPGRID_API_KEY for TUI fallback.\n");
            std::exit(1);
        }
    } else {
        if (::unsetenv("WARPGRID_API_KEY") != 0) {
            std::fprintf(stderr, "Failed to clear WARPGRID_API_KEY for TUI fallback.\n");
            std::exit(1);
        }
    }
    std::vector<std::string> args = {tui_bin, "--url", url, "--interval", std::to_string(interval_ms)};
    if (once) args.push_back("--once");
    std::vector<char*> cargs;
    for (auto& s : args) cargs.push_back(s.data());
    cargs.push_back(nullptr);
    ::execvp(tui_bin.c_str(), cargs.data());
    std::fprintf(stderr, "Headless fallback failed to exec %s; build with `make warpgrid-tui`.\n", tui_bin.c_str());
    std::exit(127);
}

} // namespace

int main(int argc, char** argv) {
    AppState st;
    if (const char* env_url = std::getenv("WARPGRID_URL"); env_url && env_url[0] != '\0') st.endpoint = env_url;
    if (const char* env_key = std::getenv("WARPGRID_API_KEY"); env_key && env_key[0] != '\0') st.api_key = env_key;
    bool force_tui = false;
    bool once = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if ((a == "--url" || a == "-u") && i + 1 < argc) st.endpoint = argv[++i];
        else if (a == "--api-key" && i + 1 < argc) st.api_key = argv[++i];
        else if (a == "--interval" && i + 1 < argc) st.interval_ms = std::clamp(std::atoi(argv[++i]), 100, 10000);
        else if (a == "--tui") force_tui = true;
        else if (a == "--once") { force_tui = true; once = true; }
        else if (a == "-h" || a == "--help") {
            std::fprintf(stderr,
                         "Usage: %s [--url http://127.0.0.1:8888] [--api-key KEY] [--interval 500] [--tui] [--once]\n",
                         argv[0]);
            return 0;
        }
    }

#if !defined(__APPLE__)
    const char* disp = std::getenv("DISPLAY");
    const char* wayl = std::getenv("WAYLAND_DISPLAY");
    const bool env_headless = (!disp || disp[0] == '\0') && (!wayl || wayl[0] == '\0');
#else
    // macOS Quartz/Cocoa does not set DISPLAY/WAYLAND_DISPLAY; probe via gtk_init_check() below.
    const bool env_headless = false;
#endif
    if (force_tui || env_headless || !gtk_init_check()) {
        exec_tui_fallback(argv[0], st.endpoint, st.api_key, st.interval_ms, once);
    }

    st.poller = std::thread([&st]() {
        while (st.running.load()) {
            auto snap = warpgrid::dash::fetch_status(st.endpoint, st.api_key);
            {
                std::lock_guard<std::mutex> lk(st.mu);
                st.latest = snap;
                if (snap.ok) {
                    if (!snap.history.empty() && st.tps_ring.empty()) {
                        for (const auto& h : snap.history) st.tps_ring.push_back(h.tok_per_sec);
                    } else {
                        st.tps_ring.push_back(snap.live_tok_per_sec);
                    }
                    if (st.tps_ring.size() > 60) {
                        st.tps_ring.erase(st.tps_ring.begin(),
                                          st.tps_ring.begin() + static_cast<std::ptrdiff_t>(st.tps_ring.size() - 60));
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(st.interval_ms));
        }
    });

    GtkApplication* app = gtk_application_new("org.warpgrid.ultralightdash", G_APPLICATION_NON_UNIQUE);
    g_signal_connect(app, "activate", G_CALLBACK(on_activate), &st);
    char* gtk_argv[2] = {argv[0], nullptr};
    int status = g_application_run(G_APPLICATION(app), 1, gtk_argv);
    if (st.timer_id != 0) {
        g_source_remove(st.timer_id);
        st.timer_id = 0;
    }
    g_object_unref(app);

    st.running.store(false);
    if (st.poller.joinable()) st.poller.join();
    return status;
}
