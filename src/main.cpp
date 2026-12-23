#if !defined(WARPGRID_NO_CUDA)
#include "models/inkling/cuda/model.hpp"
#if defined(WARPGRID_METAL)
#include "models/qwen4/metal/model.hpp"
#include "models/muse_glimmer/metal/model.hpp"
#include "models/nemochonk/metal/model.hpp"
#include "metal/deepseek_v41_metal.hpp"
#include "deepseek_server.hpp"
#elif defined(WARPGRID_ROCM)
#include "models/qwen4/rocm/model.hpp"
#include "models/muse_glimmer/rocm/model.hpp"
#include "models/nemochonk/rocm/model.hpp"
#include "rocm/deepseek_v41_rocm.hpp"
#include "deepseek_server.hpp"
#else
#include "models/qwen4/cuda/model.hpp"
#include "models/ergo/cuda/model.hpp"
#include "models/muse_glimmer/cuda/model.hpp"
#include "models/nemochonk/cuda/model.hpp"
#include "cuda/deepseek_v41_cuda.hpp"
#include "deepseek_server.hpp"
#endif
#endif
#include "cache_reclaim.hpp"
#include "ha_proxy.hpp"
#include "pp_comm.hpp"
#include "auto_optimize.hpp"
#include "ds_cold_moe.hpp"
#include "hicache_policy.hpp"
#include "expert_pool.hpp"
#include "cluster_discovery.hpp"

struct ClusterDiscoveryOptions {
    bool discover = false;
    std::string seed_addr;
    int wait_ms = ink::kClusterDiscoveryDefaultWaitMs;
};
#include "lifecycle.hpp"
#include "generic_model.hpp"
#include "model_family.hpp"
#include "prefill_scout.hpp"
#include "reap_profile.hpp"
#include "server.hpp"
#include "storage_preflight.hpp"
#include "tokenizer.hpp"
#include "vulkan/vulkan_mobile_plan.hpp"
#include <algorithm>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <fstream>
#include <memory>
#include <thread>
#if !defined(_WIN32)
#include <unistd.h>
#else
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace {

template <typename ModelT>
int effective_prefill_chunk(const ModelT& m) {
    int c = m.max_batch_tokens;
    if constexpr (requires(const ModelT& x) { x.prefill_mega_chunk_size(); }) {
        c = std::max(c, m.prefill_mega_chunk_size());
    }
    return c;
}

struct GenericRunOptions {
    std::string model_path;
    std::string served_name;
    bool served_name_explicit = false;
    std::string bind_host = "127.0.0.1";
    int port = 8888;
    int max_seq = 32768;
    int max_chunk = 512;
    int max_slots = 8;
    int cpu_threads = 0;
    int decode_threads = 0;
    bool cpu_pin = true;
    bool prewarm_mmap = false;
    bool kv_int4 = false;
    bool kv_q8 = false;
    bool bench_mode = false;
    bool profile_mode = false;
    int bench_tokens = 128;
    int bench_prefill = 0;
    std::string bench_prompt;
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = 0.0f, default_top_p = 0.0f, default_min_p = 0.0f;
    int default_top_k = 0;
    float default_dry_multiplier = 0.0f, default_dry_base = 0.0f;
    int default_dry_allowed_length = 0, default_dry_penalty_last_n = 0;
    int default_thinking_budget = 0;
    int default_reserve_answer_tokens = 0;
    bool verbose = false, loop_stop = true, dashboard = false;
    ink::LoopAction loop_action = ink::LoopAction::Stop;
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
    std::string dashboard_cors_origin;
    bool use_vulkan = false;          // --vulkan: offload GGUF projections to a Vulkan device
    std::string vulkan_device;        // --vulkan-device <index|name substring>
    std::string vulkan_devices;       // --vulkan-devices <auto|all|0,1|nvidia,intel>
    bool tp_force = false;            // --tp-force: override anti-straggler guard
    bool vulkan_kv_fp16 = false;
    bool prewarm = true;
    int vk_prefill_min_t = 0;         // --vk-prefill-min-t <N>
    double vulkan_budget_gb = 0.0;    // --vram-budget <GB>
    double ram_budget_gb = 0.0;       // --ram-budget <GB>
    double kv_budget_gb = 0.0;
    int dspark_conf_mode = -1;        // --kv-budget-gb <GB>
    std::string ssd_cache_dir;        // --ssd-cache <dir>
    double ssd_cache_gb = 8.0;        // --ssd-cache-gb <GB>
    std::string draft_model_path;     // --draft-model <small.gguf>
    bool spec_ngram = false;          // --spec-ngram
    int draft_k = 0;                  // --draft-k <N>
    std::string plugin_path;
    std::string plugin_config;
    int cold_moe_pct = 0;
    int cold_moe_cache_mb = 64;
    std::string hot_experts_path;
    std::string export_expert_profile_path;
    ink::PpConfig pp_cfg;
    bool pp_listen_host_explicit = false;
    ClusterDiscoveryOptions cluster_disc_opts;
};

// GGUF / non-Inkling, non-Qwen4 checkpoints: portable multi-threaded CPU engine (GenericTransformerModel).
int run_generic_model(GenericRunOptions o, const ink::ModelFamilyInfo& fam) {
    ink::GenericTransformerModel model;
    model.kv_type = o.kv_int4 ? ink::KvCacheType::Q4 : (o.kv_q8 ? ink::KvCacheType::Q8 : ink::KvCacheType::F16);
    model.n_threads = o.cpu_threads;
    model.decode_threads = o.decode_threads;
    model.cpu_pin = o.cpu_pin;
    model.prewarm_mmap = o.prewarm_mmap;
    model.use_vulkan = o.use_vulkan;
    model.vulkan_device = o.vulkan_device;
    model.vulkan_devices = o.vulkan_devices;
    model.tp_force = o.tp_force;
    model.vulkan_kv_fp16 = o.vulkan_kv_fp16;
    if (!o.prewarm) model.prewarm_threads = 0;
    model.vk_prefill_min_t = o.vk_prefill_min_t;
    model.vulkan_budget_gb = o.vulkan_budget_gb;
    model.ram_budget_gb = o.ram_budget_gb;
    model.kv_budget_gb = o.kv_budget_gb;
    model.ssd_cache_dir = o.ssd_cache_dir;
    model.ssd_cache_gb = o.ssd_cache_gb;
    model.draft_model_path = o.draft_model_path;
    model.spec_ngram = o.spec_ngram;
    model.draft_k = o.draft_k;
    model.plugin_path = o.plugin_path;
    model.plugin_config = o.plugin_config;
    model.cold_moe_pct = o.cold_moe_pct;
    model.cold_moe_cache_mb = o.cold_moe_cache_mb;
    model.hot_experts_path = o.hot_experts_path;
    model.export_expert_profile_path = o.export_expert_profile_path;
    if (o.pp_cfg.enabled()) {
        if (!o.pp_listen_host_explicit) o.pp_cfg.listen_host = o.bind_host;
        model.pp_cfg = o.pp_cfg;
    }
    model.load(o.model_path, o.max_seq, o.max_chunk, o.max_slots);

    if (o.pp_cfg.role == ink::PpRole::Worker || o.pp_cfg.role == ink::PpRole::Tail) {
        ink::ClusterNodeAnnouncer pp_announcer;
        if (o.cluster_disc_opts.discover || !o.cluster_disc_opts.seed_addr.empty()) {
            ink::ClusterNodeAnnouncement ann;
            ann.node_id = ink::generate_cluster_node_id();
            ann.role = (o.pp_cfg.role == ink::PpRole::Tail) ? "pp_tail" : "pp_worker";
            ann.backend = ink::pp_backend_name(ink::pp_detect_local_backend());
            ann.address = ink::detect_advertisable_host(o.pp_cfg.listen_host) + ":" + std::to_string(o.pp_cfg.listen_port);
            ann.model_digest = ink::compute_pp_model_digest(
                model.cfg.arch, model.cfg.vocab_size, model.cfg.hidden_size, model.cfg.intermediate_size,
                model.cfg.num_layers, model.cfg.num_heads, model.cfg.num_kv_heads, model.cfg.head_dim);
            ann.quant_format = "dense";
            ann.ttl_ms = ink::kClusterDiscoveryDefaultTtlMs;
            auto sample_mem = [](ink::ClusterNodeAnnouncement& a) {
                ink::GpuMemoryInfo gm{};
                if (ink::read_gpu_memory_info(gm) && gm.available) {
                    uint64_t tot = gm.vram_total_bytes + gm.gtt_total_bytes;
                    uint64_t used = gm.vram_used_bytes + gm.gtt_used_bytes;
                    a.total_vram_bytes = tot;
                    a.free_vram_bytes = (tot > used) ? (tot - used) : 0ULL;
                } else {
#ifdef _WIN32
                    a.total_vram_bytes = ink::win32::total_ram_bytes();
                    a.free_vram_bytes = ink::win32::available_ram_bytes();
#else
                    double total_mib = 0.0, avail_mib = 0.0;
                    if (ink::read_host_memory_mib(total_mib, avail_mib) && total_mib > 0.0) {
                        a.total_vram_bytes = static_cast<uint64_t>(total_mib * 1024.0 * 1024.0);
                        a.free_vram_bytes = static_cast<uint64_t>(std::max(0.0, avail_mib) * 1024.0 * 1024.0);
                    } else {
                        a.total_vram_bytes = ink::read_mem_total_bytes();
                        a.free_vram_bytes = ink::read_mem_available_bytes();
                    }
#endif
                }
            };
            sample_mem(ann);
            pp_announcer.start(o.cluster_disc_opts.discover, o.cluster_disc_opts.seed_addr, std::move(ann), sample_mem);
        }
        model.run_pp_worker_loop();
        pp_announcer.stop();
        return 0;
    }

    ink::Tokenizer tok;
    ink::configure_tokenizer_from_gguf(model.gguf, model.family_info, tok);
    if (o.served_name.empty() || o.served_name == "Inkling-2-Mini") o.served_name = model.cfg.name;
    fprintf(stderr, "[warpgrid] Generic engine: family=%s (detected from %s as %s), chat template=%d\n",
            ink::model_family_name(model.family_info.family),
            fam.source == ink::ModelSource::Gguf ? "GGUF" : "config.json", ink::model_family_name(fam.family),
            (int)tok.chat_template);

    if (o.bench_prefill > 0) {
        std::vector<int32_t> ptoks(o.bench_prefill);
        int vocab = std::max(2, model.cfg.n_vocab_tokens);
        for (int i = 0; i < o.bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
        model.reset_cache();
        if (o.profile_mode) { model.reset_profile(); model.profile_stages = true; }
        auto t0 = std::chrono::steady_clock::now();
        int pos = 0;
        while (pos < o.bench_prefill) {
            int n = std::min(model.max_batch_tokens, o.bench_prefill - pos);
            model.forward_and_greedy(ptoks.data() + pos, n, pos);
            pos += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        if (o.profile_mode) model.print_profile();
        if (!o.export_expert_profile_path.empty()) model.export_expert_profile(o.export_expert_profile_path);
        double s = std::chrono::duration<double>(t1 - t0).count();
        printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n", o.bench_prefill,
               model.max_batch_tokens, s, o.bench_prefill / s, model.kv_bytes_allocated() / 1e6);
        return 0;
    }

    if (o.bench_mode) {
        json::Value req;
        req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
        req["messages"].type = json::Value::Array;
        json::Value m;
        m["role"] = json::Value{json::Value::String, false, 0, "user"};
        m["content"] = json::Value{json::Value::String, false, 0, o.bench_prompt};
        req["messages"].arr.push_back(std::move(m));
        auto ids = tok.encode_chat(req);
        fprintf(stderr, "[bench-generic] Prompt tokens: %zu\n", ids.size());
        if ((int)ids.size() >= model.max_seq_len) throw std::runtime_error("prompt longer than --max-seq-len");

        model.reset_cache();
        if (o.profile_mode) { model.reset_profile(); model.profile_stages = true; }
        auto t0 = std::chrono::steady_clock::now();
        int32_t next_tok = 0;
        for (int p = 0; p < (int)ids.size();) {
            int n = std::min(model.max_batch_tokens, (int)ids.size() - p);
            next_tok = model.forward_and_greedy(ids.data() + p, n, p);
            if (model.draft_k > 0) model.commit_dspark_context(n, p, 0);
            p += n;
        }
        auto t1 = std::chrono::steady_clock::now();
        double prefill_s = std::chrono::duration<double>(t1 - t0).count();

        std::vector<int32_t> gen{next_tok};
        int pos = (int)ids.size();
        int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
        auto td0 = std::chrono::steady_clock::now();
        if (model.draft_k > 0) {
            int32_t drafts[32], verify_in[33], verify_out[33];
            double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
            while ((int)gen.size() < o.bench_tokens && pos < model.max_seq_len) {
                if (tok.is_stop_token(next_tok)) break;
                int cur_k = std::min({model.draft_k, 32, o.bench_tokens - (int)gen.size(), model.max_seq_len - pos - 1});
                if (cur_k <= 0) {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                    break;
                }
                auto ts0 = std::chrono::steady_clock::now();
                int n_draft = model.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                auto ts1 = std::chrono::steady_clock::now();
                draft_ms += std::chrono::duration<double, std::milli>(ts1 - ts0).count();
                if (n_draft <= 0) {
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                    continue;
                }
                verify_in[0] = next_tok;
                for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                auto ts2 = std::chrono::steady_clock::now();
                model.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                auto ts3 = std::chrono::steady_clock::now();
                verify_ms += std::chrono::duration<double, std::milli>(ts3 - ts2).count();
                int acc = 0;
                for (int j = 0; j < n_draft; ++j) {
                    if (verify_out[j] == drafts[j]) ++acc;
                    else break;
                }
                int emitted = acc + 1;
                auto ts4 = std::chrono::steady_clock::now();
                model.commit_dspark_context(emitted, pos, 0);
                auto ts5 = std::chrono::steady_clock::now();
                commit_ms += std::chrono::duration<double, std::milli>(ts5 - ts4).count();
                spec_steps += 1;
                spec_drafted += n_draft;
                spec_accepted += acc;
                bool hit_eos = false;
                for (int j = 0; j < acc; ++j) {
                    gen.push_back(drafts[j]);
                    if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                }
                if (!hit_eos && (int)gen.size() < o.bench_tokens) {
                    next_tok = verify_out[acc];
                    gen.push_back(next_tok);
                    if (tok.is_stop_token(next_tok)) hit_eos = true;
                }
                pos += emitted;
                if (hit_eos) break;
            }
            if (o.profile_mode && spec_steps > 0) {
                fprintf(stderr, "[spec-profile] rounds=%d avg: draft=%.2f ms, verify=%.2f ms, commit=%.2f ms (total=%.2f ms/round)\n",
                        spec_steps, draft_ms / spec_steps, verify_ms / spec_steps, commit_ms / spec_steps,
                        (draft_ms + verify_ms + commit_ms) / spec_steps);
            }
        } else {
            for (int step = 1; step < o.bench_tokens && pos < model.max_seq_len; ++step) {
                if (tok.is_stop_token(next_tok)) break;
                next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                gen.push_back(next_tok);
            }
        }
        auto td1 = std::chrono::steady_clock::now();
        if (o.profile_mode) model.print_profile();
        if (!o.export_expert_profile_path.empty()) model.export_expert_profile(o.export_expert_profile_path);
        double dec_s = std::chrono::duration<double>(td1 - td0).count();
        int dec_n = (int)gen.size() - 1;
        printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
        printf("=== METRICS ===\n");
        printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
        if (dec_n > 0) {
            printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n", dec_n, dec_s, dec_n / dec_s,
                   (dec_s * 1000.0) / dec_n);
        }
        if (spec_steps > 0) {
            printf("Spec   : %s k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step\n",
                   model.has_draft_model() ? "draft-gguf" : "ngram-pld", model.draft_k,
                   spec_steps, spec_accepted, spec_drafted,
                   100.0 * spec_accepted / std::max(1, spec_drafted),
                   (double)(spec_accepted + spec_steps) / spec_steps);
        }
        printf("KV     : %s, %.1f MB allocated (%.1f KB/token)\n", ink::kv_cache_type_name(model.kv_type),
               model.kv_bytes_allocated() / 1e6, model.kv_bytes_per_token() / 1024.0);
        return 0;
    }

    {
        ink::OpenAIServer<ink::GenericTransformerModel> server(
            model, tok, o.served_name, o.port, o.otlp_endpoint, o.api_key,
            o.default_temp, o.default_top_p, o.verbose, o.loop_stop, o.default_thinking_budget,
            o.default_min_p, o.default_dry_multiplier, o.default_dry_base,
            o.default_dry_allowed_length, o.default_dry_penalty_last_n, o.dashboard,
            o.dashboard_cors_origin, o.loop_action, o.loop_nudge, o.loop_tool_threshold,
            o.default_top_k, o.default_reserve_answer_tokens);
        server.set_bind_host(o.bind_host);
        server.set_model_display_name(ink::resolve_dashboard_model_name(
            o.served_name, o.served_name_explicit, o.model_path));
        if (model.pp_comm) {
            server.set_pipeline_parallel_comm(model.pp_comm.get());
        }
        ink::SignalShutdownGuard sig_guard(server);
        server.run();
    }
    if (!o.export_expert_profile_path.empty()) model.export_expert_profile(o.export_expert_profile_path);
    return 0;
}


static std::vector<std::string> normalize_path_flags(std::vector<std::string> in) {
    auto abs_one = [](const std::string& p) {
        if (p.empty()) return p;
        if (p[0] == '/') return p;
        std::error_code ec;
        auto a = std::filesystem::absolute(p, ec);
        if (ec) return p;
        return a.lexically_normal().string();
    };
    auto is_path_flag = [](const std::string& f) {
        return f == "--draft-model" || f == "--draft-vocab-file" || f == "--dflash2" || f == "--eagle3" ||
               f == "--loop-sidecar" || f == "--dump-imatrix" || f == "--calib-file" || f == "--ssd-cache";
    };
    for (size_t i = 0; i < in.size(); ++i) {
        if (is_path_flag(in[i]) && i + 1 < in.size()) {
            std::string v = in[i + 1];
            if (in[i] == "--ssd-cache") {
                std::vector<std::string> parts;
                std::string cur;
                for (char c : v) {
                    if (c == ',') { parts.push_back(cur); cur.clear(); }
                    else cur.push_back(c);
                }
                parts.push_back(cur);
                std::string joined;
                for (size_t j = 0; j < parts.size(); ++j) {
                    if (j) joined += ",";
                    joined += abs_one(parts[j]);
                }
                in[i + 1] = joined;
            } else {
                in[i + 1] = abs_one(v);
            }
            ++i;
        }
    }
    return in;
}

// Resolve effective credentials: export an explicit --api-key to the child env (overriding
// stale env), otherwise fall back to the existing WARPGRID_API_KEY. Recomputes the flag from
// the effective state so start and restart never persist a stale flag.
static bool resolve_api_credentials(std::string& api_key) {
#if !defined(_WIN32)
    if (!api_key.empty()) ::setenv("WARPGRID_API_KEY", api_key.c_str(), 1);
#else
    if (!api_key.empty()) _putenv_s("WARPGRID_API_KEY", api_key.c_str());
#endif
    const char* env = std::getenv("WARPGRID_API_KEY");
    return env != nullptr && env[0] != '\0';
}

// Verify a live PID matches a recorded start identity. False when identity cannot be checked.
static bool identity_matches(int pid, long long start_epoch) {
    return pid > 0 && start_epoch > 0 && ink::pid_alive(pid) && ink::process_matches(pid, start_epoch);
}

static std::string self_exe_path() {
#if defined(__linux__)
    char buf[4096];
    ssize_t n = ::readlink("/proc/self/exe", buf, sizeof(buf) - 1);
    if (n > 0) { buf[n] = '\0'; return std::string(buf); }
#elif defined(__APPLE__)
    char buf[4097];
    uint32_t size = sizeof(buf);
    if (_NSGetExecutablePath(buf, &size) == 0) return std::string(buf);
#elif defined(_WIN32)
    char buf[MAX_PATH];
    DWORD n = GetModuleFileNameA(nullptr, buf, MAX_PATH);
    if (n > 0 && n < MAX_PATH) return std::string(buf, n);
#endif
    return "warpgrid";
}

static int run_lifecycle(const std::string& cmd, int argc, char** argv) {
    std::string state_dir = ink::default_state_dir();
    std::string instance = "default";
    bool instance_explicit = false;
    bool show_all = false;
    std::string model_dir;
    std::string served_name;
    int port = 8888;
    std::vector<std::string> extra_argv;
    bool follow = false;
    int tail_n = 50;
    int start_timeout_ms = 30000;
    std::string api_key;
    for (int i = 0; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--state-dir" && i + 1 < argc) state_dir = argv[++i];
        else if (a == "--instance" && i + 1 < argc) { instance = argv[++i]; instance_explicit = true; }
        else if (a == "--all" || a == "-a") show_all = true;
        else if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--served-model-name" && i + 1 < argc) served_name = argv[++i];
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if (a == "-f" || a == "--follow") follow = true;
        else if (a == "--tail" && i + 1 < argc) tail_n = std::stoi(argv[++i]);
        else if (a == "--start-timeout-ms" && i + 1 < argc) start_timeout_ms = std::stoi(argv[++i]);
        else if (a == "--help" || a == "-h") {
            fprintf(stderr, "Usage: %s <start|stop|status|restart|logs|list|ps> [--state-dir DIR] [--instance NAME] [--all] [--model DIR] [--port N] [--served-model-name NAME] [--start-timeout-ms MS] [--tail N] [-f]\n", "warpgrid");
            return 0;
        } else if (a == "--api-key") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "Error: --api-key requires a non-empty value\n");
                return 1;
            }
            api_key = argv[++i];
        } else if (a == "--api-key-file") {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') {
                fprintf(stderr, "Error: --api-key-file requires a file path (or '-' for stdin)\n");
                return 1;
            }
            std::string kf = argv[++i];
            if (kf == "-") {
                std::string key_err;
                if (!ink::read_api_key_from_file("-", api_key, key_err)) {
                    fprintf(stderr, "Error: %s\n", key_err.c_str());
                    return 1;
                }
            } else {
                extra_argv.push_back("--api-key-file");
                extra_argv.push_back(ink::make_absolute(kf));
            }
        }
        else extra_argv.push_back(a);
    }
    state_dir = ink::make_absolute(state_dir);
    model_dir = ink::make_absolute(model_dir);
    ink::LifecyclePaths paths(state_dir, instance);
    std::unique_ptr<ink::InstanceLock> instance_lock;
    if (cmd == "start" || cmd == "stop" || cmd == "restart") {
        ink::ensure_state_dir(state_dir);
        auto lk = std::make_unique<ink::InstanceLock>(state_dir, paths.instance);
        if (!lk->valid()) {
            fprintf(stderr, "Error: could not acquire lifecycle lock for instance %s\n", instance.c_str());
            return 1;
        }
        instance_lock = std::move(lk);
    }
    if (cmd == "start") {
        if (model_dir.empty()) {
            fprintf(stderr, "Error: start requires --model <snapshot_dir|model.gguf>\n");
            return 1;
        }
        int existing_pid = 0;
        long long existing_epoch = 0;
        std::vector<std::string> existing_argv; std::string existing_model;
        bool existing_state = ink::read_state(paths.state_file(), existing_argv, existing_model, nullptr, &existing_epoch);
        (void)existing_state;
        if (ink::read_pid_file(paths.pid_file(), existing_pid) && ink::pid_alive(existing_pid)) {
            if (identity_matches(existing_pid, existing_epoch)) {
                fprintf(stderr, "Error: warpgrid (%s) is already running (pid %d)\n", instance.c_str(), existing_pid);
                return 1;
            }
            // Stale pid file (dead daemon, reused pid, or missing/unverifiable identity).
            ink::remove_file_quiet(paths.pid_file());
            ink::remove_file_quiet(paths.state_file());
        }
        ink::ensure_state_dir(state_dir);
        std::vector<std::string> daemon_argv{"--model", model_dir};
        if (!served_name.empty()) { daemon_argv.push_back("--served-model-name"); daemon_argv.push_back(served_name); }
        daemon_argv.push_back("--port"); daemon_argv.push_back(std::to_string(port));
        extra_argv = normalize_path_flags(extra_argv);
        for (const auto& a : extra_argv) daemon_argv.push_back(a);
        bool has_api_key = resolve_api_credentials(api_key);
        long long start_epoch = (long long)std::time(nullptr);
        if (!ink::write_state(paths.state_file(), model_dir, daemon_argv, 0, start_epoch, has_api_key)) {
            fprintf(stderr, "Error: failed to write state file %s\n", paths.state_file().c_str());
            return 1;
        }
        long long launch_offset = ink::file_size(paths.log_file());
        int child_pid = 0;
        if (!ink::daemonize(paths.log_file(), child_pid)) {
            int pid = 0;
            bool ok = false;
            for (int i = 0; i < 100; ++i) {
                if (ink::read_pid_file(paths.pid_file(), pid) && ink::pid_alive(pid)) { ok = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (ok) {
                long long real_epoch = ink::process_start_epoch(pid);
                if (real_epoch > 0) ink::write_state(paths.state_file(), model_dir, daemon_argv, 0, real_epoch, has_api_key);
            }
            if (ok && !ink::wait_for_log_line(paths.log_file(), "Listening on", start_timeout_ms, launch_offset, pid)) {
                fprintf(stderr, "Error: daemon started but did not bind port %d (see %s)\n", port, paths.log_file().c_str());
                if (ink::pid_alive(pid)) ink::terminate_pid(pid, false);
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            if (!ok) {
                fprintf(stderr, "Error: daemon failed to start (see %s)\n", paths.log_file().c_str());
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            printf("Started warpgrid (pid %d)\n", pid);
            return 0;
        }
#if defined(_WIN32)
        fprintf(stderr, "Error: daemon start is not supported on Windows; run warpgrid directly in foreground or via Start-Process\n");
        return 1;
#else
        ink::write_pid_file(paths.pid_file(), (int)getpid());
        instance_lock->close_child();
        instance_lock.reset();
        std::string exe = self_exe_path();
        std::vector<std::string> re_argv{exe};
        for (const auto& a : daemon_argv) re_argv.push_back(a);
        std::vector<char*> re_argv_ptrs;
        for (auto& a : re_argv) re_argv_ptrs.push_back(const_cast<char*>(a.c_str()));
        re_argv_ptrs.push_back(nullptr);
        execv(exe.c_str(), re_argv_ptrs.data());
        fprintf(stderr, "Error: failed to exec warpgrid\n");
        _exit(1);
#endif
    }
    if (cmd == "stop") {
        int pid = 0;
        if (!ink::read_pid_file(paths.pid_file(), pid) || !ink::pid_alive(pid)) {
            printf("warpgrid (%s) is not running\n", instance.c_str());
            ink::remove_file_quiet(paths.pid_file());
            return 0;
        }
        long long start_epoch = 0;
        std::vector<std::string> argv_state; std::string model_dir2;
        ink::read_state(paths.state_file(), argv_state, model_dir2, nullptr, &start_epoch);
        if (!identity_matches(pid, start_epoch)) {
            printf("warpgrid (%s) pid %d does not match recorded start time; refusing to kill\n", instance.c_str(), pid);
            ink::remove_file_quiet(paths.pid_file());
            return 1;
        }
        ink::terminate_pid(pid, false);
        for (int i = 0; i < 50; ++i) {
            if (!ink::pid_alive(pid)) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (ink::pid_alive(pid)) {
            ink::terminate_pid(pid, true);
            for (int i = 0; i < 20; ++i) {
                if (!ink::pid_alive(pid)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
        }
        ink::remove_file_quiet(paths.pid_file());
        printf("Stopped warpgrid (pid %d)\n", pid);
        return 0;
    }
    auto print_instance_list = [&]() -> int {
        auto names = ink::list_instances(state_dir);
        if (names.empty()) {
            printf("No warpgrid instances found in %s\n", state_dir.c_str());
            return (cmd == "status") ? 1 : 0;
        }
        int running_count = 0;
        printf("%-20s %-10s %-8s %-7s %s\n", "INSTANCE", "STATUS", "PID", "PORT", "MODEL");
        for (const auto& name : names) {
            auto info = ink::inspect_instance(state_dir, name);
            if (info.running) ++running_count;
            std::string pid_str = info.running ? std::to_string(info.pid) : "-";
            std::string port_str = info.port.empty() ? "-" : info.port;
            std::string model_str = info.model.empty() ? "-" : info.model;
            printf("%-20s %-10s %-8s %-7s %s\n",
                   info.name.c_str(),
                   info.running ? "running" : "stopped",
                   pid_str.c_str(),
                   port_str.c_str(),
                   model_str.c_str());
        }
        return (cmd == "status" && running_count == 0) ? 1 : 0;
    };

    if (cmd == "list" || cmd == "ps") {
        return print_instance_list();
    }
    if (cmd == "status") {
        if (show_all) {
            return print_instance_list();
        }
        auto info = ink::inspect_instance(state_dir, instance);
        if (!info.running) {
            if (!instance_explicit) {
                auto names = ink::list_instances(state_dir);
                if (!names.empty()) {
                    return print_instance_list();
                }
            }
            printf("warpgrid (%s) is not running\n", instance.c_str());
            return 1;
        }
        printf("warpgrid (%s) is running (pid %d)\n", instance.c_str(), info.pid);
        if (!info.port.empty()) printf("  port: %s\n", info.port.c_str());
        if (!info.model.empty()) printf("  model: %s\n", info.model.c_str());
        return 0;
    }
    if (cmd == "restart") {
        int pid = 0;
        long long start_epoch = 0;
        std::vector<std::string> argv_state; std::string model_dir2;
        bool has_api_key_saved = false;
        if (!ink::read_state(paths.state_file(), argv_state, model_dir2, nullptr, &start_epoch, &has_api_key_saved)) {
            fprintf(stderr, "Error: no state file found at %s (cannot restart)\n", paths.state_file().c_str());
            return 1;
        }
        // Recompute credentials from the effective environment (explicit --api-key wins);
        // never persist the stale flag from the original start.
        bool has_api_key = resolve_api_credentials(api_key);
        if (!has_api_key && has_api_key_saved) {
            fprintf(stderr, "Error: instance was started with --api-key, but WARPGRID_API_KEY is not set in this shell; restart would launch with no key\n");
            return 1;
        }
        if (ink::read_pid_file(paths.pid_file(), pid) && ink::pid_alive(pid)) {
            if (!identity_matches(pid, start_epoch)) {
                fprintf(stderr, "Error: pid %d does not match recorded start time; refusing to kill\n", pid);
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            ink::terminate_pid(pid, false);
            for (int i = 0; i < 50; ++i) {
                if (!ink::pid_alive(pid)) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (ink::pid_alive(pid)) ink::terminate_pid(pid, true);
            if (!ink::wait_for_confirmed_exit(pid, start_epoch, 5000)) {
                fprintf(stderr, "Error: pid %d did not exit after SIGKILL (see instance %s)\n", pid, instance.c_str());
                return 1;
            }
            ink::remove_file_quiet(paths.pid_file());
        }
        int restart_port = 8888;
        for (size_t i = 0; i < argv_state.size(); ++i) {
            if (argv_state[i] == "--port" && i + 1 < argv_state.size()) {
                restart_port = std::stoi(argv_state[i + 1]);
                break;
            }
        }
        std::vector<std::string> daemon_argv = normalize_path_flags(argv_state);
        for (size_t i = 0; i < daemon_argv.size(); ++i) {
            if (daemon_argv[i] == "--model" && i + 1 < daemon_argv.size()) {
                daemon_argv[i + 1] = ink::make_absolute(daemon_argv[i + 1]);
                ++i;
            }
        }
        long long start_epoch2 = (long long)std::time(nullptr);
        if (!ink::write_state(paths.state_file(), model_dir2, daemon_argv, 0, start_epoch2, has_api_key)) {
            fprintf(stderr, "Error: failed to write state file %s\n", paths.state_file().c_str());
            return 1;
        }
        long long launch_offset = ink::file_size(paths.log_file());
        int child_pid = 0;
        if (!ink::daemonize(paths.log_file(), child_pid)) {
            int pid2 = 0;
            bool ok = false;
            for (int i = 0; i < 100; ++i) {
                if (ink::read_pid_file(paths.pid_file(), pid2) && ink::pid_alive(pid2)) { ok = true; break; }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            if (ok) {
                long long real_epoch = ink::process_start_epoch(pid2);
                if (real_epoch > 0) ink::write_state(paths.state_file(), model_dir2, daemon_argv, 0, real_epoch, has_api_key);
            }
            if (ok && !ink::wait_for_log_line(paths.log_file(), "Listening on", start_timeout_ms, launch_offset, pid2)) {
                fprintf(stderr, "Error: daemon started but did not bind port %d (see %s)\n", restart_port, paths.log_file().c_str());
                if (ink::pid_alive(pid2)) ink::terminate_pid(pid2, false);
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            if (!ok) {
                fprintf(stderr, "Error: daemon failed to start (see %s)\n", paths.log_file().c_str());
                ink::remove_file_quiet(paths.state_file());
                ink::remove_file_quiet(paths.pid_file());
                return 1;
            }
            printf("Restarted warpgrid (pid %d)\n", pid2);
            return 0;
        }
#if defined(_WIN32)
        fprintf(stderr, "Error: daemon restart is not supported on Windows; run warpgrid directly\n");
        return 1;
#else
        ink::write_pid_file(paths.pid_file(), (int)getpid());
        instance_lock->close_child();
        instance_lock.reset();
        std::string exe = self_exe_path();
        std::vector<std::string> re_argv{exe};
        for (const auto& a : daemon_argv) re_argv.push_back(a);
        std::vector<char*> re_argv_ptrs;
        for (auto& a : re_argv) re_argv_ptrs.push_back(const_cast<char*>(a.c_str()));
        re_argv_ptrs.push_back(nullptr);
        execv(exe.c_str(), re_argv_ptrs.data());
        fprintf(stderr, "Error: failed to exec warpgrid\n");
        _exit(1);
#endif
    }
    if (cmd == "logs") {
        if (!std::filesystem::exists(paths.log_file())) {
            fprintf(stderr, "No log file at %s\n", paths.log_file().c_str());
            return 1;
        }
        auto lines = ink::read_tail_lines(paths.log_file(), tail_n);
        for (const auto& l : lines) printf("%s\n", l.c_str());
        if (follow) {
            std::ifstream ff(paths.log_file(), std::ios::in | std::ios::binary | std::ios::ate);
            auto pos = ff.tellg();
            while (true) {
                ff.close();
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                ff.open(paths.log_file(), std::ios::in | std::ios::binary | std::ios::ate);
                auto new_pos = ff.tellg();
                if (new_pos > pos) {
                    ff.seekg(pos);
                    std::string new_line;
                    while (std::getline(ff, new_line)) {
                        printf("%s\n", new_line.c_str());
                        fflush(stdout);
                    }
                    pos = new_pos;
                }
            }
        }
        return 0;
    }
    fprintf(stderr, "Unknown lifecycle command: %s\n", cmd.c_str());
    return 1;
}

} // namespace

#if defined(WARPGRID_ROCM)
// Estimate the largest max_seq (multiple of 512) whose per-slot KV/state cost
// still fits the model's fixed VRAM appetite with a safety margin. Mirrors the
// slot allocation arithmetic in models/qwen4/rocm/model.hip load() (KV caches,
// linear conv/SSM state, PLE hist/conv) plus a fixed-weights estimate from the
// on-disk safetensors sizes. This is a default-only heuristic: an explicit
// --max-seq-len is never silently reduced (caller enforces that).
static int q4_vram_fit_max_seq(const std::string& model_dir, int requested, int max_slots,
                               int chunk, double vram_budget_gb, double hicache_ram_gb = -1.0) {
    using ink::Qwen4Config;
    Qwen4Config cfg;
    try {
        cfg = Qwen4Config::load(model_dir + "/config.json");
    } catch (...) {
        return requested;  // let the real loader produce the error
    }
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return requested;
    size_t free_b = 0, total_b = 0;
    if (hipMemGetInfo(&free_b, &total_b) != hipSuccess) return requested;

    // Resident-vs-streamed split from actual safetensors headers (data_offsets):
    // routed-expert tensors stream under WARPGRID_Q4_COLD_MOE, PLE n-gram shards
    // stream under WARPGRID_Q4_NVME_PLE; everything else counts as resident.
    size_t expert_disk = 0, ple_disk = 0, other_disk = 0;
    try {
        for (const auto& entry : std::filesystem::directory_iterator(model_dir)) {
            if (entry.path().extension() != ".safetensors") continue;
            std::ifstream sf(entry.path(), std::ios::binary);
            uint64_t hlen = 0;
            sf.read(reinterpret_cast<char*>(&hlen), 8);
            if (!sf || hlen == 0 || hlen > (64u << 20)) continue;
            std::string hbuf(hlen, '\0');
            sf.read(hbuf.data(), static_cast<std::streamsize>(hlen));
            size_t pos = 0;
            while ((pos = hbuf.find('"', pos)) != std::string::npos) {
                size_t end_k = hbuf.find('"', pos + 1);
                if (end_k == std::string::npos) break;
                std::string key = hbuf.substr(pos + 1, end_k - pos - 1);
                size_t colon = hbuf.find(':', end_k);
                size_t obj_end = hbuf.find('}', colon);
                if (colon == std::string::npos || obj_end == std::string::npos) { pos = end_k + 1; continue; }
                size_t bo = hbuf.find("\"data_offsets\":[", colon);
                if (bo != std::string::npos && bo < obj_end) {
                    size_t comma = hbuf.find(',', bo);
                    size_t br = hbuf.find(']', comma);
                    if (comma != std::string::npos && br != std::string::npos && br < obj_end) {
                        uint64_t b0 = std::strtoull(hbuf.substr(bo + 16, comma - bo - 16).c_str(), nullptr, 10);
                        uint64_t b1 = std::strtoull(hbuf.substr(comma + 1, br - comma - 1).c_str(), nullptr, 10);
                        uint64_t nbytes = b1 > b0 ? b1 - b0 : 0;
                        if (key.find("ngram_embedding") != std::string::npos) ple_disk += nbytes;
                        else if (key.find(".experts.") != std::string::npos) expert_disk += nbytes;
                        else {
                            other_disk += nbytes;
                            // Native NVFP4 dense .weight (dtype U8) is expanded into a resident
                            // BF16 copy (2*N*K = 4 * packed N*K/2 bytes) by load_linear_weight.
                            size_t dt_u8 = hbuf.find("\"dtype\":\"U8\"", colon);
                            if (dt_u8 != std::string::npos && dt_u8 < obj_end &&
                                key.size() >= 7 && key.compare(key.size() - 7, 7, ".weight") == 0) {
                                other_disk += 4u * nbytes;
                            }
                        }
                    }
                }
                pos = obj_end + 1;
            }
        }
    } catch (...) {
        return requested;
    }
    if (expert_disk + ple_disk + other_disk == 0) return requested;  // scan failed; loader will error
    // Without an opt-in env, the corresponding tensors load resident: PLE shards
    // go through load_to_gpu, routed experts through the per-layer gpu_alloc path.
    // qwen4-rocm auto-enables cold_moe and PLE staging unless explicitly
    // disabled, so the streamed pools are not resident by default.
    size_t resident_non_pool = other_disk;
    const char* cm_env = std::getenv("WARPGRID_Q4_COLD_MOE");
    const char* ple_env = std::getenv("WARPGRID_Q4_NVME_PLE");
    const bool cold_on = ink::Qwen4ColdExpertStageLayout::resolve_cold_moe_enabled(
        cm_env, ink::qwen4_rocm_supports_chunked_deltanet(), free_b);
    const bool ple_on = ink::Qwen4ColdExpertStageLayout::resolve_nvme_ple_enabled(ple_env, free_b);
    if (!cold_on) resident_non_pool += expert_disk;
    if (!ple_on) resident_non_pool += ple_disk;

    const ink::Qwen4RocmCacheOptions cache;
    const int req_pool_slots = ink::Qwen4ColdExpertStageLayout::parse_pool_slots_env(
        std::getenv("WARPGRID_Q4_COLD_POOL"));
    double pool_budget_gb = vram_budget_gb;
    const double env_pool_gb = ink::Qwen4ColdExpertStageLayout::parse_positive_gb_env(
        std::getenv("WARPGRID_Q4_COLD_POOL_GB"));
    if (env_pool_gb > 0.0) pool_budget_gb = env_pool_gb;
    const int total_experts = cfg.num_experts * cfg.num_hidden_layers;
    const size_t one_expert = (total_experts > 0) ? (expert_disk / static_cast<size_t>(total_experts)) : 0;

    // Margin: scratch/buffers/workspace/concurrency headroom.
    const size_t margin = 2ULL << 30;  // 2 GiB
    auto pool_bytes_for = [&](int seq, size_t post_pool_reserve) -> size_t {
        (void)seq;
        if (!cold_on || one_expert == 0) return 0;
        const size_t total_reserve = resident_non_pool + post_pool_reserve;
        const size_t max_pool_bytes = ink::Qwen4ColdExpertStageLayout::clamp_vram_budget_bytes(
            pool_budget_gb, free_b, total_reserve);
        const int pool_slots = ink::Qwen4ColdExpertStageLayout::plan_pool_slots(
            req_pool_slots, pool_budget_gb, one_expert, total_experts,
            4096, cfg.num_experts, max_pool_bytes);
        return static_cast<size_t>(pool_slots) * one_expert;
    };

    int est_integrated = 0;
    (void)hipDeviceGetAttribute(&est_integrated, hipDeviceAttributeIntegrated, dev);
    const double est_vram_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
    const double est_hc_ram = ink::resolve_hicache_ram_gb_from_env(hicache_ram_gb);
    int est_pc_env = (cache.prefix_gb <= 0.0) ? 0 : -1;
    if (const char* pc = std::getenv("WARPGRID_Q4_PREFIX_CACHE"); pc && cache.prefix_gb > 0.0) {
        est_pc_env = (std::atoi(pc) != 0) ? 1 : 0;
    }
    const bool host_hicache_planned = (est_integrated == 0) && (est_pc_env != 0) &&
        ((est_hc_ram > 0.0) || (est_hc_ram < 0.0 && est_vram_gib <= 16.5 && est_pc_env != 1));
    const double est_vram_prefix_gb = (cache.stream || host_hicache_planned) ? 0.0 : cache.prefix_gb;

    const size_t req_post_pool = ink::Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
        cfg, requested, max_slots, chunk, cache.stream, est_vram_prefix_gb, margin);
    const size_t req_pool_bytes = pool_bytes_for(requested, req_post_pool);
    fprintf(stderr,
            "[warpgrid] VRAM fit: free=%.2f GiB resident=%.2f GiB margin=%.1f GiB slots=%d (of %d)\n",
            free_b / 1073741824.0, (resident_non_pool + req_pool_bytes) / 1073741824.0,
            margin / 1073741824.0, max_slots, requested);
    int best = 512;
    bool found = false;
    for (int seq = requested; seq >= 512; seq -= 512) {
        const size_t post_pool = ink::Qwen4ColdExpertStageLayout::estimate_post_pool_vram_reserve(
            cfg, seq, max_slots, chunk, cache.stream, est_vram_prefix_gb, margin);
        const size_t need = resident_non_pool + pool_bytes_for(seq, post_pool) + post_pool;
        if (need <= free_b) { best = seq; found = true; break; }
    }
    if (!found) {
        fprintf(stderr,
                "[warpgrid] VRAM fit: free=%.2f GiB <= resident %.2f GiB + prefix + margin; "
                "context cannot fit even at 512 (enable WARPGRID_Q4_COLD_MOE / "
                "WARPGRID_Q4_NVME_PLE to stream weights)\n",
                free_b / 1073741824.0, (resident_non_pool + req_pool_bytes) / 1073741824.0);
    }
    return best;
}
#endif

static inline bool is_expert_bank_layers_auto(const std::string& spec) {
    if (spec.size() != 4) return false;
    std::string low;
    low.reserve(4);
    for (char c : spec) {
        if (c >= 'A' && c <= 'Z') low.push_back(static_cast<char>(c - 'A' + 'a'));
        else low.push_back(c);
    }
    return low == "auto";
}

#if !defined(WARPGRID_NO_CUDA)
namespace {

static volatile std::sig_atomic_t g_expert_bank_stop = 0;

void expert_bank_signal_handler(int signo) {
    g_expert_bank_stop = (signo != 0) ? signo : SIGTERM;
}

void install_expert_bank_signal_handlers() {
    g_expert_bank_stop = 0;
#ifndef _WIN32
    struct sigaction sa{};
    sa.sa_handler = expert_bank_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
#else
    std::signal(SIGINT, expert_bank_signal_handler);
    std::signal(SIGTERM, expert_bank_signal_handler);
#endif
}

inline uint16_t current_build_expert_pool_backend_id() {
#if defined(WARPGRID_METAL)
    return static_cast<uint16_t>(ink::ExpertPoolBackendId::Metal);
#elif defined(WARPGRID_ROCM)
    return static_cast<uint16_t>(ink::ExpertPoolBackendId::Rocm);
#else
    return static_cast<uint16_t>(ink::ExpertPoolBackendId::Cuda);
#endif
}

inline std::string detect_nemochonk_quant_format_fast(const std::string& model_dir) {
    const std::string idx_candidates[] = {
        model_dir + "/model.safetensors.index.json",
        model_dir + "/consolidated.safetensors.index.json",
    };
    for (const auto& p : idx_candidates) {
        std::ifstream f(p);
        if (!f) continue;
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        if (buf.find(".trellis\"") != std::string::npos) return "exl3";
        return "mxfp4";
    }
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator(model_dir, ec)) {
        if (ec) break;
        if (!entry.is_regular_file(ec)) continue;
        if (entry.path().extension() != ".safetensors") continue;
        std::ifstream sf(entry.path(), std::ios::binary);
        if (!sf) continue;
        uint64_t hdr_len = 0;
        sf.read(reinterpret_cast<char*>(&hdr_len), sizeof(hdr_len));
        if (sf.gcount() != static_cast<std::streamsize>(sizeof(hdr_len))) continue;
        size_t to_read = static_cast<size_t>(std::min<uint64_t>(hdr_len, 4ULL * 1024ULL * 1024ULL));
        std::string hdr(to_read, '\0');
        sf.read(hdr.data(), static_cast<std::streamsize>(to_read));
        if (hdr.find(".trellis\"") != std::string::npos) return "exl3";
    }
    return "mxfp4";
}

inline uint64_t estimate_nemochonk_moe_bytes_per_layer(
    const std::string& model_dir,
    const ink::NemoChonkConfig& cfg,
    const std::string& quant_format) {
    const int E = std::max(1, cfg.moe.num_experts);
    if (quant_format == "exl3") {
        try {
            SafetensorsFile st;
            st.open(model_dir);
            for (const auto& blk : cfg.blocks) {
                if (blk.ffn != ink::NemoChonkFfnType::MoE) continue;
                const std::string pfx_native = "layers." + std::to_string(blk.ffn_sublayer) + ".feed_forward.experts.";
                const std::string pfx_hf = "model.language_model.layers." + std::to_string(blk.block_idx) + ".ffn.experts.";
                uint64_t layer_bytes = 0ULL;
                int found = 0;
                for (int e = 0; e < E; ++e) {
                    const std::string sfx = std::to_string(e) + ".";
                    const std::string base = st.has(pfx_native + sfx + "w1.trellis")
                        ? (pfx_native + sfx)
                        : (st.has(pfx_hf + sfx + "w1.trellis") ? (pfx_hf + sfx) : std::string());
                    if (base.empty()) continue;
                    const char* parts[6] = {"w1.trellis", "w1.suh", "w1.svh", "w2.trellis", "w2.suh", "w2.svh"};
                    for (const char* pt : parts) {
                        if (st.has(base + pt)) {
                            layer_bytes += static_cast<uint64_t>(st.info(base + pt).nbytes);
                        }
                    }
                    ++found;
                }
                if (found > 0) {
                    return (found == E) ? layer_bytes : ((layer_bytes / static_cast<uint64_t>(found)) * static_cast<uint64_t>(E));
                }
            }
        } catch (...) {
        }
        return static_cast<uint64_t>(E) *
            ink::NemoChonkColdMoePlan::make_exl3(
                E, 0, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim, 8u, 8u,
                cfg.moe.num_experts_per_tok).raw_expert_bytes;
    }
    return static_cast<uint64_t>(E) *
        ink::NemoChonkColdMoePlan::make(
            E, 0, cfg.moe.expert_hidden_dim, cfg.moe.expert_latent_dim,
            cfg.moe.num_experts_per_tok).raw_expert_bytes;
}

static void start_cluster_node_announcer(
    ink::ClusterNodeAnnouncer& announcer,
    const ClusterDiscoveryOptions& disc_opts,
    const std::string& role,
    const std::string& bind_host,
    uint16_t bound_port,
    uint16_t backend_id,
    uint64_t model_digest,
    const std::string& quant_format) {
    if (!disc_opts.discover && disc_opts.seed_addr.empty()) return;
    ink::ClusterNodeAnnouncement ann;
    ann.node_id = ink::generate_cluster_node_id();
    ann.role = role;
    ann.backend = ink::expert_pool_backend_name(backend_id);
    ann.address = ink::detect_advertisable_host(bind_host) + ":" + std::to_string(bound_port);
    ann.model_digest = model_digest;
    ann.quant_format = quant_format;
    ann.ttl_ms = ink::kClusterDiscoveryDefaultTtlMs;
    auto sample_vram = [](ink::ClusterNodeAnnouncement& a) {
        ink::GpuMemoryInfo gm{};
        if (ink::read_gpu_memory_info(gm) && gm.available) {
            uint64_t tot = gm.vram_total_bytes + gm.gtt_total_bytes;
            uint64_t used = gm.vram_used_bytes + gm.gtt_used_bytes;
            a.total_vram_bytes = tot;
            a.free_vram_bytes = (tot > used) ? (tot - used) : 0ULL;
        }
    };
    sample_vram(ann);
    announcer.start(disc_opts.discover, disc_opts.seed_addr, std::move(ann), sample_vram);
}

template <typename ModelT, typename LoadFn>
int run_expert_bank_standby_server(
    ModelT& model,
    const char* model_label,
    uint32_t hidden_dim,
    uint32_t num_experts,
    uint32_t bank_max_chunk,
    const std::string& bind_host,
    int port,
    uint64_t pool_digest,
    const std::string& pool_quant,
    const std::string& api_key,
    LoadFn&& load_fn,
    const ClusterDiscoveryOptions& disc_opts = {}) {
    if (!api_key.empty()) {
        fprintf(stderr, "[expert-pool] Error: --expert-bank-serve does not support --api-key authentication; bind to a private/loopback interface without --api-key\n");
        return 1;
    }
    if (model.tp_size > 1) {
        fprintf(stderr, "[expert-pool] Error: --expert-bank-serve is not supported with --tp-size > 1\n");
        return 1;
    }
    bool loaded_once = false;
    ink::ExpertPoolServerConfig scfg;
    scfg.bind_host = bind_host;
    scfg.port = static_cast<uint16_t>(port);
    scfg.weight_digest_u64 = pool_digest;
    scfg.hidden_dim = hidden_dim;
    scfg.num_experts = num_experts;
    scfg.max_chunk = bank_max_chunk;
    scfg.quant_format = pool_quant;
    scfg.backend_id = current_build_expert_pool_backend_id();
    scfg.standby_mode = true;
    scfg.gpu_mem_sampler = [](uint64_t& used, uint64_t& total) {
        ink::GpuMemoryInfo gm{};
        if (ink::read_gpu_memory_info(gm) && gm.available) {
            used = gm.vram_used_bytes + gm.gtt_used_bytes;
            total = gm.vram_total_bytes + gm.gtt_total_bytes;
        }
    };
    scfg.assign_layers_fn = [&](int ls, int le) -> bool {
        if (le < ls) {
            fprintf(stderr, "[expert-pool] standby peer assigned 0 layers (staying idle)\n");
            return true;
        }
        if (loaded_once) {
            return (ls == model.expert_bank_layer_start && le == model.expert_bank_layer_end);
        }
        fprintf(stderr, "[expert-pool] standby peer received assignment layers=%d-%d, loading routed experts...\n", ls, le);
        try {
            load_fn(ls, le);
            loaded_once = true;
            return true;
        } catch (const std::exception& e) {
            fprintf(stderr, "[expert-pool] standby load failed: %s\n", e.what());
            return false;
        }
    };
    ink::ExpertPoolServer bank_server(
        scfg,
        [&model](int layer_idx, int T, int K, const uint16_t* act, const int32_t* ids, const float* wts, uint16_t* out) {
            return model.eval_routed_experts(layer_idx, T, K, act, ids, wts, out);
        });
    install_expert_bank_signal_handlers();
    if (!bank_server.start()) {
        fprintf(stderr, "[expert-pool] failed to start standby bank server on %s:%d\n", bind_host.c_str(), port);
        return 1;
    }
    fprintf(stderr, "[expert-pool] standby %s bank server listening on %s:%u digest=0x%016llx quant=%s backend=%s (awaiting AssignLayers)\n",
            model_label, bind_host.c_str(), static_cast<unsigned>(bank_server.bound_port()),
            static_cast<unsigned long long>(pool_digest), pool_quant.c_str(),
            ink::expert_pool_backend_name(scfg.backend_id));
    ink::ClusterNodeAnnouncer announcer;
    start_cluster_node_announcer(
        announcer, disc_opts, "expert_bank", bind_host, bank_server.bound_port(),
        scfg.backend_id, pool_digest, pool_quant);
    while (!g_expert_bank_stop) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    fprintf(stderr, "[expert-pool] received signal %d, shutting down standby bank server\n", static_cast<int>(g_expert_bank_stop));
    announcer.stop();
    bank_server.stop();
    return 0;
}

template <typename ModelT>
int run_expert_bank_server(
    ModelT& model,
    const char* model_label,
    int n_layers,
    uint32_t hidden_dim,
    uint32_t num_experts,
    const std::string& bind_host,
    int port,
    const std::string& layers_spec,
    uint64_t pool_digest,
    const std::string& pool_quant,
    const std::string& api_key,
    const ClusterDiscoveryOptions& disc_opts = {}) {
    if (!api_key.empty()) {
        fprintf(stderr, "[expert-pool] Error: --expert-bank-serve does not support --api-key authentication; bind to a private/loopback interface without --api-key\n");
        return 1;
    }
    if (model.tp_size > 1) {
        fprintf(stderr, "[expert-pool] Error: --expert-bank-serve is not supported with --tp-size > 1\n");
        return 1;
    }
    int l_start = 0;
    int l_end = std::max(0, n_layers - 1);
    if (!layers_spec.empty()) {
        ink::parse_expert_pool_layer_range(layers_spec, l_start, l_end);
        l_end = std::min(l_end, std::max(0, n_layers - 1));
    }
    ink::ExpertPoolServerConfig scfg;
    scfg.bind_host = bind_host;
    scfg.port = static_cast<uint16_t>(port);
    scfg.weight_digest_u64 = pool_digest;
    scfg.hidden_dim = hidden_dim;
    scfg.num_experts = num_experts;
    scfg.layer_start = l_start;
    scfg.layer_end = l_end;
    scfg.max_chunk = static_cast<uint32_t>(std::max(0, model.max_batch_tokens));
    scfg.quant_format = pool_quant;
    scfg.backend_id = current_build_expert_pool_backend_id();
    scfg.gpu_mem_sampler = [](uint64_t& used, uint64_t& total) {
        ink::GpuMemoryInfo gm{};
        if (ink::read_gpu_memory_info(gm) && gm.available) {
            used = gm.vram_used_bytes + gm.gtt_used_bytes;
            total = gm.vram_total_bytes + gm.gtt_total_bytes;
        }
    };
    ink::ExpertPoolServer bank_server(
        scfg,
        [&model](int layer_idx, int T, int K, const uint16_t* act, const int32_t* ids, const float* wts, uint16_t* out) {
            return model.eval_routed_experts(layer_idx, T, K, act, ids, wts, out);
        });
    install_expert_bank_signal_handlers();
    if (!bank_server.start()) {
        fprintf(stderr, "[expert-pool] failed to start bank server on %s:%d\n", bind_host.c_str(), port);
        return 1;
    }
    fprintf(stderr, "[expert-pool] serving %s routed experts on %s:%u layers=%d-%d digest=0x%016llx quant=%s backend=%s\n",
            model_label, bind_host.c_str(), static_cast<unsigned>(bank_server.bound_port()),
            l_start, l_end, static_cast<unsigned long long>(pool_digest), pool_quant.c_str(),
            ink::expert_pool_backend_name(scfg.backend_id));
    ink::ClusterNodeAnnouncer announcer;
    start_cluster_node_announcer(
        announcer, disc_opts, "expert_bank", bind_host, bank_server.bound_port(),
        scfg.backend_id, pool_digest, pool_quant);
    while (!g_expert_bank_stop) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    fprintf(stderr, "[expert-pool] received signal %d, shutting down bank server\n", static_cast<int>(g_expert_bank_stop));
    announcer.stop();
    bank_server.stop();
    return 0;
}

template <typename ModelT>
struct ExpertPoolGuard {
    ModelT* model = nullptr;
    std::unique_ptr<ink::ExpertPoolClient> client;

    ExpertPoolGuard() = default;
    ExpertPoolGuard(const ExpertPoolGuard&) = delete;
    ExpertPoolGuard& operator=(const ExpertPoolGuard&) = delete;
    ExpertPoolGuard(ExpertPoolGuard&& o) noexcept
        : model(o.model), client(std::move(o.client)) {
        o.model = nullptr;
    }
    ExpertPoolGuard& operator=(ExpertPoolGuard&& o) noexcept {
        if (this != &o) {
            reset();
            model = o.model;
            client = std::move(o.client);
            o.model = nullptr;
        }
        return *this;
    }

    void reset() {
        if (model) {
            model->set_expert_pool(nullptr);
            model = nullptr;
        }
        if (client) {
            auto st = client->stats();
            if (st.remote_hits > 0 || st.local_fallbacks > 0 || st.timeouts > 0) {
                fprintf(stderr, "[expert-pool] stats: remote_hits=%llu local_fallbacks=%llu timeouts=%llu reconnects=%llu exposed_wait_ema=%.2fms\n",
                        static_cast<unsigned long long>(st.remote_hits),
                        static_cast<unsigned long long>(st.local_fallbacks),
                        static_cast<unsigned long long>(st.timeouts),
                        static_cast<unsigned long long>(st.reconnects),
                        st.exposed_wait_ms_ema);
            }
            client->stop();
            client.reset();
        }
    }

    ~ExpertPoolGuard() {
        reset();
    }
};

template <typename ModelT>
ExpertPoolGuard<ModelT> connect_and_plan_expert_peers(
    ModelT& model,
    int n_layers,
    uint64_t bytes_per_layer,
    uint32_t hidden_dim,
    uint32_t num_experts,
    const std::vector<std::string>& peers,
    int deadline_ms,
    uint64_t pool_digest,
    const std::string& pool_quant,
    int tp_size_primary,
    const ClusterDiscoveryOptions& disc_opts = {}) {
    ExpertPoolGuard<ModelT> guard;
    if (peers.empty()) return guard;
    const auto resolved_peers = ink::resolve_expert_peers_with_discovery(
        peers, disc_opts.discover, disc_opts.seed_addr, pool_digest, disc_opts.wait_ms);
    if (resolved_peers.empty()) return guard;
    ink::ExpertPoolClientConfig ccfg;
    ccfg.weight_digest_u64 = pool_digest;
    ccfg.hidden_dim = hidden_dim;
    ccfg.num_experts = num_experts;
    ccfg.quant_format = pool_quant;
    ccfg.default_deadline_ms = deadline_ms;
    guard.client = std::make_unique<ink::ExpertPoolClient>(ccfg);
    int connected_peers = 0;
    for (const auto& peer_addr : resolved_peers) {
        if (guard.client->add_peer(peer_addr, true)) {
            ++connected_peers;
            fprintf(stderr, "[expert-pool] connected peer %s (digest=0x%016llx deadline=%dms)\n",
                    peer_addr.c_str(), static_cast<unsigned long long>(pool_digest), deadline_ms);
        } else {
            fprintf(stderr, "[expert-pool] peer %s offline at boot (will auto-reconnect; expected digest=0x%016llx dim=%u E=%u quant=%s)\n",
                    peer_addr.c_str(), static_cast<unsigned long long>(pool_digest),
                    ccfg.hidden_dim, ccfg.num_experts, pool_quant.c_str());
        }
    }
    if (connected_peers > 0) {
        uint64_t primary_free = 0ULL;
        ink::GpuMemoryInfo gm{};
        if (ink::read_gpu_memory_info(gm) && gm.available) {
            uint64_t tot = gm.vram_total_bytes + gm.gtt_total_bytes;
            uint64_t used = gm.vram_used_bytes + gm.gtt_used_bytes;
            uint64_t raw_free = (tot > used) ? (tot - used) : 0ULL;
            uint64_t reserve = std::min<uint64_t>(
                raw_free / uint64_t{2},
                std::max<uint64_t>(tot / uint64_t{4}, uint64_t{16} * 1024u * 1024u * 1024u));
            uint64_t per_rank_moe_free = (raw_free > reserve) ? (raw_free - reserve) : 0ULL;
            primary_free = per_rank_moe_free * static_cast<uint64_t>(std::max(1, tp_size_primary));
        }
        ink::ExpertPoolCapacityNode primary_cap{"primary", 0.0, primary_free};
        constexpr uint64_t kStandbyFixedReserveBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
        guard.client->assign_standby_peers(n_layers, bytes_per_layer, primary_cap, 600000, kStandbyFixedReserveBytes);
        model.peer_owned_layers = guard.client->peer_owned_layer_mask(n_layers);
        for (bool v : model.peer_owned_layers) {
            if (v) {
                model.auto_peer_cold_moe = true;
                break;
            }
        }
    }
    if (guard.client->peer_count() > 0) {
        guard.model = &model;
        model.set_expert_pool(guard.client.get(), deadline_ms);
    }
    return guard;
}

template <typename ModelT>
ExpertPoolGuard<ModelT> attach_expert_peers(
    ModelT& model,
    uint32_t hidden_dim,
    uint32_t num_experts,
    const std::vector<std::string>& peers,
    int deadline_ms,
    uint64_t pool_digest,
    const std::string& pool_quant,
    const ClusterDiscoveryOptions& disc_opts = {}) {
    ExpertPoolGuard<ModelT> guard;
    if (peers.empty()) return guard;
    const auto resolved_peers = ink::resolve_expert_peers_with_discovery(
        peers, disc_opts.discover, disc_opts.seed_addr, pool_digest, disc_opts.wait_ms);
    if (resolved_peers.empty()) return guard;
    ink::ExpertPoolClientConfig ccfg;
    ccfg.weight_digest_u64 = pool_digest;
    ccfg.hidden_dim = hidden_dim;
    ccfg.num_experts = num_experts;
    ccfg.quant_format = pool_quant;
    ccfg.default_deadline_ms = deadline_ms;
    guard.client = std::make_unique<ink::ExpertPoolClient>(ccfg);
    for (const auto& peer_addr : resolved_peers) {
        if (guard.client->add_peer(peer_addr, true)) {
            fprintf(stderr, "[expert-pool] connected peer %s (digest=0x%016llx deadline=%dms)\n",
                    peer_addr.c_str(), static_cast<unsigned long long>(pool_digest), deadline_ms);
        } else {
            fprintf(stderr, "[expert-pool] peer %s offline at boot (will auto-reconnect; expected digest=0x%016llx dim=%u E=%u quant=%s)\n",
                    peer_addr.c_str(), static_cast<unsigned long long>(pool_digest),
                    ccfg.hidden_dim, ccfg.num_experts, pool_quant.c_str());
        }
    }
    if (guard.client->peer_count() > 0) {
        guard.model = &model;
        model.set_expert_pool(guard.client.get(), deadline_ms);
    }
    return guard;
}

}
#endif

int main(int argc, char** argv) {
    if (argc >= 2) {
        std::string cmd = argv[1];
        if (cmd == "--version" || cmd == "-V") {
            printf("warpgrid %s\n", ink::warpgrid_version());
            return 0;
        }
        if (cmd == "start" || cmd == "stop" || cmd == "status" || cmd == "restart" || cmd == "logs" || cmd == "list" || cmd == "ps") {
            return run_lifecycle(cmd, argc - 2, argv + 2);
        }
    }
    std::string model_dir;
    std::string served_name = "Inkling-2-Mini";
    std::string bind_host = "127.0.0.1";
    int port = 8888;
    int max_seq = 32768;
    int max_chunk = 512;
    int max_slots = 8;
    bool max_chunk_explicit = false;
    bool max_slots_explicit = false;
    bool auto_optimize = false;
    bool auto_dry_run = false;
    uint64_t auto_explicit_flags = 0;
    [[maybe_unused]] bool max_seq_explicit = false;
    bool bench_mode = false;
    [[maybe_unused]] bool canary_mode = false;
    [[maybe_unused]] bool session_mode = false;
    bool profile_mode = false;
    bool no_gemv = false;
    bool no_graph = false;
    [[maybe_unused]] bool no_prefix_cache = false;
    bool head_nvfp4 = false;
    [[maybe_unused]] bool head_screen = false;
    [[maybe_unused]] bool head_screen_offload = false;
    [[maybe_unused]] int head_screen_bits = 0;
    [[maybe_unused]] bool hybrid_cpu_miss = false;
    bool draft_nvfp4 = false;
    bool dense_nvfp4 = false;
    bool moe_nvfp4 = false;
    bool local_kv_fp8 = true;
    bool kv_int4 = false;
    bool kv_q8 = false;
    bool low_mem = false;
    bool disable_vision = false;
    bool hybrid_moe = false;
    bool no_hybrid_moe = false;
    double vram_budget_gb = 0.0;
    double ram_budget_gb = 0.0;
    bool use_vulkan = false;
    std::string vulkan_device;
    std::string vulkan_devices;
    int vk_prefill_min_t = 0;
    bool tp_force = false;
    bool vulkan_kv_fp16 = false;
    bool prewarm = true;
    int cpu_threads = 0;
    int decode_threads = 0;
    bool cpu_pin = true;
    bool prewarm_mmap = false;
    bool turbo_max = false;
    std::string plugin_path;
    std::string plugin_config;
    std::string cpu_isa = "auto";
    int cpu_moe_max_m = -1;
    std::string ssd_cache_dir;
    double ssd_cache_gb = 8.0;
    double hicache_ram_gb = -1.0;
    double kv_budget_gb = 0.0;
    int dspark_conf_mode = -1;
    int bench_tokens = 128;
    int bench_prefill = 0;
    int draft_k = 0;
    std::string draft_model_path;
    bool spec_ngram = false;
    std::string draft_vocab_file;
    std::string dflash2_dir;
    std::string eagle3_path;
    int mtp_draft_vocab = -1;
    if (const char* ev = std::getenv("WARPGRID_MTP_DRAFT_VOCAB")) {
        int v = std::atoi(ev);
        if (v >= 0) mtp_draft_vocab = v;
    }
    bool dflash2_tree = false;
    int dflash2_tree_size = 8;
    if (const char* dt = std::getenv("WARPGRID_DFLASH2_TREE"); dt && std::atoi(dt) != 0) {
        dflash2_tree = true;
    }
    if (const char* dts = std::getenv("WARPGRID_DFLASH2_TREE_SIZE"); dts && dts[0]) {
        int v = std::atoi(dts);
        if (v >= 2 && v <= ink::kMaxDf2TreeNodes) dflash2_tree_size = v;
    }
    bool mtp_tree = false;
    int mtp_tree_size = 6;
    if (const char* mt = std::getenv("WARPGRID_MTP_TREE"); mt && std::atoi(mt) != 0) {
        mtp_tree = true;
    }
    if (const char* mts = std::getenv("WARPGRID_MTP_TREE_SIZE"); mts && mts[0]) {
        int v = std::atoi(mts);
        if (v >= 2 && v <= ink::kMaxMtpTreeNodes) mtp_tree_size = v;
    }
    std::string dspark_path;
    std::string engram_path;
    float router_top_p = 1.0f;
    int router_min_k = 0;
    bool served_name_explicit = false;
    std::string loop_sidecar_path;
    std::string loop_mode = "auto";
    std::string dump_imatrix_path;
    std::string calib_file;
    bool reap_profile_enabled = false;
    std::string reap_profile_out;
    if (const char* rp = std::getenv("WARPGRID_REAP_PROFILE"); rp && std::atoi(rp) != 0) {
        reap_profile_enabled = true;
    }
    if (const char* rpo = std::getenv("WARPGRID_REAP_PROFILE_OUT"); rpo && rpo[0]) {
        reap_profile_out = rpo;
        reap_profile_enabled = true;
    }
    std::string otlp_endpoint;
    std::string api_key;
    float default_temp = ink::kDefaultTemperature;
    float default_top_p = ink::kDefaultTopP;
    int default_top_k = ink::kDefaultTopK;
    [[maybe_unused]] bool default_temp_explicit = false;
    [[maybe_unused]] bool default_top_p_explicit = false;
    [[maybe_unused]] bool default_top_k_explicit = false;
    float default_min_p = ink::kDefaultMinP;
    float default_dry_multiplier = ink::kDefaultDryMultiplier;
    float default_dry_base = ink::kDefaultDryBase;
    int default_dry_allowed_length = ink::kDefaultDryAllowedLength;
    int default_dry_penalty_last_n = ink::kDefaultDryPenaltyLastN;
    int default_thinking_budget = 0;
    int default_reserve_answer_tokens = 0;
    bool verbose = false;
    bool loop_stop = true;
    ink::LoopAction loop_action = ink::LoopAction::Stop;
    bool loop_nudge = false;
    int loop_tool_threshold = 3;
    bool dashboard = false;
    std::string dashboard_cors_origin;
    int moe_group_thresh = 64;
    int tp_size = 1;
    int tp_rank = 0;
    std::string tp_master = "127.0.0.1:29500";
    ink::PpConfig pp_cfg;
    bool pp_listen_host_explicit = false;
    bool proxy_mode = false;
    std::string proxy_backends_spec;
    int proxy_failover_timeout_ms = 15000;
    int proxy_health_interval_ms = 1000;
    std::string rank_cache_dir;
    std::vector<std::string> expert_peers;
    int expert_peer_deadline_ms = ink::kExpertPoolDefaultDeadlineMs;
    int expert_bank_serve_port = 0;
    std::string expert_bank_layers_spec;
    ClusterDiscoveryOptions cluster_disc_opts;
    int cluster_seed_serve_port = 0;
    ink::DsColdMoeConfig ds_cold_moe;
    ink::CacheRetentionConfig cache_retention;
    std::string prefill_mode = "exact";
    [[maybe_unused]] std::string tc_dtype_str = "bf16";
    [[maybe_unused]] std::string kv_dtype_str = "bf16";
    [[maybe_unused]] std::string moe_tc_dtype_str = "fp16";
    [[maybe_unused]] int moe_tc_thresh = 8;
    if (const char* mt = std::getenv("WARPGRID_Q4_MOE_TC_THRESH")) {
        char* endp = nullptr;
        long v = std::strtol(mt, &endp, 10);
        if (mt[0] && endp && *endp == '\0' && v >= 1 && v <= 65536) {
            moe_tc_thresh = static_cast<int>(v);
        } else {
            fprintf(stderr, "[warpgrid] Warning: ignoring invalid WARPGRID_Q4_MOE_TC_THRESH='%s'\n", mt);
        }
    }
    std::string bench_prompt = "What is 17 * 19? Reply with just the number.";

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--model" && i + 1 < argc) model_dir = argv[++i];
        else if (a == "--served-model-name" && i + 1 < argc) { served_name = argv[++i]; served_name_explicit = true; }
        else if (a == "--host") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --host requires an IPv4 bind address (e.g. 127.0.0.1 or 0.0.0.0)\n");
                return 1;
            }
            bind_host = argv[++i];
            uint32_t parsed_addr = 0;
            std::string host_err;
            if (!ink::parse_bind_ipv4_address(bind_host, parsed_addr, host_err)) {
                fprintf(stderr, "Error: %s\n", host_err.c_str());
                return 1;
            }
        }
        else if (a == "--port" && i + 1 < argc) port = std::stoi(argv[++i]);
        else if ((a == "--max-seq-len" || a == "--max-seq") && i + 1 < argc) { max_seq = std::stoi(argv[++i]); max_seq_explicit = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MaxSeqLen); }
        else if (a == "--max-chunk" && i + 1 < argc) { max_chunk = std::stoi(argv[++i]); max_chunk_explicit = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MaxChunk); }
        else if (a == "--max-slots" && i + 1 < argc) { max_slots = std::stoi(argv[++i]); max_slots_explicit = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MaxSlots); }
        else if (a == "--auto" || a == "--auto-optimize") auto_optimize = true;
        else if (a == "--auto-dry-run") { auto_dry_run = true; auto_optimize = true; }
        else if (a == "--bench") bench_mode = true;
        else if (a == "--canary") canary_mode = true;
        else if (a == "--session") session_mode = true;
        else if (a == "--profile") profile_mode = true;
        else if (a == "--reap-profile-out" && i + 1 < argc) { reap_profile_out = argv[++i]; reap_profile_enabled = true; }
        else if (a == "--bench-tokens" && i + 1 < argc) bench_tokens = std::stoi(argv[++i]);
        else if (a == "--bench-prefill" && i + 1 < argc) bench_prefill = std::stoi(argv[++i]);
        else if (a == "--draft-k" && i + 1 < argc) { draft_k = std::stoi(argv[++i]); ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DraftK); }
        else if (a == "--draft-model" && i + 1 < argc) draft_model_path = argv[++i];
        else if (a == "--spec-ngram") spec_ngram = true;
        else if (a == "--draft-vocab-file" && i + 1 < argc) draft_vocab_file = argv[++i];
        else if (a == "--dflash2" && i + 1 < argc) { dflash2_dir = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DFlash2); }
        else if (a == "--eagle3" && i + 1 < argc) eagle3_path = argv[++i];
        else if (a == "--mtp-draft-vocab" && i + 1 < argc) mtp_draft_vocab = std::max(0, std::stoi(argv[++i]));
        else if (a == "--dflash2-tree") dflash2_tree = true;
        else if (a == "--mtp-tree") mtp_tree = true;
        else if (a == "--dspark" && i + 1 < argc) { dspark_path = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DSpark); }
        else if ((a == "--engram" || a == "--ple") && i + 1 < argc) { engram_path = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::EngramPath); }
        else if (a == "--router-top-p") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --router-top-p requires a float in (0.0, 1.0]\n");
                return 1;
            }
            try { router_top_p = std::stof(argv[++i]); } catch (...) {
                fprintf(stderr, "Error: --router-top-p must be a valid float in (0.0, 1.0]\n");
                return 1;
            }
            if (!(router_top_p > 0.0f && router_top_p <= 1.0f)) {
                fprintf(stderr, "Error: --router-top-p must be in (0.0, 1.0]\n");
                return 1;
            }
            ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::RouterTopP);
        }
        else if (a == "--router-min-k") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --router-min-k requires a non-negative integer\n");
                return 1;
            }
            try { router_min_k = std::stoi(argv[++i]); } catch (...) {
                fprintf(stderr, "Error: --router-min-k must be a valid non-negative integer\n");
                return 1;
            }
            if (router_min_k < 0) {
                fprintf(stderr, "Error: --router-min-k must be >= 0\n");
                return 1;
            }
            ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::RouterMinK);
        }
        else if (a == "--loop-sidecar" && i + 1 < argc) loop_sidecar_path = argv[++i];
        else if (a == "--loop-mode" && i + 1 < argc) loop_mode = argv[++i];
        else if (a == "--dump-imatrix" && i + 1 < argc) dump_imatrix_path = argv[++i];
        else if (a == "--calib-file" && i + 1 < argc) calib_file = argv[++i];
        else if (a == "--otlp-endpoint" && i + 1 < argc) otlp_endpoint = argv[++i];
        else if (a == "--api-key") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --api-key requires a non-empty value\n");
                return 1;
            }
            api_key = argv[++i];
        }
        else if (a == "--api-key-file") {
            if (i + 1 >= argc || std::strlen(argv[i + 1]) == 0) {
                fprintf(stderr, "Error: --api-key-file requires a file path (or '-' for stdin)\n");
                return 1;
            }
            std::string key_err;
            if (!ink::read_api_key_from_file(argv[++i], api_key, key_err)) {
                fprintf(stderr, "Error: %s\n", key_err.c_str());
                return 1;
            }
        }
        else if (a == "--default-temp" && i + 1 < argc) { default_temp = std::stof(argv[++i]); default_temp_explicit = true; }
        else if (a == "--default-top-p" && i + 1 < argc) { default_top_p = std::stof(argv[++i]); default_top_p_explicit = true; }
        else if (a == "--default-top-k" && i + 1 < argc) { default_top_k = std::max(0, std::stoi(argv[++i])); default_top_k_explicit = true; }
        else if (a == "--default-min-p" && i + 1 < argc) default_min_p = std::stof(argv[++i]);
        else if (a == "--dry-multiplier" && i + 1 < argc) default_dry_multiplier = std::stof(argv[++i]);
        else if (a == "--dry-base" && i + 1 < argc) default_dry_base = std::stof(argv[++i]);
        else if (a == "--dry-allowed-length" && i + 1 < argc) default_dry_allowed_length = std::stoi(argv[++i]);
        else if (a == "--dry-penalty-last-n" && i + 1 < argc) default_dry_penalty_last_n = std::stoi(argv[++i]);
        else if (a == "--default-thinking-budget" && i + 1 < argc) default_thinking_budget = std::stoi(argv[++i]);
        else if (a == "--reserve-answer-tokens" && i + 1 < argc) default_reserve_answer_tokens = std::max(0, std::stoi(argv[++i]));
        else if (a == "--verbose" || a == "-v") verbose = true;
        else if (a == "--no-loop-stop" || a == "--no-loop-guard") loop_stop = false;
        else if (a == "--loop-nudge") loop_nudge = true;
        else if (a == "--loop-tool-threshold" && i + 1 < argc) loop_tool_threshold = std::max(2, std::stoi(argv[++i]));
        else if (a == "--loop-action" && i + 1 < argc) {
            if (!ink::parse_loop_action(argv[++i], loop_action)) {
                fprintf(stderr, "Error: invalid --loop-action (expected: stop | compact-hint | context-error)\n");
                return 1;
            }
        }
        else if (a == "--dashboard") dashboard = true;
        else if (a == "--dashboard-cors-origin" && i + 1 < argc) dashboard_cors_origin = argv[++i];
        else if (a == "--moe-group-thresh" && i + 1 < argc) moe_group_thresh = std::stoi(argv[++i]);
        else if (a == "--tp-size" && i + 1 < argc) tp_size = std::stoi(argv[++i]);
        else if (a == "--tp-rank" && i + 1 < argc) tp_rank = std::stoi(argv[++i]);
        else if (a == "--tp-master" && i + 1 < argc) tp_master = argv[++i];
        else if (a == "--expert-peer") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --expert-peer requires <host:port|auto>\n");
                return 1;
            }
            expert_peers.push_back(argv[++i]);
        }
        else if (a == "--discover") {
            cluster_disc_opts.discover = true;
        }
        else if (a == "--seed") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --seed requires <host:port>\n");
                return 1;
            }
            std::string sh;
            uint16_t sp = 0;
            if (!ink::parse_cluster_host_port(argv[i + 1], sh, sp)) {
                fprintf(stderr, "Error: --seed requires <host:port> with port in 1..65535\n");
                return 1;
            }
            cluster_disc_opts.seed_addr = argv[++i];
        }
        else if (a == "--seed-serve") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --seed-serve requires <port>\n");
                return 1;
            }
            int p = 0;
            try { p = std::stoi(argv[++i]); } catch (...) { p = -1; }
            if (p <= 0 || p > 65535) {
                fprintf(stderr, "Error: --seed-serve port must be in 1..65535\n");
                return 1;
            }
            cluster_seed_serve_port = p;
        }
        else if (a == "--discover-wait-ms") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --discover-wait-ms requires <int>\n");
                return 1;
            }
            int ms = 0;
            try { ms = std::stoi(argv[++i]); } catch (...) { ms = -1; }
            if (ms < ink::kClusterDiscoveryMinWaitMs || ms > ink::kClusterDiscoveryMaxWaitMs) {
                fprintf(stderr, "Error: --discover-wait-ms must be in %d..%d\n",
                        ink::kClusterDiscoveryMinWaitMs, ink::kClusterDiscoveryMaxWaitMs);
                return 1;
            }
            cluster_disc_opts.wait_ms = ms;
        }
        else if (a == "--expert-peer-deadline-ms") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --expert-peer-deadline-ms requires <int>\n");
                return 1;
            }
            int ms = std::stoi(argv[++i]);
            if (ms <= 0 || ms > 60000) {
                fprintf(stderr, "Error: --expert-peer-deadline-ms must be in 1..60000\n");
                return 1;
            }
            expert_peer_deadline_ms = ms;
        }
        else if (a == "--expert-bank-serve") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --expert-bank-serve requires <port>\n");
                return 1;
            }
            int p = std::stoi(argv[++i]);
            if (p <= 0 || p > 65535) {
                fprintf(stderr, "Error: --expert-bank-serve port must be in 1..65535\n");
                return 1;
            }
            expert_bank_serve_port = p;
        }
        else if (a == "--expert-bank-layers") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --expert-bank-layers requires <start-end|auto>\n");
                return 1;
            }
            expert_bank_layers_spec = argv[++i];
            int ls = 0, le = 0;
            if (!is_expert_bank_layers_auto(expert_bank_layers_spec) &&
                !ink::parse_expert_pool_layer_range(expert_bank_layers_spec, ls, le)) {
                fprintf(stderr, "Error: invalid --expert-bank-layers '%s' (expected <start-end> or auto)\n", expert_bank_layers_spec.c_str());
                return 1;
            }
        }
        else if (a == "--pp-role") {
            if (i + 1 >= argc || !ink::parse_pp_role(argv[i + 1], pp_cfg.role)) {
                fprintf(stderr, "Error: --pp-role requires one of: head | worker | tail\n");
                return 1;
            }
            ++i;
        }
        else if (a == "--pp-layers") {
            if (i + 1 >= argc ||
                !ink::parse_pp_layer_spec(argv[i + 1], pp_cfg.layer_start, pp_cfg.layer_end, pp_cfg.auto_layers)) {
                fprintf(stderr, "Error: --pp-layers requires <start-end> (e.g. 0-23) or auto\n");
                return 1;
            }
            ++i;
        }
        else if (a == "--pp-next") {
            if (i + 1 >= argc || !ink::parse_pp_host_port(argv[i + 1], pp_cfg.next_host, pp_cfg.next_port)) {
                fprintf(stderr, "Error: --pp-next requires <host:port>\n");
                return 1;
            }
            ++i;
        }
        else if (a == "--pp-listen") {
            std::string lh;
            int lp = 0;
            if (i + 1 >= argc || !ink::parse_pp_listen_spec(argv[i + 1], lh, lp)) {
                fprintf(stderr, "Error: --pp-listen requires <[host:]port> with port in 1..65535\n");
                return 1;
            }
            ++i;
            pp_cfg.listen_port = lp;
            if (!lh.empty()) {
                pp_cfg.listen_host = lh;
                pp_listen_host_explicit = true;
            }
        }
        else if (a == "--pp-timeout-ms") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --pp-timeout-ms requires a positive integer\n");
                return 1;
            }
            try { pp_cfg.timeout_ms = std::stoi(argv[++i]); } catch (...) { pp_cfg.timeout_ms = -1; }
            if (pp_cfg.timeout_ms <= 0) {
                fprintf(stderr, "Error: --pp-timeout-ms must be > 0\n");
                return 1;
            }
        }
        else if (a == "--pp-local-fallback") {
            pp_cfg.local_fallback = true;
        }
        else if (a == "--proxy") {
            proxy_mode = true;
        }
        else if (a == "--proxy-backends") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --proxy-backends requires <host:port,host:port,...>\n");
                return 1;
            }
            proxy_backends_spec = argv[++i];
        }
        else if (a == "--proxy-failover-timeout-ms") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --proxy-failover-timeout-ms requires an integer in 500..120000\n");
                return 1;
            }
            try { proxy_failover_timeout_ms = std::stoi(argv[++i]); } catch (...) { proxy_failover_timeout_ms = -1; }
            if (proxy_failover_timeout_ms < 500 || proxy_failover_timeout_ms > 120000) {
                fprintf(stderr, "Error: --proxy-failover-timeout-ms must be in 500..120000\n");
                return 1;
            }
        }
        else if (a == "--proxy-health-interval-ms") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --proxy-health-interval-ms requires an integer in 100..30000\n");
                return 1;
            }
            try { proxy_health_interval_ms = std::stoi(argv[++i]); } catch (...) { proxy_health_interval_ms = -1; }
            if (proxy_health_interval_ms < 100 || proxy_health_interval_ms > 30000) {
                fprintf(stderr, "Error: --proxy-health-interval-ms must be in 100..30000\n");
                return 1;
            }
        }
        else if (a == "--rank-cache" && i + 1 < argc) { rank_cache_dir = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::RankCacheDir); }
        else if (a == "--cold-moe-pct" || a == "--cold-moe-cache-mb" || a == "--moe-nvme-dir" || a == "--hot-experts" || a == "--export-expert-profile") {
            std::string cm_err;
            if (ink::parse_ds_cold_moe_cli_flag(argc, argv, i, ds_cold_moe, cm_err) < 0) {
                fprintf(stderr, "Error: %s\n", cm_err.c_str());
                return 1;
            }
            if (a == "--cold-moe-pct") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::ColdMoePct);
            else if (a == "--moe-nvme-dir") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::MoeNvmeDir);
            else if (a == "--hot-experts") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::HotExperts);
            else if (a == "--export-expert-profile") ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::ExportExpertProfile);
        }
        else if (a == "--rank-cache-max-gb" || a == "--moe-nvme-max-gb" || a == "--cache-keep-latest" || a == "--prune-caches") {
            std::string cr_err;
            if (ink::parse_cache_retention_cli_flag(argc, argv, i, cache_retention, cr_err) < 0) {
                fprintf(stderr, "Error: %s\n", cr_err.c_str());
                return 1;
            }
        }
        else if (a == "--prompt" && i + 1 < argc) bench_prompt = argv[++i];
        else if (a == "--no-gemv") no_gemv = true;
        else if (a == "--no-graph") no_graph = true;
        else if (a == "--no-prefix-cache") no_prefix_cache = true;
        else if (a == "--kv-budget-gb" && i + 1 < argc) kv_budget_gb = std::stod(argv[++i]);
        else if (a == "--dspark-conf" && i + 1 < argc) {
            std::string v = argv[++i];
            if (v == "0" || v == "off" || v == "false") dspark_conf_mode = 0;
            else if (v == "1" || v == "on" || v == "true") dspark_conf_mode = 1;
            else dspark_conf_mode = -1;
        }
        else if (a == "--head-nvfp4") head_nvfp4 = true;
        else if (a == "--head-screen") head_screen = true;
        else if (a == "--head-screen-offload") { head_screen = true; head_screen_offload = true; }
        else if (a == "--head-screen-bits") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --head-screen-bits requires a value (6 or 8)\n");
                return 1;
            }
            const char* raw = argv[++i];
            if (std::strcmp(raw, "6") == 0) {
                head_screen_bits = 6;
            } else if (std::strcmp(raw, "8") == 0) {
                head_screen_bits = 8;
            } else {
                fprintf(stderr, "Error: invalid --head-screen-bits '%s' (expected: 6 or 8)\n", raw);
                return 1;
            }
        }
        else if (a == "--hybrid-cpu-miss") hybrid_cpu_miss = true;
        else if (a == "--draft-nvfp4") draft_nvfp4 = true;
        else if (a == "--dense-nvfp4") dense_nvfp4 = true;
        else if (a == "--moe-nvfp4") moe_nvfp4 = true;
        else if (a == "--local-kv-fp8") local_kv_fp8 = true;
        else if (a == "--no-local-kv-fp8") local_kv_fp8 = false;
        else if (a == "--kv-int4") { kv_int4 = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::KvInt4); }
        else if (a == "--kv-q8") { kv_q8 = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::KvQ8); }
        else if (a == "--low-mem") { low_mem = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::LowMem); }
        else if (a == "--no-vision") { disable_vision = true; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::DisableVision); }
        else if (a == "--hybrid") hybrid_moe = true;
        else if (a == "--no-hybrid") no_hybrid_moe = true;
        else if (a == "--vram-budget" && i + 1 < argc) vram_budget_gb = std::stod(argv[++i]);
        else if (a == "--vulkan") use_vulkan = true;
        else if (a == "--backend" && i + 1 < argc) {
            const auto bc = warpgrid::vulkan::parse_backend_choice(argv[++i]);
            if (bc == warpgrid::vulkan::BackendChoice::Vulkan) use_vulkan = true;
            else if (bc == warpgrid::vulkan::BackendChoice::Cpu) { use_vulkan = false; vulkan_device.clear(); vulkan_devices.clear(); }
            else if (bc == warpgrid::vulkan::BackendChoice::Invalid) {
                fprintf(stderr, "Error: unknown --backend '%s' (expected: vulkan, cpu, auto)\n", argv[i]);
                return 1;
            }
        }
        else if (a == "--vulkan-device" && i + 1 < argc) { vulkan_device = argv[++i]; use_vulkan = true; }
        else if (a == "--vulkan-devices" && i + 1 < argc) { vulkan_devices = argv[++i]; use_vulkan = true; }
        else if (a == "--vk-prefill-min-t" && i + 1 < argc) vk_prefill_min_t = std::atoi(argv[++i]);
        else if (a == "--tp-force") tp_force = true;
        else if (a == "--vulkan-kv-fp16") { vulkan_kv_fp16 = true; use_vulkan = true; }
        else if (a == "--no-prewarm") prewarm = false;
        else if (a == "--ram-budget" && i + 1 < argc) ram_budget_gb = std::stod(argv[++i]);
        else if (a == "--cpu-threads" && i + 1 < argc) cpu_threads = std::stoi(argv[++i]);
        else if (a == "--decode-threads" && i + 1 < argc) decode_threads = std::stoi(argv[++i]);
        else if (a == "--cpu-pin") cpu_pin = true;
        else if (a == "--no-cpu-pin") cpu_pin = false;
        else if (a == "--prewarm-mmap") prewarm_mmap = true;
        else if (a == "--turbo-max") turbo_max = true;
        else if (a == "--plugin" && i + 1 < argc) plugin_path = argv[++i];
        else if (a == "--plugin-config" && i + 1 < argc) plugin_config = argv[++i];
        else if (a == "--cpu-isa" && i + 1 < argc) cpu_isa = argv[++i];
        else if (a == "--cpu-moe-max-m" && i + 1 < argc) cpu_moe_max_m = std::stoi(argv[++i]);
        else if (a == "--ssd-cache" && i + 1 < argc) { ssd_cache_dir = argv[++i]; ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::SsdCacheDir); }
        else if (a == "--ssd-cache-gb" && i + 1 < argc) { ssd_cache_gb = std::stod(argv[++i]); ink::auto_opt::set_flag(auto_explicit_flags, ink::auto_opt::ExplicitFlag::SsdCacheGb); }
        else if (a == "--hicache-ram-gb" && i + 1 < argc) {
            hicache_ram_gb = std::stod(argv[++i]);
            if (!std::isfinite(hicache_ram_gb) || hicache_ram_gb < 0.0) {
                fprintf(stderr, "Error: --hicache-ram-gb must be a finite number >= 0 (0 disables host RAM HiCache)\n");
                return 1;
            }
        }
        else if (a == "--prefill-mode" && i + 1 < argc) prefill_mode = argv[++i];
        else if (a == "--tc-dtype" && i + 1 < argc) tc_dtype_str = argv[++i];
        else if (a == "--kv-dtype") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --kv-dtype requires a value (bf16 or fp8)\n");
                return 1;
            }
            kv_dtype_str = argv[++i];
            if (kv_dtype_str != "bf16" && kv_dtype_str != "fp8") {
                fprintf(stderr, "Error: invalid --kv-dtype '%s' (expected: bf16 or fp8)\n", kv_dtype_str.c_str());
                return 1;
            }
        }
        else if (a == "--moe-tc-dtype" && i + 1 < argc) moe_tc_dtype_str = argv[++i];
        else if (a == "--moe-tc-thresh") {
            if (i + 1 >= argc) {
                fprintf(stderr, "Error: --moe-tc-thresh requires a positive integer\n");
                return 1;
            }
            const char* raw = argv[++i];
            char* endp = nullptr;
            long v = std::strtol(raw, &endp, 10);
            if (!raw[0] || !endp || *endp != '\0' || v < 1 || v > 65536) {
                fprintf(stderr, "Error: invalid --moe-tc-thresh '%s' (expected positive integer in [1, 65536])\n", raw);
                return 1;
            }
            moe_tc_thresh = static_cast<int>(v);
        }
        else if (a == "--help" || a == "-h") {
            fprintf(stderr,
                    "Usage: %s --model <snapshot_dir> [options]\n"
                    "  --auto, --auto-optimize Auto-detect hardware/model and select optimal safe serving switches\n"
                    "  --auto-dry-run         Print auto-resolved switches and equivalent CLI command, then exit 0\n"
                    "  --host <addr>          HTTP server bind address (default: 127.0.0.1; use 0.0.0.0 for LAN/containers)\n"
                    "  --port <N>             HTTP server port (default: 8888)\n"
                    "  --api-key <key>        Require Bearer / x-api-key authentication\n"
                    "  --api-key-file <path>  Read API key from file (or '-' for stdin) without exposing it in argv/env\n"
                    "  --max-seq-len <N>      Max context length (default: 32768)\n"
                    "  --max-chunk <N>        Prefill chunk size (default: 2048 for Qwen4, 512 otherwise)\n"
                    "  --max-slots <N>        Concurrent sequence slots (default: 4)\n"
                    "  --dflash2 <dir>        DFlash2 speculative drafter directory\n"
                    "  --eagle3 <file>        EAGLE3-3Tap safetensors overlay for NemoChonk MTP\n"
                    "  --mtp-draft-vocab <N>  Quantized MTP draft shortlist vocab size (default 65536, 0=full)\n"
                    "  --dflash2-tree         Enable Tree-DFlash2 speculative verification (NemoChonk CUDA)\n"
                    "  --dspark <path>        DeepSeek-V4.1 DSpark speculative drafter path\n"
                    "  --engram <path>        DeepSeek-V4.1 Engram sidecar GGUF path\n"
                    "  --router-top-p <F>     DeepSeek-V4.1/Ergo MoE router top-p expert pruning in (0.0, 1.0] (default: 1.0 = off)\n"
                    "  --router-min-k <N>     DeepSeek-V4.1/Ergo MoE router minimum active experts per token (default: 0)\n"
                    "  --loop-sidecar <path>  Qwen4 Adaptive-Loop sidecar (.safetensors or directory)\n"
                    "  --loop-mode <M>        Qwen4 loop mode: auto (default), t1, t2, t3\n"
                    "  --draft-k <N>          Speculative draft width (default: 5..7)\n"
                    "  --draft-nvfp4          Opt-in: quantize DFlash2 drafter + draft LM head to NVFP4 (keeps target lossless)\n"
                    "  --fast-fp8             Opt-in: quantize dense/HC/shared/LM-head + drafter to NVFP4 + FP8 KV\n"
                    "  --dry-multiplier <F>   Opt-in DRY repetition penalty (default: 0.0 = off; disabled at temp=0)\n"
                    "  --dry-allowed-length N Minimum repeated n-gram length before DRY triggers (default: 3; use 8 for prose)\n"
                    "  --tp-size <N> --tp-rank <R> --tp-master <host:port>  Tensor parallelism\n"
                    "  --expert-peer <host:port|auto>  Repeatable stateless Expert Pool peer (or 'auto' for discovery)\n"
                    "  --expert-peer-deadline-ms <N>  Per-layer Expert Pool RPC deadline in ms before local failover (default: 20)\n"
                    "  --expert-bank-serve <port> Start stateless Expert Pool bank server on <port> for this model\n"
                    "  --expert-bank-layers <start-end|auto>  Layer range served by --expert-bank-serve ('auto' for standby dynamic assignment; default: all layers)\n"
                    "  --discover             Enable zero-config LAN UDP multicast announcement/discovery (239.255.77.71:9199)\n"
                    "  --seed <host:port>     Register with or discover peers from a TCP cluster seed registry\n"
                    "  --seed-serve <port>    Run standalone lightweight TCP cluster seed registry server on <port>\n"
                    "  --discover-wait-ms <N> Discovery collection window in ms before primary connects (default: 2500, range: 100..60000)\n"
                    "  --pp-role <head|worker|tail> --pp-layers <start-end|auto> --pp-next <host:port> --pp-listen <[host:]port>\n"
                    "  --pp-timeout-ms <N>    Pipeline parallelism TCP timeout in ms (default: 5000)\n"
                    "  --pp-local-fallback    Allow PP head node to execute remaining layers locally on peer failure\n"
                    "  --proxy                Run CPU-only stateless OpenAI-compatible HA failover & SSE stream-splicing proxy\n"
                    "  --proxy-backends <list> Comma-separated cluster Head candidates (<host:port,host:port,...>)\n"
                    "  --proxy-failover-timeout-ms <N> Max time to wait for backup Head mid-stream (default: 15000, 500..120000)\n"
                    "  --proxy-health-interval-ms <N>  Background /health probe cadence in ms (default: 1000, 100..30000)\n"
                    "  --rank-cache <dir>     Pre-sharded per-rank weight cache directory for fast TP cold starts\n"
                    "  --rank-cache-max-gb N  Optional disk quota in GiB for .wgrc rank caches (0 = unlimited)\n"
                    "  --cold-moe-pct <0..50> Offload N%% of DeepSeek EXL3 MoE experts per layer to local NVMe (default: 0 = off)\n"
                   "  --cold-moe-cache-mb <N|auto> Dynamic VRAM cache budget for DeepSeek cold experts (auto=default, 0=off, N=MiB)\n"
                    "  --moe-nvme-dir <dir>   Directory for DeepSeek cold-MoE NVMe backing files (default: --rank-cache or /tmp/wg-ds-moe-nvme)\n"
                    "  --moe-nvme-max-gb N    Optional disk quota in GiB for .wgcm cold-MoE partitions (0 = unlimited)\n"
                    "  --cache-keep-latest N  Retain at most N fingerprints per rank on replacement (default: 1)\n"
                    "  --prune-caches         Run eager startup cache GC across configured cache directories and log reclaimed GiB\n"
                    "  --hot-experts <file>   Optional expert routing frequency profile for cold-MoE hot/cold partitioning\n"
                    "  --export-expert-profile <file> Export online per-layer expert routing hit counters on shutdown\n"
                    "  --prefill-mode <M>     Prefill quality/speed preset: exact (default, 100%% lossless), fast (top-4 MoE prefill, exact tail+decode),\n"
                    "                         or turbo (fast + Prefill Scout: lossy chunk pruning; best for long prose/RAG, not dense code)\n"
                    "  --head-screen          Qwen4 CUDA certified lossless LM-head screen (keeps exact BF16 argmax parity)\n"
                    "  --head-screen-offload  Qwen4 CUDA certified LM-head screen with exact BF16 offloaded to Host RAM\n"
                    "  --head-screen-bits <B> Certified LM-head screen bitwidth: 6 (Q6_G64) or 8 (Q8); default auto (6 under --low-mem offload)\n"
                    "  --tc-dtype <D>         Qwen4 CUDA dense NVFP4 TC dtype: bf16 (default), fp16, tf32, or off (exact SIMT)\n"
                    "  --kv-dtype <D>         Qwen4 CUDA KV cache dtype: bf16 (default) or fp8 (dynamic per-head-token FP8 E4M3, -49.2%% KV VRAM)\n"
                    "  --moe-tc-dtype <D>     Qwen4 CUDA 3-tier Q3 MoE L2-hot TC dtype: fp16 (default), bf16, or off (exact SIMT)\n"
                    "  --moe-tc-thresh <N>    Qwen4 CUDA 3-tier Q3 MoE min tokens/expert for TC path (default: 8)\n"
                    "  --bench [--bench-tokens N] [--bench-prefill N] [--profile]\n"
                    "  --vulkan               GGUF engine: offload projections to a Vulkan GPU (make NO_CUDA=1 VULKAN=1)\n"
                    "  --backend <B>          Compute backend selection: vulkan, cpu, or auto\n"
                    "  --vulkan-device <D>    Vulkan device index or name/vendor substring (intel, rtx, amd, llvmpipe);\n"
                    "                         default: discrete > integrated GPU. --vram-budget <GB> caps the weights\n"
                    "  --vulkan-devices <S>   Multi-GPU heterogeneous Vulkan TP (auto, all, 0,1, amd,intel, nvidia,intel);\n"
                    "                         auto-probes BW/PCIe/ReBAR with anti-straggler guard (--tp-force overrides)\n"
                    "  --vulkan-kv-fp16       GGUF engine: keep the resident Vulkan KV in FP16 even when FP32 would fit\n"
                    "  --no-prewarm           GGUF engine: skip reading the model file into the page cache before loading\n"
                    "  --vk-prefill-min-t <N> Prefill minimum token threshold for Vulkan offload (0 = auto: 16 dGPU, 64 UMA iGPU)\n"
                    "  --ssd-cache <dir>      Persistent NVMe prefix cache directory (--ssd-cache-gb N sets quota)\n"
                    "  --no-prefix-cache      Disable RadixPrefixCache KV block pool and boundary snapshots\n"
                    "  --hicache-ram-gb <GB>  SPEC-23 Tier-2 Host RAM HiCache budget across discrete-GPU backends (env: WARPGRID_HICACHE_RAM_GB; auto on <=16.5 GiB GPUs, bypassed on UMA, 0=off)\n"
                    "  --reserve-answer-tokens <N> Reserve N tokens inside the completion window for final content after reasoning\n"
                    "  --spec-ngram           Zero-VRAM prompt-lookup N-gram/suffix speculative decoding (GGUF, Qwen4 CUDA, and\n"
                    "                         Qwen4 Apple Metal, where --dflash2 wins if it loads). --draft-k sets the width\n"
                    "                         (default 5, max 7; 3 with concurrent requests). Not token-identical to a run without it\n"
                    "  --draft-model <gguf>   GGUF engine: lossless speculative decoding using a smaller GGUF draft model\n"
                    "  --cpu-isa <isa>        GGUF CPU ISA override: auto|scalar|avx2|vnni|avx512|sdot|i8mm|sve2|sme2|rvv\n"
                    "  --cpu-threads <N>      CPU worker threads for prefill (0 = topology-aware auto)\n"
                    "  --decode-threads <N>   Dedicated CPU worker threads for T=1 decode (0 = auto; capped for <=2.5 GiB models)\n"
                    "  --cpu-pin / --no-cpu-pin Pin CPU workers to P-cores & NUMA-interleaved topology (default: on)\n"
                    "  --prewarm-mmap         Opt-in OS page prefetch (MADV_WILLNEED / PrefetchVirtualMemory) at load\n"
                    "  --turbo-max            Windows Turbo Max mode: HIGH priority, disable EcoQoS throttling, 1ms timer\n"
                    "  --plugin <lib>         Load C99 Accelerator / NPU plugin (.so / .dll) via WarpGrid Plugin ABI v1\n"
                    "  --plugin-config <str>  Optional configuration string passed to --plugin init()\n"
                    "  --version, -V          Print warpgrid version and exit\n"
                    "\nDaemon lifecycle subcommands:\n"
                    "  %s start   --model <dir> [--instance NAME] [--port N] [--start-timeout-ms MS] [server options...]\n"
                    "  %s stop    [--instance NAME]\n"
                    "  %s restart [--instance NAME] [--api-key KEY] [--start-timeout-ms MS]\n"
                    "  %s status  [--instance NAME | --all]\n"
                    "  %s list    (or ps) List all instances in --state-dir\n"
                    "  %s logs    [--instance NAME] [--tail N] [-f]\n",
                    argv[0], argv[0], argv[0], argv[0], argv[0], argv[0], argv[0]);
            return 0;
        }
        else if (a == "--fast-fp8") {
            head_nvfp4 = true;
            draft_nvfp4 = true;
            dense_nvfp4 = true;
            moe_nvfp4 = true;
            local_kv_fp8 = true;
        }
    }

#if !defined(WARPGRID_VULKAN)
    if (use_vulkan || !vulkan_devices.empty()) {
        fprintf(stderr, "Error: --vulkan / --vulkan-device / --vulkan-devices need the Vulkan backend, which this binary was built without.\n"
                        "       Rebuild with: make NO_CUDA=1 VULKAN=1\n");
        return 1;
    }
#endif

    if (!turbo_max) {
        if (const char* env_tm = std::getenv("WARPGRID_TURBO_MAX"); env_tm && env_tm[0] == '1') {
            turbo_max = true;
        }
    }
#ifdef _WIN32
    ink::win32::TurboMaxGuard win_turbo_guard;
    if (turbo_max) win_turbo_guard.enable(false);
#else
    (void)turbo_max;
#endif

    if (api_key.empty()) {
        if (const char* env_key = std::getenv("WARPGRID_API_KEY"); env_key && env_key[0] != '\0') {
            api_key = env_key;
        }
    }
    ink::PrefillModeSettings pm;
    if (!ink::resolve_prefill_mode(prefill_mode, pm)) {
        fprintf(stderr, "Error: invalid --prefill-mode '%s' (expected: exact, fast, or turbo)\n", prefill_mode.c_str());
        return 1;
    }
    // Fine-grained env-var-only overrides
    if (const char* ev = std::getenv("WARPGRID_PREFILL_TOPK"); ev && ev[0] != '\0') {
        pm.prefill_topk = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_EXACT_TAIL"); ev && ev[0] != '\0') {
        pm.prefill_exact_tail = std::atoi(ev);
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT"); ev && ev[0] != '\0') {
        pm.scout.mode = ev;
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT_KEEP"); ev && ev[0] != '\0') {
        pm.scout.keep_ratio = static_cast<float>(std::atof(ev));
    }
    if (const char* ev = std::getenv("WARPGRID_PREFILL_SCOUT_MIN_TOKENS"); ev && ev[0] != '\0') {
        pm.scout.min_tokens = std::atoi(ev);
    }
    const int prefill_topk = pm.prefill_topk;
    const int prefill_exact_tail = pm.prefill_exact_tail;
    (void)prefill_topk;
    (void)prefill_exact_tail;
    const ink::PrefillScoutConfig scout_cfg = pm.scout;
    ink::PrefillScout prefill_scout(scout_cfg);

    try {
        ink::gguf::q8_isa_override() = ink::gguf::parse_cpu_isa(cpu_isa);
    } catch (const std::exception& e) {
        fprintf(stderr, "Error: %s\n", e.what());
        return 1;
    }

    if (pp_cfg.enabled()) {
        if (!pp_cfg.auto_layers && pp_cfg.layer_end < pp_cfg.layer_start) {
            fprintf(stderr, "Error: --pp-role requires --pp-layers <start-end|auto>\n");
            return 1;
        }
        if ((pp_cfg.role == ink::PpRole::Head || pp_cfg.role == ink::PpRole::Worker) &&
            (pp_cfg.next_host.empty() || pp_cfg.next_port <= 0)) {
            fprintf(stderr, "Error: --pp-role %s requires --pp-next <host:port>\n", ink::pp_role_name(pp_cfg.role));
            return 1;
        }
        if ((pp_cfg.role == ink::PpRole::Worker || pp_cfg.role == ink::PpRole::Tail) && pp_cfg.listen_port <= 0) {
            fprintf(stderr, "Error: --pp-role %s requires --pp-listen <[host:]port>\n", ink::pp_role_name(pp_cfg.role));
            return 1;
        }
        if (!dflash2_dir.empty() || !draft_model_path.empty() || spec_ngram || draft_k > 0) {
            fprintf(stderr, "Error: --pp-role does not yet support speculative decoding (--dflash2 / --draft-model / --spec-ngram / --draft-k)\n");
            return 1;
        }
    }

    const bool ds_tp_worker_no_model = (tp_size > 1 && tp_rank > 0 && model_dir.empty());
    (void)ds_tp_worker_no_model;
    (void)served_name_explicit;
    (void)dspark_path;
    (void)engram_path;
    (void)router_top_p;
    (void)router_min_k;
    (void)rank_cache_dir;
    (void)ds_cold_moe;
    (void)cache_retention;
    if (cluster_seed_serve_port > 0) {
        ink::ClusterSeedServerConfig scfg;
        scfg.bind_host = bind_host;
        scfg.port = static_cast<uint16_t>(cluster_seed_serve_port);
        ink::ClusterSeedServer seed_server(scfg);
        ink::reset_shutdown_signal();
        ink::install_shutdown_signal_handlers();
        if (!seed_server.start()) {
            fprintf(stderr, "[cluster-discovery] failed to start seed registry on %s:%d\n",
                    bind_host.c_str(), cluster_seed_serve_port);
            return 1;
        }
        fprintf(stderr, "[cluster-discovery] seed registry listening on %s:%u\n",
                bind_host.c_str(), static_cast<unsigned>(seed_server.bound_port()));
        while (ink::shutdown_signal_received() == 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        fprintf(stderr, "[cluster-discovery] received signal %d, shutting down seed registry\n",
                ink::shutdown_signal_received());
        seed_server.stop();
        return 0;
    }
    if (cache_retention.prune_caches && model_dir.empty() &&
        (!rank_cache_dir.empty() || !ds_cold_moe.nvme_dir.empty())) {
        ink::CacheReclaimer reclaimer(cache_retention);
        std::string rc_key = ink::cache_reclaim_detail::canonical_dir_key(rank_cache_dir);
        std::string cm_key = ink::cache_reclaim_detail::canonical_dir_key(ds_cold_moe.nvme_dir);
        if (!rank_cache_dir.empty()) {
            auto r = reclaimer.startup_gc(rank_cache_dir, -1);
            ink::log_cache_reclaim_result("prune", rank_cache_dir, r);
        }
        if (!ds_cold_moe.nvme_dir.empty() && cm_key != rc_key) {
            auto r = reclaimer.startup_gc(ds_cold_moe.nvme_dir, -1);
            ink::log_cache_reclaim_result("prune", ds_cold_moe.nvme_dir, r);
        }
        return 0;
    }
    if (proxy_mode) {
        ink::HaProxyConfig proxy_cfg;
        proxy_cfg.bind_host = bind_host;
        proxy_cfg.port = port;
        proxy_cfg.api_key = api_key;
        proxy_cfg.failover_timeout_ms = proxy_failover_timeout_ms;
        proxy_cfg.health_interval_ms = proxy_health_interval_ms;
        std::string parse_err;
        if (!ink::parse_ha_proxy_backends(proxy_backends_spec, proxy_cfg.backends, parse_err)) {
            fprintf(stderr, "Error: --proxy requires valid --proxy-backends: %s\n", parse_err.c_str());
            return 1;
        }
        return ink::run_ha_proxy_cli(std::move(proxy_cfg));
    }
#if !defined(WARPGRID_NO_CUDA) && !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
    if (!ds_tp_worker_no_model && model_dir.empty()) {
#else
    if (model_dir.empty()) {
#endif
        fprintf(stderr, "Usage: %s --model <snapshot_dir|model.gguf> [--port 8888] [--api-key <key>] [--max-seq-len 32768] [--bench]\n"
                        "       GGUF / Qwen2-3 / DeepSeek-R1-Distill / Llama: [--kv-q8 | --kv-int4] [--cpu-threads N] [--prompt TEXT]\n", argv[0]);
        fprintf(stderr, "       [--ssd-cache <dir>[,<dir2>,...]] [--ssd-cache-gb 16]\n"
                        "       --ssd-cache: persistent NVMe prefix cache dir; a comma-separated list (e.g.\n"
                        "       /mnt/nvme0/wg,/mnt/nvme1/wg) stripes large entries across all dirs with parallel I/O.\n"
                        "       --ssd-cache-gb is the total quota across all dirs.\n");
        return 1;
    }

    ink::storage::log_storage_preflight({model_dir, ssd_cache_dir});

    if (auto_optimize) {
        std::string probe_disk = !ds_cold_moe.nvme_dir.empty() ? ds_cold_moe.nvme_dir
                                 : (!rank_cache_dir.empty() ? rank_cache_dir : "/tmp");
        auto hw = ink::auto_opt::probe_hardware(probe_disk);
        auto mp = ink::auto_opt::probe_model(model_dir, ds_cold_moe.nvme_dir);

        ink::auto_opt::AutoConfig cur;
        cur.tp_size = tp_size;
        cur.tp_rank = tp_rank;
        cur.max_slots = max_slots;
        cur.max_seq_len = max_seq;
        cur.max_chunk = max_chunk;
        cur.cold_moe_pct = ds_cold_moe.cold_pct;
        cur.moe_nvme_dir = ds_cold_moe.nvme_dir;
        cur.hot_experts_path = ds_cold_moe.hot_experts_path;
        cur.export_expert_profile_path = ds_cold_moe.export_profile_path;
        cur.draft_k = draft_k;
        cur.dflash2_dir = dflash2_dir;
        cur.dspark_path = dspark_path;
        cur.router_top_p = router_top_p;
        cur.router_min_k = router_min_k;
        cur.ssd_cache_dir = ssd_cache_dir;
        cur.ssd_cache_gb = ssd_cache_gb;
        cur.rank_cache_dir = rank_cache_dir;
        cur.engram_path = engram_path;
        cur.low_mem = low_mem;
        cur.disable_vision = disable_vision;
        cur.kv_int4 = kv_int4;
        cur.kv_q8 = kv_q8;

        auto res = ink::auto_opt::resolve_policy(hw, mp, auto_explicit_flags, cur);
        if (res.config.max_slots != max_slots) max_slots_explicit = true;
        if (res.config.max_chunk != max_chunk) max_chunk_explicit = true;
        max_slots = res.config.max_slots;
        max_seq = res.config.max_seq_len;
        max_chunk = res.config.max_chunk;
        ds_cold_moe.cold_pct = res.config.cold_moe_pct;
        ds_cold_moe.nvme_dir = res.config.moe_nvme_dir;
        ds_cold_moe.hot_experts_path = res.config.hot_experts_path;
        ds_cold_moe.export_profile_path = res.config.export_expert_profile_path;
        draft_k = res.config.draft_k;
        dflash2_dir = res.config.dflash2_dir;
        dspark_path = res.config.dspark_path;
        router_top_p = res.config.router_top_p;
        router_min_k = res.config.router_min_k;
        ssd_cache_dir = res.config.ssd_cache_dir;
        ssd_cache_gb = res.config.ssd_cache_gb;
        rank_cache_dir = res.config.rank_cache_dir;
        engram_path = res.config.engram_path;
        low_mem = res.config.low_mem;
        disable_vision = res.config.disable_vision;
        kv_int4 = res.config.kv_int4;
        kv_q8 = res.config.kv_q8;

        std::string summary = ink::auto_opt::format_summary(hw, mp, res);
        if (auto_dry_run) {
            std::string eq_cli = ink::auto_opt::format_equivalent_cli(argv[0], model_dir, res.config);
            std::fprintf(stdout, "%s\nEquivalent CLI:\n  %s\n", summary.c_str(), eq_cli.c_str());
            return 0;
        }
        std::fprintf(stderr, "%s", summary.c_str());
    }

    try {
#if !defined(WARPGRID_NO_CUDA)
#if 1
        // Detect DeepSeek-V4.1 (EXL3 directory or GGUF with deepseek41 architecture, or TP worker without --model)
        enum class Ds41Kind { None, Exl3, Gguf };
        auto detect_ds41 = [&](const std::string& p) -> Ds41Kind {
            namespace fs = std::filesystem;
            std::error_code ec;
            if (p.empty()) return ds_tp_worker_no_model ? Ds41Kind::Gguf : Ds41Kind::None;
            if (!fs::exists(p, ec)) return Ds41Kind::None;
            auto is_ds41_gguf = [](const std::string& gp) -> bool {
                try {
                    ink::GgufFile gf;
                    gf.open(gp);
                    std::string arch = gf.get_str("general.architecture", "");
                    return arch == "deepseek41" || arch == "deepseek_v41";
                } catch (...) {
                    return false;
                }
            };
            if (fs::is_regular_file(p, ec)) {
                return is_ds41_gguf(p) ? Ds41Kind::Gguf : Ds41Kind::None;
            }
            if (fs::is_directory(p, ec)) {
                auto cfg_path = fs::path(p) / "config.json";
                if (fs::exists(cfg_path, ec)) {
                    std::ifstream cf(cfg_path);
                    if (cf) {
                        std::string text((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                        try {
                            auto j = json::parse(text);
                            bool is_ds41 = false;
                            if (j.contains("model_type") && j["model_type"].as_str() == "deepseek_v41") is_ds41 = true;
                            if (j.contains("architectures") && j["architectures"].is_array()) {
                                for (const auto& a : j["architectures"].arr) {
                                    if (a.as_str() == "DeepseekV41ForCausalLM") is_ds41 = true;
                                }
                            }
                            bool is_exl3 = j.contains("quantization_config") &&
                                           j["quantization_config"].contains("quant_method") &&
                                           j["quantization_config"]["quant_method"].as_str() == "exl3";
                            if (is_ds41 && is_exl3) return Ds41Kind::Exl3;
                        } catch (...) {}
                    }
                    return Ds41Kind::None;
                }
                for (const auto& entry : fs::directory_iterator(p, ec)) {
                    if (entry.is_regular_file(ec)) {
                        std::string ep = entry.path().string();
                        if (ep.size() >= 5) {
                            std::string ext = ep.substr(ep.size() - 5);
                            std::transform(ext.begin(), ext.end(), ext.begin(),
                                           [](unsigned char c) { return (char)std::tolower(c); });
                            if (ext == ".gguf" && is_ds41_gguf(ep)) return Ds41Kind::Gguf;
                        }
                    }
                }
            }
            return Ds41Kind::None;
        };

        Ds41Kind ds_kind = detect_ds41(model_dir);
        if (ds_kind != Ds41Kind::None) {
            if (!served_name_explicit) served_name = "DeepSeek-V4.1-Flash";
            auto ds = std::make_unique<ink::DeepSeekV41Model>();
            ds->engram_path = engram_path;
            ds->dspark_path = dspark_path;
            ds->draft_k = (!dspark_path.empty() || (ds_kind == Ds41Kind::Exl3 && draft_k > 0))
                              ? (draft_k > 0 ? draft_k : 5)
                              : 0;
            ds->tp_size = tp_size;
            ds->tp_rank = tp_rank;
            ds->tp_master = tp_master;
            ds->rank_cache_dir = rank_cache_dir;
            ds->cold_moe = ds_cold_moe;
            ds->cache_retention = cache_retention;
            ds->router_top_p = router_top_p;
            ds->router_min_k = router_min_k;
            ds->disable_vision = disable_vision;
            ds->kv_budget_gb = kv_budget_gb;
            ds->dspark_conf_mode = dspark_conf_mode;
            int ds_chunk = max_chunk_explicit ? max_chunk : 2048;
            ds->load(model_dir, max_seq, ds_chunk, max_slots);
            if (tp_size > 1 && tp_rank > 0) {
                ds->run_tp_worker();
                return 0;
            }
            const std::string ds_pool_quant = ds->expert_pool_quant_format();
            const uint64_t ds_pool_digest = ink::compute_expert_pool_weight_digest(
                model_dir, ds->cfg.hidden_size, ds->cfg.n_routed_experts, ds_pool_quant);
            if (expert_bank_serve_port > 0) {
                return run_expert_bank_server(
                    *ds, "DeepSeek-V4.1", ds->cfg.num_hidden_layers,
                    static_cast<uint32_t>(ds->cfg.hidden_size), static_cast<uint32_t>(ds->cfg.n_routed_experts),
                    bind_host, expert_bank_serve_port, expert_bank_layers_spec,
                    ds_pool_digest, ds_pool_quant, api_key, cluster_disc_opts);
            }
            auto ds_expert_pool_guard = attach_expert_peers(
                *ds, static_cast<uint32_t>(ds->cfg.hidden_size), static_cast<uint32_t>(ds->cfg.n_routed_experts),
                expert_peers, expert_peer_deadline_ms, ds_pool_digest, ds_pool_quant, cluster_disc_opts);
            ink::Tokenizer tok;
            if (ds_kind == Ds41Kind::Exl3) {
                tok.load(model_dir + "/tokenizer.json");
                tok.configure_deepseek_format();
            } else {
                ds->load_tokenizer(tok);
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
                ds->reset_cache();
                if (profile_mode) { ds->reset_profile(); ds->profile_stages = true; }
                auto t0 = std::chrono::steady_clock::now();
                int pos = 0;
                while (pos < bench_prefill) {
                    int n = std::min(ds->max_batch_tokens, bench_prefill - pos);
                    ds->forward_and_greedy(ptoks.data() + pos, n, pos);
                    pos += n;
                }
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) { ds->print_profile(); ds->profile_stages = false; }
                double s = std::chrono::duration<double>(t1 - t0).count();
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                       bench_prefill, ds->max_batch_tokens, s, bench_prefill / s);
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));

                std::string rendered = tok.render_chat_for_format(req);
                auto ids = tok.encode(rendered);
                fprintf(stderr, "[bench] Prompt tokens: %zu\n", ids.size());

                ds->reset_cache();
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = ds->forward_and_greedy(ids.data(), (int)ids.size(), 0);
                if (ds->draft_k > 0) ds->commit_dspark_context((int)ids.size(), 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_s = std::chrono::duration<double>(t1 - t0).count();

                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)ids.size();

                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
                double total_draft_ms = 0.0, total_verify_ms = 0.0;
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) { ds->reset_profile(); ds->profile_stages = true; }

                if (ds->draft_k > 0) {
                    int k = ds->draft_k;
                    int32_t drafts[8];
                    int32_t verify_in[8];
                    int32_t verify_out[8];
                    while ((int)gen.size() < bench_tokens) {
                        if (next_tok == tok.eos_id) break;
                        int cur_k = std::min(k, bench_tokens - (int)gen.size());
                        if (cur_k <= 0) break;

                        auto s0 = std::chrono::steady_clock::now();
                        cur_k = ds->draft_tokens_adaptive(next_tok, pos, cur_k, drafts, 0);
                        auto s1 = std::chrono::steady_clock::now();
                        verify_in[0] = next_tok;
                        for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];

                        ds->forward_verify_greedy(verify_in, cur_k + 1, pos, verify_out);
                        auto s2 = std::chrono::steady_clock::now();
                        total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                        total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();

                        int acc = 0;
                        for (int j = 0; j < cur_k; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < cur_k + 1) ds->rollback_conv_states(emitted);
                        ds->commit_dspark_context(emitted, pos);

                        spec_steps += 1;
                        spec_drafted += cur_k;
                        spec_accepted += acc;
                        ds->record_dspark_feedback(nullptr, cur_k, acc, 0);

                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (drafts[j] == tok.eos_id) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (next_tok == tok.eos_id) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (next_tok == tok.eos_id) break;
                        next_tok = ds->forward_and_greedy(&next_tok, 1, pos++);
                        gen.push_back(next_tok);
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) { ds->print_profile(); ds->profile_stages = false; }
                double dec_s = std::chrono::duration<double>(td1 - td0).count();
                int dec_n = (int)gen.size() - 1;

                printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
                printf("=== METRICS ===\n");
                printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
                if (dec_n > 0) {
                    printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                           dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
                }
                if (spec_steps > 0) {
                    printf("DSpark : k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                           ds->draft_k, spec_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + spec_steps) / spec_steps,
                           (dec_s * 1000.0) / spec_steps,
                           total_draft_ms / spec_steps, total_verify_ms / spec_steps);
                }
                return 0;
            }

            ink::DeepSeekSsdSlotCache ds_ssd_cache;
            if (!ssd_cache_dir.empty() && ds->supports_slot_state_spill()) {
                ds_ssd_cache.init(ssd_cache_dir, ds->slot_state_fingerprint(), ssd_cache_gb);
                if (ds_ssd_cache.enabled()) {
                    fprintf(stderr, "[warpgrid-ssd] DeepSeek slot spill cache enabled: dir=%s quota=%.1f GiB fingerprint=%016llx entries=%zu\n",
                            ssd_cache_dir.c_str(), ssd_cache_gb,
                            (unsigned long long)ds_ssd_cache.model_fingerprint(),
                            ds_ssd_cache.entry_count());
                }
            }
            const float ds_default_temp = default_temp_explicit ? default_temp : 1.0f;
            const int ds_default_top_k = default_top_k_explicit ? default_top_k : ink::kDefaultTopK;
            ink::DeepSeekOpenAIServer server(*ds, tok, served_name, port, otlp_endpoint, api_key,
                                             dashboard, dashboard_cors_origin,
                                             ds_ssd_cache.enabled() ? &ds_ssd_cache : nullptr,
                                             ds_default_temp, ds_default_top_k,
                                             default_thinking_budget, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_model_display_name(ink::resolve_dashboard_model_name(
                served_name, served_name_explicit, model_dir));
            server.set_expert_pool_client(ds_expert_pool_guard.client.get());
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            return 0;
        }
#endif
        if (ink::Qwen4Config::is_qwen4_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Qwen4-35B-A3B";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tokenizer.json";
            if (!std::filesystem::exists(tok_path) && std::filesystem::exists(model_dir + "/tokenizer-compat/tokenizer.json")) {
                tok_path = model_dir + "/tokenizer-compat/tokenizer.json";
            }
            tok.load(tok_path);
            tok.select_qwen4_chat_template();
            if (tok.chat_template == ink::Tokenizer::ChatTemplate::ChatML) {
                fprintf(stderr, "[warpgrid] tokenizer lacks Qwen4 control tokens; using ChatML template\n");
            }

            ink::Qwen4Model qmodel;
            qmodel.use_cuda_graph = !no_graph;
            qmodel.prefix_cache_enabled = ink::resolve_prefix_cache_enabled(no_prefix_cache, expert_bank_serve_port);
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            qmodel.user_no_graph = no_graph;
            qmodel.fast_fp8 = dense_nvfp4;
            qmodel.head_nvfp4 = head_nvfp4;
            qmodel.head_screen = head_screen;
            qmodel.head_screen_offload = head_screen_offload;
            qmodel.head_screen_bits = head_screen_bits;
            qmodel.hybrid_cpu_miss = hybrid_cpu_miss;
            qmodel.draft_nvfp4 = draft_nvfp4;
            qmodel.disable_vision = disable_vision;
            qmodel.low_mem = low_mem;
            qmodel.hybrid_moe = hybrid_moe;
            qmodel.no_hybrid_moe = no_hybrid_moe;
            qmodel.max_slots_explicit = max_slots_explicit;
            qmodel.max_chunk_explicit = max_chunk_explicit;
            qmodel.vram_budget_gb = vram_budget_gb;
            qmodel.ram_budget_gb = ram_budget_gb;
            qmodel.hicache_ram_gb = hicache_ram_gb;
            qmodel.ssd_cache_dir = ssd_cache_dir;
            qmodel.ssd_cache_gb = ssd_cache_gb;
            qmodel.cpu_threads = cpu_threads;
            if (tc_dtype_str == "bf16") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::BF16;
            } else if (tc_dtype_str == "fp16") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::FP16;
            } else if (tc_dtype_str == "tf32") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::TF32;
            } else if (tc_dtype_str == "off") {
                qmodel.tc_dtype = ink::Qwen4Model::TcDtype::OFF;
            } else {
                fprintf(stderr, "Error: invalid --tc-dtype '%s' (expected: bf16, fp16, tf32, or off)\n", tc_dtype_str.c_str());
                return 1;
            }
            if (kv_dtype_str == "fp8") {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::FP8;
            } else {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::BF16;
            }
            if (moe_tc_dtype_str == "fp16") {
                qmodel.moe_tc_dtype = ink::Qwen4MoeTierPool::MoeTcDtype::FP16;
            } else if (moe_tc_dtype_str == "bf16") {
                qmodel.moe_tc_dtype = ink::Qwen4MoeTierPool::MoeTcDtype::BF16;
            } else if (moe_tc_dtype_str == "off") {
                qmodel.moe_tc_dtype = ink::Qwen4MoeTierPool::MoeTcDtype::OFF;
            } else {
                fprintf(stderr, "Error: invalid --moe-tc-dtype '%s' (expected: fp16, bf16, or off)\n", moe_tc_dtype_str.c_str());
                return 1;
            }
            qmodel.moe_tc_thresh = moe_tc_thresh;
            qmodel.spec_ngram = spec_ngram;
            int q4_chunk = max_chunk_explicit ? max_chunk : 4096;
#elif defined(WARPGRID_METAL)
            if (kv_dtype_str == "fp8") {
                fprintf(stderr, "[warpgrid] warn: --kv-dtype fp8 is currently supported on Qwen4 CUDA only; using bf16\n");
            }
            qmodel.fast_fp8 = head_nvfp4 || dense_nvfp4;
            int q4_chunk = max_chunk_explicit ? max_chunk : 2048;
            qmodel.prefill_topk = std::max(0, prefill_topk);
            qmodel.prefill_exact_tail = std::max(0, prefill_exact_tail);
            qmodel.low_mem = low_mem;
            qmodel.disable_vision = disable_vision;
            qmodel.hybrid_moe = hybrid_moe;
            qmodel.no_hybrid_moe = no_hybrid_moe;
            qmodel.vram_budget_gb = vram_budget_gb;
            qmodel.hicache_ram_gb = hicache_ram_gb;
            qmodel.ssd_cache_dir = ssd_cache_dir;
            qmodel.ssd_cache_gb = ssd_cache_gb;
            qmodel.spec_ngram = spec_ngram;
            qmodel.set_think_tokens(tok.thinking_id, tok.thinking_end_id);
#else
            if (kv_dtype_str == "fp8") {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::FP8;
            } else {
                qmodel.kv_dtype = ink::Qwen4Model::KvDtype::BF16;
            }
            qmodel.spec_ngram = spec_ngram;
            qmodel.fast_fp8 = head_nvfp4 || dense_nvfp4;
            qmodel.vram_budget_gb = vram_budget_gb;
            qmodel.ram_budget_gb = ram_budget_gb;
            qmodel.hicache_ram_gb = hicache_ram_gb;
            qmodel.ssd_cache_dir = ssd_cache_dir;
            qmodel.ssd_cache_gb = ssd_cache_gb;
            int q4_chunk = max_chunk_explicit ? max_chunk : 2048;
#endif
            if (const char* w = ink::qwen4_spec_ngram_warning(spec_ngram, ink::kQwen4SpecNgramBuildBackend)) fputs(w, stderr);
            qmodel.dflash2_dir = dflash2_dir;
            qmodel.loop_sidecar_path = loop_sidecar_path;
            qmodel.loop_mode = loop_mode;
            qmodel.draft_k = draft_k;
            qmodel.tp_size = tp_size;
            qmodel.tp_rank = tp_rank;
            qmodel.tp_master = tp_master;
#if defined(WARPGRID_ROCM)
            // VRAM-fit clamp for the default context size only: an explicit
            // --max-seq-len is never silently reduced (actionable error instead).
            if (!max_seq_explicit) {
                int fit = q4_vram_fit_max_seq(model_dir, max_seq, max_slots, q4_chunk, vram_budget_gb, hicache_ram_gb);
                if (fit > 0 && fit < max_seq) {
                    fprintf(stderr,
                            "[warpgrid] default --max-seq-len %d does not fit available VRAM; "
                            "clamped to %d (pass --max-seq-len explicitly to override)\n",
                            max_seq, fit);
                    max_seq = fit;
                }
            }
            if (bench_prefill > max_seq && !prefill_scout.enabled()) {
                fprintf(stderr, "Error: --bench-prefill %d exceeds --max-seq-len %d\n", bench_prefill, max_seq);
                return 1;
            }
#endif
            qmodel.load(model_dir, max_seq, q4_chunk, max_slots);

            if (tp_size > 1 && tp_rank > 0) {
                qmodel.run_tp_worker_loop();
                return 0;
            }
            const std::string q4_pool_quant = qmodel.expert_pool_quant_format();
            const uint64_t q4_pool_digest = ink::compute_expert_pool_weight_digest(
                model_dir, qmodel.cfg.hidden_size, qmodel.cfg.num_experts, q4_pool_quant);
            if (expert_bank_serve_port > 0) {
                int rc = run_expert_bank_server(
                    qmodel, "Qwen4", qmodel.cfg.num_hidden_layers,
                    static_cast<uint32_t>(qmodel.cfg.hidden_size), static_cast<uint32_t>(qmodel.cfg.num_experts),
                    bind_host, expert_bank_serve_port, expert_bank_layers_spec,
                    q4_pool_digest, q4_pool_quant, api_key, cluster_disc_opts);
                qmodel.shutdown_tp_workers();
                return rc;
            }
            auto q4_expert_pool_guard = attach_expert_peers(
                qmodel, static_cast<uint32_t>(qmodel.cfg.hidden_size), static_cast<uint32_t>(qmodel.cfg.num_experts),
                expert_peers, expert_peer_deadline_ms, q4_pool_digest, q4_pool_quant, cluster_disc_opts);

            if (!dump_imatrix_path.empty()) {
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
                std::string ctext = bench_prompt;
                if (!calib_file.empty()) {
                    std::ifstream cf(calib_file);
                    if (!cf) throw std::runtime_error("Cannot open --calib-file: " + calib_file);
                    ctext.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
                }
                auto cids = tok.encode(ctext);
                int max_t = std::min((int)cids.size(), qmodel.max_seq_len);
                if (max_t <= 0) {
                    throw std::runtime_error("--dump-imatrix calibration text encoded to 0 tokens");
                }
                fprintf(stderr, "[warpgrid-qwen4] SPEC-22 GPU imatrix calibration on %d tokens...\n", max_t);
                qmodel.reset_cache();
                qmodel.enable_imatrix_capture(true);
                auto t_im0 = std::chrono::steady_clock::now();
                int pos = 0;
                while (pos < max_t) {
                    int n = std::min(qmodel.max_batch_tokens, max_t - pos);
                    (void)qmodel.forward_and_greedy(cids.data() + pos, n, pos);
                    pos += n;
                }
                qmodel.enable_imatrix_capture(false);
                qmodel.save_imatrix(dump_imatrix_path);
                double im_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_im0).count();
                fprintf(stderr, "[warpgrid-qwen4] SPEC-22 imatrix capture completed in %.2f s (%.1f tok/s)\n",
                        im_s, max_t / std::max(1e-6, im_s));
                qmodel.shutdown_tp_workers();
                return 0;
#else
                throw std::runtime_error("--dump-imatrix for Qwen4 is currently supported on CUDA only");
#endif
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
                int orig_bench_prefill = bench_prefill;
                if (prefill_scout.enabled()) {
                    auto sr = prefill_scout.prune(ptoks);
                    if (sr.applied) {
                        ptoks = std::move(sr.pruned_tokens);
                    }
                }
                int eff_prefill = (int)ptoks.size();
                qmodel.reset_cache();
                if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
                auto t0 = std::chrono::steady_clock::now();
                const int step_chunk = effective_prefill_chunk(qmodel);
                int pos = 0;
                int32_t prefill_argmax = -1;
                while (pos < eff_prefill) {
                    int n = std::min(step_chunk, eff_prefill - pos);
#if defined(WARPGRID_METAL)
                    qmodel.set_prefill_tail_remaining(eff_prefill - (pos + n));
                    qmodel.set_next_forward_is_prefill(true);
#endif
                    prefill_argmax = qmodel.forward_and_greedy(ptoks.data() + pos, n, pos);
                    pos += n;
#if defined(WARPGRID_ROCM)
                    if (eff_prefill >= 32768 && (pos == eff_prefill || pos % 16384 == 0)) {
                        const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                        fprintf(stderr, "[prefill] %d/%d  %.2f s  %.1f tok/s  argmax=%d\n",
                                pos, eff_prefill, elapsed, pos / elapsed, prefill_argmax);
                    }
#endif
                }
                printf("[prefill-argmax] %d\n", prefill_argmax); // deterministic bit-exact signature
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                double s = std::chrono::duration<double>(t1 - t0).count();
                if (eff_prefill != orig_bench_prefill) {
                    printf("Prefill %d -> %d tokens (scout=%.2fx, chunk=%d): %.3f s -> %.1f eff tok/s (%.1f raw tok/s)\n",
                           orig_bench_prefill, eff_prefill, (double)orig_bench_prefill / (double)eff_prefill,
                           step_chunk, s, orig_bench_prefill / s, eff_prefill / s);
                } else {
                    printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                           bench_prefill, step_chunk, s, bench_prefill / s);
                }
                if (bench_mode && bench_tokens > 0 && pos < qmodel.max_seq_len) {
                    if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
                    auto td0 = std::chrono::steady_clock::now();
                    int dec_done = 0;
                    int max_dec = std::min(bench_tokens, qmodel.max_seq_len - pos);
                    int32_t next_tok = prefill_argmax >= 0 ? prefill_argmax : 0;
                    for (int step = 0; step < max_dec; ++step) {
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                        ++dec_done;
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                    double ds = std::chrono::duration<double>(td1 - td0).count();
                    printf("Decode %d tokens: %.3f s -> %.2f tok/s (%.2f ms/tok)\n",
                           dec_done, ds, dec_done / ds, (ds * 1000.0) / dec_done);
                }
                qmodel.print_loop_stats();
                qmodel.shutdown_tp_workers();
                return 0;
            }

            if (canary_mode) {
                // Deterministic reference runs on fixed IDs: compares greedy
                // continuation, whole vs chunked prefill, cold vs warm expert
                // cache, and first-token logits stability across repeated runs.
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));
                auto ids = tok.encode_chat(req);
                const int L = (int)ids.size();
                if (L <= 0) { fprintf(stderr, "[canary] FAIL: empty prompt ids\n"); return 1; }
                int fails = 0;
                auto check_eq = [&](const char* name, const std::vector<int32_t>& got,
                                    const std::vector<int32_t>& ref) {
                    if (got == ref) { printf("PASS canary %s\n", name); }
                    else {
                        fprintf(stderr, "FAIL canary %s: got size=%zu ref size=%zu\n", name, got.size(), ref.size());
                        for (size_t i = 0; i < std::min(got.size(), ref.size()); ++i) {
                            if (got[i] != ref[i]) { fprintf(stderr, "  first diff at %zu: got=%d ref=%d\n", i, got[i], ref[i]); break; }
                        }
                        ++fails;
                    }
                };
                auto gen_greedy = [&](const std::vector<int32_t>& in, int chunk, int ntok,
                                      std::vector<int32_t>& out) {
                    qmodel.reset_cache();
                    out.clear();
                    int pos = 0;
                    int32_t next_tok = 0;
                    while (pos < (int)in.size()) {
                        int n = std::min(chunk, (int)in.size() - pos);
                        next_tok = qmodel.forward_and_greedy(in.data() + pos, n, pos, 0);
                        pos += n;
                    }
                    out.push_back(next_tok);
                    int guard = 0;
                    while ((int)out.size() < ntok + 1 && guard++ < ntok) {
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        if (tok.is_stop_token(next_tok)) break;
                        out.push_back(next_tok);
                    }
                };

                std::vector<int32_t> ref_ids, chunked_ids, warm_ids;
                gen_greedy(ids, qmodel.max_batch_tokens, 32, ref_ids);
                gen_greedy(ids, 8, 32, chunked_ids);
                check_eq("prefill_whole_vs_chunked8", chunked_ids, ref_ids);

                gen_greedy(ids, qmodel.max_batch_tokens, 32, warm_ids);
                check_eq("greedy_determinism", warm_ids, ref_ids);

                {
                    qmodel.reset_cache();
                    std::vector<int32_t> out;
                    int pos = 0;
                    int32_t next_tok = qmodel.forward_and_greedy(ids.data(), (int)ids.size(), pos, 0);
                    pos += (int)ids.size();
                    out.push_back(next_tok);
                    int guard = 0;
                    while ((int)out.size() < 33 && guard++ < 32) {
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        if (tok.is_stop_token(next_tok)) break;
                        out.push_back(next_tok);
                    }
                    check_eq("cold_vs_warm_expert_cache", out, ref_ids);
                }

                {
                    std::vector<float> a_logits, b_logits;
                    qmodel.reset_cache();
                    qmodel.forward_logits(ids.data(), L, 0, a_logits, 0);
                    qmodel.reset_cache();
                    qmodel.forward_logits(ids.data(), L, 0, b_logits, 0);
                    int amax_a = 0, amax_b = 0;
                    float best_a = -1e30f, best_b = -1e30f;
                    for (size_t i = 0; i < a_logits.size(); ++i) {
                        if (a_logits[i] > best_a) { best_a = a_logits[i]; amax_a = (int)i; }
                        if (b_logits[i] > best_b) { best_b = b_logits[i]; amax_b = (int)i; }
                    }
                    double max_abs = 0.0, sum_abs = 0.0;
                    for (size_t i = 0; i < a_logits.size(); ++i) {
                        double d = std::fabs((double)a_logits[i] - b_logits[i]);
                        if (d > max_abs) max_abs = d;
                        sum_abs += d;
                    }
                    double mean_abs = sum_abs / (double)a_logits.size();
                    bool ok = (amax_a == amax_b) && mean_abs < 1e-3 && max_abs < 0.5;
                    if (ok) printf("PASS canary logits_stability (argmax=%d, mean=%.2e, max=%.2e)\n", amax_a, mean_abs, max_abs);
                    else {
                        fprintf(stderr, "FAIL canary logits_stability: argmax %d vs %d, mean=%.3e max=%.3e\n",
                                amax_a, amax_b, mean_abs, max_abs);
                        ++fails;
                    }
                }

                printf("=== CANARY %s (%d fails) ===\n", fails ? "FAIL" : "PASS", fails);
                qmodel.shutdown_tp_workers();
                return fails ? 1 : 0;
            }

            if (session_mode) {
                const char* sp = std::getenv("WARPGRID_Q4_SESSION_PROMPTS");
                const int nsess = sp ? std::atoi(sp) : 4;
                const char* st = std::getenv("WARPGRID_Q4_SESSION_TOKS");
                const int target_toks = st ? std::atoi(st) : 0;
                for (int s = 0; s < nsess; ++s) {
                    std::string prompt = (s % 2 == 0)
                        ? bench_prompt
                        : std::string("Explain in two sentences why the sky appears blue during the day, and what causes sunsets to be red.");
                    if (target_toks > 0) {
                        static const char* filler =
                            "The quarterly report describes revenue growth across regions, operational costs, "
                            "and the engineering roadmap for the next fiscal year. Market conditions remained "
                            "volatile but demand for the product exceeded expectations in all segments. "
                            "The team completed the migration to the new storage layer and reduced latency "
                            "by a significant margin. Customer satisfaction scores improved after the update. "
                            "Security audits passed without critical findings. The infrastructure scaled "
                            "horizontally to handle the increased load during peak traffic hours. "
                            "Documentation was refreshed and the on-call rotation was simplified. ";
                        std::string doc;
                        doc.reserve((size_t)target_toks * 5);
                        while ((int)doc.size() / 4 < target_toks) doc += filler;
                        prompt = doc;
                    }
                    json::Value req;
                    req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                    req["messages"].type = json::Value::Array;
                    json::Value m;
                    m["role"] = json::Value{json::Value::String, false, 0, "user"};
                    m["content"] = json::Value{json::Value::String, false, 0, prompt};
                    req["messages"].arr.push_back(std::move(m));
                    auto ids = tok.encode_chat(req);
                    qmodel.reset_cache();
                    auto t0 = std::chrono::steady_clock::now();
                    int32_t next_tok = 0;
                    {
                        int pos = 0;
                        const int chunk = std::max(1, effective_prefill_chunk(qmodel));
                        while (pos < (int)ids.size()) {
                            int n = std::min(chunk, (int)ids.size() - pos);
                            next_tok = qmodel.forward_and_greedy(ids.data() + pos, n, pos, 0);
                            pos += n;
                        }
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    double prefill_s = std::chrono::duration<double>(t1 - t0).count();
                    std::vector<int32_t> gen{next_tok};
                    int pos = (int)ids.size();
                    auto td0 = std::chrono::steady_clock::now();
                    int guard = 0;
                    while ((int)gen.size() < 64 && guard++ < 64) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        gen.push_back(next_tok);
                    }
                    auto td1 = std::chrono::steady_clock::now();
                    double dec_s = std::chrono::duration<double>(td1 - td0).count();
                    printf("SESSION req=%d prompt_toks=%zu prefill=%.3fs (%.1f tok/s) decode=%d/%.3fs (%.1f tok/s)\n",
                           s, ids.size(), prefill_s, ids.size() / std::max(1e-9, prefill_s),
                           (int)gen.size() - 1, dec_s, ((int)gen.size() - 1) / std::max(1e-9, dec_s));
                }
                qmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
                req["messages"].type = json::Value::Array;
                json::Value m;
                m["role"] = json::Value{json::Value::String, false, 0, "user"};
                m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
                req["messages"].arr.push_back(std::move(m));

                auto ids = tok.encode_chat(req);
                fprintf(stderr, "[bench-qwen4] Prompt tokens: %zu\n", ids.size());

                qmodel.reset_cache();
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = qmodel.forward_and_greedy(ids.data(), (int)ids.size(), 0);
                if (qmodel.draft_k > 0) qmodel.commit_dspark_context((int)ids.size(), 0);
                auto t1 = std::chrono::steady_clock::now();
                double prefill_s = std::chrono::duration<double>(t1 - t0).count();

                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)ids.size();

                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
#if defined(WARPGRID_METAL)
                int ngram_plain_steps = 0;
#endif
                double total_draft_ms = 0.0, total_verify_ms = 0.0;
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.reset_profile(); qmodel.profile_stages = true; }
#if !defined(WARPGRID_METAL)
                if ((qmodel.df2.loaded || qmodel.spec_ngram) && qmodel.draft_k > 0) {
                    const bool is_ngram_only = !qmodel.df2.loaded;
#else
                if (qmodel.df2.loaded && qmodel.draft_k > 0) {
                    const bool is_ngram_only = false;
                    (void)is_ngram_only;
#endif
                    int k = std::min(qmodel.draft_k, 7);
                    int32_t drafts[8], verify_in[8], verify_out[8];
                    while ((int)gen.size() < bench_tokens) {
                        if (tok.is_stop_token(next_tok)) break;
                        int cur_k = std::min(k, bench_tokens - (int)gen.size());
                        if (cur_k <= 0) break;
                        auto s0 = std::chrono::steady_clock::now();
                        int n_draft = cur_k;
#if !defined(WARPGRID_METAL)
                        if (is_ngram_only) {
                            n_draft = qmodel.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        } else
#endif
                        {
                            qmodel.draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        }
                        auto s1 = std::chrono::steady_clock::now();
                        total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                        if (n_draft <= 0) {
                            next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                            qmodel.commit_dspark_context(1, pos - 1, 0);
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) break;
                            continue;
                        }
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        qmodel.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                        auto s2 = std::chrono::steady_clock::now();
                        total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();
                        int acc = 0;
                        for (int j = 0; j < n_draft; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < n_draft + 1) qmodel.rollback_conv_states(emitted, 0);
                        qmodel.commit_dspark_context(emitted, pos, 0);
                        spec_steps += 1; spec_drafted += n_draft; spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
#if defined(WARPGRID_METAL)
                } else if (qmodel.ngram_drafter_active() && qmodel.draft_k > 0) {
                    int32_t drafts[8], verify_in[8], verify_out[8];
                    while ((int)gen.size() < bench_tokens && pos < qmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        int cur_k = std::min({qmodel.draft_k, bench_tokens - (int)gen.size(), qmodel.max_seq_len - pos - 1});
                        int n_draft = cur_k > 0 ? qmodel.try_draft_tokens(next_tok, pos, cur_k, drafts, 0) : 0;
                        if (n_draft <= 0) {
                            next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                            gen.push_back(next_tok);
                            ngram_plain_steps += 1;
                            continue;
                        }
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        qmodel.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                        int acc = 0;
                        for (int j = 0; j < n_draft; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        int emitted = acc + 1;
                        if (emitted < n_draft + 1) qmodel.rollback_conv_states(emitted, 0);
                        qmodel.commit_dspark_context(emitted, pos, 0);
                        spec_steps += 1; spec_drafted += n_draft; spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen.push_back(drafts[j]);
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen.push_back(next_tok);
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
#endif
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = qmodel.forward_and_greedy(&next_tok, 1, pos++);
                        gen.push_back(next_tok);
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) { qmodel.print_profile(); qmodel.profile_stages = false; }
                double dec_s = std::chrono::duration<double>(td1 - td0).count();
                int dec_n = (int)gen.size() - 1;

                printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
                printf("=== METRICS ===\n");
                printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
                if (dec_n > 0) {
                    printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                           dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
                }
#if defined(WARPGRID_METAL)
                if (qmodel.ngram_drafter_active() && (spec_steps > 0 || ngram_plain_steps > 0)) {
                    const int steps = spec_steps + ngram_plain_steps;
                    printf("Spec   : ngram-pld k=%d, steps=%d (verify=%d, plain=%d), accept=%d/%d (%.1f%%), mean_a=%.2f tok/step\n",
                           qmodel.draft_k, steps, spec_steps, ngram_plain_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + steps) / std::max(1, steps));
                } else
#endif
                if (spec_steps > 0) {
                    printf("%s: k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                           qmodel.df2.loaded ? "DFlash2" : "NgramSpec",
                           qmodel.draft_k, spec_steps, spec_accepted, spec_drafted,
                           100.0 * spec_accepted / std::max(1, spec_drafted),
                           (double)(spec_accepted + spec_steps) / spec_steps,
                           (dec_s * 1000.0) / spec_steps,
                           total_draft_ms / spec_steps, total_verify_ms / spec_steps);
                }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
                qmodel.print_ngram_stats();
#endif
                qmodel.print_loop_stats();
                qmodel.shutdown_tp_workers();
                return 0;
            }

            // Official Qwen4-35B-A3B thinking-mode / agentic reference sampling defaults
            // (temp=1.0, top_p=0.95, top_k=20, min_p=0.0, DRY=0.0) unless overridden on the CLI.
            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.95f;
            if (!default_top_k_explicit) default_top_k = 20;

            {
                ink::OpenAIServer<ink::Qwen4Model> server(
                    qmodel, tok, served_name, port, otlp_endpoint, api_key,
                    default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                    default_min_p, default_dry_multiplier, default_dry_base,
                    default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                    dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                    default_top_k, default_reserve_answer_tokens);
                server.set_bind_host(bind_host);
                server.set_model_display_name(ink::resolve_dashboard_model_name(
                    served_name, served_name_explicit, model_dir));
                server.set_prefill_scout(scout_cfg);
                server.set_expert_pool_client(q4_expert_pool_guard.client.get());
                ink::SignalShutdownGuard sig_guard(server);
                server.run();
            }
            qmodel.shutdown_tp_workers();
            return 0;
        }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
        if (ink::ErgoConfig::is_ergo_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Amazon-Ergo";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tokenizer.json";
            tok.load(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Ergo);

            ink::ErgoModel emodel;
            emodel.tp_size = tp_size;
            emodel.tp_rank = tp_rank;
            emodel.tp_master = tp_master;
            emodel.router_top_p = router_top_p;
            emodel.router_min_k = router_min_k;
            emodel.hicache_ram_gb = hicache_ram_gb;
            emodel.ssd_cache_dir = ssd_cache_dir;
            emodel.ssd_cache_gb = ssd_cache_gb;
            if (!dflash2_dir.empty()) {
                emodel.dflash2_dir = dflash2_dir;
            } else if (!dspark_path.empty()) {
                emodel.dflash2_dir = dspark_path;
            } else if (const char* ev = std::getenv("WARPGRID_ERGO_DSPARK_DIR"); ev && ev[0] != '\0') {
                emodel.dflash2_dir = ev;
            }
            if (vram_budget_gb > 0.0) {
                emodel.vram_expert_budget_bytes = (size_t)(vram_budget_gb * 1024.0 * 1024.0 * 1024.0);
            }
            int ergo_chunk = max_chunk_explicit ? max_chunk : 4096;
            emodel.load(model_dir, max_seq, ergo_chunk, max_slots);
            if (tp_size > 1 && tp_rank > 0) {
                emodel.run_tp_worker_loop();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.99f;

            ink::OpenAIServer<ink::ErgoModel> server(
                emodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_model_display_name(ink::resolve_dashboard_model_name(
                served_name, served_name_explicit, model_dir));
            server.set_prefill_scout(scout_cfg);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            return 0;
        }
#endif
#if !defined(WARPGRID_ROCM)
        if (ink::NemoChonkConfig::is_nemochonk_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "NemoChonk";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tekken.json";
            tok.load_tekken(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Mistral5);

            ink::NemoChonkModel nmodel;
            nmodel.tp_size = tp_size;
            nmodel.tp_rank = tp_rank;
            nmodel.tp_master = tp_master;
            nmodel.cold_moe_pct = ds_cold_moe.cold_pct;
            nmodel.moe_nvme_dir = ds_cold_moe.nvme_dir;
#if !defined(WARPGRID_ROCM)
            nmodel.rank_cache_dir = rank_cache_dir;
#endif
#if defined(WARPGRID_METAL) || defined(WARPGRID_ROCM)
            nmodel.dflash2_dir = dflash2_dir;
#else
            if (!dflash2_dir.empty()) {
                if (ink::NemoChonkDFlash2Config::is_dflash2_dir(dflash2_dir)) {
                    nmodel.dflash2_dir = dflash2_dir;
                } else {
                    nmodel.mtp_model_dir = dflash2_dir;
                }
            }
#endif
            nmodel.eagle3_path = eagle3_path;
            nmodel.mtp_draft_vocab = mtp_draft_vocab;
            nmodel.draft_k = (draft_k > 0) ? draft_k : ((!dflash2_dir.empty() || !eagle3_path.empty() || mtp_tree) ? 3 : 0);
            nmodel.dflash2_tree = dflash2_tree;
            nmodel.dflash2_tree_size = dflash2_tree_size;
            nmodel.mtp_tree = mtp_tree;
            nmodel.mtp_tree_size = mtp_tree_size;
            nmodel.fast_fp8 = dense_nvfp4 || head_nvfp4;
            nmodel.draft_nvfp4 = draft_nvfp4;
            nmodel.spec_ngram = spec_ngram;
            nmodel.use_cuda_graph = !no_graph;
            nmodel.prefix_cache_enabled = ink::resolve_prefix_cache_enabled(no_prefix_cache, expert_bank_serve_port);
            nmodel.reap_profile_enabled = reap_profile_enabled;
            nmodel.reap_profile_out = reap_profile_out;
#if defined(WARPGRID_METAL)
            int nc_chunk = max_chunk_explicit ? max_chunk : 1024;
#elif defined(WARPGRID_ROCM)
            int nc_chunk = max_chunk_explicit ? max_chunk : 2048;
#else
            int nc_chunk = max_chunk_explicit ? max_chunk : 2048;
#endif
            int nc_slots = (bench_mode && !max_slots_explicit) ? 1 : max_slots;
            int nc_max_seq = max_seq;
            if (expert_bank_serve_port > 0 && is_expert_bank_layers_auto(expert_bank_layers_spec)) {
                auto meta_cfg = ink::NemoChonkConfig::load_from_dir(model_dir);
                const std::string standby_quant = detect_nemochonk_quant_format_fast(model_dir);
                const uint64_t standby_digest = ink::compute_expert_pool_weight_digest(
                    model_dir, meta_cfg.moe.expert_latent_dim, meta_cfg.moe.num_experts, standby_quant);
                int rc = run_expert_bank_standby_server(
                    nmodel, "NemoChonk",
                    static_cast<uint32_t>(meta_cfg.moe.expert_latent_dim),
                    static_cast<uint32_t>(meta_cfg.moe.num_experts),
                    static_cast<uint32_t>(nc_chunk),
                    bind_host, expert_bank_serve_port, standby_digest, standby_quant, api_key,
                    [&](int ls, int le) {
                        nmodel.expert_bank_layer_start = ls;
                        nmodel.expert_bank_layer_end = le;
                        nmodel.load(model_dir, 128, nc_chunk, 1);
                    },
                    cluster_disc_opts);
                nmodel.shutdown_tp_workers();
                return rc;
            }
            if (expert_bank_serve_port > 0) {
                int ls = 0, le = 100000;
                if (!expert_bank_layers_spec.empty()) {
                    ink::parse_expert_pool_layer_range(expert_bank_layers_spec, ls, le);
                }
                nmodel.expert_bank_layer_start = ls;
                nmodel.expert_bank_layer_end = le;
                nc_max_seq = 128;
                nc_slots = 1;
            }
            ExpertPoolGuard<ink::NemoChonkModel> expert_pool_guard;
            if (expert_bank_serve_port == 0 && !expert_peers.empty() && tp_rank == 0) {
                auto meta_cfg = ink::NemoChonkConfig::load_from_dir(model_dir);
                const int num_blocks = static_cast<int>(meta_cfg.blocks.size());
                const std::string pre_quant = detect_nemochonk_quant_format_fast(model_dir);
                const uint64_t pre_digest = ink::compute_expert_pool_weight_digest(
                    model_dir, meta_cfg.moe.expert_latent_dim, meta_cfg.moe.num_experts, pre_quant);
                const uint64_t est_bpl = estimate_nemochonk_moe_bytes_per_layer(model_dir, meta_cfg, pre_quant);
                nmodel.auto_peer_cold_moe = (ds_cold_moe.cold_pct > 0);
                expert_pool_guard = connect_and_plan_expert_peers(
                    nmodel, num_blocks, est_bpl,
                    static_cast<uint32_t>(meta_cfg.moe.expert_latent_dim),
                    static_cast<uint32_t>(meta_cfg.moe.num_experts),
                    expert_peers, expert_peer_deadline_ms, pre_digest, pre_quant, tp_size,
                    cluster_disc_opts);
            }
            nmodel.load(model_dir, nc_max_seq, nc_chunk, nc_slots);
            if (tp_size > 1 && tp_rank > 0) {
                nmodel.run_tp_worker_loop();
                return 0;
            }

            const std::string pool_quant = nmodel.expert_pool_quant_format();
            const uint64_t pool_digest = ink::compute_expert_pool_weight_digest(
                model_dir, nmodel.cfg.moe.expert_latent_dim, nmodel.cfg.moe.num_experts, pool_quant);

            if (expert_bank_serve_port > 0) {
                int rc = run_expert_bank_server(
                    nmodel, "NemoChonk", static_cast<int>(nmodel.cfg.blocks.size()),
                    static_cast<uint32_t>(nmodel.cfg.moe.expert_latent_dim), static_cast<uint32_t>(nmodel.cfg.moe.num_experts),
                    bind_host, expert_bank_serve_port, expert_bank_layers_spec,
                    pool_digest, pool_quant, api_key, cluster_disc_opts);
                nmodel.shutdown_tp_workers();
                return rc;
            }

            if (bench_mode) {
                std::string prompt = "<s>[INST]What is the capital of France?[/INST]";
                auto pids = tok.encode(prompt, true);
                nmodel.reset_cache(0);
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = nmodel.forward_and_greedy(pids.data(), (int)pids.size(), 0, 0);
                if (nmodel.df2.loaded) {
                    nmodel.commit_dspark_context((int)pids.size(), 0, 0);
                }
                auto t1 = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)pids.size();
                auto d0 = std::chrono::steady_clock::now();
                int total_spec_steps = 0;
                int total_spec_accepted = 0;
                if ((nmodel.df2.loaded || nmodel.mtp.loaded || nmodel.spec_ngram) && nmodel.draft_k > 0) {
                    int k = std::min(nmodel.draft_k, ink::NemoChonkModel::kMaxVerifyT - 1);
                    int32_t step_out[ink::NemoChonkModel::kMaxVerifyT];
                    while ((int)gen.size() < bench_tokens && pos < nmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        int rem_ctx = nmodel.max_seq_len - pos;
                        int rem_out = bench_tokens - (int)gen.size();
                        int k_step = std::min(k, std::min(rem_ctx - 1, rem_out - 1));
                        int produced = 0;
                        if (k_step > 0) {
                            produced = nmodel.forward_spec_step_greedy(next_tok, pos, k_step, step_out, 0);
                            ++total_spec_steps;
                            total_spec_accepted += (produced - 1);
                        } else {
                            step_out[0] = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            produced = 1;
                        }
                        for (int i = 0; i < produced && (int)gen.size() < bench_tokens; ++i) {
                            next_tok = step_out[i];
                            gen.push_back(next_tok);
                            ++pos;
                            if (tok.is_stop_token(next_tok)) break;
                        }
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                        gen.push_back(next_tok);
                        ++pos;
                    }
                }
                auto d1 = std::chrono::steady_clock::now();
                double dec_s = std::chrono::duration<double>(d1 - d0).count();
                int dec_n = (int)gen.size() > 1 ? (int)gen.size() - 1 : 0;
                double mean_acc = total_spec_steps > 0 ? (double)total_spec_accepted / total_spec_steps : 0.0;
                double nc_cold_hit = ink::nemochonk_cold_moe_hit_rate(nmodel.cold_hits, nmodel.cold_misses) * 100.0;
                fprintf(stderr, "[nemochonk bench] prefill=%zu tok in %.2f ms (%.1f tok/s), decode=%d tok in %.3f s (%.2f tok/s) [df2=%s mtp=%s ngram=%d mean_a=%.2f fast_fp8=%d lm_fp8=%d cold_hit=%.1f%%]\n",
                        pids.size(), prefill_ms, prefill_ms > 0 ? pids.size() * 1000.0 / prefill_ms : 0.0,
                        dec_n, dec_s, dec_s > 0 ? dec_n / dec_s : 0.0,
                        (nmodel.df2.loaded && nmodel.draft_k > 0) ? "on" : "off",
                        (nmodel.mtp.loaded && nmodel.draft_k > 0) ? "on" : "off",
                        nmodel.spec_ngram ? 1 : 0, mean_acc, nmodel.fast_fp8 ? 1 : 0,
                        nmodel.lm_head.is_mxfp8() ? 1 : 0,
                        nc_cold_hit);
                fprintf(stderr, "[nemochonk bench] output: %s\n", tok.decode(gen, false).c_str());
                if (!reap_profile_out.empty() && nmodel.supports_reap_profile()) {
                    std::string tsv = nmodel.dump_reap_profile_tsv(false);
                    if (ink::write_reap_tsv_file(reap_profile_out, tsv)) {
                        fprintf(stderr, "[warpgrid] wrote REAP profile to %s\n", reap_profile_out.c_str());
                    } else {
                        fprintf(stderr, "[warpgrid] warning: failed to write REAP profile to %s\n", reap_profile_out.c_str());
                    }
                }
                nmodel.shutdown_tp_workers();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 0.0f;
            if (!default_top_p_explicit) default_top_p = 1.0f;

            {
                ink::OpenAIServer<ink::NemoChonkModel> server(
                    nmodel, tok, served_name, port, otlp_endpoint, api_key,
                    default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                    default_min_p, default_dry_multiplier, default_dry_base,
                    default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                    dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                    default_top_k, default_reserve_answer_tokens);
                server.set_bind_host(bind_host);
                server.set_model_display_name(ink::resolve_dashboard_model_name(
                    served_name, served_name_explicit, model_dir));
                server.set_prefill_scout(scout_cfg);
                server.set_expert_pool_client(expert_pool_guard.client.get());
                ink::SignalShutdownGuard sig_guard(server);
                server.run();
            }
            if (!reap_profile_out.empty() && nmodel.supports_reap_profile()) {
                std::string tsv = nmodel.dump_reap_profile_tsv(false);
                if (ink::write_reap_tsv_file(reap_profile_out, tsv)) {
                    fprintf(stderr, "[warpgrid] wrote REAP profile to %s\n", reap_profile_out.c_str());
                } else {
                    fprintf(stderr, "[warpgrid] warning: failed to write REAP profile to %s\n", reap_profile_out.c_str());
                }
            }
            nmodel.shutdown_tp_workers();
            return 0;
        }
#endif
#if !defined(WARPGRID_METAL)
        if (ink::NemoChonkConfig::is_nemochonk_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "NemoChonk";
            ink::Tokenizer tok;
            std::string tok_path = model_dir + "/tekken.json";
            tok.load_tekken(tok_path);
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::Mistral5);

            ink::NemoChonkModel nmodel;
            nmodel.tp_size = tp_size;
            nmodel.tp_rank = tp_rank;
            nmodel.tp_master = tp_master;
            nmodel.cold_moe_pct = ds_cold_moe.cold_pct;
            nmodel.moe_nvme_dir = ds_cold_moe.nvme_dir;
#if defined(WARPGRID_ROCM)
            nmodel.dflash2_dir = dflash2_dir;
#else
            if (!dflash2_dir.empty()) {
                if (ink::NemoChonkDFlash2Config::is_dflash2_dir(dflash2_dir)) {
                    nmodel.dflash2_dir = dflash2_dir;
                } else {
                    nmodel.mtp_model_dir = dflash2_dir;
                }
            }
#endif
            nmodel.eagle3_path = eagle3_path;
            nmodel.mtp_draft_vocab = mtp_draft_vocab;
            nmodel.draft_k = (draft_k > 0) ? draft_k : ((!dflash2_dir.empty() || !eagle3_path.empty() || mtp_tree) ? 3 : 0);
            nmodel.dflash2_tree = dflash2_tree;
            nmodel.dflash2_tree_size = dflash2_tree_size;
            nmodel.mtp_tree = mtp_tree;
            nmodel.mtp_tree_size = mtp_tree_size;
            nmodel.fast_fp8 = dense_nvfp4 || head_nvfp4;
            nmodel.draft_nvfp4 = draft_nvfp4;
            nmodel.spec_ngram = spec_ngram;
            nmodel.use_cuda_graph = !no_graph;
            nmodel.prefix_cache_enabled = ink::resolve_prefix_cache_enabled(no_prefix_cache, expert_bank_serve_port);
            nmodel.reap_profile_enabled = reap_profile_enabled;
            nmodel.reap_profile_out = reap_profile_out;
#ifdef WARPGRID_ROCM
            int nc_chunk = max_chunk_explicit ? max_chunk : 2048;
#else
            int nc_chunk = max_chunk_explicit ? max_chunk : 2048;
#endif
            int nc_slots = (bench_mode && !max_slots_explicit) ? 1 : max_slots;
            int nc_max_seq = max_seq;
            if (expert_bank_serve_port > 0 && is_expert_bank_layers_auto(expert_bank_layers_spec)) {
                auto meta_cfg = ink::NemoChonkConfig::load_from_dir(model_dir);
                const std::string standby_quant = detect_nemochonk_quant_format_fast(model_dir);
                const uint64_t standby_digest = ink::compute_expert_pool_weight_digest(
                    model_dir, meta_cfg.moe.expert_latent_dim, meta_cfg.moe.num_experts, standby_quant);
                int rc = run_expert_bank_standby_server(
                    nmodel, "NemoChonk",
                    static_cast<uint32_t>(meta_cfg.moe.expert_latent_dim),
                    static_cast<uint32_t>(meta_cfg.moe.num_experts),
                    static_cast<uint32_t>(nc_chunk),
                    bind_host, expert_bank_serve_port, standby_digest, standby_quant, api_key,
                    [&](int ls, int le) {
                        nmodel.expert_bank_layer_start = ls;
                        nmodel.expert_bank_layer_end = le;
                        nmodel.load(model_dir, 128, nc_chunk, 1);
                    },
                    cluster_disc_opts);
                nmodel.shutdown_tp_workers();
                return rc;
            }
            if (expert_bank_serve_port > 0) {
                int ls = 0, le = 100000;
                if (!expert_bank_layers_spec.empty()) {
                    ink::parse_expert_pool_layer_range(expert_bank_layers_spec, ls, le);
                }
                nmodel.expert_bank_layer_start = ls;
                nmodel.expert_bank_layer_end = le;
                nc_max_seq = 128;
                nc_slots = 1;
            }
            ExpertPoolGuard<ink::NemoChonkModel> expert_pool_guard;
            if (expert_bank_serve_port == 0 && !expert_peers.empty() && tp_rank == 0) {
                auto meta_cfg = ink::NemoChonkConfig::load_from_dir(model_dir);
                const int num_blocks = static_cast<int>(meta_cfg.blocks.size());
                const std::string pre_quant = detect_nemochonk_quant_format_fast(model_dir);
                const uint64_t pre_digest = ink::compute_expert_pool_weight_digest(
                    model_dir, meta_cfg.moe.expert_latent_dim, meta_cfg.moe.num_experts, pre_quant);
                const uint64_t est_bpl = estimate_nemochonk_moe_bytes_per_layer(model_dir, meta_cfg, pre_quant);
                nmodel.auto_peer_cold_moe = (ds_cold_moe.cold_pct > 0);
                expert_pool_guard = connect_and_plan_expert_peers(
                    nmodel, num_blocks, est_bpl,
                    static_cast<uint32_t>(meta_cfg.moe.expert_latent_dim),
                    static_cast<uint32_t>(meta_cfg.moe.num_experts),
                    expert_peers, expert_peer_deadline_ms, pre_digest, pre_quant, tp_size,
                    cluster_disc_opts);
            }
            nmodel.load(model_dir, nc_max_seq, nc_chunk, nc_slots);
            if (tp_size > 1 && tp_rank > 0) {
                nmodel.run_tp_worker_loop();
                return 0;
            }

            const std::string pool_quant = nmodel.expert_pool_quant_format();
            const uint64_t pool_digest = ink::compute_expert_pool_weight_digest(
                model_dir, nmodel.cfg.moe.expert_latent_dim, nmodel.cfg.moe.num_experts, pool_quant);

            if (expert_bank_serve_port > 0) {
                int rc = run_expert_bank_server(
                    nmodel, "NemoChonk", static_cast<int>(nmodel.cfg.blocks.size()),
                    static_cast<uint32_t>(nmodel.cfg.moe.expert_latent_dim), static_cast<uint32_t>(nmodel.cfg.moe.num_experts),
                    bind_host, expert_bank_serve_port, expert_bank_layers_spec,
                    pool_digest, pool_quant, api_key, cluster_disc_opts);
                nmodel.shutdown_tp_workers();
                return rc;
            }

            if (bench_mode) {
                std::string prompt = "<s>[INST]What is the capital of France?[/INST]";
                auto pids = tok.encode(prompt, true);
                nmodel.reset_cache(0);
                auto t0 = std::chrono::steady_clock::now();
                int32_t next_tok = nmodel.forward_and_greedy(pids.data(), (int)pids.size(), 0, 0);
                if (nmodel.df2.loaded) {
                    nmodel.commit_dspark_context((int)pids.size(), 0, 0);
                }
                auto t1 = std::chrono::steady_clock::now();
                double prefill_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                std::vector<int32_t> gen;
                gen.push_back(next_tok);
                int pos = (int)pids.size();
                auto d0 = std::chrono::steady_clock::now();
                int total_spec_steps = 0;
                int total_spec_accepted = 0;
                if ((nmodel.df2.loaded || nmodel.mtp.loaded || nmodel.spec_ngram) && nmodel.draft_k > 0) {
                    int k = std::min(nmodel.draft_k, ink::NemoChonkModel::kMaxVerifyT - 1);
                    int32_t step_out[ink::NemoChonkModel::kMaxVerifyT];
                    while ((int)gen.size() < bench_tokens && pos < nmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        int rem_ctx = nmodel.max_seq_len - pos;
                        int rem_out = bench_tokens - (int)gen.size();
                        int k_step = std::min(k, std::min(rem_ctx - 1, rem_out - 1));
                        int produced = 0;
                        if (k_step > 0) {
                            produced = nmodel.forward_spec_step_greedy(next_tok, pos, k_step, step_out, 0);
                            ++total_spec_steps;
                            total_spec_accepted += (produced - 1);
                        } else {
                            step_out[0] = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            produced = 1;
                        }
                        for (int i = 0; i < produced && (int)gen.size() < bench_tokens; ++i) {
                            next_tok = step_out[i];
                            gen.push_back(next_tok);
                            ++pos;
                            if (tok.is_stop_token(next_tok)) break;
                        }
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = nmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                        gen.push_back(next_tok);
                        ++pos;
                    }
                }
                auto d1 = std::chrono::steady_clock::now();
                double dec_s = std::chrono::duration<double>(d1 - d0).count();
                int dec_n = (int)gen.size() > 1 ? (int)gen.size() - 1 : 0;
                double mean_acc = total_spec_steps > 0 ? (double)total_spec_accepted / total_spec_steps : 0.0;
                fprintf(stderr, "[nemochonk bench] prefill=%zu tok in %.2f ms (%.1f tok/s), decode=%d tok in %.3f s (%.2f tok/s) [df2=%s mtp=%s ngram=%d mean_a=%.2f fast_fp8=%d lm_fp8=%d cold_hit=%.1f%%]\n",
                        pids.size(), prefill_ms, prefill_ms > 0 ? pids.size() * 1000.0 / prefill_ms : 0.0,
                        dec_n, dec_s, dec_s > 0 ? dec_n / dec_s : 0.0,
                        (nmodel.df2.loaded && nmodel.draft_k > 0) ? "on" : "off",
                        (nmodel.mtp.loaded && nmodel.draft_k > 0) ? "on" : "off",
                        nmodel.spec_ngram ? 1 : 0, mean_acc, nmodel.fast_fp8 ? 1 : 0,
                        nmodel.lm_head.is_mxfp8() ? 1 : 0,
                        ink::nemochonk_cold_moe_hit_rate(nmodel.cold_hits, nmodel.cold_misses) * 100.0);
                fprintf(stderr, "[nemochonk bench] output: %s\n", tok.decode(gen, false).c_str());
                if (!reap_profile_out.empty() && nmodel.supports_reap_profile()) {
                    std::string tsv = nmodel.dump_reap_profile_tsv(false);
                    if (ink::write_reap_tsv_file(reap_profile_out, tsv)) {
                        fprintf(stderr, "[warpgrid] wrote REAP profile to %s\n", reap_profile_out.c_str());
                    } else {
                        fprintf(stderr, "[warpgrid] warning: failed to write REAP profile to %s\n", reap_profile_out.c_str());
                    }
                }
                nmodel.shutdown_tp_workers();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 0.0f;
            if (!default_top_p_explicit) default_top_p = 1.0f;

            {
                ink::OpenAIServer<ink::NemoChonkModel> server(
                    nmodel, tok, served_name, port, otlp_endpoint, api_key,
                    default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                    default_min_p, default_dry_multiplier, default_dry_base,
                    default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                    dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                    default_top_k, default_reserve_answer_tokens);
                server.set_bind_host(bind_host);
                server.set_model_display_name(ink::resolve_dashboard_model_name(
                    served_name, served_name_explicit, model_dir));
                server.set_prefill_scout(scout_cfg);
                server.set_expert_pool_client(expert_pool_guard.client.get());
                ink::SignalShutdownGuard sig_guard(server);
                server.run();
            }
            if (!reap_profile_out.empty() && nmodel.supports_reap_profile()) {
                std::string tsv = nmodel.dump_reap_profile_tsv(false);
                if (ink::write_reap_tsv_file(reap_profile_out, tsv)) {
                    fprintf(stderr, "[warpgrid] wrote REAP profile to %s\n", reap_profile_out.c_str());
                } else {
                    fprintf(stderr, "[warpgrid] warning: failed to write REAP profile to %s\n", reap_profile_out.c_str());
                }
            }
            nmodel.shutdown_tp_workers();
            return 0;
        }
#endif
#if !defined(WARPGRID_METAL)
        if (ink::MuseGlimmerConfig::is_muse_glimmer_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Muse-Glimmer-1.5";
            ink::Tokenizer tok;
            tok.load(model_dir + "/tokenizer.json");
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::MuseGlimmer);

            ink::MuseGlimmerModel mgmodel;
            mgmodel.tp_size = tp_size;
            mgmodel.tp_rank = tp_rank;
            mgmodel.tp_master = tp_master;
#if defined(WARPGRID_ROCM)
            mgmodel.use_hip_graph = !no_graph;
#else
            mgmodel.use_cuda_graph = !no_graph;
#endif
            mgmodel.dflash2_dir = dflash2_dir;
            mgmodel.spec_ngram = spec_ngram;
            mgmodel.draft_k = (draft_k > 0) ? draft_k : (!dflash2_dir.empty() ? 3 : (spec_ngram ? 5 : 0));
            if (pp_cfg.enabled()) {
                if (!pp_listen_host_explicit) pp_cfg.listen_host = bind_host;
                pp_cfg.tp_size = static_cast<uint32_t>(std::max(1, tp_size));
                mgmodel.pp_cfg = pp_cfg;
            }
            int mg_chunk = max_chunk_explicit ? max_chunk : 2048;
            mgmodel.load(model_dir, max_seq, mg_chunk, max_slots);
            if (tp_size > 1 && tp_rank > 0) {
                mgmodel.run_tp_worker_loop();
                return 0;
            }
            if (pp_cfg.role == ink::PpRole::Worker || pp_cfg.role == ink::PpRole::Tail) {
                ink::ClusterNodeAnnouncer pp_announcer;
                const uint64_t pp_digest = ink::compute_expert_pool_weight_digest(
                    model_dir, mgmodel.cfg.hidden_size, 0, "dense");
                start_cluster_node_announcer(
                    pp_announcer, cluster_disc_opts,
                    pp_cfg.role == ink::PpRole::Tail ? "pp_tail" : "pp_worker",
                    pp_cfg.listen_host, static_cast<uint16_t>(pp_cfg.listen_port),
                    current_build_expert_pool_backend_id(), pp_digest, "dense");
                mgmodel.run_pp_worker_loop();
                pp_announcer.stop();
                mgmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                const int vocab = std::max(2, mgmodel.cfg.vocab_size);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
                mgmodel.reset_cache(0);
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                auto t0 = std::chrono::steady_clock::now();
                mgmodel.forward_and_greedy(ptoks.data(), bench_prefill, 0, 0);
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double s = std::chrono::duration<double>(t1 - t0).count();
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n",
                       bench_prefill, mgmodel.max_batch_tokens, s, bench_prefill / s,
                       mgmodel.kv_bytes_allocated() / 1e6);
                mgmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req.type = json::Value::Object;
                json::Value msgs;
                msgs.type = json::Value::Array;
                json::Value um;
                um.type = json::Value::Object;
                json::Value role_v;
                role_v.type = json::Value::String;
                role_v.str = "user";
                json::Value content_v;
                content_v.type = json::Value::String;
                content_v.str = bench_prompt.empty() ? "What is the capital of France?" : bench_prompt;
                um.obj["role"] = std::move(role_v);
                um.obj["content"] = std::move(content_v);
                msgs.arr.push_back(std::move(um));
                req.obj["messages"] = std::move(msgs);
                json::Value eff_v;
                eff_v.type = json::Value::String;
                eff_v.str = "low";
                req.obj["reasoning_effort"] = std::move(eff_v);
                auto prompt_ids = tok.encode_chat(req);
                mgmodel.reset_cache(0);
                auto tp0 = std::chrono::steady_clock::now();
                int32_t next_tok = 0;
                for (int p = 0; p < (int)prompt_ids.size();) {
                    const int n = std::min(mgmodel.max_batch_tokens, (int)prompt_ids.size() - p);
                    next_tok = mgmodel.forward_and_greedy(prompt_ids.data() + p, n, p, 0);
                    mgmodel.commit_dspark_context(n, p, 0);
                    p += n;
                }
                auto tp1 = std::chrono::steady_clock::now();
                int pos = (int)prompt_ids.size();
                std::vector<int32_t> gen_ids;
                gen_ids.push_back(next_tok);
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                int gen_steps = 0;
                int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
                if (mgmodel.draft_k > 0 && (!mgmodel.dflash2_dir.empty() || mgmodel.spec_ngram)) {
                    int32_t drafts[16], verify_in[16], verify_out[16];
                    while ((int)gen_ids.size() < bench_tokens && pos < mgmodel.max_seq_len) {
                        if (tok.is_stop_token(next_tok)) break;
                        const int cur_k = std::min({mgmodel.draft_k, bench_tokens - (int)gen_ids.size(), mgmodel.max_seq_len - pos - 1, 15});
                        if (cur_k <= 0) {
                            next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            mgmodel.commit_dspark_context(1, pos, 0);
                            ++pos;
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            break;
                        }
                        const int n_draft = mgmodel.try_draft_tokens(next_tok, pos, cur_k, drafts, 0);
                        if (n_draft <= 0) {
                            next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            mgmodel.commit_dspark_context(1, pos, 0);
                            ++pos;
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            continue;
                        }
                        verify_in[0] = next_tok;
                        for (int j = 0; j < n_draft; ++j) verify_in[j + 1] = drafts[j];
                        mgmodel.forward_verify_greedy(verify_in, n_draft + 1, pos, verify_out, 0);
                        int acc = 0;
                        for (int j = 0; j < n_draft; ++j) {
                            if (verify_out[j] == drafts[j]) ++acc;
                            else break;
                        }
                        const int emitted = acc + 1;
                        mgmodel.commit_dspark_context(emitted, pos, 0);
                        mgmodel.rollback_conv_states(emitted, 0);
                        spec_steps += 1;
                        spec_drafted += n_draft;
                        spec_accepted += acc;
                        bool hit_eos = false;
                        for (int j = 0; j < acc; ++j) {
                            gen_ids.push_back(drafts[j]);
                            ++gen_steps;
                            if (tok.is_stop_token(drafts[j])) { hit_eos = true; break; }
                        }
                        if (!hit_eos && (int)gen_ids.size() < bench_tokens) {
                            next_tok = verify_out[acc];
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            if (tok.is_stop_token(next_tok)) hit_eos = true;
                        }
                        pos += emitted;
                        if (hit_eos) break;
                    }
                } else {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        gen_ids.push_back(next_tok);
                        ++gen_steps;
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double ps = std::chrono::duration<double>(tp1 - tp0).count();
                double ds = std::chrono::duration<double>(td1 - td0).count();
                std::string text;
                for (int32_t id : gen_ids) {
                    if (!tok.is_stop_token(id)) text += tok.decode_token(id, false);
                }
                printf("Prompt (%zu tok): %.1f ms (%.1f tok/s)\n", prompt_ids.size(), ps * 1e3, prompt_ids.size() / std::max(ps, 1e-9));
                if (spec_steps > 0) {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s, spec_steps=%d, mean_a=%.2f, accept=%.1f%%)\n",
                           gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9),
                           spec_steps, (double)(spec_accepted + spec_steps) / (double)spec_steps,
                           spec_drafted > 0 ? 100.0 * (double)spec_accepted / (double)spec_drafted : 0.0);
                } else {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s)\n", gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9));
                }
                printf("Output: %s\n", text.c_str());
                mgmodel.shutdown_tp_workers();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.95f;
            if (!default_top_k_explicit) default_top_k = 64;

            ink::OpenAIServer<ink::MuseGlimmerModel> server(
                mgmodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_model_display_name(ink::resolve_dashboard_model_name(
                served_name, served_name_explicit, model_dir));
            server.set_prefill_scout(scout_cfg);
            if (mgmodel.pp_comm) {
                server.set_pipeline_parallel_comm(mgmodel.pp_comm.get());
            }
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            mgmodel.shutdown_tp_workers();
            return 0;
        }
#endif
        if (ink::MuseGlimmerConfig::is_muse_glimmer_model_dir(model_dir)) {
            if (served_name == "Inkling-2-Mini") served_name = "Muse-Glimmer-1.5";
            ink::Tokenizer tok;
            tok.load(model_dir + "/tokenizer.json");
            tok.set_chat_template(ink::Tokenizer::ChatTemplate::MuseGlimmer);

            ink::MuseGlimmerModel mgmodel;
            mgmodel.tp_size = tp_size;
            mgmodel.tp_rank = tp_rank;
            mgmodel.tp_master = tp_master;
#if defined(WARPGRID_ROCM)
            mgmodel.use_hip_graph = !no_graph;
#elif !defined(WARPGRID_METAL)
            mgmodel.use_cuda_graph = !no_graph;
#endif
            mgmodel.dflash2_dir = dflash2_dir;
            mgmodel.spec_ngram = spec_ngram;
            const int max_mg_server_k = !dflash2_dir.empty() ? (ink::kMaxDraftTokens - 1) : 7;
            const int default_mg_k = !dflash2_dir.empty() ? (bench_mode ? 15 : max_mg_server_k) : (spec_ngram ? 5 : 0);
            mgmodel.draft_k = (draft_k > 0) ? draft_k : default_mg_k;
            if (!bench_mode && bench_prefill == 0 && mgmodel.draft_k > max_mg_server_k) {
                mgmodel.draft_k = max_mg_server_k;
            }
            if (pp_cfg.enabled()) {
                if (!pp_listen_host_explicit) pp_cfg.listen_host = bind_host;
                pp_cfg.tp_size = static_cast<uint32_t>(std::max(1, tp_size));
                mgmodel.pp_cfg = pp_cfg;
            }
#if defined(WARPGRID_METAL)
            int mg_chunk = max_chunk_explicit ? max_chunk : 2048;
#else
            int mg_chunk = max_chunk_explicit ? max_chunk : 1024;
#endif
            mgmodel.load(model_dir, max_seq, mg_chunk, max_slots);
            if (tp_size > 1 && tp_rank > 0) {
                mgmodel.run_tp_worker_loop();
                return 0;
            }
            if (pp_cfg.role == ink::PpRole::Worker || pp_cfg.role == ink::PpRole::Tail) {
                ink::ClusterNodeAnnouncer pp_announcer;
                const uint64_t pp_digest = ink::compute_expert_pool_weight_digest(
                    model_dir, mgmodel.cfg.hidden_size, 0, "dense");
                start_cluster_node_announcer(
                    pp_announcer, cluster_disc_opts,
                    pp_cfg.role == ink::PpRole::Tail ? "pp_tail" : "pp_worker",
                    pp_cfg.listen_host, static_cast<uint16_t>(pp_cfg.listen_port),
                    current_build_expert_pool_backend_id(), pp_digest, "dense");
                mgmodel.run_pp_worker_loop();
                pp_announcer.stop();
                mgmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_prefill > 0) {
                std::vector<int32_t> ptoks(bench_prefill);
                const int vocab = std::max(2, mgmodel.cfg.vocab_size);
                for (int i = 0; i < bench_prefill; ++i) ptoks[i] = (1000 + i % 5000) % vocab;
                mgmodel.reset_cache(0);
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                auto t0 = std::chrono::steady_clock::now();
                mgmodel.forward_and_greedy(ptoks.data(), bench_prefill, 0, 0);
                auto t1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double s = std::chrono::duration<double>(t1 - t0).count();
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s, KV %.1f MB\n",
                       bench_prefill, mgmodel.max_batch_tokens, s, bench_prefill / s,
                       mgmodel.kv_bytes_allocated() / 1e6);
                mgmodel.shutdown_tp_workers();
                return 0;
            }

            if (bench_mode) {
                json::Value req;
                req.type = json::Value::Object;
                json::Value msgs;
                msgs.type = json::Value::Array;
                json::Value um;
                um.type = json::Value::Object;
                json::Value role_v;
                role_v.type = json::Value::String;
                role_v.str = "user";
                json::Value content_v;
                content_v.type = json::Value::String;
                content_v.str = bench_prompt.empty() ? "What is the capital of France?" : bench_prompt;
                um.obj["role"] = std::move(role_v);
                um.obj["content"] = std::move(content_v);
                msgs.arr.push_back(std::move(um));
                req.obj["messages"] = std::move(msgs);
                json::Value eff_v;
                eff_v.type = json::Value::String;
                eff_v.str = "low";
                req.obj["reasoning_effort"] = std::move(eff_v);
                auto prompt_ids = tok.encode_chat(req);
                mgmodel.reset_cache(0);
                auto tp0 = std::chrono::steady_clock::now();
                int32_t next_tok = mgmodel.forward_and_greedy(prompt_ids.data(), (int)prompt_ids.size(), 0, 0);
                auto tp1 = std::chrono::steady_clock::now();
                int pos = (int)prompt_ids.size();
                std::vector<int32_t> gen_ids;
                gen_ids.push_back(next_tok);
                auto td0 = std::chrono::steady_clock::now();
                if (profile_mode) {
                    mgmodel.reset_profile();
                    mgmodel.profile_stages = true;
                }
                int gen_steps = 0;
                int spec_rounds = 0;
                int spec_accepted = 0;
#if defined(WARPGRID_METAL) || defined(WARPGRID_ROCM)
                if (mgmodel.max_dspark_slots() > 0 && mgmodel.draft_k > 0) {
                    mgmodel.commit_dspark_context((int)prompt_ids.size(), 0, 0, 0);
                    const int k = mgmodel.effective_batch_draft_k(1, mgmodel.draft_k);
                    std::vector<int32_t> drafts((size_t)k);
                    std::vector<int32_t> vin((size_t)(k + 1));
                    std::vector<int32_t> vout((size_t)(k + 1));
                    while (gen_steps + 1 < bench_tokens) {
                        if (tok.is_stop_token(next_tok)) break;
                        int nd = mgmodel.try_draft_tokens(next_tok, pos, k, drafts.data(), 0);
                        if (nd <= 0) {
                            next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos, 0);
                            mgmodel.commit_dspark_context(1, pos, 0, 0);
                            pos += 1;
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                            continue;
                        }
                        vin[0] = next_tok;
                        for (int i = 0; i < nd; ++i) vin[(size_t)(i + 1)] = drafts[(size_t)i];
                        mgmodel.forward_verify_greedy(vin.data(), nd + 1, pos, vout.data(), 0);
                        int acc = 0;
                        while (acc < nd && vout[(size_t)acc] == drafts[(size_t)acc]) ++acc;
                        int emitted = acc + 1;
                        mgmodel.rollback_conv_states(emitted, 0);
                        mgmodel.commit_dspark_context(emitted, pos, 0, 0);
                        ++spec_rounds;
                        spec_accepted += acc;
                        for (int i = 0; i < acc && gen_steps + 1 < bench_tokens; ++i) {
                            int32_t dt = drafts[(size_t)i];
                            gen_ids.push_back(dt);
                            ++gen_steps;
                            if (tok.is_stop_token(dt)) { next_tok = dt; break; }
                        }
                        if (tok.is_stop_token(next_tok)) { pos += emitted; break; }
                        next_tok = vout[(size_t)acc];
                        if (gen_steps + 1 < bench_tokens) {
                            gen_ids.push_back(next_tok);
                            ++gen_steps;
                        }
                        pos += emitted;
                    }
                } else
#endif
                {
                    for (int step = 1; step < bench_tokens; ++step) {
                        if (tok.is_stop_token(next_tok)) break;
                        next_tok = mgmodel.forward_and_greedy(&next_tok, 1, pos++, 0);
                        gen_ids.push_back(next_tok);
                        ++gen_steps;
                    }
                }
                auto td1 = std::chrono::steady_clock::now();
                if (profile_mode) mgmodel.print_profile();
                double ps = std::chrono::duration<double>(tp1 - tp0).count();
                double ds = std::chrono::duration<double>(td1 - td0).count();
                std::string text;
                for (int32_t id : gen_ids) {
                    if (!tok.is_stop_token(id)) text += tok.decode_token(id, false);
                }
                printf("Prompt (%zu tok): %.1f ms (%.1f tok/s)\n", prompt_ids.size(), ps * 1e3, prompt_ids.size() / std::max(ps, 1e-9));
                if (spec_rounds > 0) {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s, spec rounds=%d, mean_accepted=%.2f)\n",
                           gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9),
                           spec_rounds, (double)spec_accepted / (double)spec_rounds);
                } else {
                    printf("Decode (%d tok): %.1f ms (%.1f tok/s)\n", gen_steps, ds * 1e3, gen_steps / std::max(ds, 1e-9));
                }
                printf("Output: %s\n", text.c_str());
                mgmodel.shutdown_tp_workers();
                return 0;
            }

            if (!default_temp_explicit) default_temp = 1.0f;
            if (!default_top_p_explicit) default_top_p = 0.95f;
            if (!default_top_k_explicit) default_top_k = 64;

            ink::OpenAIServer<ink::MuseGlimmerModel> server(
                mgmodel, tok, served_name, port, otlp_endpoint, api_key,
                default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                default_min_p, default_dry_multiplier, default_dry_base,
                default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_model_display_name(ink::resolve_dashboard_model_name(
                served_name, served_name_explicit, model_dir));
            server.set_prefill_scout(scout_cfg);
            if (mgmodel.pp_comm) {
                server.set_pipeline_parallel_comm(mgmodel.pp_comm.get());
            }
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
            mgmodel.shutdown_tp_workers();
            return 0;
        }
#endif // !WARPGRID_NO_CUDA
        {
            const ink::ModelFamilyInfo fam = ink::detect_model_family(model_dir);
            if (ink::routes_to_generic(fam)) {
                if (tp_size > 1) throw std::runtime_error("--tp-size > 1 is not supported by the generic CPU engine");
                GenericRunOptions o;
                o.model_path = model_dir;
                o.served_name = served_name;
                o.served_name_explicit = served_name_explicit;
                o.bind_host = bind_host;
                o.port = port;
                o.max_seq = max_seq;
                o.max_chunk = max_chunk;
                o.max_slots = max_slots;
                o.cpu_threads = cpu_threads;
                o.decode_threads = decode_threads;
                o.cpu_pin = cpu_pin;
                o.prewarm_mmap = prewarm_mmap;
                o.kv_int4 = kv_int4;
                o.kv_q8 = kv_q8;
                o.bench_mode = bench_mode;
                o.profile_mode = profile_mode;
                o.bench_tokens = bench_tokens;
                o.bench_prefill = bench_prefill;
                o.bench_prompt = bench_prompt;
                o.otlp_endpoint = otlp_endpoint;
                o.api_key = api_key;
                o.default_temp = default_temp;
                o.default_top_p = default_top_p;
                o.default_top_k = default_top_k;
                o.default_min_p = default_min_p;
                o.default_dry_multiplier = default_dry_multiplier;
                o.default_dry_base = default_dry_base;
                o.default_dry_allowed_length = default_dry_allowed_length;
                o.default_dry_penalty_last_n = default_dry_penalty_last_n;
                o.default_thinking_budget = default_thinking_budget;
                o.default_reserve_answer_tokens = default_reserve_answer_tokens;
                o.verbose = verbose;
                o.loop_stop = loop_stop;
                o.loop_action = loop_action;
                o.loop_nudge = loop_nudge;
                o.loop_tool_threshold = loop_tool_threshold;
                o.dashboard = dashboard;
                o.dashboard_cors_origin = dashboard_cors_origin;
                o.use_vulkan = use_vulkan;
                o.vulkan_device = vulkan_device;
                o.vulkan_devices = vulkan_devices;
                o.vk_prefill_min_t = vk_prefill_min_t;
                o.tp_force = tp_force;
                o.vulkan_kv_fp16 = vulkan_kv_fp16;
                o.prewarm = prewarm;
                o.vulkan_budget_gb = vram_budget_gb;
                o.ram_budget_gb = ram_budget_gb;
                o.kv_budget_gb = kv_budget_gb;
                o.ssd_cache_dir = ssd_cache_dir;
                o.ssd_cache_gb = ssd_cache_gb;
                o.draft_model_path = draft_model_path;
                o.spec_ngram = spec_ngram;
                o.draft_k = draft_k;
                o.plugin_path = plugin_path;
                o.plugin_config = plugin_config;
                o.cold_moe_pct = ds_cold_moe.cold_pct;
                o.cold_moe_cache_mb = ds_cold_moe.cache_mb >= 0 ? ds_cold_moe.cache_mb : 64;
                o.hot_experts_path = ds_cold_moe.hot_experts_path;
                o.export_expert_profile_path = ds_cold_moe.export_profile_path;
                o.pp_cfg = pp_cfg;
                o.pp_listen_host_explicit = pp_listen_host_explicit;
                o.cluster_disc_opts = cluster_disc_opts;
                return run_generic_model(std::move(o), fam);
            }
#if defined(WARPGRID_NO_CUDA)
            (void)served_name; (void)port; (void)max_chunk_explicit; (void)max_slots_explicit; (void)no_gemv;
            (void)no_graph; (void)no_prefix_cache; (void)head_nvfp4; (void)draft_nvfp4; (void)dense_nvfp4; (void)moe_nvfp4;
            (void)local_kv_fp8; (void)low_mem; (void)disable_vision; (void)hybrid_moe; (void)no_hybrid_moe;
            (void)vram_budget_gb; (void)ram_budget_gb; (void)hicache_ram_gb; (void)cpu_moe_max_m; (void)ssd_cache_dir; (void)ssd_cache_gb;
            (void)kv_budget_gb; (void)draft_vocab_file; (void)dflash2_dir; (void)dump_imatrix_path; (void)calib_file;
            (void)moe_group_thresh; (void)tp_rank; (void)tp_master; (void)draft_k; (void)tp_force; (void)vulkan_kv_fp16; (void)prewarm;
            (void)decode_threads; (void)prewarm_mmap; (void)plugin_path; (void)plugin_config;
            throw std::runtime_error(
                "'" + model_dir + "' is not a GGUF / generic-engine checkpoint (detected family: " +
                ink::model_family_name(fam.family) + (fam.note.empty() ? "" : ", " + fam.note) +
                "). This is the zero-NVIDIA build (make NO_CUDA=1), which only runs GGUF models on the CPU "
                "(Qwen2/2.5/3, DeepSeek-R1-Distill, Llama, SmolLM3, ...). Inkling-2 and Qwen4 safetensors "
                "checkpoints need the CUDA build (make), Metal (macOS) or ROCm (make ROCM=1); or pass a .gguf file.");
#endif
        }
#if !defined(WARPGRID_NO_CUDA)
        ink::Tokenizer tok;
        tok.load(model_dir + "/tokenizer.json");

        ink::Inkling2Model model;
        model.use_bf16_gemv = !no_gemv;
        model.use_cuda_graph = !no_graph;
        model.head_nvfp4 = head_nvfp4;
        model.draft_nvfp4 = draft_nvfp4;
        model.dense_nvfp4 = dense_nvfp4;
        model.moe_nvfp4 = moe_nvfp4;
        model.local_kv_fp8 = local_kv_fp8;
        model.kv_int4 = kv_int4;
#if defined(WARPGRID_ROCM)
        if (kv_int4) {
            fprintf(stderr, "[warpgrid] Note: --kv-int4 is not yet supported on ROCm; falling back to FP8 KV\n");
            model.kv_int4 = false;
        }
#endif
#if !defined(WARPGRID_ROCM)
        model.low_mem = low_mem;
        model.disable_vision = disable_vision;
        model.hybrid_moe = hybrid_moe;
        model.no_hybrid_moe = no_hybrid_moe;
        model.max_slots_explicit = max_slots_explicit;
        model.max_chunk_explicit = max_chunk_explicit;
        model.vram_budget_gb = vram_budget_gb;
        model.ssd_cache_dir = ssd_cache_dir;
        model.ssd_cache_gb = ssd_cache_gb;
#if !defined(WARPGRID_METAL)
        model.ram_budget_gb = ram_budget_gb;
        model.cpu_threads = cpu_threads;
        model.cpu_moe_max_m = cpu_moe_max_m;
#else
        (void)ram_budget_gb; (void)cpu_threads; (void)cpu_moe_max_m;
#endif
#else
        (void)low_mem; (void)disable_vision; (void)hybrid_moe; (void)no_hybrid_moe;
        (void)max_slots_explicit; (void)max_chunk_explicit;
        (void)vram_budget_gb; (void)ram_budget_gb; (void)cpu_threads; (void)cpu_moe_max_m;
        (void)ssd_cache_dir; (void)ssd_cache_gb;
#endif
        model.kv_budget_gb = kv_budget_gb;
        model.hicache_ram_gb = hicache_ram_gb;
        model.draft_k = (draft_k == 0 && !dflash2_dir.empty()) ? 7 : draft_k;
        model.draft_vocab_file = draft_vocab_file;
        model.dflash2_dir = dflash2_dir;
        model.moe_group_thresh = moe_group_thresh;
        model.tp_size = tp_size;
        model.tp_rank = tp_rank;
        model.tp_master = tp_master;
#if defined(WARPGRID_METAL) || defined(WARPGRID_ROCM)
        if (tp_size > 1) {
            throw std::runtime_error("--tp-size > 1 is only supported on the CUDA backend");
        }
#endif
#if defined(WARPGRID_METAL)
        model.prefill_topk = std::max(0, prefill_topk);
        model.prefill_exact_tail = std::max(0, prefill_exact_tail);
#endif
        model.load(model_dir, max_seq, max_chunk, max_slots);

        if (tp_size > 1 && tp_rank > 0) {
            model.run_tp_worker_loop();
            return 0;
        }

        if (!dump_imatrix_path.empty()) {
#ifdef WARPGRID_METAL
            std::string ctext = bench_prompt;
            if (!calib_file.empty()) {
                std::ifstream cf(calib_file);
                if (!cf) throw std::runtime_error("Cannot open calib file: " + calib_file);
                ctext.assign((std::istreambuf_iterator<char>(cf)), std::istreambuf_iterator<char>());
            }
            auto cids = tok.encode(ctext);
            int max_t = std::min((int)cids.size(), model.max_seq_len);
            fprintf(stderr, "[imatrix] Calibrating on %d tokens...\n", max_t);
            model.reset_cache();
            model.enable_imatrix_capture(true);
            int pos = 0;
            while (pos < max_t) {
                int n = std::min(model.max_batch_tokens, max_t - pos);
                model.forward_and_greedy(cids.data() + pos, n, pos);
                pos += n;
            }
            model.enable_imatrix_capture(false);
            model.save_imatrix(dump_imatrix_path);
            return 0;
#else
            throw std::runtime_error("--dump-imatrix is only supported on the Metal backend");
#endif
        }

        if (bench_prefill > 0) {
            std::vector<int32_t> ptoks(bench_prefill);
            for (int i = 0; i < bench_prefill; ++i) ptoks[i] = 1000 + (i % 5000);
            int orig_bench_prefill = bench_prefill;
            if (prefill_scout.enabled()) {
                auto sr = prefill_scout.prune(ptoks);
                if (sr.applied) {
                    ptoks = std::move(sr.pruned_tokens);
                }
            }
            int eff_prefill = (int)ptoks.size();
            model.reset_cache();
            if (profile_mode) { model.reset_profile(); model.profile_stages = true; }
            auto t0 = std::chrono::steady_clock::now();
            int step_chunk = effective_prefill_chunk(model);
            int pos = 0;
            while (pos < eff_prefill) {
                int n = std::min(step_chunk, eff_prefill - pos);
#if defined(WARPGRID_METAL)
                model.set_prefill_tail_remaining(eff_prefill - (pos + n));
                model.set_next_forward_is_prefill(true);
#endif
                model.forward_and_greedy(ptoks.data() + pos, n, pos);
                pos += n;
            }
            auto t1 = std::chrono::steady_clock::now();
            if (profile_mode) { model.print_profile(); model.profile_stages = false; }
            double s = std::chrono::duration<double>(t1 - t0).count();
            if (eff_prefill != orig_bench_prefill) {
                printf("Prefill %d -> %d tokens (scout=%.2fx, chunk=%d): %.3f s -> %.1f eff tok/s (%.1f raw tok/s)\n",
                       orig_bench_prefill, eff_prefill, (double)orig_bench_prefill / (double)eff_prefill,
                       step_chunk, s, orig_bench_prefill / s, eff_prefill / s);
            } else {
                printf("Prefill %d tokens (chunk=%d): %.3f s -> %.1f tok/s\n",
                       bench_prefill, step_chunk, s, bench_prefill / s);
            }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (model.tier_mgr.active()) {
                const auto& ts = model.tier_mgr.stats();
                double hp = ts.total_expert_calls ? (100.0 * (double)ts.vram_hits / (double)ts.total_expert_calls) : 0.0;
                printf("Hybrid : calls=%llu, vram_hits=%llu (%.1f%%), cpu=%llu, pcie=%llu, promo=%llu, ram_miss=%llu, decays=%llu, ghost=%llu, scan_rej=%llu, nvme_mb=%.1f (slots=%d, cpu_max_m=%d)\n",
                       (unsigned long long)ts.total_expert_calls, (unsigned long long)ts.vram_hits, hp,
                       (unsigned long long)ts.cpu_executions, (unsigned long long)ts.pcie_streams,
                       (unsigned long long)ts.vram_promotions, (unsigned long long)ts.ram_lru_misses,
                       (unsigned long long)ts.lfu_decays, (unsigned long long)ts.ghost_hits,
                       (unsigned long long)ts.scan_rejections,
                       (double)ts.nvme_bytes_read / (1024.0 * 1024.0),
                       model.tier_mgr.num_vram_slots(), model.tier_mgr.cpu_pcie_threshold());
            }
#endif
            model.shutdown_tp_workers();
            return 0;
        }

        if (bench_mode) {
            json::Value req;
            req["reasoning_effort"] = json::Value{json::Value::String, false, 0, "low"};
            req["messages"].type = json::Value::Array;
            json::Value m;
            m["role"] = json::Value{json::Value::String, false, 0, "user"};
            m["content"] = json::Value{json::Value::String, false, 0, bench_prompt};
            req["messages"].arr.push_back(std::move(m));

            auto ids = tok.encode_chat(req);
            fprintf(stderr, "[bench] Prompt tokens: %zu\n", ids.size());

            model.reset_cache();
            auto t0 = std::chrono::steady_clock::now();
            int step_chunk = effective_prefill_chunk(model);
            int32_t next_tok = 0;
            for (int p = 0; p < (int)ids.size(); ) {
                int n = std::min(step_chunk, (int)ids.size() - p);
#if defined(WARPGRID_METAL)
                model.set_next_forward_is_prefill(true);
#endif
                next_tok = model.forward_and_greedy(ids.data() + p, n, p);
                if (model.draft_k > 0) model.commit_dspark_context(n, p);
                p += n;
            }
            auto t1 = std::chrono::steady_clock::now();
            double prefill_s = std::chrono::duration<double>(t1 - t0).count();

            std::vector<int32_t> gen;
            gen.push_back(next_tok);
            int pos = (int)ids.size();

            int spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
            double total_draft_ms = 0.0, total_verify_ms = 0.0;
            auto td0 = std::chrono::steady_clock::now();
            if (profile_mode) { model.reset_profile(); model.profile_stages = true; }

            if (model.draft_k > 0) {
                int k = model.draft_k;
                int32_t drafts[8];
                int32_t verify_in[8];
                int32_t verify_out[8];
                while ((int)gen.size() < bench_tokens) {
                    if (next_tok == tok.eos_id) break;
                    int cur_k = std::min(k, bench_tokens - (int)gen.size());
                    if (cur_k <= 0) break;

                    auto s0 = std::chrono::steady_clock::now();
                    model.draft_tokens(next_tok, pos, cur_k, drafts, 0);
                    auto s1 = std::chrono::steady_clock::now();
                    verify_in[0] = next_tok;
                    for (int j = 0; j < cur_k; ++j) verify_in[j + 1] = drafts[j];

                    model.forward_verify_greedy(verify_in, cur_k + 1, pos, verify_out);
                    auto s2 = std::chrono::steady_clock::now();
                    total_draft_ms += std::chrono::duration<double, std::milli>(s1 - s0).count();
                    total_verify_ms += std::chrono::duration<double, std::milli>(s2 - s1).count();

                    int acc = 0;
                    for (int j = 0; j < cur_k; ++j) {
                        if (verify_out[j] == drafts[j]) {
                            ++acc;
                        } else {
                            break;
                        }
                    }
                    int emitted = acc + 1; // acc matching drafts + 1 bonus token verify_out[acc]
                    if (emitted < cur_k + 1) {
                        model.rollback_conv_states(emitted);
                    }
                    model.commit_dspark_context(emitted, pos);

                    spec_steps += 1;
                    spec_drafted += cur_k;
                    spec_accepted += acc;

                    bool hit_eos = false;
                    for (int j = 0; j < acc; ++j) {
                        gen.push_back(drafts[j]);
                        if (drafts[j] == tok.eos_id) { hit_eos = true; break; }
                    }
                    if (!hit_eos && (int)gen.size() < bench_tokens) {
                        next_tok = verify_out[acc];
                        gen.push_back(next_tok);
                        if (next_tok == tok.eos_id) hit_eos = true;
                    }
                    pos += emitted;
                    if (hit_eos) break;
                }
            } else {
                for (int step = 1; step < bench_tokens; ++step) {
                    if (next_tok == tok.eos_id) break;
                    next_tok = model.forward_and_greedy(&next_tok, 1, pos++);
                    gen.push_back(next_tok);
                }
            }
            auto td1 = std::chrono::steady_clock::now();
            if (profile_mode) { model.print_profile(); model.profile_stages = false; }
            double dec_s = std::chrono::duration<double>(td1 - td0).count();
            int dec_n = (int)gen.size() - 1;

            printf("=== OUTPUT (%zu tokens) ===\n%s\n", gen.size(), tok.decode(gen, false).c_str());
            printf("=== METRICS ===\n");
            printf("Prefill: %zu tokens in %.3f s (%.1f tok/s)\n", ids.size(), prefill_s, ids.size() / prefill_s);
            if (dec_n > 0) {
                printf("Decode : %d tokens in %.3f s (%.2f tok/s, %.2f ms/tok)\n",
                       dec_n, dec_s, dec_n / dec_s, (dec_s * 1000.0) / dec_n);
            }
            if (spec_steps > 0) {
                printf("DSpark : k=%d, steps=%d, accept=%d/%d (%.1f%%), mean_a=%.2f tok/step, step_ms=%.2f (draft=%.2f + verify=%.2f)\n",
                       model.draft_k, spec_steps, spec_accepted, spec_drafted,
                       100.0 * spec_accepted / std::max(1, spec_drafted),
                       (double)(spec_accepted + spec_steps) / spec_steps,
                       (dec_s * 1000.0) / spec_steps,
                       total_draft_ms / spec_steps, total_verify_ms / spec_steps);
            }
#if !defined(WARPGRID_METAL) && !defined(WARPGRID_ROCM)
            if (model.tier_mgr.active()) {
                const auto& ts = model.tier_mgr.stats();
                double hp = ts.total_expert_calls ? (100.0 * (double)ts.vram_hits / (double)ts.total_expert_calls) : 0.0;
                printf("Hybrid : calls=%llu, vram_hits=%llu (%.1f%%), cpu=%llu, pcie=%llu, promo=%llu, ram_miss=%llu, decays=%llu, ghost=%llu, scan_rej=%llu, nvme_mb=%.1f (slots=%d, cpu_max_m=%d)\n",
                       (unsigned long long)ts.total_expert_calls, (unsigned long long)ts.vram_hits, hp,
                       (unsigned long long)ts.cpu_executions, (unsigned long long)ts.pcie_streams,
                       (unsigned long long)ts.vram_promotions, (unsigned long long)ts.ram_lru_misses,
                       (unsigned long long)ts.lfu_decays, (unsigned long long)ts.ghost_hits,
                       (unsigned long long)ts.scan_rejections,
                       (double)ts.nvme_bytes_read / (1024.0 * 1024.0),
                       model.tier_mgr.num_vram_slots(), model.tier_mgr.cpu_pcie_threshold());
            }
#endif
            model.shutdown_tp_workers();
            return 0;
        }

        // Official Inkling-2-Mini reference sampling defaults (temp=1.0, top_p=1.0, top_k=0, min_p=0.0, DRY=0.0)
        // unless overridden on the CLI.
        if (!default_temp_explicit) default_temp = 1.0f;
        if (!default_top_p_explicit) default_top_p = 1.0f;

        {
            ink::OpenAIServer<ink::Inkling2Model> server(model, tok, served_name, port, otlp_endpoint, api_key,
                                     default_temp, default_top_p, verbose, loop_stop, default_thinking_budget,
                                     default_min_p, default_dry_multiplier, default_dry_base,
                                     default_dry_allowed_length, default_dry_penalty_last_n, dashboard,
                                     dashboard_cors_origin, loop_action, loop_nudge, loop_tool_threshold,
                                     default_top_k, default_reserve_answer_tokens);
            server.set_bind_host(bind_host);
            server.set_model_display_name(ink::resolve_dashboard_model_name(
                served_name, served_name_explicit, model_dir));
            server.set_prefill_scout(scout_cfg);
            ink::SignalShutdownGuard sig_guard(server);
            server.run();
        }
        model.shutdown_tp_workers();
#endif // !WARPGRID_NO_CUDA
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
    return 0;
}
