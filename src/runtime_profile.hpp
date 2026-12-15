#pragma once
#include <string>

namespace ink {

// Static runtime profile, filled ONCE at server startup (never touched on the decode/prefill path).
// Zero / empty values mean "not reported by this backend" and render as "—" on the dashboard.
struct RuntimeProfile {
    // KV compression & memory (ratio and bytes/token describe the context-scaling KV cache vs a BF16 baseline)
    std::string kv_format;
    double kv_compression_ratio = 0.0;
    double kv_bytes_per_token = 0.0;
    double kv_total_mib = 0.0;
    std::string weight_format;
    double model_load_s = 0.0;
    // Hardware & startup calibration
    std::string gpu_name;
    double vram_total_mib = 0.0;
    bool low_mem = false;
    bool hybrid_moe = false;
    bool unified_memory = false;
    int vram_expert_slots = 0;
    int total_experts = 0;
    double cal_h2d_ms = 0.0;
    double cal_cpu_m1_ms = 0.0;
    double cal_cpu_m4_ms = 0.0;
    int cpu_pcie_threshold = 0;
    bool parallel_cpu_split = false;
    int cpu_threads = 0;
    std::string cpu_isa;
    int prefix_snapshots = 0;
    bool ssd_cache_enabled = false;
    int ssd_cache_dirs = 0;
};

} // namespace ink
