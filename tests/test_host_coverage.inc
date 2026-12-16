// Host coverage tests: Qwen4 config loading, safetensors error paths, sharded sampling and
// OpenAIServer HTTP paths. Included by tests/test_host.cpp (uses its EXPECT_* macros and run_test).

namespace cov {

static std::string tmp_dir(const std::string& tag) {
    std::string d = (std::filesystem::temp_directory_path() / ("warpgrid_cov_" + std::to_string((int)getpid()) + "_" + tag)).string();
    std::error_code ec;
    std::filesystem::remove_all(d, ec);
    std::filesystem::create_directories(d);
    return d;
}

static void write_file(const std::string& path, const std::string& data) {
    std::ofstream f(path, std::ios::binary);
    f.write(data.data(), (std::streamsize)data.size());
}

template <typename Fn>
static bool throws_with(Fn&& fn, const std::string& needle) {
    try {
        fn();
    } catch (const std::exception& e) {
        return needle.empty() || std::string(e.what()).find(needle) != std::string::npos;
    }
    return false;
}

} // namespace cov

// ---------------------------------------------------------------- Qwen4Config ----

static void test_qwen4_config_load_defaults_and_overrides() {
    using ink::Qwen4Config;
    const std::string dir = cov::tmp_dir("q4cfg");

    // Missing file: load() throws, the model-dir probe says no.
    EXPECT_TRUE(cov::throws_with([&] { Qwen4Config::load(dir + "/nope.json"); }, "Cannot open Qwen4 config.json"));
    EXPECT_TRUE(!Qwen4Config::is_qwen4_model_dir(dir));

    // Empty object: every field keeps its default; layer schedule comes from the default interval (4).
    cov::write_file(dir + "/empty.json", "{}");
    Qwen4Config d = Qwen4Config::load(dir + "/empty.json");
    Qwen4Config ref;
    EXPECT_EQ(d.vocab_size, ref.vocab_size);
    EXPECT_EQ(d.unpadded_vocab_size, ref.vocab_size);
    EXPECT_EQ(d.hidden_size, ref.hidden_size);
    EXPECT_EQ(d.num_hidden_layers, 40);
    EXPECT_EQ((int)d.is_linear_layer.size(), 40);
    EXPECT_TRUE(d.is_linear(0) && d.is_linear(1) && d.is_linear(2) && !d.is_linear(3));
    EXPECT_EQ(d.num_linear_layers(), 30);
    EXPECT_EQ(d.num_full_layers(), 10);
    EXPECT_TRUE(!d.is_linear(-1) && !d.is_linear(40)); // out of range is never linear
    EXPECT_EQ(d.rotary_dim, 64);                         // 256 * 0.25
    EXPECT_TRUE(d.ple_layer_ids.empty());
    EXPECT_EQ(d.ple_index_for_layer(0), -1);
    EXPECT_EQ(d.eos_token_id, ref.eos_token_id);
    EXPECT_EQ(d.output_gate_type, std::string("sigmoid"));
    EXPECT_TRUE(d.norm_topk_prob && !d.tie_word_embeddings);

    // A full text_config (nested, as in the multimodal checkpoint) overrides every field.
    const std::string full = R"({
      "model_type": "qwen4_moe",
      "text_config": {
        "vocab_size": 1000, "hidden_size": 64, "num_hidden_layers": 6, "rms_norm_eps": 1e-5,
        "max_position_embeddings": 4096, "tie_word_embeddings": true, "bos_token_id": 7,
        "eos_token_id": [11, 12], "hc_count": 2, "hc_lowrank": 16,
        "layer_types": ["linear_attention", "full_attention", "linear_attention",
                        "linear_attention", "full_attention", "linear_attention", "full_attention"],
        "linear_conv_kernel_dim": 3, "linear_num_key_heads": 2, "linear_key_head_dim": 8,
        "linear_num_value_heads": 4, "linear_value_head_dim": 16, "output_gate_type": "swish",
        "num_attention_heads": 4, "num_key_value_heads": 1, "head_dim": 32,
        "rope_parameters": {"rope_theta": 50000.0, "partial_rotary_factor": 0.5},
        "indexer_budget": 128, "indexer_compress_ratio": 2, "indexer_head_dim": 16,
        "indexer_kv_heads": 2, "indexer_n_heads": 3,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
        "shared_expert_intermediate_size": 48, "norm_topk_prob": false,
        "ple_layer_ids": [2, 5], "ple_embed_dim": 24, "ple_conv_kernel_size": 2, "ngram_size": 2,
        "heads_per_ngram": 3, "ngram_vocab_size_base": 12345678901, "make_ngram_vocab_size_divisible_by": 64,
        "split_ngram_parts": 4, "seed": 99, "mtp_num_hidden_layers": 2
      }
    })";
    cov::write_file(dir + "/config.json", full);
    EXPECT_TRUE(Qwen4Config::is_qwen4_model_dir(dir));
    Qwen4Config c = Qwen4Config::load(dir + "/config.json");
    EXPECT_EQ(c.vocab_size, 1000);
    EXPECT_EQ(c.unpadded_vocab_size, 1000);
    EXPECT_EQ(c.hidden_size, 64);
    EXPECT_EQ(c.num_hidden_layers, 6);
    EXPECT_TRUE(std::fabs(c.rms_norm_eps - 1e-5f) < 1e-12f);
    EXPECT_EQ(c.max_position_embeddings, 4096);
    EXPECT_TRUE(c.tie_word_embeddings);
    EXPECT_EQ(c.bos_token_id, 7);
    EXPECT_EQ(c.eos_token_id, 11); // first element of an eos array
    EXPECT_EQ(c.hc_count, 2);
    EXPECT_EQ(c.hc_lowrank, 16);
    // layer_types is longer than num_hidden_layers: only the first 6 are used.
    EXPECT_EQ((int)c.is_linear_layer.size(), 6);
    EXPECT_TRUE(c.is_linear(0) && !c.is_linear(1) && c.is_linear(2) && c.is_linear(3) && !c.is_linear(4) && c.is_linear(5));
    EXPECT_EQ(c.num_linear_layers(), 4);
    EXPECT_EQ(c.num_full_layers(), 2);
    EXPECT_EQ(c.linear_conv_kernel_dim, 3);
    EXPECT_EQ(c.linear_num_key_heads, 2);
    EXPECT_EQ(c.linear_key_head_dim, 8);
    EXPECT_EQ(c.linear_num_value_heads, 4);
    EXPECT_EQ(c.linear_value_head_dim, 16);
    EXPECT_EQ(c.output_gate_type, std::string("swish"));
    EXPECT_EQ(c.num_attention_heads, 4);
    EXPECT_EQ(c.num_key_value_heads, 1);
    EXPECT_EQ(c.head_dim, 32);
    EXPECT_TRUE(std::fabs(c.rope_theta - 50000.0f) < 1e-3f);
    EXPECT_TRUE(std::fabs(c.partial_rotary_factor - 0.5f) < 1e-7f);
    EXPECT_EQ(c.rotary_dim, 16);
    EXPECT_EQ(c.indexer_budget, 128);
    EXPECT_EQ(c.indexer_compress_ratio, 2);
    EXPECT_EQ(c.indexer_head_dim, 16);
    EXPECT_EQ(c.indexer_kv_heads, 2);
    EXPECT_EQ(c.indexer_n_heads, 3);
    EXPECT_EQ(c.num_experts, 8);
    EXPECT_EQ(c.num_experts_per_tok, 2);
    EXPECT_EQ(c.moe_intermediate_size, 32);
    EXPECT_EQ(c.shared_expert_intermediate_size, 48);
    EXPECT_TRUE(!c.norm_topk_prob);
    EXPECT_EQ((int)c.ple_layer_ids.size(), 2);
    EXPECT_EQ(c.ple_index_for_layer(1), 0); // ple_layer_ids are 1-indexed
    EXPECT_EQ(c.ple_index_for_layer(4), 1);
    EXPECT_EQ(c.ple_index_for_layer(2), -1);
    EXPECT_EQ(c.ple_embed_dim, 24);
    EXPECT_EQ(c.ple_conv_kernel_size, 2);
    EXPECT_EQ(c.ngram_size, 2);
    EXPECT_EQ(c.heads_per_ngram, 3);
    EXPECT_EQ(c.ngram_vocab_size_base, (int64_t)12345678901LL); // 64-bit, not truncated to int
    EXPECT_EQ(c.make_ngram_vocab_size_divisible_by, 64);
    EXPECT_EQ(c.split_ngram_parts, 4);
    EXPECT_EQ(c.seed, 99);
    EXPECT_EQ(c.mtp_num_hidden_layers, 2);

    // Flat config: scalar eos, top-level rope_theta, full_attention_interval schedule.
    cov::write_file(dir + "/flat.json",
                    R"({"num_hidden_layers": 6, "eos_token_id": 5, "rope_theta": 1234.5,
                        "full_attention_interval": 3, "head_dim": 128, "partial_rotary_factor": 0.5})");
    Qwen4Config f = Qwen4Config::load(dir + "/flat.json");
    EXPECT_EQ(f.eos_token_id, 5);
    EXPECT_TRUE(std::fabs(f.rope_theta - 1234.5f) < 1e-3f);
    EXPECT_EQ(f.rotary_dim, 64);
    EXPECT_TRUE(f.is_linear(0) && f.is_linear(1) && !f.is_linear(2) && f.is_linear(3) && f.is_linear(4) && !f.is_linear(5));

    // Empty eos array keeps the default; a non-string output_gate_type is ignored.
    cov::write_file(dir + "/edge.json", R"({"eos_token_id": [], "output_gate_type": 3})");
    Qwen4Config e = Qwen4Config::load(dir + "/edge.json");
    EXPECT_EQ(e.eos_token_id, ref.eos_token_id);
    EXPECT_EQ(e.output_gate_type, std::string("sigmoid"));

    // Malformed JSON throws from load(); is_qwen4_model_dir swallows it and says no.
    cov::write_file(dir + "/bad.json", "{\"vocab_size\": ");
    EXPECT_TRUE(cov::throws_with([&] { Qwen4Config::load(dir + "/bad.json"); }, ""));
    const std::string bad_dir = cov::tmp_dir("q4bad");
    cov::write_file(bad_dir + "/config.json", "not json");
    EXPECT_TRUE(!Qwen4Config::is_qwen4_model_dir(bad_dir));

    // Model-dir detection by model_type variants and by architectures.
    const std::string arch_dir = cov::tmp_dir("q4arch");
    cov::write_file(arch_dir + "/config.json", R"({"architectures": [1, "Qwen4MoeForCausalLM"]})");
    EXPECT_TRUE(Qwen4Config::is_qwen4_model_dir(arch_dir));
    cov::write_file(arch_dir + "/config.json", R"({"model_type": "qwen4_moe_text"})");
    EXPECT_TRUE(Qwen4Config::is_qwen4_model_dir(arch_dir));
    cov::write_file(arch_dir + "/config.json", R"({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})");
    EXPECT_TRUE(!Qwen4Config::is_qwen4_model_dir(arch_dir));
    cov::write_file(arch_dir + "/config.json", R"({"model_type": 4})");
    EXPECT_TRUE(!Qwen4Config::is_qwen4_model_dir(arch_dir));

    // Prime helpers used for the n-gram hash vocab.
    EXPECT_TRUE(!Qwen4Config::is_prime(-3) && !Qwen4Config::is_prime(0) && !Qwen4Config::is_prime(1));
    EXPECT_TRUE(Qwen4Config::is_prime(2) && Qwen4Config::is_prime(3) && !Qwen4Config::is_prime(4));
    EXPECT_TRUE(!Qwen4Config::is_prime(9) && Qwen4Config::is_prime(97) && !Qwen4Config::is_prime(91));
    EXPECT_EQ(Qwen4Config::find_nth_prime_after(10, 0), (int64_t)10);
    EXPECT_EQ(Qwen4Config::find_nth_prime_after(10, 3), (int64_t)17);

    std::filesystem::remove_all(dir);
    std::filesystem::remove_all(bad_dir);
    std::filesystem::remove_all(arch_dir);
}

// ---------------------------------------------------------------- Safetensors ----

namespace cov {
static std::string st_blob(const std::string& hdr, size_t payload_bytes, uint8_t fill = 0) {
    std::string out;
    uint64_t hlen = (uint64_t)hdr.size();
    out.append(reinterpret_cast<const char*>(&hlen), 8);
    out += hdr;
    std::string payload(payload_bytes, '\0');
    for (size_t i = 0; i < payload_bytes; ++i) payload[i] = (char)(uint8_t)(fill + i);
    out += payload;
    return out;
}
} // namespace cov

static void test_safetensors_header_validation_errors() {
    const std::string dir = cov::tmp_dir("sthdr");
    auto expect_open_throws = [&](const std::string& name, const std::string& blob, const std::string& needle) {
        cov::write_file(dir + "/" + name, blob);
        SafetensorsFile st;
        bool ok = cov::throws_with([&] { st.open(dir + "/" + name); }, needle);
        if (!ok) fprintf(stderr, "  safetensors case '%s' did not throw '%s'\n", name.c_str(), needle.c_str());
        return ok && st.shard_count() == 0 && st.tensors().empty();
    };

    SafetensorsFile missing;
    EXPECT_TRUE(cov::throws_with([&] { missing.open(dir + "/does_not_exist.safetensors"); }, "Failed to open safetensors"));
    EXPECT_TRUE(expect_open_throws("short.st", "abc", "Invalid safetensors file"));
    {
        std::string zero(16, '\0'); // header length 0
        EXPECT_TRUE(expect_open_throws("zero_hlen.st", zero, "Invalid safetensors header length"));
    }
    {
        std::string big;
        uint64_t hlen = 1000; // larger than the file
        big.append(reinterpret_cast<const char*>(&hlen), 8);
        big += "{}";
        EXPECT_TRUE(expect_open_throws("big_hlen.st", big, "Invalid safetensors header length"));
    }
    EXPECT_TRUE(expect_open_throws("array.st", cov::st_blob("[1,2]", 0), "not a JSON object"));
    EXPECT_TRUE(expect_open_throws("entry_not_obj.st", cov::st_blob(R"({"t":5})", 0), "Malformed tensor entry"));
    EXPECT_TRUE(expect_open_throws("entry_missing.st", cov::st_blob(R"({"t":{"dtype":"F32","shape":[1]}})", 4),
                                   "Malformed tensor entry"));
    EXPECT_TRUE(expect_open_throws("bad_offsets_len.st",
                                   cov::st_blob(R"({"t":{"dtype":"F32","shape":[1],"data_offsets":[0]}})", 4),
                                   "Malformed shape/data_offsets"));
    EXPECT_TRUE(expect_open_throws("shape_not_arr.st",
                                   cov::st_blob(R"({"t":{"dtype":"F32","shape":1,"data_offsets":[0,4]}})", 4),
                                   "Malformed shape/data_offsets"));
    EXPECT_TRUE(expect_open_throws("neg_offsets.st",
                                   cov::st_blob(R"({"t":{"dtype":"F32","shape":[1],"data_offsets":[4,0]}})", 4),
                                   "Invalid data_offsets"));
    EXPECT_TRUE(expect_open_throws("past_eof.st",
                                   cov::st_blob(R"({"t":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}})", 8),
                                   "exceeds file size"));
    EXPECT_TRUE(expect_open_throws("neg_dim.st",
                                   cov::st_blob(R"({"t":{"dtype":"F32","shape":[-1],"data_offsets":[0,4]}})", 4),
                                   "Negative shape dimension"));
    EXPECT_TRUE(expect_open_throws(
        "overflow.st",
        cov::st_blob(R"({"t":{"dtype":"U8","shape":[4294967296,4294967296,4294967296],"data_offsets":[0,4]}})", 4),
        "Shape overflow"));
    EXPECT_TRUE(expect_open_throws("bad_dtype.st",
                                   cov::st_blob(R"({"t":{"dtype":"F4","shape":[1],"data_offsets":[0,4]}})", 4),
                                   "Unsupported safetensors dtype"));
    EXPECT_TRUE(expect_open_throws("size_mismatch.st",
                                   cov::st_blob(R"({"t":{"dtype":"F16","shape":[3],"data_offsets":[0,4]}})", 4),
                                   "byte size mismatch"));

    // Every dtype width, a zero-sized dimension, and __metadata__ skipping.
    const std::string ok_hdr =
        R"({"__metadata__":{"format":"pt"},)"
        R"("f64":{"dtype":"F64","shape":[1],"data_offsets":[0,8]},)"
        R"("i32":{"dtype":"I32","shape":[2],"data_offsets":[8,16]},)"
        R"("bf16":{"dtype":"BF16","shape":[2],"data_offsets":[16,20]},)"
        R"("u8":{"dtype":"U8","shape":[2,2],"data_offsets":[20,24]},)"
        R"("f8":{"dtype":"F8_E4M3","shape":[4],"data_offsets":[24,28]},)"
        R"("empty":{"dtype":"F32","shape":[0,7],"data_offsets":[28,28]}})";
    cov::write_file(dir + "/ok.st", cov::st_blob(ok_hdr, 28, 1));
    {
    SafetensorsFile st;
    st.open(dir + "/ok.st");
    EXPECT_EQ(st.shard_count(), (size_t)1);
    EXPECT_EQ(st.tensors().size(), (size_t)6);
    EXPECT_EQ(st.all_meta().size(), (size_t)6);
    EXPECT_TRUE(!st.has("__metadata__"));
    EXPECT_EQ(st.get("empty").nbytes, (size_t)0);
    EXPECT_EQ(st.get("empty").shape.size(), (size_t)2);
    EXPECT_EQ(st.total_file_bytes(), (size_t)(8 + ok_hdr.size() + 28));

    // Slice reads through every entry point: mmap pointer, read_slice, pread_slice, nocache, resolved.
    const uint8_t* p = st.tensor_ptr("u8");
    EXPECT_TRUE(p != nullptr);
    EXPECT_EQ((int)p[0], 21); // payload byte i holds fill + i = 1 + 20
    uint8_t buf[4] = {0, 0, 0, 0};
    st.read_slice("u8", 1, buf, 2);
    EXPECT_TRUE(buf[0] == 22 && buf[1] == 23);
    std::memset(buf, 0, sizeof(buf));
    st.pread_slice("u8", 2, buf, 2);
    EXPECT_TRUE(buf[0] == 23 && buf[1] == 24);
    std::memset(buf, 0, sizeof(buf));
    st.pread_nocache_slice("i32", 4, buf, 4);
    EXPECT_TRUE(buf[0] == 13 && buf[3] == 16);
    auto rs = st.resolve("f8");
    EXPECT_EQ(rs.nbytes, (size_t)4);
    EXPECT_TRUE(rs.fd >= 0 && rs.fd_nocache >= 0);
    std::memset(buf, 0, sizeof(buf));
    SafetensorsFile::pread_resolved(rs, 1, buf, 3);
    EXPECT_TRUE(buf[0] == 26 && buf[2] == 28);
    std::memset(buf, 0, sizeof(buf));
    SafetensorsFile::pread_resolved(rs, 0, buf, 2, /*nocache=*/true);
    EXPECT_TRUE(buf[0] == 25 && buf[1] == 26);
    // Zero-length reads are no-ops; out-of-range reads throw on every path.
    st.pread_slice("u8", 4, buf, 0);
    st.pread_nocache_slice("u8", 4, buf, 0);
    SafetensorsFile::pread_resolved(rs, 4, buf, 0);
    EXPECT_TRUE(cov::throws_with([&] { st.read_slice("u8", 3, buf, 2); }, "Slice out of bounds"));
    EXPECT_TRUE(cov::throws_with([&] { st.pread_slice("u8", 5, buf, 0); }, "Slice out of bounds"));
    EXPECT_TRUE(cov::throws_with([&] { st.pread_nocache_slice("u8", 0, buf, 5); }, "Slice out of bounds"));
    EXPECT_TRUE(cov::throws_with([&] { SafetensorsFile::pread_resolved(rs, 2, buf, 3); }, "Resolved slice out of bounds"));
    EXPECT_TRUE(cov::throws_with([&] { st.resolve("missing"); }, "Missing tensor"));
    st.advise_dontneed();

    // Move construction and move assignment transfer ownership and empty the source.
    SafetensorsFile moved(std::move(st));
    EXPECT_EQ(moved.tensors().size(), (size_t)6);
    EXPECT_EQ(st.tensors().size(), (size_t)0);
    SafetensorsFile assigned;
    cov::write_file(dir + "/one.st", cov::st_blob(R"({"x":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 1));
    assigned.open(dir + "/one.st");
    assigned = std::move(moved);
    EXPECT_TRUE(assigned.has("u8") && !assigned.has("x"));
    EXPECT_EQ(moved.shard_count(), (size_t)0);
    SafetensorsFile& self = assigned;
    assigned = std::move(self); // self-move keeps the contents
    EXPECT_TRUE(assigned.has("u8"));

    // open() on a file replaces a previously opened checkpoint.
    assigned.open(dir + "/one.st");
    EXPECT_TRUE(assigned.has("x") && !assigned.has("u8"));
    }

    std::filesystem::remove_all(dir);
}

static void test_safetensors_sharded_directory_index() {
    namespace fs = std::filesystem;
    const std::string dir = cov::tmp_dir("stdir");
    const std::string a_hdr = R"({"a":{"dtype":"U8","shape":[2],"data_offsets":[0,2]},"extra":{"dtype":"U8","shape":[1],"data_offsets":[2,3]}})";
    const std::string b_hdr = R"({"b":{"dtype":"I16","shape":[2],"data_offsets":[0,4]}})";
    cov::write_file(dir + "/model-00001-of-00002.safetensors", cov::st_blob(a_hdr, 3, 10));
    fs::create_directories(dir + "/sub");
    cov::write_file(dir + "/sub/model-00002-of-00002.safetensors", cov::st_blob(b_hdr, 4, 50));
    auto write_index = [&](const std::string& wmap) {
        cov::write_file(dir + "/model.safetensors.index.json", "{\"metadata\":{},\"weight_map\":" + wmap + "}");
    };

    // Happy path: two shards (one in a subdirectory), tensors not listed in the index are dropped.
    write_index(R"({"a":"model-00001-of-00002.safetensors","b":"sub/model-00002-of-00002.safetensors"})");
    {
        SafetensorsFile st;
        st.open(dir); // open() on a directory goes through open_dir
        EXPECT_EQ(st.shard_count(), (size_t)2);
        EXPECT_TRUE(st.has("a") && st.has("b") && !st.has("extra"));
        uint8_t buf[4] = {0, 0, 0, 0};
        st.read_slice("b", 0, buf, 4);
        EXPECT_TRUE(buf[0] == 50 && buf[3] == 53);
    }

    auto expect_dir_throws = [&](const std::string& wmap_or_raw, bool raw, const std::string& needle) {
        if (raw) cov::write_file(dir + "/model.safetensors.index.json", wmap_or_raw);
        else write_index(wmap_or_raw);
        SafetensorsFile s;
        bool ok = cov::throws_with([&] { s.open_dir(dir); }, needle);
        if (!ok) fprintf(stderr, "  index case %s did not throw '%s'\n", wmap_or_raw.c_str(), needle.c_str());
        return ok && s.shard_count() == 0;
    };
    EXPECT_TRUE(expect_dir_throws("{\"metadata\":{}}", true, "missing weight_map"));
    EXPECT_TRUE(expect_dir_throws("[]", true, "missing weight_map"));
    EXPECT_TRUE(expect_dir_throws("{}", false, "Empty weight_map"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":""})", false, "Invalid empty shard path"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":"sub\\x.safetensors"})", false, "Invalid characters"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":"/etc/passwd"})", false, "Absolute shard path"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":"../outside.safetensors"})", false, "Path traversal rejected"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":"sub/."})", false, "Invalid shard filename"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":"model-00001-of-00002.safetensors","zz":"model-00001-of-00002.safetensors"})",
                                  false, "listed in index but missing"));
    EXPECT_TRUE(expect_dir_throws(R"({"a":"missing.safetensors"})", false, "Failed to open safetensors"));

    // A subdirectory symlinked outside the model dir is rejected (canonical containment check).
    const std::string outside = cov::tmp_dir("stoutside");
    cov::write_file(outside + "/o.safetensors", cov::st_blob(b_hdr, 4));
    {
        std::error_code sym_ec;
        fs::create_directory_symlink(outside, dir + "/link", sym_ec);
        if (!sym_ec) {
            EXPECT_TRUE(expect_dir_throws(R"({"b":"link/o.safetensors"})", false, "escapes model directory"));
        }
        // ... while a leaf-file symlink (Hugging Face snapshot style) is allowed.
        sym_ec.clear();
        fs::create_symlink(outside + "/o.safetensors", dir + "/leaf.safetensors", sym_ec);
        if (!sym_ec) {
            write_index(R"({"b":"leaf.safetensors"})");
            SafetensorsFile leaf;
            leaf.open_dir(dir);
            EXPECT_TRUE(leaf.has("b"));
        }
    }

    // Single-file fallbacks, in priority order, and the no-checkpoint error.
    const std::string single = cov::tmp_dir("stsingle");
    {
        SafetensorsFile none;
        EXPECT_TRUE(cov::throws_with([&] { none.open_dir(single); }, "No safetensors checkpoint found"));
        cov::write_file(single + "/model.safetensors", cov::st_blob(R"({"plain":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 1));
        SafetensorsFile plain;
        plain.open_dir(single);
        EXPECT_TRUE(plain.has("plain"));
        cov::write_file(single + "/model-00001-of-00001.safetensors",
                        cov::st_blob(R"({"one":{"dtype":"U8","shape":[1],"data_offsets":[0,1]}})", 1));
        SafetensorsFile one;
        one.open_dir(single);
        EXPECT_TRUE(one.has("one") && !one.has("plain"));
    }

    fs::remove_all(dir);
    fs::remove_all(outside);
    fs::remove_all(single);
}

// ---------------------------------------------------------------- Sampling ----

namespace cov {
// Exact shard summaries for a logit row split into `num_shards` contiguous ranges, with every token
// of a shard listed as a candidate (u_bound = 0) or only its top `keep` tokens (u_bound = the largest
// weight left out). weights are exp((l - local_max) / T), as the GPU extract kernels produce them.
struct ShardRow {
    std::vector<ink::SampledRowSummary> sums;
    std::vector<std::vector<ink::SampledCand>> cands;
    std::vector<const ink::SampledCand*> ptrs;
};

static ShardRow make_shards(const std::vector<float>& logits, int num_shards, float temp, int keep = 1 << 30) {
    ShardRow r;
    const int V = (int)logits.size();
    const int per = (V + num_shards - 1) / num_shards;
    r.sums.resize((size_t)num_shards);
    r.cands.resize((size_t)num_shards);
    for (int s = 0; s < num_shards; ++s) {
        const int lo = s * per, hi = std::min(V, lo + per);
        float mx = -1e30f;
        for (int i = lo; i < hi; ++i) mx = std::max(mx, logits[(size_t)i]);
        std::vector<ink::SampledCand> all;
        double sum = 0.0;
        for (int i = lo; i < hi; ++i) {
            double w = (temp > 0.0f) ? std::exp((double)(logits[(size_t)i] - mx) / (double)temp)
                                     : (logits[(size_t)i] == mx ? 1.0 : 0.0);
            sum += w;
            all.push_back({(float)w, (int32_t)i});
        }
        std::sort(all.begin(), all.end(), [](const auto& a, const auto& b) { return a.weight > b.weight; });
        float u = 0.0f;
        if ((int)all.size() > keep) {
            u = all[(size_t)keep].weight;
            all.resize((size_t)keep);
        }
        r.sums[(size_t)s] = {mx, (float)sum, u, (int32_t)all.size()};
        r.cands[(size_t)s] = all;
    }
    for (auto& c : r.cands) r.ptrs.push_back(c.data());
    return r;
}

static bool dist_close(std::vector<std::pair<double, int32_t>> a, std::vector<std::pair<double, int32_t>> b,
                       double tol = 1e-5) {
    auto by_id = [](const auto& x, const auto& y) { return x.second < y.second; };
    std::sort(a.begin(), a.end(), by_id);
    std::sort(b.begin(), b.end(), by_id);
    if (a.size() != b.size()) return false;
    double sa = 0.0, sb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i].first) || !std::isfinite(b[i].first)) return false;
        if (a[i].second != b[i].second || !(std::fabs(a[i].first - b[i].first) <= tol)) return false;
        sa += a[i].first;
        sb += b[i].first;
    }
    return a.empty() || (std::fabs(sa - 1.0) <= 1e-6 && std::fabs(sb - 1.0) <= 1e-6);
}
} // namespace cov

static void test_sampling_sharded_distribution_matches_full_vocab() {
    using ink::build_filtered_distribution;
    using ink::build_filtered_distribution_from_shards;
    const std::vector<float> logits = {0.1f, 2.0f, -1.0f, 1.5f, 0.7f, 3.0f, -0.5f, 2.2f, 0.0f, 1.0f, -2.0f, 0.4f};
    const int V = (int)logits.size();
    std::vector<std::pair<double, int32_t>> out;

    // Argument guards.
    auto sh = cov::make_shards(logits, 3, 1.0f);
    EXPECT_TRUE(!build_filtered_distribution_from_shards(sh.sums.data(), sh.ptrs.data(), 0, V, 1.0f, 1.0f, out));
    EXPECT_TRUE(!build_filtered_distribution_from_shards(nullptr, sh.ptrs.data(), 3, V, 1.0f, 1.0f, out));
    EXPECT_TRUE(!build_filtered_distribution_from_shards(sh.sums.data(), nullptr, 3, V, 1.0f, 1.0f, out));

    // Exact candidates: full softmax, top-p and top-k (with and without top-p) match the reference.
    for (float temp : {0.7f, 1.0f, 1.6f}) {
        for (int shards : {1, 3, 4}) {
            auto s = cov::make_shards(logits, shards, temp);
            EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), shards, V, temp, 1.0f, out));
            EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, temp, 1.0f)));
            EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), shards, V, temp, 0.8f, out));
            EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, temp, 0.8f)));
            EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), shards, V, temp, 1.0f, out, 3));
            EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, temp, 1.0f, 0.0f, -1, 0.0f, 3)));
            EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), shards, V, temp, 0.6f, out, 4));
            EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, temp, 0.6f, 0.0f, -1, 0.0f, 4)));
            // top_k >= vocab is the full distribution.
            EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), shards, V, temp, 1.0f, out, 100));
            EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, temp, 1.0f)));
        }
    }

    // top_p = 0 keeps only the single best token, with or without top-k.
    auto s3 = cov::make_shards(logits, 3, 1.0f);
    EXPECT_TRUE(build_filtered_distribution_from_shards(s3.sums.data(), s3.ptrs.data(), 3, V, 1.0f, 0.0f, out));
    EXPECT_TRUE(out.size() == 1 && out[0].second == 5 && std::fabs(out[0].first - 1.0) < 1e-12);
    EXPECT_TRUE(build_filtered_distribution_from_shards(s3.sums.data(), s3.ptrs.data(), 3, V, 1.0f, 0.0f, out, 4));
    EXPECT_TRUE(out.size() == 1 && out[0].second == 5);

    // Greedy: each shard reports its single argmax; ties break to the lower id; malformed rows refuse.
    {
        std::vector<ink::SampledRowSummary> sums = {{2.0f, 1.0f, 0.0f, 1}, {3.0f, 1.0f, 0.0f, 1}, {3.0f, 1.0f, 0.0f, 1}};
        ink::SampledCand c0[1] = {{1.0f, 4}}, c1[1] = {{1.0f, 9}}, c2[1] = {{1.0f, 7}};
        const ink::SampledCand* ptrs[3] = {c0, c1, c2};
        EXPECT_TRUE(build_filtered_distribution_from_shards(sums.data(), ptrs, 3, V, 0.0f, 1.0f, out));
        EXPECT_TRUE(out.size() == 1 && out[0].second == 7);
        sums[1].count = 2;
        EXPECT_TRUE(!build_filtered_distribution_from_shards(sums.data(), ptrs, 3, V, 0.0f, 1.0f, out));
        sums[1].count = 1;
        sums[2].local_max = std::numeric_limits<float>::infinity();
        EXPECT_TRUE(!build_filtered_distribution_from_shards(sums.data(), ptrs, 3, V, 0.0f, 1.0f, out));
        sums[2].local_max = 3.0f;
        ptrs[0] = nullptr;
        EXPECT_TRUE(!build_filtered_distribution_from_shards(sums.data(), ptrs, 3, V, 0.0f, 1.0f, out));
    }

    // Malformed sampled rows refuse (so the caller falls back to full-vocab sampling).
    {
        auto s = cov::make_shards(logits, 3, 1.0f);
        auto bad = s;
        bad.sums[0].local_max = std::numeric_limits<float>::quiet_NaN();
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        bad = s;
        bad.sums[2].local_max = std::numeric_limits<float>::infinity();
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        bad = s;
        bad.sums[1].count = ink::kSampledVerifyMaxCand + 1;
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        bad = s;
        bad.sums[1].local_sum = -1.0f;
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        bad = s;
        bad.sums[1].u_bound = std::numeric_limits<float>::infinity();
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        bad = s;
        bad.ptrs[1] = nullptr;
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        bad = s;
        for (auto& x : bad.sums) x.count = 0; // no candidates at all
        EXPECT_TRUE(!build_filtered_distribution_from_shards(bad.sums.data(), bad.ptrs.data(), 3, V, 1.0f, 1.0f, out));
    }

    // Truncated candidate lists (u_bound > 0): full softmax cannot be certified, top-p can when the
    // kept mass crosses the threshold above every left-out token, and refuses at an exact tie.
    {
        auto s = cov::make_shards(logits, 3, 1.0f, /*keep=*/2);
        EXPECT_TRUE(!build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 1.0f, out));
        EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 0.5f, out));
        EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, 1.0f, 0.5f)));
        // A threshold the kept candidates never reach.
        auto tiny = cov::make_shards(logits, 3, 1.0f, /*keep=*/1);
        EXPECT_TRUE(!build_filtered_distribution_from_shards(tiny.sums.data(), tiny.ptrs.data(), 3, V, 1.0f, 0.999f, out));
        // top-k with truncated lists: certified when the k-th kept weight beats every left-out token.
        EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 1.0f, out, 2));
        EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, 1.0f, 1.0f, 0.0f, -1, 0.0f, 2)));
        EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 0.5f, out, 2));
        EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(logits.data(), V, 1.0f, 0.5f, 0.0f, -1, 0.0f, 2)));
        // top-k larger than what is certifiable: full-softmax top-k refuses; top-p inside it may still certify.
        EXPECT_TRUE(!build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 1.0f, out, 8));
        EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 0.3f, out, 8));
        EXPECT_TRUE(out.size() >= 1 && out[0].second == 5);
        EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 3, V, 1.0f, 0.0f, out, 8));
        EXPECT_TRUE(out.size() == 1 && out[0].second == 5);
        EXPECT_TRUE(!build_filtered_distribution_from_shards(tiny.sums.data(), tiny.ptrs.data(), 3, V, 1.0f, 0.99f, out, 8));
    }

    // An exact top-p tie (cumulative mass == top_p) refuses rather than guess the boundary.
    {
        const std::vector<float> two = {0.0f, 0.0f, 0.0f, 0.0f};
        auto s = cov::make_shards(two, 2, 1.0f);
        EXPECT_TRUE(!build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 2, 4, 1.0f, 0.5f, out));
        EXPECT_TRUE(!build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 2, 4, 1.0f, 0.5f, out, 4));
        auto t = cov::make_shards(two, 2, 1.0f, /*keep=*/1);
        EXPECT_TRUE(!build_filtered_distribution_from_shards(t.sums.data(), t.ptrs.data(), 2, 4, 1.0f, 0.25f, out, 3));
    }

    // Large vocab: weights below the prune epsilon are dropped like the full-vocab path does.
    {
        std::vector<float> big(2048, -40.0f);
        big[100] = 5.0f;
        big[1500] = 4.0f;
        auto s = cov::make_shards(big, 4, 1.0f);
        EXPECT_TRUE(build_filtered_distribution_from_shards(s.sums.data(), s.ptrs.data(), 4, 2048, 1.0f, 1.0f, out));
        EXPECT_TRUE(cov::dist_close(out, build_filtered_distribution(big.data(), 2048, 1.0f, 1.0f), 1e-6));
        EXPECT_EQ(out.size(), (size_t)2);
    }
}

static void test_sampling_speculative_verify_from_shards() {
    const int V = 8, K = 3, shards = 2;
    // Row r peaks on token (r + 2); draft tokens agree on rows 0 and 1 and disagree on row 2.
    std::vector<std::vector<float>> rows;
    for (int r = 0; r <= K; ++r) {
        std::vector<float> l(V, 0.0f);
        l[(size_t)(r + 2)] = 6.0f;
        rows.push_back(l);
    }
    const int row_stride = K + 1;
    auto pack = [&](float temp, int keep) {
        std::vector<ink::SampledRowSummary> sums((size_t)shards * row_stride);
        std::vector<ink::SampledCand> cands((size_t)shards * row_stride * ink::kSampledVerifyMaxCand);
        for (int r = 0; r <= K; ++r) {
            auto sh = cov::make_shards(rows[(size_t)r], shards, temp, keep);
            for (int s = 0; s < shards; ++s) {
                int idx = s * row_stride + r;
                sums[(size_t)idx] = sh.sums[(size_t)s];
                for (size_t j = 0; j < sh.cands[(size_t)s].size(); ++j)
                    cands[(size_t)idx * ink::kSampledVerifyMaxCand + j] = sh.cands[(size_t)s][j];
            }
        }
        return std::make_pair(sums, cands);
    };

    const int32_t drafts_ok[K] = {2, 3, 4};
    const int32_t drafts_bad[K] = {2, 3, 0};
    auto [sums, cands] = pack(0.5f, 1 << 30);
    std::mt19937 rng(7);
    ink::SpecVerifyResult res;
    // top_p = 0 makes every row deterministic: all drafts accepted, bonus token from the last row.
    EXPECT_TRUE(ink::speculative_verify_from_shards(sums.data(), cands.data(), shards, row_stride, 0, K, V, drafts_ok,
                                                    0.5f, 0.0f, rng, res));
    EXPECT_EQ(res.accepted, 3);
    EXPECT_EQ(res.next_token, 5);
    EXPECT_TRUE(ink::speculative_verify_from_shards(sums.data(), cands.data(), shards, row_stride, 0, K, V, drafts_bad,
                                                    0.5f, 0.0f, rng, res));
    EXPECT_EQ(res.accepted, 2);
    EXPECT_EQ(res.next_token, 4); // resampled from row 2's residual: its only token
    // With draft distributions it goes through the block verifier and agrees.
    std::vector<std::vector<std::pair<double, int32_t>>> qd = {{{1.0, 2}}, {{1.0, 3}}, {{1.0, 4}}};
    EXPECT_TRUE(ink::speculative_verify_from_shards(sums.data(), cands.data(), shards, row_stride, 0, K, V, drafts_ok,
                                                    0.5f, 0.0f, rng, res, 0, &qd));
    EXPECT_EQ(res.accepted, 3);
    EXPECT_EQ(res.next_token, 5);

    // A row that cannot be certified refuses and restores the RNG, on every path.
    auto [tsums, tcands] = pack(0.5f, 1); // truncated lists cannot certify full softmax (top_p = 1)
    std::mt19937 r1(123), r1_ref(123);
    EXPECT_TRUE(!ink::speculative_verify_from_shards(tsums.data(), tcands.data(), shards, row_stride, 0, K, V, drafts_ok,
                                                     0.5f, 1.0f, r1, res));
    EXPECT_TRUE(r1 == r1_ref);
    EXPECT_TRUE(!ink::speculative_verify_from_shards(tsums.data(), tcands.data(), shards, row_stride, 0, K, V, drafts_ok,
                                                     0.5f, 1.0f, r1, res, 0, &qd));
    EXPECT_TRUE(r1 == r1_ref);
    // Only the bonus row is uncertifiable: drafts accepted, then refusal.
    auto [msums, mcands] = pack(0.5f, 1 << 30);
    for (int s = 0; s < shards; ++s) msums[(size_t)(s * row_stride + K)].local_max = std::numeric_limits<float>::quiet_NaN();
    EXPECT_TRUE(!ink::speculative_verify_from_shards(msums.data(), mcands.data(), shards, row_stride, 0, K, V, drafts_ok,
                                                     0.5f, 0.0f, r1, res));
    EXPECT_TRUE(r1 == r1_ref);
}

static void test_sampling_helpers_and_edge_cases() {
    // draft_token_dists_to_vec: clamps counts, drops non-positive probs, renormalizes.
    ink::DraftTokenDist src[3] = {};
    src[0].count = 3;
    src[0].probs[0] = 0.6f; src[0].ids[0] = 4;
    src[0].probs[1] = 0.0f; src[0].ids[1] = 5;
    src[0].probs[2] = 0.2f; src[0].ids[2] = 6;
    src[1].count = 40; // clamped to 16 entries, all zero here
    src[2].count = -2;
    auto v = ink::draft_token_dists_to_vec(src, 3);
    EXPECT_EQ(v.size(), (size_t)3);
    EXPECT_EQ(v[0].size(), (size_t)2);
    EXPECT_TRUE(std::fabs(v[0][0].first - 0.75) < 1e-6 && v[0][0].second == 4);
    EXPECT_TRUE(std::fabs(v[0][1].first - 0.25) < 1e-6 && v[0][1].second == 6);
    EXPECT_TRUE(v[1].empty() && v[2].empty());
    EXPECT_TRUE(ink::draft_token_dists_to_vec(nullptr, 3).empty());
    EXPECT_TRUE(ink::draft_token_dists_to_vec(src, 0).empty());

    // fill_verify_row_args: plain rows, then a thinking budget that is already over and accumulates bias.
    static ink::SampledVerifyExtractArgs args;
    const int32_t drafts[3] = {9, 9, 9};
    ink::fill_verify_row_args(args, 5, 2, drafts, 0.5f, 0.9f, nullptr, 7);
    for (int r = 5; r <= 7; ++r) {
        EXPECT_TRUE(std::fabs(args.inv_temps[r] - 2.0f) < 1e-6f && args.top_ps[r] == 0.9f && args.top_ks[r] == 7);
        EXPECT_TRUE(args.bias_toks[r] == -1 && args.bias_vals[r] == 0.0f);
    }
    ink::ThinkingBudgetTracker think;
    think.budget = 2;
    think.thinking_id = 1;
    think.end_message_id = 3;
    think.on_token(1);
    think.on_token(9);
    think.on_token(9); // 2 thinking tokens: at budget
    ink::fill_verify_row_args(args, 0, 2, drafts, 0.0f, 1.0f, &think);
    EXPECT_EQ(args.inv_temps[0], 0.0f); // greedy
    EXPECT_TRUE(args.bias_toks[0] == 3 && std::fabs(args.bias_vals[0] - 0.5f) < 1e-6f);
    EXPECT_TRUE(std::fabs(args.bias_vals[1] - 1.0f) < 1e-6f);
    EXPECT_TRUE(std::fabs(args.bias_vals[2] - 1.5f) < 1e-6f);
    EXPECT_EQ(think.thinking_tokens, 2); // the caller's tracker is not advanced
    // Rows past kSampledVerifyMaxRows are not written.
    ink::fill_verify_row_args(args, ink::kSampledVerifyMaxRows - 1, 3, drafts, 1.0f, 0.5f, nullptr);
    EXPECT_EQ(args.top_ps[ink::kSampledVerifyMaxRows - 1], 0.5f);

    // ThinkingBudgetTracker::may_trigger_within outside a thinking block.
    ink::ThinkingBudgetTracker idle;
    idle.budget = 4;
    idle.end_message_id = 3;
    EXPECT_TRUE(!idle.may_trigger_within(4) && idle.may_trigger_within(5));
    EXPECT_TRUE(!idle.may_trigger_within(0));

    // build_filtered_distribution: unsorted / duplicate DRY penalties are sorted and deduped (keeping the
    // larger penalty), negative ids are skipped, and the result matches a pre-sorted list.
    const std::vector<float> logits = {1.0f, 3.0f, 2.0f, 0.5f, 2.9f};
    std::vector<std::pair<int32_t, float>> messy = {{4, 0.5f}, {-1, 9.0f}, {1, 1.0f}, {4, 2.0f}};
    std::vector<std::pair<int32_t, float>> clean = {{1, 1.0f}, {4, 2.0f}};
    auto a = ink::build_filtered_distribution(logits.data(), 5, 0.8f, 1.0f, 0.0f, -1, 0.0f, 0, 0.0f, &messy);
    auto b = ink::build_filtered_distribution(logits.data(), 5, 0.8f, 1.0f, 0.0f, -1, 0.0f, 0, 0.0f, &clean);
    EXPECT_TRUE(cov::dist_close(a, b, 1e-12));
    // DRY + bias + softcap on the sampled path keeps the biased token's weight consistent.
    auto c = ink::build_filtered_distribution(logits.data(), 5, 1.0f, 1.0f, 2.0f, 3, 4.0f, 0, 0.0f, &clean);
    double p3 = ink::lookup_prob(c, 3);
    EXPECT_TRUE(p3 > ink::lookup_prob(c, 1));
    // Greedy with DRY picks the best token after penalties (1: 3-1.5, 4: 2.9-2 => token 2 wins) ...
    std::vector<std::pair<int32_t, float>> greedy_pen = {{1, 1.5f}, {4, 2.0f}};
    auto g = ink::build_filtered_distribution(logits.data(), 5, 0.0f, 1.0f, 0.0f, -1, 0.0f, 0, 0.0f, &greedy_pen);
    EXPECT_TRUE(g.size() == 1 && g[0].second == 2);
    // ... and an exact tie after penalties goes to the lower token id (1: 3-1 == 2: 2).
    auto gt = ink::build_filtered_distribution(logits.data(), 5, 0.0f, 1.0f, 0.0f, -1, 0.0f, 0, 0.0f, &clean);
    EXPECT_TRUE(gt.size() == 1 && gt[0].second == 1);
    // A bias with no DRY on the sampled path raises max_l correctly (biased token dominates).
    auto h = ink::build_filtered_distribution(logits.data(), 5, 0.5f, 0.5f, 0.0f, 0, 10.0f);
    EXPECT_TRUE(h.size() == 1 && h[0].second == 0);
    // All weights pruned away (huge vocab of -inf-ish logits plus NaN-free max): falls back to argmax.
    std::vector<float> flat(4, -std::numeric_limits<float>::infinity());
    auto f = ink::build_filtered_distribution(flat.data(), 4, 1.0f, 1.0f);
    EXPECT_TRUE(f.size() == 1 && f[0].first == 1.0);
    // min_p so strict that nothing survives except the best token.
    auto m = ink::build_filtered_distribution(logits.data(), 5, 1.0f, 1.0f, 0.0f, -1, 0.0f, 0, 5.0f);
    EXPECT_TRUE(m.size() == 1 && m[0].second == 1);

    // sample_from_distribution: rounding past the end returns the last token; empty returns 0.
    std::mt19937 rng(3);
    std::vector<std::pair<double, int32_t>> under = {{0.0, 5}, {0.0, 6}};
    EXPECT_EQ(ink::sample_from_distribution(under, rng), 6);
    EXPECT_EQ(ink::sample_from_distribution({}, rng), 0);
    // sample_token greedy with only a bias goes through the distribution path.
    EXPECT_EQ(ink::sample_token(logits.data(), 5, 0.0f, 1.0f, rng, 0.0f, 3, 10.0f), 3);
    EXPECT_EQ(ink::argmax_token(nullptr, 5), 0);

    // speculative_accept_or_resample: rejection with nothing left in the residual keeps the draft.
    std::vector<std::pair<double, int32_t>> p = {{1.0, 2}};
    std::vector<std::pair<double, int32_t>> q = {{0.5, 3}, {0.5, 2}};
    int32_t tok = -1;
    std::mt19937 r0(1);
    // q_x for token 9 is 0 => alpha 0 => reject; residual p - q is {2: 0.5} so it resamples token 2.
    EXPECT_TRUE(!ink::speculative_accept_or_resample(p, 9, &q, r0, tok));
    EXPECT_EQ(tok, 2);
    std::vector<std::pair<double, int32_t>> p_eq_q = {{0.5, 3}, {0.5, 2}};
    EXPECT_TRUE(!ink::speculative_accept_or_resample(p_eq_q, 9, &q, r0, tok));
    EXPECT_EQ(tok, 9); // empty residual: falls back to the draft token

    // speculative_block_verify_distributions: no drafts samples from the first target.
    std::mt19937 r2(5);
    auto res0 = ink::speculative_block_verify_distributions({{{1.0, 11}}}, {}, nullptr, 0, r2);
    EXPECT_TRUE(res0.accepted == 0 && res0.next_token == 11);
    auto res_empty = ink::speculative_block_verify_distributions({}, {}, nullptr, 0, r2);
    EXPECT_EQ(res_empty.next_token, 0);
    // Draft token impossible under the target at step 0: c[1] = 0 and later steps are skipped;
    // the step-0 residual has no mass left (p == q), so it samples from p0.
    const int32_t dr[2] = {1, 2};
    std::vector<std::vector<std::pair<double, int32_t>>> tgt = {{{1.0, 7}}, {{1.0, 2}}, {{1.0, 8}}};
    std::vector<std::vector<std::pair<double, int32_t>>> drf = {{{1.0, 7}}, {{1.0, 2}}};
    auto r_imp = ink::speculative_block_verify_distributions(tgt, drf, dr, 2, r2);
    EXPECT_TRUE(r_imp.accepted == 0 && r_imp.next_token == 7);
    // Resampled token equals the next draft: the walk continues accepting.
    const int32_t dr2[2] = {7, 2};
    std::vector<std::vector<std::pair<double, int32_t>>> drf2 = {{{0.5, 7}, {0.5, 1}}, {{1.0, 2}}};
    std::vector<std::vector<std::pair<double, int32_t>>> tgt2 = {{{1.0, 7}}, {{1.0, 2}}, {{1.0, 8}}};
    for (int seed = 0; seed < 8; ++seed) {
        std::mt19937 rs((unsigned)seed);
        auto rr = ink::speculative_block_verify_distributions(tgt2, drf2, dr2, 2, rs);
        EXPECT_TRUE(rr.accepted == 2 && rr.next_token == 8);
    }

    // speculative_verify_sequence with draft dists + thinking budget + DRY goes through the block verifier.
    std::vector<float> tl(3 * 4, 0.0f);
    tl[0 * 4 + 1] = 8.0f;
    tl[1 * 4 + 2] = 8.0f;
    tl[2 * 4 + 3] = 8.0f;
    const int32_t sd[2] = {1, 2};
    std::vector<std::vector<std::pair<double, int32_t>>> sdq = {{{1.0, 1}}, {{1.0, 2}}};
    ink::ThinkingBudgetTracker tt;
    tt.budget = 100;
    tt.thinking_id = 0;
    tt.end_message_id = 3;
    std::mt19937 r3(9);
    auto rv = ink::speculative_verify_sequence(tl.data(), 2, 4, sd, 0.3f, 0.5f, r3, 0.0f, &sdq, &tt);
    EXPECT_TRUE(rv.accepted == 2 && rv.next_token == 3);
    ink::DryRepetitionTracker dry;
    dry.multiplier = 1.0f;
    dry.allowed_length = 1;
    dry.penalty_last_n = 16;
    for (int32_t t : {1, 2, 1}) dry.on_token(t); // "1 2 1" -> after a 1, the 2 is penalized
    auto rd = ink::speculative_verify_sequence(tl.data(), 2, 4, sd, 0.3f, 0.5f, r3, 0.0f, nullptr, nullptr, 0, 0.0f, &dry);
    EXPECT_TRUE(rd.accepted >= 1);
}

static void test_sampling_dry_extra_prefix_and_pack() {
    ink::DryRepetitionTracker dry;
    dry.multiplier = 0.8f;
    dry.allowed_length = 2;
    dry.penalty_last_n = 8;
    static const uint8_t breakers[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 1};
    dry.breakers = breakers;
    dry.breaker_size = sizeof(breakers);
    for (int32_t t : {1, 2, 3}) dry.on_token(t);
    EXPECT_TRUE(!dry.is_armed());
    // A breaker inside the extra prefix resets the run, so "1" alone (run 1 < allowed_length) cannot arm;
    // "1 2" repeats the history's "1 2" and arms after the third extra token.
    const int32_t extra[5] = {9, 1, 2, 3, 1};
    EXPECT_EQ(dry.first_armed_prefix(extra, 1), -1);
    EXPECT_EQ(dry.first_armed_prefix(extra, 2), -1);
    EXPECT_EQ(dry.first_armed_prefix(extra, 5), 3);
    // History wraps: penalty_last_n = 8, push enough to roll the ring buffer.
    for (int32_t t : {4, 5, 6, 7, 8, 4}) dry.on_token(t);
    const int32_t extra2[2] = {5, 6};
    EXPECT_TRUE(dry.first_armed_prefix(extra2, 2) >= 1);
    // Disabled tracker never arms; null extras never arm.
    ink::DryRepetitionTracker off;
    EXPECT_EQ(off.first_armed_prefix(extra, 5), -1);
    ink::DryRepetitionTracker fresh;
    fresh.multiplier = 1.0f;
    EXPECT_EQ(fresh.first_armed_prefix(nullptr, 3), -1);

    // pack_sparse_dry_block: disabled tracker and not-yet-armed tracker write empty rows.
    int32_t offsets[ink::kSampledVerifyMaxRows + 1];
    std::vector<ink::SparseDryEntry> entries = {{1, 1.0f}};
    EXPECT_TRUE(ink::pack_sparse_dry_block(nullptr, extra, 2, 0, offsets, entries));
    EXPECT_TRUE(offsets[0] == 1 && offsets[3] == 1 && entries.size() == 1);
    ink::DryRepetitionTracker unarmed;
    unarmed.multiplier = 1.0f;
    unarmed.allowed_length = 4;
    unarmed.penalty_last_n = 32;
    const int32_t novel[2] = {100, 101};
    EXPECT_TRUE(ink::pack_sparse_dry_block(&unarmed, novel, 2, 10, offsets, entries));
    EXPECT_TRUE(offsets[10] == 1 && offsets[13] == 1);
    // Bad arguments refuse.
    EXPECT_TRUE(!ink::pack_sparse_dry_block(nullptr, extra, 2, -1, offsets, entries));
    EXPECT_TRUE(!ink::pack_sparse_dry_block(nullptr, extra, 2, ink::kSampledVerifyMaxRows - 1, offsets, entries));
    EXPECT_TRUE(!ink::pack_sparse_dry_block(nullptr, extra, 2, 0, nullptr, entries));
    // An armed tracker over the per-row cap rolls the entries back.
    ink::DryRepetitionTracker armed;
    armed.multiplier = 1.0f;
    armed.allowed_length = 1;
    armed.penalty_last_n = 64;
    for (int32_t t : {1, 2, 1, 3, 1, 4, 1}) armed.on_token(t);
    EXPECT_TRUE(armed.is_armed());
    const int32_t blk[1] = {5};
    std::vector<ink::SparseDryEntry> e2;
    EXPECT_TRUE(ink::pack_sparse_dry_block(&armed, blk, 1, 0, offsets, e2));
    EXPECT_TRUE(!e2.empty());
    std::vector<ink::SparseDryEntry> e3 = {{7, 1.0f}};
    EXPECT_TRUE(!ink::pack_sparse_dry_block(&armed, blk, 1, 0, offsets, e3, /*max_per_row=*/1));
    EXPECT_TRUE(e3.size() == 1 && offsets[0] == 1 && offsets[2] == 1);
    EXPECT_TRUE(armed.may_penalize_block(blk, 1));
    EXPECT_TRUE(!off.may_penalize_block(blk, 1));
}

// ---------------------------------------------------------------- OpenAIServer ----
//
// ScriptedModel reuses a tiny GenericTransformerModel for everything OpenAIServer reads (cfg, slots,
// KV block pool) but hides the forward entry points, so each request emits a scripted token sequence.
// OpenAIServer<ModelT> calls them through the static type, so the hidden versions are the ones used.
// That makes the stream parser (think tags, tool calls, UTF-8 joins, stop tokens) deterministic.

namespace cov {

struct ScriptedModel : ink::GenericTransformerModel {
    std::mutex script_mu;
    std::vector<int32_t> script;            // emitted in order; the last token repeats
    // Optional per-request scripts: a prompt containing `marker` gets its own script (see begin()).
    std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> keyed;
    std::vector<std::vector<int32_t>> slot_script = std::vector<std::vector<int32_t>>(16);
    std::vector<int> cursor = std::vector<int>(16, 0);
    std::vector<int> prefill_end = std::vector<int>(16, 0); // position after the prompt, per slot
    std::atomic<int> prefill_delay_ms{0};
    std::atomic<int> token_delay_ms{0};
    // Gate: the next prefill call blocks (worker held) until release_gate(), at most 20 s.
    std::atomic<bool> hold_next_prefill{false}, in_gate{false}, gate_open{false};
    void release_gate() { gate_open = true; }
    bool wait_in_gate(int ms = 10000) {
        for (int i = 0; i < ms && !in_gate; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        return in_gate.load();
    }

    void set_script(std::vector<int32_t> s, int prefill_delay = 0, int token_delay = 0) {
        std::lock_guard<std::mutex> lk(script_mu);
        script = std::move(s);
        keyed.clear();
        prefill_delay_ms = prefill_delay;
        token_delay_ms = token_delay;
    }
    void set_keyed_scripts(std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> k) {
        std::lock_guard<std::mutex> lk(script_mu);
        keyed = std::move(k);
    }
    // Called at prefill: picks the slot's script from the prompt tokens (first keyed marker found).
    void begin(int slot, const int32_t* toks, int T) {
        std::lock_guard<std::mutex> lk(script_mu);
        const std::vector<int32_t>* pick = &script;
        for (const auto& k : keyed) {
            if (std::search(toks, toks + T, k.first.begin(), k.first.end()) != toks + T) {
                pick = &k.second;
                break;
            }
        }
        slot_script.at((size_t)slot) = *pick;
        cursor.at((size_t)slot) = 0;
    }
    // Caller holds script_mu.
    int32_t truth_at(int slot, int c) const {
        const auto& sc = slot_script.at((size_t)slot);
        if (sc.empty()) return 0;
        return sc[(size_t)std::min<int>(c, (int)sc.size() - 1)];
    }
    int32_t next(int slot) {
        std::lock_guard<std::mutex> lk(script_mu);
        int& c = cursor.at((size_t)slot);
        return truth_at(slot, c++);
    }
    void one_hot(int32_t t, float* row) const {
        for (int i = 0; i < cfg.vocab_size; ++i) row[i] = 0.0f;
        if (t >= 0 && t < cfg.vocab_size) row[t] = 1.0e4f;
    }

    void prefill_pause() {
        if (hold_next_prefill.exchange(false)) {
            in_gate = true;
            for (int i = 0; i < 20000 && !gate_open; ++i) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            gate_open = false;
            in_gate = false;
        }
        int d = prefill_delay_ms.load();
        if (d > 0) std::this_thread::sleep_for(std::chrono::milliseconds(d));
    }
    void note_prefill(int slot, int end_pos) {
        std::lock_guard<std::mutex> lk(script_mu);
        prefill_end.at((size_t)slot) = end_pos;
    }
    int32_t forward_and_greedy(const int32_t* toks, int T, int start_pos, int slot_id = 0) {
        prefill_pause();
        note_prefill(slot_id, start_pos + T);
        begin(slot_id, toks, T);
        return next(slot_id);
    }
    void forward_logits(const int32_t* toks, int T, int start_pos, std::vector<float>& h_logits, int slot_id = 0) {
        prefill_pause();
        note_prefill(slot_id, start_pos + T);
        begin(slot_id, toks, T);
        h_logits.assign((size_t)cfg.vocab_size, 0.0f);
        one_hot(next(slot_id), h_logits.data());
    }
    void forward_batch_decode_greedy(const int32_t*, const int32_t* h_slots, const int32_t*, int B, int32_t* out) {
        if (token_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_delay_ms.load()));
        for (int b = 0; b < B; ++b) out[b] = next(h_slots[b]);
    }
    void forward_batch_decode_logits(const int32_t*, const int32_t* h_slots, const int32_t*, int B,
                                     std::vector<float>& flat) {
        if (token_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_delay_ms.load()));
        flat.assign((size_t)B * (size_t)cfg.vocab_size, 0.0f);
        for (int b = 0; b < B; ++b) one_hot(next(h_slots[b]), flat.data() + (size_t)b * (size_t)cfg.vocab_size);
    }
};

// A loaded scripted model + ChatML tokenizer. Leaked on purpose: OpenAIServer::run() never returns,
// so the server threads keep references to both for the rest of the process.
struct ServerFixture {
    ScriptedModel* model = nullptr;
    ink::Tokenizer* tok = nullptr;
    int32_t tool_open = -1, tool_close = -1;
};

static ServerFixture* g_server_fixture = nullptr;

static ServerFixture& server_fixture() {
    if (g_server_fixture) return *g_server_fixture;
    auto* fx = new ServerFixture;
    const std::string path = e7::tmp_path("cov_scripted.gguf");
    e7::TinySpec spec;
    e7::build_tiny_gguf(spec, path);
    fx->model = new ScriptedModel;
    fx->model->quiet = true;
    fx->model->n_threads = 1;
    fx->model->load(path, 256, 64, 2);
    std::remove(path.c_str());
    fx->tok = new ink::Tokenizer;
    ink::configure_tokenizer_from_gguf(fx->model->gguf, fx->model->family_info, *fx->tok, true);
    // The tiny vocab has no <tool_call> tags: use two control-byte tokens the scripts never emit as text.
    fx->tool_open = fx->tok->encode(std::string(1, '\x01'), false).at(0);
    fx->tool_close = fx->tok->encode(std::string(1, '\x02'), false).at(0);
    fx->tok->invoke_tool_id = fx->tool_open;
    fx->tok->tool_call_end_id = fx->tool_close;
    g_server_fixture = fx;
    return *fx;
}

// Token ids for raw bytes (byte-level vocab: one token per byte, no merges).
static std::vector<int32_t> byte_ids(const ink::Tokenizer& tok, const std::string& s) {
    std::vector<int32_t> out;
    for (char c : s) {
        auto ids = tok.encode(std::string(1, c), false);
        out.insert(out.end(), ids.begin(), ids.end());
    }
    return out;
}

// Starts make(port) on a free port in a detached thread (run() never returns; the server is leaked).
template <typename ModelT, typename Make>
static int start_server(Make&& make) {
    const int port = e7::free_tcp_port();
    auto* srv = make(port);
    std::thread([srv, port] {
        try {
            srv->run();
        } catch (const std::exception& e) {
            fprintf(stderr, "  server on port %d failed: %s\n", port, e.what());
        }
    }).detach();
    return port;
}

struct HttpResp {
    int status = 0;
    std::string headers;
    std::string body;
};

static ink::socket_t connect_port(int port) {
    for (int attempt = 0; attempt < 200; ++attempt) {
        ink::socket_t fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd == ink::kInvalidSocket) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
            continue;
        }
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        a.sin_port = htons((uint16_t)port);
        if (::connect(fd, (sockaddr*)&a, sizeof(a)) == 0) {
            // Never hang the suite: a response that stalls for 30 s reads as EOF and fails the test.
#ifdef _WIN32
            DWORD tv_ms = 30000;
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv_ms), sizeof(tv_ms));
#else
            timeval tv{30, 0};
            ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
#endif
#ifdef SO_NOSIGPIPE
            int one = 1;
            ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, reinterpret_cast<const char*>(&one), sizeof(one));
#endif
            return fd;
        }
        ink::win32::close_socket(fd);
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    return ink::kInvalidSocket;
}

static HttpResp parse_resp(const std::string& raw) {
    HttpResp r;
    size_t p = raw.find("\r\n\r\n");
    if (p == std::string::npos) return r;
    r.headers = raw.substr(0, p);
    r.body = raw.substr(p + 4);
    if (raw.rfind("HTTP/1.1 ", 0) == 0) r.status = std::atoi(raw.c_str() + 9);
    return r;
}

// Reads until the peer closes. Returns false on a receive error/timeout or after a 60 s overall
// deadline (e.g. a stuck stream that keeps sending keepalives), so the caller fails instead of hanging.
static bool read_all(ink::socket_t fd, std::string& resp, int deadline_ms = 60000) {
    const auto t0 = std::chrono::steady_clock::now();
    char buf[4096];
    for (;;) {
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(deadline_ms)) {
            fprintf(stderr, "  http: response deadline exceeded\n");
            return false;
        }
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n == 0) return true;
        if (n < 0) {
            fprintf(stderr, "  http: recv failed: %s\n", std::strerror(errno));
            return false;
        }
        resp.append(buf, (size_t)n);
    }
}

// Sends `parts` one after another (with a short pause between) and reads the whole response.
static HttpResp http_raw(int port, const std::vector<std::string>& parts) {
    ink::socket_t fd = connect_port(port);
    if (fd == ink::kInvalidSocket) return {};
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) std::this_thread::sleep_for(std::chrono::milliseconds(30));
        ::send(fd, parts[i].data(), static_cast<int>(parts[i].size()), 0);
    }
    std::string raw;
    const bool ok = read_all(fd, raw);
    ink::win32::close_socket(fd);
    HttpResp r = parse_resp(raw);
    if (!ok) r.status = -1; // incomplete response: every status assertion fails
    return r;
}

static HttpResp http_req(int port, const std::string& method, const std::string& path, const std::string& body = "",
                         const std::string& extra_headers = "") {
    std::string req = method + " " + path + " HTTP/1.1\r\nHost: 127.0.0.1\r\n" + extra_headers;
    if (!body.empty() || method == "POST") {
        req += "Content-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\n";
    }
    req += "Connection: close\r\n\r\n" + body;
    return http_raw(port, {req});
}

static std::string chat_body(const std::string& user, const std::string& extra = "") {
    return "{\"model\":\"cov\",\"messages\":[{\"role\":\"user\",\"content\":" + json::escape_str(user) + "}]" +
           (extra.empty() ? "" : "," + extra) + "}";
}

// Splits an SSE body into the JSON payloads of its `data:` frames (without [DONE]).
static std::vector<json::Value> sse_frames(const std::string& body, bool* saw_done = nullptr) {
    std::vector<json::Value> out;
    size_t pos = 0;
    if (saw_done) *saw_done = false;
    while (pos < body.size()) {
        size_t end = body.find("\n\n", pos);
        if (end == std::string::npos) break;
        std::string frame = body.substr(pos, end - pos);
        pos = end + 2;
        if (frame.rfind("data: ", 0) != 0) continue;
        std::string payload = frame.substr(6);
        if (payload == "[DONE]") {
            if (saw_done) *saw_done = true;
            continue;
        }
        out.push_back(json::parse(payload));
    }
    return out;
}

static json::Value status_json(int port, const std::string& auth = "") {
    auto r = http_req(port, "GET", "/status", "", auth);
    return json::parse(r.body.empty() ? "{}" : r.body);
}

} // namespace cov

static void test_server_http_routing_auth_and_dashboard() {
    auto& fx = cov::server_fixture();
    fx.model->set_script({fx.tok->eos_id});
    const std::string key_hdr = "Authorization: Bearer sk-cov\r\n";
    const std::string origin = "https://dash.example";
    const int port = cov::start_server<cov::ScriptedModel>([&](int p) {
        return new ink::OpenAIServer<cov::ScriptedModel>(*fx.model, *fx.tok, "cov-model", p, "", "sk-cov", 0.0f, 1.0f,
                                                         false, true, 0, 0.0f, 0.0f, 1.75f, 3, 1024,
                                                         /*dashboard=*/true, origin);
    });
    EXPECT_TRUE(port > 0);

    // /health is public, carries the dashboard CORS headers.
    auto h = cov::http_req(port, "GET", "/health");
    EXPECT_EQ(h.status, 200);
    EXPECT_TRUE(h.body == ink::format_health_json());
    EXPECT_TRUE(h.headers.find("Access-Control-Allow-Origin: " + origin) != std::string::npos);
    EXPECT_TRUE(h.headers.find("Vary: Origin") != std::string::npos);

    // Protected endpoints: 401 without (or with a wrong) key, with WWW-Authenticate and CORS; 200 with it.
    auto u = cov::http_req(port, "GET", "/v1/models");
    EXPECT_EQ(u.status, 401);
    EXPECT_TRUE(u.headers.find("WWW-Authenticate: Bearer") != std::string::npos);
    EXPECT_TRUE(u.headers.find("Access-Control-Allow-Origin: " + origin) != std::string::npos);
    EXPECT_TRUE(u.body.find("invalid_api_key") != std::string::npos);
    EXPECT_EQ(cov::http_req(port, "GET", "/v1/models", "", "Authorization: Bearer nope\r\n").status, 401);
    EXPECT_EQ(cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("hi")).status, 401);
    auto m = cov::http_req(port, "GET", "/v1/models", "", key_hdr);
    EXPECT_EQ(m.status, 200);
    auto mj = json::parse(m.body);
    EXPECT_EQ(mj["data"].arr.at(0)["id"].as_str(), std::string("cov-model"));
    EXPECT_TRUE(m.headers.find("Content-Type: application/json") != std::string::npos);

    // /status and /metrics behind the key.
    EXPECT_EQ(cov::http_req(port, "GET", "/status").status, 401);
    auto st = cov::http_req(port, "GET", "/status", "", key_hdr);
    EXPECT_EQ(st.status, 200);
    auto st_json = json::parse(st.body);
    EXPECT_TRUE(st_json.contains("requests"));
    EXPECT_EQ(st_json["version"].as_str(), std::string(ink::warpgrid_version()));
    auto me = cov::http_req(port, "GET", "/metrics", "", key_hdr);
    EXPECT_EQ(me.status, 200);
    EXPECT_TRUE(me.headers.find("text/plain; version=0.0.4") != std::string::npos);
    EXPECT_TRUE(me.body.find("warpgrid_requests_cancelled_total") != std::string::npos);

    // Dashboard HTML and CORS preflight are public when the dashboard is on.
    auto d = cov::http_req(port, "GET", "/dashboard");
    EXPECT_EQ(d.status, 200);
    EXPECT_TRUE(d.headers.find("text/html") != std::string::npos && !d.body.empty());
    EXPECT_EQ(cov::http_req(port, "GET", "/").status, 200);
    for (const char* p : {"/status", "/metrics", "/health", "/v1/models"}) {
        auto o = cov::http_req(port, "OPTIONS", p);
        EXPECT_EQ(o.status, 204);
        EXPECT_TRUE(o.headers.find("Access-Control-Allow-Methods: GET, OPTIONS") != std::string::npos);
        EXPECT_TRUE(o.body.empty());
    }
    // OPTIONS on a non-dashboard path is not public.
    EXPECT_EQ(cov::http_req(port, "OPTIONS", "/v1/chat/completions").status, 401);

    // Unknown routes are 404 once authorized; a malformed request line is rejected with 400 before auth/routing.
    auto nf = cov::http_req(port, "GET", "/nope", "", key_hdr);
    EXPECT_EQ(nf.status, 404);
    EXPECT_TRUE(nf.body.find("not found") != std::string::npos);
    EXPECT_EQ(cov::http_raw(port, {"BROKEN\r\n\r\n"}).status, 400);

    // Invalid JSON in a chat request is a 400 with the parse error, and counts as a request error.
    auto bad = cov::http_req(port, "POST", "/v1/chat/completions", "{not json", key_hdr);
    EXPECT_EQ(bad.status, 400);
    EXPECT_TRUE(bad.body.find("\"error\"") != std::string::npos);
    EXPECT_TRUE(cov::status_json(port, key_hdr)["requests"]["error"].as_int(0) >= 1);

    // A body split across packets is reassembled from Content-Length; a chat request then succeeds.
    const std::string body = cov::chat_body("split body");
    const std::string head = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\n" + key_hdr +
                             "Content-Length: " + std::to_string(body.size()) + "\r\n\r\n";
    auto split = cov::http_raw(port, {head, body.substr(0, 10), body.substr(10)});
    EXPECT_EQ(split.status, 200);
    EXPECT_EQ(json::parse(split.body)["choices"].arr.at(0)["finish_reason"].as_str(), std::string("stop"));

    // A client that hangs up before finishing its headers gets nothing and the server keeps serving.
    {
        ink::socket_t fd = cov::connect_port(port);
        const std::string partial = "GET /health HTTP/1.1\r\nHost: x\r\n";
        ::send(fd, partial.data(), static_cast<int>(partial.size()), 0);
#ifdef _WIN32
        ::shutdown(fd, SD_SEND);
#else
        ::shutdown(fd, SHUT_WR);
#endif
        std::string got;
        const bool closed = cov::read_all(fd, got, 10000);
        EXPECT_TRUE(closed && got.empty());
        ink::win32::close_socket(fd);
    }
    EXPECT_EQ(cov::http_req(port, "GET", "/health").status, 200);
}

static void test_server_dashboard_off_and_cors_header_injection() {
    auto& fx = cov::server_fixture();
    // Dashboard off: no HTML, no CORS, no auth (empty key) -> everything reachable, /dashboard is 404.
    const int p_off = cov::start_server<cov::ScriptedModel>([&](int p) {
        return new ink::OpenAIServer<cov::ScriptedModel>(*fx.model, *fx.tok, "cov-off", p, "", "", 0.0f, 1.0f, false,
                                                         true, 0, 0.0f, 0.0f, 1.75f, 3, 1024, false, "https://x");
    });
    EXPECT_EQ(cov::http_req(p_off, "GET", "/dashboard").status, 404);
    EXPECT_EQ(cov::http_req(p_off, "OPTIONS", "/status").status, 404);
    auto s = cov::http_req(p_off, "GET", "/status");
    EXPECT_EQ(s.status, 200);
    EXPECT_TRUE(s.headers.find("Access-Control-Allow-Origin") == std::string::npos);

    // A CORS origin carrying CR/LF would inject headers: it is dropped entirely.
    const int p_inj = cov::start_server<cov::ScriptedModel>([&](int p) {
        return new ink::OpenAIServer<cov::ScriptedModel>(*fx.model, *fx.tok, "cov-inj", p, "", "", 0.0f, 1.0f, false,
                                                         true, 0, 0.0f, 0.0f, 1.75f, 3, 1024, true,
                                                         "https://a\r\nSet-Cookie: x=1");
    });
    auto h = cov::http_req(p_inj, "GET", "/health");
    EXPECT_EQ(h.status, 200);
    EXPECT_TRUE(h.headers.find("Set-Cookie") == std::string::npos);
    EXPECT_TRUE(h.headers.find("Access-Control-Allow-Origin") == std::string::npos);
    // The dashboard still works: HTML is served and preflight answers 204, just without CORS headers.
    EXPECT_EQ(cov::http_req(p_inj, "GET", "/dashboard").status, 200);
    auto o = cov::http_req(p_inj, "OPTIONS", "/status");
    EXPECT_EQ(o.status, 204);
    EXPECT_TRUE(o.headers.find("Access-Control-Allow") == std::string::npos);
}

namespace cov {
static int g_chat_port = -1;
static int chat_port() {
    if (g_chat_port > 0) return g_chat_port;
    auto& fx = server_fixture();
    // Defaults out of range are clamped by the constructor (min_p, DRY settings, thinking budget).
    g_chat_port = start_server<ScriptedModel>([&](int p) {
        return new ink::OpenAIServer<ScriptedModel>(*fx.model, *fx.tok, "cov-chat", p, "", "", 0.0f, 1.0f,
                                                    /*verbose=*/true, /*loop_stop=*/false, -5, 7.0f, -1.0f, 99.0f,
                                                    0, 99999, false, "");
    });
    return g_chat_port;
}
} // namespace cov

static void test_server_chat_stream_parser_think_tools_utf8() {
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const int port = cov::chat_port();
    EXPECT_TRUE(tok.thinking_id >= 0 && tok.thinking_end_id >= 0 && tok.uses_think_tags());

    // <think>re</think>Hi é<tool_call>{json}</tool_call><tool_call>not json</tool_call><|im_end|>
    std::vector<int32_t> script = {tok.thinking_id};
    auto add = [&](const std::string& s) {
        auto ids = cov::byte_ids(tok, s);
        script.insert(script.end(), ids.begin(), ids.end());
    };
    add("re");
    script.push_back(tok.thinking_end_id);
    add("Hi \xC3\xA9"); // "é" arrives as two byte tokens and must not be split across deltas
    script.push_back(fx.tool_open);
    add(R"({"name":"get_weather","arguments":{"city":"Oslo"}})");
    script.push_back(fx.tool_close);
    script.push_back(fx.tool_open);
    add("not json");
    script.push_back(fx.tool_close);
    script.push_back(tok.eos_id);
    fx.model->set_script(script);

    // Non-streaming: reasoning, content, one parsed tool call (the bad one is dropped), usage.
    auto r = cov::http_req(port, "POST", "/v1/chat/completions",
                           cov::chat_body("weather?", "\"temperature\":0,\"max_tokens\":200"));
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    const auto& choice = j["choices"].arr.at(0);
    EXPECT_EQ(choice["finish_reason"].as_str(), std::string("tool_calls"));
    EXPECT_EQ(choice["message"]["content"].as_str(), std::string("Hi \xC3\xA9"));
    EXPECT_EQ(choice["message"]["reasoning"].as_str(), std::string("re"));
    EXPECT_EQ(choice["message"]["reasoning_content"].as_str(), std::string("re"));
    EXPECT_EQ(choice["message"]["tool_calls"].arr.size(), (size_t)1);
    const auto& tc = choice["message"]["tool_calls"].arr[0];
    EXPECT_EQ(tc["type"].as_str(), std::string("function"));
    EXPECT_EQ(tc["function"]["name"].as_str(), std::string("get_weather"));
    EXPECT_EQ(json::parse(tc["function"]["arguments"].as_str())["city"].as_str(), std::string("Oslo"));
    EXPECT_TRUE(tc["id"].as_str().rfind("call_", 0) == 0);
    EXPECT_EQ(j["usage"]["completion_tokens"].as_int(-1), (int)script.size());
    EXPECT_TRUE(j["usage"]["prompt_tokens"].as_int(0) > 0);

    // Streaming the same script with sampling on (forward_logits path): the deltas rebuild the same message.
    auto s = cov::http_req(port, "POST", "/v1/chat/completions",
                           cov::chat_body("weather?", "\"stream\":true,\"temperature\":0.7,\"top_p\":0.9,\"seed\":3"));
    EXPECT_EQ(s.status, 200);
    EXPECT_TRUE(s.headers.find("Content-Type: text/event-stream") != std::string::npos);
    bool done = false;
    auto frames = cov::sse_frames(s.body, &done);
    EXPECT_TRUE(done);
    std::string reasoning, content, finish;
    int tool_chunks = 0;
    for (const auto& f : frames) {
        const auto& c0 = f["choices"].arr.at(0);
        const auto& delta = c0["delta"];
        if (delta.contains("reasoning")) reasoning += delta["reasoning"].as_str();
        if (delta.contains("content")) {
            // Every delta is valid UTF-8 on its own: the 2-byte "é" is never split.
            const std::string piece = delta["content"].as_str();
            EXPECT_TRUE(piece != "\xC3" && piece != "\xA9");
            content += piece;
        }
        if (delta.contains("tool_calls")) {
            ++tool_chunks;
            EXPECT_EQ(delta["tool_calls"].arr.at(0)["index"].as_int(-1), 0);
            EXPECT_EQ(delta["tool_calls"].arr.at(0)["function"]["name"].as_str(), std::string("get_weather"));
        }
        if (c0["finish_reason"].is_string()) {
            finish = c0["finish_reason"].as_str();
            EXPECT_EQ(f["usage"]["completion_tokens"].as_int(-1), (int)script.size());
        }
    }
    EXPECT_EQ(reasoning, std::string("re"));
    EXPECT_EQ(content, std::string("Hi \xC3\xA9"));
    EXPECT_EQ(tool_chunks, 1);
    EXPECT_EQ(finish, std::string("tool_calls"));
}

static void test_server_chat_length_utf8_flush_and_unterminated_tool() {
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const int port = cov::chat_port();

    // max_tokens cuts a tool call before </tool_call>: it is still parsed at the end; finish stays "length".
    std::vector<int32_t> script = {fx.tool_open};
    auto js = cov::byte_ids(tok, R"({"name":"f","args":{"x":1}})");
    script.insert(script.end(), js.begin(), js.end());
    script.push_back(tok.eos_id); // never reached
    fx.model->set_script(script);
    auto r = cov::http_req(port, "POST", "/v1/chat/completions",
                           cov::chat_body("call f", "\"max_completion_tokens\":" + std::to_string(1 + js.size())));
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    const auto& c0 = j["choices"].arr.at(0);
    EXPECT_EQ(c0["finish_reason"].as_str(), std::string("length"));
    EXPECT_EQ(c0["message"]["tool_calls"].arr.size(), (size_t)1);
    EXPECT_EQ(c0["message"]["tool_calls"].arr[0]["function"]["arguments"].as_str(), std::string("{\"x\":1}"));
    EXPECT_TRUE(!c0["message"].contains("reasoning"));

    // A dangling UTF-8 lead byte is never silently dropped: at the stop token and when cut by max_tokens,
    // the pending bytes are flushed as they are (the client sees the same bytes the model produced).
    std::vector<int32_t> s2 = cov::byte_ids(tok, "ok\xC3");
    s2.push_back(tok.eos_id);
    fx.model->set_script(s2);
    auto r2 = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("x", "\"max_tokens\":50"));
    auto j2 = json::parse(r2.body);
    EXPECT_EQ(j2["choices"].arr.at(0)["finish_reason"].as_str(), std::string("stop"));
    EXPECT_EQ(j2["choices"].arr.at(0)["message"]["content"].as_str(), std::string("ok\xC3"));
    auto r3 = cov::http_req(port, "POST", "/v1/chat/completions",
                            cov::chat_body("x", "\"max_tokens\":3,\"stream\":true"));
    bool done = false;
    auto frames = cov::sse_frames(r3.body, &done);
    EXPECT_TRUE(done && !frames.empty());
    EXPECT_EQ(frames.back()["choices"].arr.at(0)["finish_reason"].as_str(), std::string("length"));
    EXPECT_EQ(frames.back()["usage"]["completion_tokens"].as_int(-1), 3);
    std::string streamed;
    for (const auto& f : frames) {
        const auto& d = f["choices"].arr.at(0)["delta"];
        if (d.contains("content")) streamed += d["content"].as_str();
    }
    EXPECT_EQ(streamed, std::string("ok\xC3"));

    // A thinking block left open at the stop token: everything is reasoning, content is empty.
    std::vector<int32_t> s4 = {tok.thinking_id};
    auto rs = cov::byte_ids(tok, "hmm");
    s4.insert(s4.end(), rs.begin(), rs.end());
    s4.push_back(tok.eos_id);
    fx.model->set_script(s4);
    auto j4 = json::parse(cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("x")).body);
    EXPECT_EQ(j4["choices"].arr.at(0)["message"]["reasoning"].as_str(), std::string("hmm"));
    EXPECT_EQ(j4["choices"].arr.at(0)["message"]["content"].as_str(), std::string(""));

    // Two concurrent streams on the two slots both complete (batched decode path).
    std::vector<int32_t> s5 = cov::byte_ids(tok, "abcdef");
    s5.push_back(tok.eos_id);
    fx.model->set_script(s5, 0, 2);
    cov::HttpResp ra, rb;
    std::thread ta([&] { ra = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("one", "\"stream\":true")); });
    std::thread tb([&] { rb = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("two", "\"stream\":true")); });
    ta.join();
    tb.join();
    for (const auto* rr : {&ra, &rb}) {
        bool d = false;
        std::string text;
        for (const auto& f : cov::sse_frames(rr->body, &d)) {
            const auto& delta = f["choices"].arr.at(0)["delta"];
            if (delta.contains("content")) text += delta["content"].as_str();
        }
        EXPECT_TRUE(d);
        EXPECT_EQ(text, std::string("abcdef"));
    }
    fx.model->set_script({tok.eos_id});
}

static void test_server_chat_request_errors() {
    auto& fx = cov::server_fixture();
    fx.model->set_script({fx.tok->eos_id});
    const int port = cov::chat_port();
    const int errors_before = cov::status_json(port)["requests"]["error"].as_int(0);

    // Prompt longer than max_seq_len (256): OpenAI-style context_length_exceeded.
    auto big = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body(std::string(400, 'z')));
    EXPECT_EQ(big.status, 400);
    auto bj = json::parse(big.body);
    EXPECT_EQ(bj["error"]["code"].as_str(), std::string("context_length_exceeded"));
    EXPECT_EQ(bj["error"]["param"].as_str(), std::string("messages"));

    // Image URLs that are not base64 data URLs are refused.
    const std::string bad_img =
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":"
        "\"https://example.com/cat.png\"}},{\"type\":\"text\",\"text\":\"what\"}]}]}";
    auto bi = cov::http_req(port, "POST", "/v1/chat/completions", bad_img);
    EXPECT_EQ(bi.status, 400);
    EXPECT_TRUE(bi.body.find("invalid or unsupported image_url") != std::string::npos);

    // A valid image on a text-only model is refused.
    const std::string png =
        "data:image/png;base64,"
        "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC";
    const std::string good_img =
        "{\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"image_url\",\"image_url\":{\"url\":\"" + png +
        "\"}},{\"type\":\"text\",\"text\":\"what\"}]}]}";
    auto gi = cov::http_req(port, "POST", "/v1/chat/completions", good_img);
    EXPECT_EQ(gi.status, 400);
    EXPECT_TRUE(gi.body.find("no vision encoder") != std::string::npos);

    EXPECT_TRUE(cov::status_json(port)["requests"]["error"].as_int(0) >= errors_before + 3);
    // The server is still healthy after the errors.
    auto ok = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("hello"));
    EXPECT_EQ(ok.status, 200);
}

static void test_server_loop_stop_and_note() {
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const int port = cov::start_server<cov::ScriptedModel>([&](int p) {
        return new ink::OpenAIServer<cov::ScriptedModel>(*fx.model, *fx.tok, "cov-loop", p, "", "", 0.0f, 1.0f,
                                                         false, /*loop_stop=*/true);
    });
    // A period-1 loop in content: stopped after 64 repeats, finish "stop", content kept as generated.
    fx.model->set_script(cov::byte_ids(tok, "a"));
    auto r = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("loop", "\"max_tokens\":200"));
    EXPECT_EQ(r.status, 200);
    auto j = json::parse(r.body);
    EXPECT_EQ(j["choices"].arr.at(0)["finish_reason"].as_str(), std::string("stop"));
    EXPECT_EQ(j["usage"]["completion_tokens"].as_int(-1), 64);
    EXPECT_EQ(j["choices"].arr.at(0)["message"]["content"].as_str(), std::string(64, 'a'));

    // A loop inside reasoning leaves no content: the server writes a retry note instead (also streamed).
    std::vector<int32_t> think_loop = {tok.thinking_id};
    auto bs = cov::byte_ids(tok, "b");
    think_loop.insert(think_loop.end(), bs.begin(), bs.end());
    fx.model->set_script(think_loop);
    auto s = cov::http_req(port, "POST", "/v1/chat/completions",
                           cov::chat_body("loop", "\"max_tokens\":200,\"stream\":true"));
    std::string content;
    bool done = false;
    std::string finish;
    for (const auto& f : cov::sse_frames(s.body, &done)) {
        const auto& c0 = f["choices"].arr.at(0);
        if (c0["delta"].contains("content")) content += c0["delta"]["content"].as_str();
        if (c0["finish_reason"].is_string()) finish = c0["finish_reason"].as_str();
    }
    EXPECT_TRUE(done);
    EXPECT_TRUE(content.find("stopped a repetition loop") != std::string::npos);
    EXPECT_EQ(finish, std::string("stop"));
    fx.model->set_script({tok.eos_id});
}

static void test_server_client_disconnect_cancels_request() {
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const int port = cov::chat_port();
    const int cancelled_before = cov::status_json(port)["requests"]["cancelled"].as_int(0);
    // A slow, effectively endless stream: the client reads the first bytes and hangs up.
    fx.model->set_script(cov::byte_ids(tok, "xyz"), 0, 5);
    ink::socket_t fd = cov::connect_port(port);
    const std::string body = cov::chat_body("long", "\"stream\":true,\"max_tokens\":100000");
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(fd, req.data(), static_cast<int>(req.size()), 0);
    char buf[256];
    ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    EXPECT_TRUE(n > 0);
    EXPECT_TRUE(std::string(buf, (size_t)n).rfind("HTTP/1.1 200 OK", 0) == 0);
    linger lg{1, 0}; // reset the connection so the server's next send fails at once
    ::setsockopt(fd, SOL_SOCKET, SO_LINGER, reinterpret_cast<const char*>(&lg), sizeof(lg));
    ink::win32::close_socket(fd);

    int cancelled = cancelled_before;
    for (int i = 0; i < 200 && cancelled <= cancelled_before; ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        cancelled = cov::status_json(port)["requests"]["cancelled"].as_int(0);
    }
    EXPECT_TRUE(cancelled > cancelled_before);
    // The slot is released: the next request completes normally.
    fx.model->set_script({tok.eos_id});
    auto ok = cov::http_req(port, "POST", "/v1/chat/completions", cov::chat_body("after"));
    EXPECT_EQ(ok.status, 200);
}

static void test_server_sse_keepalive_while_prefill_is_slow() {
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const int port = cov::chat_port();
    // Prefill is held at the gate until the client has seen a keepalive comment, so the comment must
    // come first and is not a matter of timing margins.
    std::vector<int32_t> s = cov::byte_ids(tok, "k");
    s.push_back(tok.eos_id);
    fx.model->set_script(s);
    fx.model->hold_next_prefill = true;
    ink::socket_t fd = cov::connect_port(port);
    const std::string body = cov::chat_body("slow", "\"stream\":true");
    const std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Length: " +
                            std::to_string(body.size()) + "\r\n\r\n" + body;
    ::send(fd, req.data(), static_cast<int>(req.size()), 0);
    const bool gated = fx.model->wait_in_gate();
    std::string raw;
    char buf[1024];
    const auto t0 = std::chrono::steady_clock::now();
    while (raw.find(ink::kSseKeepaliveFrame) == std::string::npos &&
           std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(ink::kSseKeepaliveIntervalMs + 10000)) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, (size_t)n);
    }
    fx.model->release_gate();
    const bool rest_ok = cov::read_all(fd, raw);
    ink::win32::close_socket(fd);
    EXPECT_TRUE(gated && rest_ok);
    auto r = cov::parse_resp(raw);
    EXPECT_EQ(r.status, 200);
    const size_t ka = r.body.find(ink::kSseKeepaliveFrame);
    const size_t first_data = r.body.find("data: ");
    EXPECT_TRUE(ka != std::string::npos);
    EXPECT_TRUE(first_data != std::string::npos && ka < first_data);
    bool done = false;
    std::string content;
    for (const auto& f : cov::sse_frames(r.body, &done)) {
        const auto& d = f["choices"].arr.at(0)["delta"];
        if (d.contains("content")) content += d["content"].as_str();
    }
    EXPECT_TRUE(done);
    EXPECT_EQ(content, std::string("k"));
}

// ---------------------------------------------------------------- Speculative decoding ----
//
// SpecScriptedModel adds the DSpark / DFlash2 drafting and verify hooks on top of ScriptedModel.
// The script is the "target model's" truth. The drafter proposes the next truth tokens, but gets one
// wrong on every other step, so verification sees both fully and partially accepted blocks. Since the
// verifier always answers with the truth, a correct server must stream exactly the script: speculation
// is lossless. Counters record which entry points the server used.

namespace cov {

struct SpecScriptedModel : ScriptedModel {
    bool ragged = false;
    std::atomic<int> draft_calls{0}, draft_batch_calls{0}, verify_greedy_calls{0}, verify_sampled_calls{0};
    std::atomic<int> batch_verify_greedy_calls{0}, batch_verify_sampled_calls{0}, ragged_calls{0};
    std::vector<int> steps = std::vector<int>(16, 0);

    int max_dspark_slots() const { return 2; }
    bool supports_ragged_prefill() const { return ragged; }

    // Drafts follow the truth from the slot's cursor; on odd steps draft #1 is wrong.
    void make_drafts(int slot, int k, int32_t* drafts, ink::DraftTokenDist* q) {
        std::lock_guard<std::mutex> lk(script_mu);
        const int c = cursor.at((size_t)slot);
        const bool wrong = (steps.at((size_t)slot)++ % 2) == 1;
        for (int j = 0; j < k; ++j) {
            int32_t t = truth_at(slot, c + j);
            if (wrong && j == 1) t = (t + 1) % cfg.vocab_size;
            drafts[j] = t;
            if (q) {
                q[j] = {};
                q[j].probs[0] = 1.0f;
                q[j].ids[0] = t;
                q[j].count = 1;
                q[j].pre_conf = 0.9f;
            }
        }
    }

    // Truth-checks a verify block [anchor, d0..d(L-2)] for a slot and advances its cursor.
    // Also checks the block's anchor (the slot's last emitted token) and position: a server that mixes
    // up slots, rows or positions is counted in bad_blocks even if the emitted text happens to match.
    std::atomic<int> bad_blocks{0};
    ink::SpecVerifyResult verify_block(int slot, const int32_t* in, int L, int32_t* out_tokens, int pos) {
        if (token_delay_ms > 0) std::this_thread::sleep_for(std::chrono::milliseconds(token_delay_ms.load()));
        std::lock_guard<std::mutex> lk(script_mu);
        int& c = cursor.at((size_t)slot);
        if (c < 1 || in[0] != truth_at(slot, c - 1) || pos != prefill_end.at((size_t)slot) + c - 1) {
            fprintf(stderr, "  bad verify block: slot=%d cursor=%d anchor=%d want=%d pos=%d want=%d\n", slot, c, in[0],
                    truth_at(slot, c - 1), pos, prefill_end.at((size_t)slot) + c - 1);
            ++bad_blocks;
        }
        ink::SpecVerifyResult r;
        for (int j = 0; j < L; ++j) {
            if (out_tokens) out_tokens[j] = truth_at(slot, c + j);
        }
        while (r.accepted < L - 1 && in[1 + r.accepted] == truth_at(slot, c + r.accepted)) ++r.accepted;
        r.next_token = truth_at(slot, c + r.accepted);
        c += r.accepted + 1;
        return r;
    }

    void draft_tokens(int32_t, int, int k, int32_t* drafts, int slot = 0, const ink::DFlash2SelectParams* = nullptr,
                      ink::DraftTokenDist* q = nullptr) {
        ++draft_calls;
        make_drafts(slot, k, drafts, q);
    }
    void draft_tokens_batch(const int32_t*, const int32_t*, const int32_t* slots, int B, int k, int32_t* flat,
                            const ink::DFlash2SelectParams*, ink::DraftTokenDist* q) {
        ++draft_batch_calls;
        for (int b = 0; b < B; ++b) make_drafts(slots[b], k, flat + (size_t)b * k, q ? q + (size_t)b * k : nullptr);
    }
    void forward_verify_greedy(const int32_t* in, int L, int pos, int32_t* out) {
        ++verify_greedy_calls;
        verify_block(0, in, L, out, pos);
    }
    template <typename... Rest>
    ink::SpecVerifyResult forward_verify_sampled(const int32_t* in, int L, int pos, Rest&&...) {
        ++verify_sampled_calls;
        return verify_block(0, in, L, nullptr, pos);
    }
    void forward_batch_verify_greedy(const int32_t* in, const int32_t* slots, const int32_t* h_pos, int B, int L,
                                     int32_t* out) {
        ++batch_verify_greedy_calls;
        for (int b = 0; b < B; ++b) verify_block(slots[b], in + (size_t)b * L, L, out + (size_t)b * L, h_pos[b]);
    }
    template <typename... Rest>
    void forward_batch_verify_sampled(const int32_t* in, const int32_t* slots, const int32_t* h_pos, int B, int L,
                                      const float*, const float*, std::mt19937**, const ink::ThinkingBudgetTracker**,
                                      ink::SpecVerifyResult* res, Rest&&...) {
        ++batch_verify_sampled_calls;
        for (int b = 0; b < B; ++b) res[b] = verify_block(slots[b], in + (size_t)b * L, L, nullptr, h_pos[b]);
    }
    template <typename... Rest>
    void forward_ragged_prefill_greedy(const int32_t* toks, const int32_t*, const int32_t* tok_pos, const int32_t* slots,
                                       const int32_t* offsets, int B, int, int32_t* out, Rest&&...) {
        ++ragged_calls;
        prefill_pause();
        for (int b = 0; b < B; ++b) {
            note_prefill(slots[b], tok_pos[offsets[b + 1] - 1] + 1);
            begin(slots[b], toks + offsets[b], offsets[b + 1] - offsets[b]);
            out[b] = next(slots[b]);
        }
    }
};

struct SpecServer {
    SpecScriptedModel* model = nullptr;
    int port = -1;
};

static SpecServer make_spec_server(bool dflash2, bool ragged, int slots = 2) {
    auto& fx = server_fixture(); // shared tokenizer (with the tool-call ids)
    SpecServer s;
    const std::string path = e7::tmp_path(std::string("cov_spec_") + (dflash2 ? "df2" : "ds") + (ragged ? "_rg" : "") + ".gguf");
    e7::TinySpec spec;
    e7::build_tiny_gguf(spec, path);
    s.model = new SpecScriptedModel;
    s.model->quiet = true;
    s.model->n_threads = 1;
    // 128-token chunks: room for two short prompts in one ragged prefill batch.
    s.model->load(path, 512, 128, slots);
    std::remove(path.c_str());
    s.model->draft_k = 4;
    s.model->ragged = ragged;
    if (dflash2) s.model->dflash2_dir = "/nonexistent/dflash2"; // only checked for emptiness by the server
    if (s.model->cfg.sliding_window_size <= 0) s.model->cfg.sliding_window_size = 4096;
    auto* model = s.model;
    s.port = start_server<SpecScriptedModel>([&](int p) {
        return new ink::OpenAIServer<SpecScriptedModel>(*model, *fx.tok, "cov-spec", p, "", "", 0.0f, 1.0f, false,
                                                        /*loop_stop=*/false);
    });
    return s;
}

static std::string stream_text(const HttpResp& r, std::string* finish = nullptr, int* completion = nullptr) {
    if (r.status != 200) return "<HTTP " + std::to_string(r.status) + ">"; // incl. -1: incomplete response
    std::string text;
    bool done = false;
    for (const auto& f : sse_frames(r.body, &done)) {
        const auto& c0 = f["choices"].arr.at(0);
        if (c0["delta"].contains("content")) text += c0["delta"]["content"].as_str();
        if (c0["finish_reason"].is_string()) {
            if (finish) *finish = c0["finish_reason"].as_str();
            if (completion) *completion = f["usage"]["completion_tokens"].as_int(-1);
        }
    }
    return done ? text : "<no [DONE]>";
}

static std::atomic<int> g_unique_prompt{0};

// Bounded wait until /status reports at least `n` queued (not yet admitted) requests.
static bool wait_pending(int port, int n, int timeout_ms = 10000) {
    for (int waited = 0; waited < timeout_ms; waited += 10) {
        if (status_json(port)["requests"]["pending"].as_int(0) >= n) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}
static std::string unique_prompt() { return "q" + std::to_string(++g_unique_prompt) + " please answer"; }

} // namespace cov

static void spec_run_single_and_pair(cov::SpecServer& srv, const char* tag) {
    auto& fx = cov::server_fixture();
    const auto& tok = *fx.tok;
    const std::string text = "the quick brown fox jumps over the lazy dog";
    std::vector<int32_t> script = cov::byte_ids(tok, text);
    script.push_back(tok.eos_id);
    srv.model->set_script(script);

    for (const char* sampling : {"\"temperature\":0", "\"temperature\":0.8,\"top_p\":0.9,\"seed\":11"}) {
        std::string finish;
        int completion = -1;
        auto r = cov::http_req(srv.port, "POST", "/v1/chat/completions",
                               cov::chat_body(cov::unique_prompt(), std::string("\"stream\":true,") + sampling));
        EXPECT_EQ(r.status, 200);
        const std::string got = cov::stream_text(r, &finish, &completion);
        if (got != text) fprintf(stderr, "  [%s] single %s got '%s'\n", tag, sampling, got.c_str());
        EXPECT_EQ(got, text);
        EXPECT_EQ(finish, std::string("stop"));
        EXPECT_EQ(completion, (int)script.size());
    }
    // max_tokens in the middle of an accepted block: output stops exactly at the limit.
    {
        auto r = cov::http_req(srv.port, "POST", "/v1/chat/completions",
                               cov::chat_body(cov::unique_prompt(), "\"max_tokens\":10,\"temperature\":0"));
        auto j = json::parse(r.body);
        EXPECT_EQ(j["choices"].arr.at(0)["message"]["content"].as_str(), text.substr(0, 10));
        EXPECT_EQ(j["choices"].arr.at(0)["finish_reason"].as_str(), std::string("length"));
    }

    // Two overlapping requests on both DSpark slots: the batched speculative path, greedy then sampled.
    // Each request gets its own script (chosen by its prompt), so a server that routes one request's
    // tokens to the other fails. A's prefill is held at the gate until B is queued, so both decode together.
    for (const char* sampling : {"\"temperature\":0", "\"temperature\":0.7,\"seed\":5"}) {
        const std::string pa = cov::unique_prompt(), pb = cov::unique_prompt();
        const std::string text_a = "alpha one two three four five", text_b = "bravo six seven eight nine ten";
        auto with_eos = [&](const std::string& t) {
            auto v = cov::byte_ids(tok, t);
            v.push_back(tok.eos_id);
            return v;
        };
        srv.model->set_script(script, 0, 15);
        srv.model->set_keyed_scripts({{cov::byte_ids(tok, pa), with_eos(text_a)}, {cov::byte_ids(tok, pb), with_eos(text_b)}});
        cov::HttpResp ra, rb;
        srv.model->hold_next_prefill = true;
        std::thread ta([&] {
            ra = cov::http_req(srv.port, "POST", "/v1/chat/completions",
                               cov::chat_body(pa, std::string("\"stream\":true,") + sampling));
        });
        const bool gated = srv.model->wait_in_gate();
        std::thread tb([&] {
            rb = cov::http_req(srv.port, "POST", "/v1/chat/completions",
                               cov::chat_body(pb, std::string("\"stream\":true,") + sampling));
        });
        const bool queued = gated && cov::wait_pending(srv.port, 1);
        srv.model->release_gate(); // always release and join before any assertion can return
        ta.join();
        tb.join();
        EXPECT_TRUE(gated && queued);
        const std::string ga = cov::stream_text(ra), gb = cov::stream_text(rb);
        if (ga != text_a || gb != text_b) fprintf(stderr, "  [%s] pair %s got '%s' / '%s'\n", tag, sampling, ga.c_str(), gb.c_str());
        EXPECT_EQ(ga, text_a);
        EXPECT_EQ(gb, text_b);
    }
    srv.model->set_script({tok.eos_id});
}

static void test_server_speculative_dspark_single_and_batched() {
    auto srv = cov::make_spec_server(/*dflash2=*/false, /*ragged=*/false);
    spec_run_single_and_pair(srv, "dspark");
    auto& m = *srv.model;
    printf("  [spec dspark] draft=%d verify_g=%d verify_s=%d batch_g=%d batch_s=%d\n", m.draft_calls.load(),
           m.verify_greedy_calls.load(), m.verify_sampled_calls.load(), m.batch_verify_greedy_calls.load(),
           m.batch_verify_sampled_calls.load());
    EXPECT_TRUE(m.draft_calls > 0);
    EXPECT_TRUE(m.verify_greedy_calls > 0);
    EXPECT_TRUE(m.verify_sampled_calls > 0);
    EXPECT_TRUE(m.batch_verify_greedy_calls > 0);
    EXPECT_TRUE(m.batch_verify_sampled_calls > 0);
    EXPECT_EQ(m.bad_blocks.load(), 0);
    // Speculative steps are reported on /status.
    auto st = cov::status_json(srv.port);
    EXPECT_TRUE(st["requests"]["total"].as_int(0) >= 7);
}

static void test_server_speculative_dflash2_and_ragged_prefill() {
    auto srv = cov::make_spec_server(/*dflash2=*/true, /*ragged=*/true, /*slots=*/3);
    spec_run_single_and_pair(srv, "dflash2");
    auto& m = *srv.model;

    // Ragged prefill batches the prefills of several requests admitted together. Hold the worker in a
    // slow first prefill so two more requests queue up, then both are admitted and prefilled in one batch
    // (slot 2 is not a DSpark slot, so they also decode through the plain batched path).
    auto& tok = *cov::server_fixture().tok;
    const std::string texts[3] = {"ragged first", "ragged second", "ragged third"};
    const std::string prompts[3] = {cov::unique_prompt(), cov::unique_prompt(), cov::unique_prompt()};
    m.set_script({tok.eos_id}, 0, 10);
    {
        std::vector<std::pair<std::vector<int32_t>, std::vector<int32_t>>> keyed;
        for (int i = 0; i < 3; ++i) {
            auto v = cov::byte_ids(tok, texts[i]);
            v.push_back(tok.eos_id);
            keyed.push_back({cov::byte_ids(tok, prompts[i]), v});
        }
        m.set_keyed_scripts(keyed);
    }
    const int ragged_before = m.ragged_calls.load();
    cov::HttpResp rs[3];
    const std::string opts = "\"stream\":true,\"temperature\":0";
    m.hold_next_prefill = true;
    std::thread first([&] { rs[0] = cov::http_req(srv.port, "POST", "/v1/chat/completions", cov::chat_body(prompts[0], opts)); });
    const bool gated = m.wait_in_gate();
    std::thread second([&] { rs[1] = cov::http_req(srv.port, "POST", "/v1/chat/completions", cov::chat_body(prompts[1], opts)); });
    std::thread third([&] { rs[2] = cov::http_req(srv.port, "POST", "/v1/chat/completions", cov::chat_body(prompts[2], opts)); });
    const bool queued = gated && cov::wait_pending(srv.port, 2);
    m.release_gate(); // always release and join before any assertion can return
    first.join();
    second.join();
    third.join();
    EXPECT_TRUE(gated && queued);
    for (int i = 0; i < 3; ++i) EXPECT_EQ(cov::stream_text(rs[i]), texts[i]);
    EXPECT_TRUE(m.ragged_calls > ragged_before);
    m.set_script({tok.eos_id});
    printf("  [spec dflash2] draft=%d draft_batch=%d verify_g=%d verify_s=%d batch_g=%d batch_s=%d ragged=%d\n",
           m.draft_calls.load(), m.draft_batch_calls.load(), m.verify_greedy_calls.load(),
           m.verify_sampled_calls.load(), m.batch_verify_greedy_calls.load(), m.batch_verify_sampled_calls.load(),
           m.ragged_calls.load());
    EXPECT_TRUE(m.ragged_calls > 0);
    EXPECT_EQ(m.bad_blocks.load(), 0);
    EXPECT_TRUE(m.draft_calls > 0);
    EXPECT_TRUE(m.draft_batch_calls > 0);
    EXPECT_TRUE(m.verify_greedy_calls + m.verify_sampled_calls > 0);
    EXPECT_TRUE(m.batch_verify_greedy_calls + m.batch_verify_sampled_calls > 0);
}
