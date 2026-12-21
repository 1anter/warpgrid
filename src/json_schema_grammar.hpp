#pragma once
#include "json.hpp"
#include "tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ink {

inline constexpr int kJsonSchemaMaxDepth = 32;
inline constexpr size_t kJsonSchemaMaxNodes = 4096;
inline constexpr int kJsonSchemaMaxRuntimeDepth = 64;
inline constexpr size_t kJsonSchemaMaxActiveThreads = 32;
inline constexpr size_t kJsonSchemaMaxMaskCache = 256;
inline constexpr uint32_t kJsonSchemaAdditionalProp = 0xFFFFFFFFu;

enum class ResponseFormatType {
    Text,
    JsonObject,
    JsonSchema
};

struct ResponseFormatConfig {
    ResponseFormatType type = ResponseFormatType::Text;
    std::string schema_name;
    bool strict = false;
    json::Value schema;
};

struct JsonSchemaNode {
    enum class Kind : uint8_t {
        Any,
        Object,
        Array,
        String,
        Integer,
        Number,
        Boolean,
        Null,
        Literal,
        Union
    };

    struct Prop {
        std::string name;
        std::string json_key;
        uint32_t node_id = 0;
        bool required = false;
    };

    Kind kind = Kind::Any;
    std::vector<Prop> props;
    uint64_t required_lo = 0;
    uint64_t required_hi = 0;
    bool allow_additional = true;
    uint32_t additional_node = 0;
    uint32_t items_node = 0;
    int min_items = 0;
    int max_items = -1;
    int min_length = 0;
    int max_length = -1;
    std::vector<std::string> literals;
    std::vector<uint32_t> branches;
};

struct CompiledJsonSchema {
    std::vector<JsonSchemaNode> nodes;
    uint32_t root_id = 0;
    bool valid = false;
};

namespace detail {

inline bool is_json_ws(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r';
}

inline bool is_hex_digit(uint8_t c) {
    return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
}

inline bool is_number_literal(const std::string& lit) {
    return !lit.empty() && (lit[0] == '-' || (lit[0] >= '0' && lit[0] <= '9'));
}

inline bool is_valid_nonneg_int_json(const json::Value& v, int& out) {
    if (!v.is_number() || !std::isfinite(v.num)) return false;
    if (v.num < 0.0 || v.num > 1000000.0 || std::floor(v.num) != v.num) return false;
    out = static_cast<int>(v.num);
    return true;
}

inline bool is_pure_json_string_body(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0;
    const size_t n = s.size();
    while (i < n) {
        uint8_t b = static_cast<uint8_t>(s[i]);
        if (b < 0x20 || b == '"' || b == '\\') return false;
        if (b < 0x80) {
            ++i;
            continue;
        }
        int rem = 0;
        uint8_t min1 = 0x80, max1 = 0xBF;
        if (b >= 0xC2 && b <= 0xDF) {
            rem = 1;
        } else if (b == 0xE0) {
            rem = 2;
            min1 = 0xA0;
        } else if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
            rem = 2;
        } else if (b == 0xED) {
            rem = 2;
            max1 = 0x9F;
        } else if (b == 0xF0) {
            rem = 3;
            min1 = 0x90;
        } else if (b >= 0xF1 && b <= 0xF3) {
            rem = 3;
        } else if (b == 0xF4) {
            rem = 3;
            max1 = 0x8F;
        } else {
            return false;
        }
        if (i + static_cast<size_t>(rem) >= n) return false;
        uint8_t c1 = static_cast<uint8_t>(s[i + 1]);
        if (c1 < min1 || c1 > max1) return false;
        for (int k = 2; k <= rem; ++k) {
            uint8_t ck = static_cast<uint8_t>(s[i + static_cast<size_t>(k)]);
            if (ck < 0x80 || ck > 0xBF) return false;
        }
        i += static_cast<size_t>(rem + 1);
    }
    return true;
}

class JsonSchemaCompiler {
public:
    explicit JsonSchemaCompiler(const json::Value& root) : root_(root) {}

    std::shared_ptr<CompiledJsonSchema> compile(std::string& out_err) {
        out_err.clear();
        if (!root_.is_object()) {
            out_err = "json_schema.schema must be a JSON object";
            return nullptr;
        }
        if (root_.contains("$defs") && !root_["$defs"].is_object()) {
            out_err = "schema $defs must be a JSON object";
            return nullptr;
        }
        if (root_.contains("definitions") && !root_["definitions"].is_object()) {
            out_err = "schema definitions must be a JSON object";
            return nullptr;
        }
        out_ = std::make_shared<CompiledJsonSchema>();
        JsonSchemaNode any_node;
        any_node.kind = JsonSchemaNode::Kind::Any;
        out_->nodes.push_back(std::move(any_node));
        any_id_ = 0;

        std::vector<std::string> ref_stack;
        uint32_t root_id = 0;
        if (!compile_node(root_, 0, ref_stack, root_id, out_err)) {
            return nullptr;
        }
        out_->root_id = root_id;
        out_->valid = true;
        return out_;
    }

private:
    const json::Value& root_;
    std::shared_ptr<CompiledJsonSchema> out_;
    uint32_t any_id_ = 0;

    bool alloc_node(uint32_t& id, std::string& err) {
        if (out_->nodes.size() >= kJsonSchemaMaxNodes) {
            err = "schema node limit exceeded";
            return false;
        }
        id = static_cast<uint32_t>(out_->nodes.size());
        out_->nodes.emplace_back();
        return true;
    }

    const json::Value* resolve_ref(const std::string& ref, std::string& err) const {
        if (ref == "#") return &root_;
        const std::string p1 = "#/$defs/";
        const std::string p2 = "#/definitions/";
        if (ref.rfind(p1, 0) == 0) {
            std::string name = ref.substr(p1.size());
            if (root_.contains("$defs") && root_["$defs"].is_object() && root_["$defs"].contains(name)) {
                return &root_["$defs"][name];
            }
            err = "unresolved $ref: " + ref;
            return nullptr;
        }
        if (ref.rfind(p2, 0) == 0) {
            std::string name = ref.substr(p2.size());
            if (root_.contains("definitions") && root_["definitions"].is_object() && root_["definitions"].contains(name)) {
                return &root_["definitions"][name];
            }
            err = "unresolved $ref: " + ref;
            return nullptr;
        }
        err = "unsupported $ref: " + ref;
        return nullptr;
    }

    bool compile_typed_node(const json::Value& s, const std::string& type_str,
                            int depth, std::vector<std::string>& ref_stack,
                            uint32_t& out_id, std::string& err) {
        if (type_str == "null") {
            if (!alloc_node(out_id, err)) return false;
            out_->nodes[out_id].kind = JsonSchemaNode::Kind::Null;
            return true;
        }
        if (type_str == "boolean") {
            if (!alloc_node(out_id, err)) return false;
            out_->nodes[out_id].kind = JsonSchemaNode::Kind::Boolean;
            return true;
        }
        if (type_str == "integer") {
            if (!alloc_node(out_id, err)) return false;
            out_->nodes[out_id].kind = JsonSchemaNode::Kind::Integer;
            return true;
        }
        if (type_str == "number") {
            if (!alloc_node(out_id, err)) return false;
            out_->nodes[out_id].kind = JsonSchemaNode::Kind::Number;
            return true;
        }
        if (type_str == "string") {
            int min_len = 0;
            int max_len = -1;
            if (s.contains("minLength")) {
                if (!is_valid_nonneg_int_json(s["minLength"], min_len)) {
                    err = "string minLength must be a non-negative integer";
                    return false;
                }
            }
            if (s.contains("maxLength")) {
                if (!is_valid_nonneg_int_json(s["maxLength"], max_len)) {
                    err = "string maxLength must be a non-negative integer";
                    return false;
                }
            }
            if (max_len >= 0 && min_len > max_len) {
                err = "string minLength exceeds maxLength";
                return false;
            }
            if (!alloc_node(out_id, err)) return false;
            auto& node = out_->nodes[out_id];
            node.kind = JsonSchemaNode::Kind::String;
            node.min_length = min_len;
            node.max_length = max_len;
            return true;
        }
        if (type_str == "array") {
            int min_items = 0;
            int max_items = -1;
            if (s.contains("minItems")) {
                if (!is_valid_nonneg_int_json(s["minItems"], min_items)) {
                    err = "array minItems must be a non-negative integer";
                    return false;
                }
            }
            if (s.contains("maxItems")) {
                if (!is_valid_nonneg_int_json(s["maxItems"], max_items)) {
                    err = "array maxItems must be a non-negative integer";
                    return false;
                }
            }
            uint32_t items_id = any_id_;
            if (s.contains("items")) {
                const auto& itv = s["items"];
                if (itv.is_bool()) {
                    if (!itv.b) {
                        max_items = 0;
                    }
                } else if (itv.is_object()) {
                    if (!compile_node(itv, depth + 1, ref_stack, items_id, err)) return false;
                } else {
                    err = "array items must be a schema object or boolean";
                    return false;
                }
            }
            if (max_items >= 0 && min_items > max_items) {
                err = "array minItems exceeds maxItems";
                return false;
            }
            if (!alloc_node(out_id, err)) return false;
            auto& node = out_->nodes[out_id];
            node.kind = JsonSchemaNode::Kind::Array;
            node.items_node = items_id;
            node.min_items = min_items;
            node.max_items = max_items;
            return true;
        }
        if (type_str == "object") {
            bool allow_add = true;
            uint32_t add_node = any_id_;
            if (s.contains("additionalProperties")) {
                const auto& ap = s["additionalProperties"];
                if (ap.is_bool()) {
                    allow_add = ap.b;
                } else if (ap.is_object()) {
                    allow_add = true;
                    if (!compile_node(ap, depth + 1, ref_stack, add_node, err)) return false;
                } else {
                    err = "additionalProperties must be a boolean or schema object";
                    return false;
                }
            }
            std::vector<JsonSchemaNode::Prop> props;
            std::unordered_map<std::string, size_t> prop_index;
            if (s.contains("properties")) {
                const auto& pv = s["properties"];
                if (!pv.is_object()) {
                    err = "object properties must be a JSON object";
                    return false;
                }
                for (const auto& kv : pv.obj) {
                    if (props.size() >= 128) {
                        err = "object has more than 128 properties";
                        return false;
                    }
                    uint32_t child_id = any_id_;
                    if (!compile_node(kv.second, depth + 1, ref_stack, child_id, err)) return false;
                    prop_index[kv.first] = props.size();
                    props.push_back(JsonSchemaNode::Prop{kv.first, json::escape_str(kv.first), child_id, false});
                }
            }
            uint64_t req_lo = 0;
            uint64_t req_hi = 0;
            if (s.contains("required")) {
                const auto& rv = s["required"];
                if (!rv.is_array()) {
                    err = "object required must be an array of strings";
                    return false;
                }
                for (const auto& item : rv.arr) {
                    if (!item.is_string()) {
                        err = "object required entries must be strings";
                        return false;
                    }
                    auto it = prop_index.find(item.str);
                    size_t idx = 0;
                    if (it == prop_index.end()) {
                        if (!allow_add) {
                            err = "required property '" + item.str + "' missing from properties with additionalProperties: false";
                            return false;
                        }
                        if (props.size() >= 128) {
                            err = "object has more than 128 properties";
                            return false;
                        }
                        idx = props.size();
                        prop_index[item.str] = idx;
                        props.push_back(JsonSchemaNode::Prop{item.str, json::escape_str(item.str), add_node, true});
                    } else {
                        idx = it->second;
                        props[idx].required = true;
                    }
                    if (idx < 64) req_lo |= (1ULL << idx);
                    else req_hi |= (1ULL << (idx - 64));
                }
            }
            if (!alloc_node(out_id, err)) return false;
            auto& node = out_->nodes[out_id];
            node.kind = JsonSchemaNode::Kind::Object;
            node.props = std::move(props);
            node.required_lo = req_lo;
            node.required_hi = req_hi;
            node.allow_additional = allow_add;
            node.additional_node = add_node;
            return true;
        }
        err = "unsupported schema type: '" + type_str + "'";
        return false;
    }

    static bool reject_unsupported_keywords(const json::Value& s, std::string& err) {
        static const char* kUnsupported[] = {
            "allOf", "not", "if", "then", "else", "pattern", "patternProperties",
            "propertyNames", "minProperties", "maxProperties", "contains",
            "dependentRequired", "dependentSchemas", "unevaluatedProperties",
            "unevaluatedItems", "prefixItems"
        };
        for (const char* kw : kUnsupported) {
            if (s.contains(kw)) {
                err = std::string("unsupported JSON Schema validation keyword: '") + kw + "'";
                return false;
            }
        }
        return true;
    }

    static bool has_other_structural_keywords(const json::Value& s, const char* primary, bool allow_type = false) {
        static const char* kStructural[] = {
            "$ref", "const", "enum", "anyOf", "oneOf", "type",
            "properties", "required", "additionalProperties",
            "items", "minItems", "maxItems", "minLength", "maxLength"
        };
        for (const char* kw : kStructural) {
            if (std::strcmp(kw, primary) == 0) continue;
            if (allow_type && std::strcmp(kw, "type") == 0) continue;
            if (s.contains(kw)) {
                return true;
            }
        }
        return false;
    }

    static bool single_type_mask(const std::string& type_str, uint8_t& out_bit, std::string& err) {
        if (type_str == "null") { out_bit = 1u << 0; return true; }
        if (type_str == "boolean") { out_bit = 1u << 1; return true; }
        if (type_str == "string") { out_bit = 1u << 2; return true; }
        if (type_str == "array") { out_bit = 1u << 3; return true; }
        if (type_str == "object") { out_bit = 1u << 4; return true; }
        if (type_str == "integer") { out_bit = 1u << 5; return true; }
        if (type_str == "number") { out_bit = (1u << 5) | (1u << 6); return true; }
        err = "unsupported schema type: '" + type_str + "'";
        return false;
    }

    static bool parse_type_mask(const json::Value& tv, uint8_t& out_mask, std::string& err) {
        out_mask = 0;
        if (tv.is_string()) {
            return single_type_mask(tv.str, out_mask, err);
        }
        if (tv.is_array() && !tv.arr.empty()) {
            for (const auto& item : tv.arr) {
                if (!item.is_string()) {
                    err = "schema type array entries must be strings";
                    return false;
                }
                uint8_t bit = 0;
                if (!single_type_mask(item.str, bit, err)) return false;
                out_mask |= bit;
            }
            return true;
        }
        err = "schema type must be a string or non-empty array of strings";
        return false;
    }

    static bool value_matches_type_mask(const json::Value& v, uint8_t mask) {
        if (v.is_null()) return (mask & (1u << 0)) != 0;
        if (v.is_bool()) return (mask & (1u << 1)) != 0;
        if (v.is_string()) return (mask & (1u << 2)) != 0;
        if (v.is_array()) return (mask & (1u << 3)) != 0;
        if (v.is_object()) return (mask & (1u << 4)) != 0;
        if (v.is_number()) {
            if (!std::isfinite(v.num)) return false;
            if (std::floor(v.num) == v.num) {
                return (mask & ((1u << 5) | (1u << 6))) != 0;
            }
            return (mask & (1u << 6)) != 0;
        }
        return false;
    }

    static uint8_t literal_json_type_bit(const std::string& lit) {
        if (lit.empty()) return 0;
        if (lit == "null") return 1u << 0;
        if (lit == "true" || lit == "false") return 1u << 1;
        if (lit[0] == '"') return 1u << 2;
        if (lit[0] == '[') return 1u << 3;
        if (lit[0] == '{') return 1u << 4;
        if (lit.find('.') == std::string::npos && lit.find('e') == std::string::npos && lit.find('E') == std::string::npos) {
            return (1u << 5) | (1u << 6);
        }
        return 1u << 6;
    }

    uint8_t node_type_mask(uint32_t id, int depth = 0) const {
        if (depth > kJsonSchemaMaxDepth || id >= out_->nodes.size()) return 0x7Fu;
        const auto& n = out_->nodes[id];
        switch (n.kind) {
            case JsonSchemaNode::Kind::Any: return 0x7Fu;
            case JsonSchemaNode::Kind::Null: return 1u << 0;
            case JsonSchemaNode::Kind::Boolean: return 1u << 1;
            case JsonSchemaNode::Kind::String: return 1u << 2;
            case JsonSchemaNode::Kind::Array: return 1u << 3;
            case JsonSchemaNode::Kind::Object: return 1u << 4;
            case JsonSchemaNode::Kind::Integer: return (1u << 5) | (1u << 6);
            case JsonSchemaNode::Kind::Number: return (1u << 5) | (1u << 6);
            case JsonSchemaNode::Kind::Literal: {
                uint8_t m = 0;
                for (const auto& lit : n.literals) m |= literal_json_type_bit(lit);
                return m;
            }
            case JsonSchemaNode::Kind::Union: {
                uint8_t m = 0;
                for (uint32_t b : n.branches) m |= node_type_mask(b, depth + 1);
                return m;
            }
        }
        return 0x7Fu;
    }

    bool can_nodes_overlap(uint32_t a_id, uint32_t b_id, int depth = 0) const {
        if (depth > kJsonSchemaMaxDepth || a_id >= out_->nodes.size() || b_id >= out_->nodes.size()) return true;
        if ((node_type_mask(a_id) & node_type_mask(b_id)) == 0) return false;
        const auto& a = out_->nodes[a_id];
        const auto& b = out_->nodes[b_id];
        if (a.kind == JsonSchemaNode::Kind::Union) {
            for (uint32_t br : a.branches) {
                if (can_nodes_overlap(br, b_id, depth + 1)) return true;
            }
            return false;
        }
        if (b.kind == JsonSchemaNode::Kind::Union) {
            for (uint32_t br : b.branches) {
                if (can_nodes_overlap(a_id, br, depth + 1)) return true;
            }
            return false;
        }
        if (a.kind == JsonSchemaNode::Kind::Literal && b.kind == JsonSchemaNode::Kind::Literal) {
            for (const auto& la : a.literals) {
                for (const auto& lb : b.literals) {
                    if (la == lb) return true;
                }
            }
            return false;
        }
        if (a.kind == JsonSchemaNode::Kind::Object && b.kind == JsonSchemaNode::Kind::Object) {
            for (const auto& pa : a.props) {
                if (!pa.required) continue;
                for (const auto& pb : b.props) {
                    if (pb.name == pa.name && pb.required) {
                        if (!can_nodes_overlap(pa.node_id, pb.node_id, depth + 1)) {
                            return false;
                        }
                    }
                }
            }
            return true;
        }
        return true;
    }

    bool compile_node(const json::Value& s, int depth, std::vector<std::string>& ref_stack,
                      uint32_t& out_id, std::string& err) {
        if (depth > kJsonSchemaMaxDepth) {
            err = "schema nesting depth exceeds limit";
            return false;
        }
        if (!s.is_object()) {
            err = "schema node must be a JSON object";
            return false;
        }
        if (!reject_unsupported_keywords(s, err)) {
            return false;
        }
        if (s.contains("$ref")) {
            if (has_other_structural_keywords(s, "$ref")) {
                err = "sibling validation keywords alongside $ref are not supported";
                return false;
            }
            if (!s["$ref"].is_string()) {
                err = "$ref must be a string";
                return false;
            }
            const std::string& ref = s["$ref"].str;
            for (const auto& active_ref : ref_stack) {
                if (active_ref == ref) {
                    err = "circular $ref detected: " + ref;
                    return false;
                }
            }
            const json::Value* target = resolve_ref(ref, err);
            if (!target) return false;
            ref_stack.push_back(ref);
            bool ok = compile_node(*target, depth + 1, ref_stack, out_id, err);
            ref_stack.pop_back();
            return ok;
        }
        if (s.contains("const")) {
            if (has_other_structural_keywords(s, "const", true)) {
                err = "sibling validation keywords alongside const are not supported";
                return false;
            }
            if (s.contains("type")) {
                uint8_t tmask = 0;
                if (!parse_type_mask(s["type"], tmask, err)) return false;
                if (!value_matches_type_mask(s["const"], tmask)) {
                    err = "const value does not match declared schema type";
                    return false;
                }
            }
            if (!alloc_node(out_id, err)) return false;
            auto& node = out_->nodes[out_id];
            node.kind = JsonSchemaNode::Kind::Literal;
            node.literals.push_back(json::dump(s["const"]));
            return true;
        }
        if (s.contains("enum")) {
            if (has_other_structural_keywords(s, "enum", true)) {
                err = "sibling validation keywords alongside enum are not supported";
                return false;
            }
            const auto& ev = s["enum"];
            if (!ev.is_array() || ev.arr.empty()) {
                err = "schema enum must be a non-empty array";
                return false;
            }
            bool has_type = s.contains("type");
            uint8_t tmask = 0x7Fu;
            if (has_type && !parse_type_mask(s["type"], tmask, err)) {
                return false;
            }
            std::vector<std::string> lits;
            lits.reserve(ev.arr.size());
            for (const auto& item : ev.arr) {
                if (has_type && !value_matches_type_mask(item, tmask)) continue;
                std::string lit = json::dump(item);
                if (std::find(lits.begin(), lits.end(), lit) == lits.end()) {
                    lits.push_back(std::move(lit));
                }
            }
            if (lits.empty()) {
                err = "no enum values match declared schema type";
                return false;
            }
            if (!alloc_node(out_id, err)) return false;
            auto& node = out_->nodes[out_id];
            node.kind = JsonSchemaNode::Kind::Literal;
            node.literals = std::move(lits);
            return true;
        }
        if (s.contains("anyOf") || s.contains("oneOf")) {
            const bool is_one_of = s.contains("oneOf");
            const char* key = is_one_of ? "oneOf" : "anyOf";
            if (has_other_structural_keywords(s, key)) {
                err = std::string("sibling validation keywords alongside ") + key + " are not supported";
                return false;
            }
            const auto& uv = s[key];
            if (!uv.is_array() || uv.arr.empty()) {
                err = std::string("schema ") + key + " must be a non-empty array";
                return false;
            }
            std::vector<uint32_t> branches;
            branches.reserve(uv.arr.size());
            for (const auto& br : uv.arr) {
                uint32_t bid = 0;
                if (!compile_node(br, depth + 1, ref_stack, bid, err)) return false;
                branches.push_back(bid);
            }
            if (is_one_of) {
                for (size_t i = 0; i < branches.size(); ++i) {
                    for (size_t j = i + 1; j < branches.size(); ++j) {
                        if (can_nodes_overlap(branches[i], branches[j])) {
                            err = "oneOf branches must be mutually exclusive";
                            return false;
                        }
                    }
                }
            }
            if (branches.size() == 1) {
                out_id = branches[0];
                return true;
            }
            if (!alloc_node(out_id, err)) return false;
            auto& node = out_->nodes[out_id];
            node.kind = JsonSchemaNode::Kind::Union;
            node.branches = std::move(branches);
            return true;
        }
        if (s.contains("type")) {
            const auto& tv = s["type"];
            if (tv.is_string()) {
                return compile_typed_node(s, tv.str, depth, ref_stack, out_id, err);
            }
            if (tv.is_array() && !tv.arr.empty()) {
                std::vector<uint32_t> branches;
                branches.reserve(tv.arr.size());
                for (const auto& item : tv.arr) {
                    if (!item.is_string()) {
                        err = "schema type array entries must be strings";
                        return false;
                    }
                    uint32_t bid = 0;
                    if (!compile_typed_node(s, item.str, depth + 1, ref_stack, bid, err)) return false;
                    branches.push_back(bid);
                }
                if (branches.size() == 1) {
                    out_id = branches[0];
                    return true;
                }
                if (!alloc_node(out_id, err)) return false;
                auto& node = out_->nodes[out_id];
                node.kind = JsonSchemaNode::Kind::Union;
                node.branches = std::move(branches);
                return true;
            }
            err = "schema type must be a string or non-empty array of strings";
            return false;
        }
        if (s.contains("properties") || s.contains("required") || s.contains("additionalProperties")) {
            return compile_typed_node(s, "object", depth, ref_stack, out_id, err);
        }
        if (s.contains("items") || s.contains("minItems") || s.contains("maxItems")) {
            return compile_typed_node(s, "array", depth, ref_stack, out_id, err);
        }
        if (s.contains("minLength") || s.contains("maxLength")) {
            return compile_typed_node(s, "string", depth, ref_stack, out_id, err);
        }
        out_id = any_id_;
        return true;
    }
};

struct PdaFrame {
    enum class Kind : uint8_t {
        Value,
        Object,
        ObjectKey,
        Array,
        String,
        Integer,
        Number,
        Bool,
        Null,
        Literal
    };

    Kind kind = Kind::Value;
    uint8_t sub = 0;
    uint8_t utf8_rem = 0;
    uint8_t utf8_min = 0x80;
    uint8_t utf8_max = 0xBF;
    uint32_t node_id = 0;
    uint32_t count = 0;
    uint32_t aux = 0;
    uint64_t seen_lo = 0;
    uint64_t seen_hi = 0;

    bool operator==(const PdaFrame& o) const {
        return kind == o.kind && sub == o.sub && utf8_rem == o.utf8_rem &&
               utf8_min == o.utf8_min && utf8_max == o.utf8_max &&
               node_id == o.node_id && count == o.count && aux == o.aux &&
               seen_lo == o.seen_lo && seen_hi == o.seen_hi;
    }
};

struct PdaThread {
    std::vector<PdaFrame> stack;
    std::string buf;

    bool operator==(const PdaThread& o) const {
        return stack == o.stack && buf == o.buf;
    }
};

struct PdaState {
    std::vector<PdaThread> threads;

    uint64_t hash() const {
        uint64_t h = 14695981039346656037ULL;
        auto mix = [&](uint64_t v) {
            h ^= v;
            h *= 1099511628211ULL;
        };
        mix(threads.size());
        for (const auto& t : threads) {
            mix(t.stack.size());
            for (const auto& f : t.stack) {
                uint64_t packed = static_cast<uint64_t>(f.kind) |
                                  (static_cast<uint64_t>(f.sub) << 8) |
                                  (static_cast<uint64_t>(f.utf8_rem) << 16) |
                                  (static_cast<uint64_t>(f.utf8_min) << 24) |
                                  (static_cast<uint64_t>(f.utf8_max) << 32);
                mix(packed);
                mix((static_cast<uint64_t>(f.node_id) << 32) | f.count);
                mix(f.aux);
                mix(f.seen_lo);
                mix(f.seen_hi);
            }
            mix(t.buf.size());
            for (unsigned char c : t.buf) mix(c);
        }
        return h;
    }

    bool operator==(const PdaState& o) const {
        return threads == o.threads;
    }
};

enum ObjSub : uint8_t {
    ObjExpectOpen = 0,
    ObjExpectFirstKeyOrClose = 1,
    ObjExpectColon = 2,
    ObjAfterValue = 3,
    ObjExpectNextKey = 4
};

enum ArrSub : uint8_t {
    ArrExpectOpen = 0,
    ArrExpectFirstOrClose = 1,
    ArrAfterElem = 2,
    ArrExpectNextElem = 3
};

enum StrSub : uint8_t {
    StrExpectOpen = 0,
    StrBody = 1,
    StrEscape = 2,
    StrHex0 = 3,
    StrHex1 = 4,
    StrHex2 = 5,
    StrHex3 = 6
};

enum NumSub : uint8_t {
    NumStart = 0,
    NumAfterMinus = 1,
    NumZero = 2,
    NumIntDigits = 3,
    NumAfterDot = 4,
    NumFracDigits = 5,
    NumAfterExp = 6,
    NumAfterExpSign = 7,
    NumExpDigits = 8
};

inline bool is_seen(const PdaFrame& f, size_t idx) {
    if (idx < 64) return ((f.seen_lo >> idx) & 1ULL) != 0;
    return ((f.seen_hi >> (idx - 64)) & 1ULL) != 0;
}

inline void mark_seen(PdaFrame& f, size_t idx) {
    if (idx < 64) f.seen_lo |= (1ULL << idx);
    else f.seen_hi |= (1ULL << (idx - 64));
}

inline bool all_required_seen(const PdaFrame& f, const JsonSchemaNode& node) {
    return (f.seen_lo & node.required_lo) == node.required_lo &&
           (f.seen_hi & node.required_hi) == node.required_hi;
}

inline bool has_more_allowed_keys(const PdaFrame& f, const JsonSchemaNode& node) {
    if (node.allow_additional) return true;
    for (size_t i = 0; i < node.props.size(); ++i) {
        if (!is_seen(f, i)) return true;
    }
    return false;
}

inline bool is_num_accepting(uint8_t sub) {
    return sub == NumZero || sub == NumIntDigits || sub == NumFracDigits || sub == NumExpDigits;
}

inline bool is_thread_accepting(const PdaThread& t) {
    if (t.stack.empty()) return true;
    if (t.stack.size() == 1) {
        const auto& f = t.stack[0];
        if ((f.kind == PdaFrame::Kind::Integer || f.kind == PdaFrame::Kind::Number) && is_num_accepting(f.sub)) {
            return true;
        }
        if (f.kind == PdaFrame::Kind::Literal && f.sub == 1) {
            return true;
        }
    }
    return false;
}

inline bool is_thread_complete(const PdaThread& t) {
    return t.stack.empty();
}

inline void push_unique_thread(std::vector<PdaThread>& dst, PdaThread&& t) {
    if (dst.size() >= kJsonSchemaMaxActiveThreads) return;
    for (const auto& existing : dst) {
        if (existing == t) return;
    }
    dst.push_back(std::move(t));
}

inline void expand_value_top(const CompiledJsonSchema& schema, PdaThread t, std::vector<PdaThread>& out) {
    std::vector<PdaThread> work;
    work.push_back(std::move(t));
    while (!work.empty()) {
        PdaThread cur = std::move(work.back());
        work.pop_back();
        if (cur.stack.empty() || cur.stack.back().kind != PdaFrame::Kind::Value) {
            push_unique_thread(out, std::move(cur));
            continue;
        }
        uint32_t nid = cur.stack.back().node_id;
        const auto& node = schema.nodes[nid];
        if (node.kind == JsonSchemaNode::Kind::Union) {
            cur.stack.pop_back();
            for (uint32_t bid : node.branches) {
                PdaThread br = cur;
                PdaFrame f;
                f.kind = PdaFrame::Kind::Value;
                f.node_id = bid;
                br.stack.push_back(f);
                work.push_back(std::move(br));
            }
            continue;
        }
        push_unique_thread(out, std::move(cur));
    }
}

inline uint32_t hex_nibble(uint8_t c) {
    if (c >= '0' && c <= '9') return static_cast<uint32_t>(c - '0');
    if (c >= 'a' && c <= 'f') return static_cast<uint32_t>(c - 'a' + 10);
    return static_cast<uint32_t>(c - 'A' + 10);
}

inline bool step_string_body_byte(PdaFrame& f, uint8_t b, int min_len, int max_len, bool& closed) {
    closed = false;
    const bool pending_hi_surrogate = (f.aux & 0x10000u) != 0;
    if (f.sub == StrBody) {
        if (f.utf8_rem > 0) {
            if (b < f.utf8_min || b > f.utf8_max) return false;
            f.utf8_rem--;
            f.utf8_min = 0x80;
            f.utf8_max = 0xBF;
            if (f.utf8_rem == 0) {
                f.count++;
            }
            return true;
        }
        if (b == '"') {
            if (static_cast<int>(f.count) < min_len) return false;
            f.aux = 0;
            closed = true;
            return true;
        }
        if (b == '\\') {
            if (!pending_hi_surrogate && max_len >= 0 && static_cast<int>(f.count) >= max_len) return false;
            f.sub = StrEscape;
            return true;
        }
        f.aux = 0;
        if (max_len >= 0 && static_cast<int>(f.count) >= max_len) return false;
        if (b >= 0x20 && b <= 0x7F) {
            f.count++;
            return true;
        }
        if (b >= 0xC2 && b <= 0xDF) {
            f.utf8_rem = 1;
            f.utf8_min = 0x80;
            f.utf8_max = 0xBF;
            return true;
        }
        if (b == 0xE0) {
            f.utf8_rem = 2;
            f.utf8_min = 0xA0;
            f.utf8_max = 0xBF;
            return true;
        }
        if ((b >= 0xE1 && b <= 0xEC) || (b >= 0xEE && b <= 0xEF)) {
            f.utf8_rem = 2;
            f.utf8_min = 0x80;
            f.utf8_max = 0xBF;
            return true;
        }
        if (b == 0xED) {
            f.utf8_rem = 2;
            f.utf8_min = 0x80;
            f.utf8_max = 0x9F;
            return true;
        }
        if (b == 0xF0) {
            f.utf8_rem = 3;
            f.utf8_min = 0x90;
            f.utf8_max = 0xBF;
            return true;
        }
        if (b >= 0xF1 && b <= 0xF3) {
            f.utf8_rem = 3;
            f.utf8_min = 0x80;
            f.utf8_max = 0xBF;
            return true;
        }
        if (b == 0xF4) {
            f.utf8_rem = 3;
            f.utf8_min = 0x80;
            f.utf8_max = 0x8F;
            return true;
        }
        return false;
    }
    if (f.sub == StrEscape) {
        if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
            if (max_len >= 0 && static_cast<int>(f.count) >= max_len) return false;
            f.aux = 0;
            f.count++;
            f.sub = StrBody;
            return true;
        }
        if (b == 'u') {
            f.aux = pending_hi_surrogate ? 0x10000u : 0u;
            f.sub = StrHex0;
            return true;
        }
        return false;
    }
    if (f.sub >= StrHex0 && f.sub <= StrHex3) {
        if (!is_hex_digit(b)) return false;
        uint32_t cp = ((f.aux & 0xFFFFu) << 4) | hex_nibble(b);
        if (f.sub == StrHex3) {
            const bool is_low_surrogate = (cp >= 0xDC00u && cp <= 0xDFFFu);
            const bool is_high_surrogate = (cp >= 0xD800u && cp <= 0xDBFFu);
            if (pending_hi_surrogate && is_low_surrogate) {
                f.aux = 0;
            } else {
                if (max_len >= 0 && static_cast<int>(f.count) >= max_len) return false;
                f.count++;
                f.aux = is_high_surrogate ? 0x10000u : 0u;
            }
            f.sub = StrBody;
        } else {
            f.aux = (f.aux & 0x10000u) | (cp & 0xFFFFu);
            f.sub++;
        }
        return true;
    }
    return false;
}

inline void step_thread_byte(const CompiledJsonSchema& schema, const PdaThread& src, uint8_t b, std::vector<PdaThread>& out) {
    if (src.stack.empty()) return;
    PdaThread cur = src;
    for (int pop_guard = 0; pop_guard < 8; ++pop_guard) {
        if (cur.stack.empty()) return;
        PdaFrame& f = cur.stack.back();

        if (f.kind == PdaFrame::Kind::Value) {
            if (is_json_ws(b)) {
                if (cur.stack.size() == 1) {
                    if (f.count >= 2u) return;
                    ++f.count;
                }
                push_unique_thread(out, std::move(cur));
                return;
            }
            f.count = 0;
            const auto& node = schema.nodes[f.node_id];
            if (node.kind == JsonSchemaNode::Kind::Any) {
                const bool can_nest = static_cast<int>(cur.stack.size()) < kJsonSchemaMaxRuntimeDepth;
                if (b == '{' && can_nest) {
                    f.kind = PdaFrame::Kind::Object;
                    f.sub = ObjExpectFirstKeyOrClose;
                    f.seen_lo = 0;
                    f.seen_hi = 0;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == '[' && can_nest) {
                    f.kind = PdaFrame::Kind::Array;
                    f.sub = ArrExpectFirstOrClose;
                    f.count = 0;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == '"') {
                    f.kind = PdaFrame::Kind::String;
                    f.sub = StrBody;
                    f.count = 0;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == '-' || (b >= '0' && b <= '9')) {
                    f.kind = PdaFrame::Kind::Number;
                    f.sub = (b == '-') ? NumAfterMinus : (b == '0' ? NumZero : NumIntDigits);
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == 't' || b == 'f') {
                    f.kind = PdaFrame::Kind::Bool;
                    f.aux = (b == 't') ? 1u : 0u;
                    f.count = 1;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == 'n') {
                    f.kind = PdaFrame::Kind::Null;
                    f.count = 1;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Object) {
                if (b != '{') return;
                f.kind = PdaFrame::Kind::Object;
                f.sub = ObjExpectFirstKeyOrClose;
                f.seen_lo = 0;
                f.seen_hi = 0;
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Array) {
                if (b != '[') return;
                f.kind = PdaFrame::Kind::Array;
                f.sub = ArrExpectFirstOrClose;
                f.count = 0;
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::String) {
                if (b != '"') return;
                f.kind = PdaFrame::Kind::String;
                f.sub = StrBody;
                f.count = 0;
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Integer) {
                if (b != '-' && !(b >= '0' && b <= '9')) return;
                f.kind = PdaFrame::Kind::Integer;
                f.sub = (b == '-') ? NumAfterMinus : (b == '0' ? NumZero : NumIntDigits);
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Number) {
                if (b != '-' && !(b >= '0' && b <= '9')) return;
                f.kind = PdaFrame::Kind::Number;
                f.sub = (b == '-') ? NumAfterMinus : (b == '0' ? NumZero : NumIntDigits);
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Boolean) {
                if (b != 't' && b != 'f') return;
                f.kind = PdaFrame::Kind::Bool;
                f.aux = (b == 't') ? 1u : 0u;
                f.count = 1;
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Null) {
                if (b != 'n') return;
                f.kind = PdaFrame::Kind::Null;
                f.count = 1;
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (node.kind == JsonSchemaNode::Kind::Literal) {
                f.kind = PdaFrame::Kind::Literal;
                f.sub = 0;
                f.count = 0;
                cur.buf.clear();
                continue;
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::Object) {
            const auto& node = schema.nodes[f.node_id];
            if (is_json_ws(b)) {
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (f.sub == ObjExpectFirstKeyOrClose) {
                if (b == '}') {
                    if (!all_required_seen(f, node)) return;
                    cur.stack.pop_back();
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == '"' && has_more_allowed_keys(f, node)) {
                    PdaFrame kf;
                    kf.kind = PdaFrame::Kind::ObjectKey;
                    kf.node_id = f.node_id;
                    kf.sub = StrBody;
                    cur.buf.clear();
                    cur.buf.push_back('"');
                    cur.stack.push_back(kf);
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                return;
            }
            if (f.sub == ObjExpectColon) {
                if (b != ':') return;
                uint32_t val_node = node.additional_node;
                if (f.aux != kJsonSchemaAdditionalProp && f.aux < node.props.size()) {
                    val_node = node.props[f.aux].node_id;
                }
                f.sub = ObjAfterValue;
                PdaFrame vf;
                vf.kind = PdaFrame::Kind::Value;
                vf.node_id = val_node;
                cur.stack.push_back(vf);
                expand_value_top(schema, std::move(cur), out);
                return;
            }
            if (f.sub == ObjAfterValue) {
                if (b == '}') {
                    if (!all_required_seen(f, node)) return;
                    cur.stack.pop_back();
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == ',' && has_more_allowed_keys(f, node)) {
                    f.sub = ObjExpectNextKey;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                return;
            }
            if (f.sub == ObjExpectNextKey) {
                if (b == '"' && has_more_allowed_keys(f, node)) {
                    PdaFrame kf;
                    kf.kind = PdaFrame::Kind::ObjectKey;
                    kf.node_id = f.node_id;
                    kf.sub = StrBody;
                    cur.buf.clear();
                    cur.buf.push_back('"');
                    cur.stack.push_back(kf);
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                return;
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::ObjectKey) {
            if (cur.stack.size() < 2) return;
            PdaFrame& obj_f = cur.stack[cur.stack.size() - 2];
            const auto& node = schema.nodes[f.node_id];
            if (!node.allow_additional) {
                std::string cand = cur.buf;
                cand.push_back(static_cast<char>(b));
                bool any_prefix = false;
                uint32_t exact_idx = kJsonSchemaAdditionalProp;
                for (size_t i = 0; i < node.props.size(); ++i) {
                    if (is_seen(obj_f, i)) continue;
                    const std::string& jk = node.props[i].json_key;
                    if (jk.size() >= cand.size() && jk.compare(0, cand.size(), cand) == 0) {
                        any_prefix = true;
                        if (jk.size() == cand.size()) {
                            exact_idx = static_cast<uint32_t>(i);
                        }
                    }
                }
                if (!any_prefix) return;
                if (exact_idx != kJsonSchemaAdditionalProp && b == '"') {
                    mark_seen(obj_f, exact_idx);
                    obj_f.aux = exact_idx;
                    obj_f.sub = ObjExpectColon;
                    cur.buf.clear();
                    cur.stack.pop_back();
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                cur.buf = std::move(cand);
                push_unique_thread(out, std::move(cur));
                return;
            }
            bool closed = false;
            if (!step_string_body_byte(f, b, 0, -1, closed)) return;
            if (cur.buf.size() < 4096) {
                cur.buf.push_back(static_cast<char>(b));
            }
            if (closed) {
                std::string decoded_key;
                bool decoded_ok = false;
                if (cur.buf.size() >= 2 && cur.buf.front() == '"' && cur.buf.back() == '"') {
                    try {
                        json::Value kv = json::parse(cur.buf);
                        if (kv.is_string()) {
                            decoded_key = std::move(kv.str);
                            decoded_ok = true;
                        }
                    } catch (...) {
                    }
                }
                uint32_t matched_idx = kJsonSchemaAdditionalProp;
                for (size_t i = 0; i < node.props.size(); ++i) {
                    if ((decoded_ok && node.props[i].name == decoded_key) || node.props[i].json_key == cur.buf) {
                        if (is_seen(obj_f, i)) return;
                        matched_idx = static_cast<uint32_t>(i);
                        mark_seen(obj_f, i);
                        break;
                    }
                }
                obj_f.aux = matched_idx;
                obj_f.sub = ObjExpectColon;
                cur.buf.clear();
                cur.stack.pop_back();
            }
            push_unique_thread(out, std::move(cur));
            return;
        }

        if (f.kind == PdaFrame::Kind::Array) {
            const auto& node = schema.nodes[f.node_id];
            if (is_json_ws(b)) {
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (f.sub == ArrExpectFirstOrClose) {
                if (b == ']') {
                    if (static_cast<int>(f.count) < node.min_items) return;
                    cur.stack.pop_back();
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (node.max_items >= 0 && static_cast<int>(f.count) >= node.max_items) return;
                f.count++;
                f.sub = ArrAfterElem;
                PdaFrame vf;
                vf.kind = PdaFrame::Kind::Value;
                vf.node_id = node.items_node;
                cur.stack.push_back(vf);
                std::vector<PdaThread> expanded;
                expand_value_top(schema, std::move(cur), expanded);
                for (const auto& et : expanded) {
                    step_thread_byte(schema, et, b, out);
                }
                return;
            }
            if (f.sub == ArrAfterElem) {
                if (b == ']') {
                    if (static_cast<int>(f.count) < node.min_items) return;
                    cur.stack.pop_back();
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                if (b == ',') {
                    if (node.max_items >= 0 && static_cast<int>(f.count) >= node.max_items) return;
                    f.sub = ArrExpectNextElem;
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                return;
            }
            if (f.sub == ArrExpectNextElem) {
                if (node.max_items >= 0 && static_cast<int>(f.count) >= node.max_items) return;
                f.count++;
                f.sub = ArrAfterElem;
                PdaFrame vf;
                vf.kind = PdaFrame::Kind::Value;
                vf.node_id = node.items_node;
                cur.stack.push_back(vf);
                std::vector<PdaThread> expanded;
                expand_value_top(schema, std::move(cur), expanded);
                for (const auto& et : expanded) {
                    step_thread_byte(schema, et, b, out);
                }
                return;
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::String) {
            const auto& node = schema.nodes[f.node_id];
            bool closed = false;
            if (!step_string_body_byte(f, b, node.min_length, node.max_length, closed)) return;
            if (closed) {
                cur.stack.pop_back();
            }
            push_unique_thread(out, std::move(cur));
            return;
        }

        if (f.kind == PdaFrame::Kind::Integer) {
            if (f.sub == NumAfterMinus) {
                if (b == '0') { f.sub = NumZero; push_unique_thread(out, std::move(cur)); return; }
                if (b >= '1' && b <= '9') { f.sub = NumIntDigits; push_unique_thread(out, std::move(cur)); return; }
                return;
            }
            if (f.sub == NumIntDigits && b >= '0' && b <= '9') {
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (is_num_accepting(f.sub)) {
                cur.stack.pop_back();
                continue;
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::Number) {
            if (f.sub == NumAfterMinus) {
                if (b == '0') { f.sub = NumZero; push_unique_thread(out, std::move(cur)); return; }
                if (b >= '1' && b <= '9') { f.sub = NumIntDigits; push_unique_thread(out, std::move(cur)); return; }
                return;
            }
            if (f.sub == NumZero) {
                if (b == '.') { f.sub = NumAfterDot; push_unique_thread(out, std::move(cur)); return; }
                if (b == 'e' || b == 'E') { f.sub = NumAfterExp; push_unique_thread(out, std::move(cur)); return; }
                cur.stack.pop_back();
                continue;
            }
            if (f.sub == NumIntDigits) {
                if (b >= '0' && b <= '9') { push_unique_thread(out, std::move(cur)); return; }
                if (b == '.') { f.sub = NumAfterDot; push_unique_thread(out, std::move(cur)); return; }
                if (b == 'e' || b == 'E') { f.sub = NumAfterExp; push_unique_thread(out, std::move(cur)); return; }
                cur.stack.pop_back();
                continue;
            }
            if (f.sub == NumAfterDot) {
                if (b >= '0' && b <= '9') { f.sub = NumFracDigits; push_unique_thread(out, std::move(cur)); return; }
                return;
            }
            if (f.sub == NumFracDigits) {
                if (b >= '0' && b <= '9') { push_unique_thread(out, std::move(cur)); return; }
                if (b == 'e' || b == 'E') { f.sub = NumAfterExp; push_unique_thread(out, std::move(cur)); return; }
                cur.stack.pop_back();
                continue;
            }
            if (f.sub == NumAfterExp) {
                if (b == '+' || b == '-') { f.sub = NumAfterExpSign; push_unique_thread(out, std::move(cur)); return; }
                if (b >= '0' && b <= '9') { f.sub = NumExpDigits; push_unique_thread(out, std::move(cur)); return; }
                return;
            }
            if (f.sub == NumAfterExpSign) {
                if (b >= '0' && b <= '9') { f.sub = NumExpDigits; push_unique_thread(out, std::move(cur)); return; }
                return;
            }
            if (f.sub == NumExpDigits) {
                if (b >= '0' && b <= '9') { push_unique_thread(out, std::move(cur)); return; }
                cur.stack.pop_back();
                continue;
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::Bool) {
            const char* target = (f.aux == 1u) ? "true" : "false";
            const uint32_t len = (f.aux == 1u) ? 4u : 5u;
            if (f.count < len && b == static_cast<uint8_t>(target[f.count])) {
                f.count++;
                if (f.count == len) {
                    cur.stack.pop_back();
                }
                push_unique_thread(out, std::move(cur));
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::Null) {
            static constexpr char kNull[4] = {'n', 'u', 'l', 'l'};
            if (f.count < 4u && b == static_cast<uint8_t>(kNull[f.count])) {
                f.count++;
                if (f.count == 4u) {
                    cur.stack.pop_back();
                }
                push_unique_thread(out, std::move(cur));
            }
            return;
        }

        if (f.kind == PdaFrame::Kind::Literal) {
            const auto& node = schema.nodes[f.node_id];
            std::string cand = cur.buf;
            cand.push_back(static_cast<char>(b));
            bool any_prefix = false;
            bool exact_match = false;
            bool has_longer = false;
            bool exact_is_num = false;
            for (const auto& lit : node.literals) {
                if (lit.size() >= cand.size() && lit.compare(0, cand.size(), cand) == 0) {
                    any_prefix = true;
                    if (lit.size() == cand.size()) {
                        exact_match = true;
                        if (is_number_literal(lit)) exact_is_num = true;
                    } else {
                        has_longer = true;
                    }
                }
            }
            if (any_prefix) {
                if (exact_match && !has_longer && !exact_is_num) {
                    cur.buf.clear();
                    cur.stack.pop_back();
                    push_unique_thread(out, std::move(cur));
                    return;
                }
                cur.buf = std::move(cand);
                f.sub = exact_match ? 1u : 0u;
                push_unique_thread(out, std::move(cur));
                return;
            }
            if (f.sub == 1u) {
                cur.buf.clear();
                cur.stack.pop_back();
                continue;
            }
            return;
        }

        return;
    }
}

inline PdaState step_state_byte(const CompiledJsonSchema& schema, const PdaState& state, uint8_t b) {
    PdaState next;
    for (const auto& t : state.threads) {
        step_thread_byte(schema, t, b, next.threads);
    }
    return next;
}

inline PdaState initial_pda_state(const CompiledJsonSchema& schema) {
    PdaState s;
    PdaThread root;
    PdaFrame f;
    f.kind = PdaFrame::Kind::Value;
    f.node_id = schema.root_id;
    root.stack.push_back(f);
    expand_value_top(schema, std::move(root), s.threads);
    return s;
}

inline bool is_pure_unbounded_string_state(const CompiledJsonSchema& schema, const PdaState& st) {
    if (st.threads.size() != 1) return false;
    const auto& t = st.threads[0];
    if (t.stack.empty()) return false;
    const auto& f = t.stack.back();
    if (f.kind != PdaFrame::Kind::String) return false;
    if (f.sub != StrBody || f.utf8_rem != 0) return false;
    const auto& node = schema.nodes[f.node_id];
    return node.max_length < 0;
}

}

class JsonSchemaVocabIndex {
public:
    struct TrieNode {
        uint8_t byte_val = 0;
        uint32_t first_child = 0;
        uint32_t next_sibling = 0;
        uint32_t tok_start = 0;
        uint32_t tok_count = 0;
    };

    JsonSchemaVocabIndex() = default;

    void build(const Tokenizer& tok) {
        vocab_size_ = tok.vocab_size();
        num_words_ = (vocab_size_ + 63u) / 64u;
        token_bytes_.assign(vocab_size_, {});
        stop_tokens_.clear();
        pure_string_mask_.assign(num_words_, 0ULL);

        std::vector<std::pair<std::string, int32_t>> all_entries;
        std::vector<std::pair<std::string, int32_t>> non_pure_entries;
        all_entries.reserve(vocab_size_);
        non_pure_entries.reserve(vocab_size_ / 4 + 16);

        for (size_t id = 0; id < vocab_size_; ++id) {
            int32_t tid = static_cast<int32_t>(id);
            if (tok.is_stop_token(tid)) {
                stop_tokens_.push_back(tid);
                continue;
            }
            std::string piece = tok.decode_token(tid, true);
            if (piece.empty()) continue;
            token_bytes_[id] = piece;
            all_entries.emplace_back(piece, tid);
            if (detail::is_pure_json_string_body(piece)) {
                pure_string_mask_[id >> 6] |= (1ULL << (id & 63u));
            } else {
                non_pure_entries.emplace_back(piece, tid);
            }
        }
        build_trie(all_entries, full_trie_, full_tok_ids_);
        build_trie(non_pure_entries, non_pure_trie_, non_pure_tok_ids_);
    }

    size_t vocab_size() const { return vocab_size_; }
    size_t num_words() const { return num_words_; }
    bool ready() const { return vocab_size_ > 0; }
    const std::vector<int32_t>& stop_tokens() const { return stop_tokens_; }
    const std::vector<uint64_t>& pure_string_mask() const { return pure_string_mask_; }
    const std::vector<TrieNode>& full_trie() const { return full_trie_; }
    const std::vector<int32_t>& full_tok_ids() const { return full_tok_ids_; }
    const std::vector<TrieNode>& non_pure_trie() const { return non_pure_trie_; }
    const std::vector<int32_t>& non_pure_tok_ids() const { return non_pure_tok_ids_; }

    const std::string& token_bytes(int32_t id) const {
        static const std::string kEmpty;
        if (id < 0 || static_cast<size_t>(id) >= token_bytes_.size()) return kEmpty;
        return token_bytes_[static_cast<size_t>(id)];
    }

private:
    static void build_trie(const std::vector<std::pair<std::string, int32_t>>& entries,
                           std::vector<TrieNode>& nodes,
                           std::vector<int32_t>& tok_ids) {
        nodes.clear();
        tok_ids.clear();
        nodes.emplace_back();
        std::vector<std::vector<int32_t>> node_toks(1);
        for (const auto& kv : entries) {
            uint32_t cur = 0;
            for (unsigned char c : kv.first) {
                uint32_t child = nodes[cur].first_child;
                uint32_t found = 0;
                while (child != 0) {
                    if (nodes[child].byte_val == c) {
                        found = child;
                        break;
                    }
                    child = nodes[child].next_sibling;
                }
                if (found == 0) {
                    found = static_cast<uint32_t>(nodes.size());
                    TrieNode nn;
                    nn.byte_val = c;
                    nn.next_sibling = nodes[cur].first_child;
                    nodes[cur].first_child = found;
                    nodes.push_back(nn);
                    node_toks.emplace_back();
                }
                cur = found;
            }
            node_toks[cur].push_back(kv.second);
        }
        tok_ids.reserve(entries.size());
        for (size_t i = 0; i < nodes.size(); ++i) {
            nodes[i].tok_start = static_cast<uint32_t>(tok_ids.size());
            nodes[i].tok_count = static_cast<uint32_t>(node_toks[i].size());
            for (int32_t tid : node_toks[i]) {
                tok_ids.push_back(tid);
            }
        }
    }

    size_t vocab_size_ = 0;
    size_t num_words_ = 0;
    std::vector<std::string> token_bytes_;
    std::vector<int32_t> stop_tokens_;
    std::vector<uint64_t> pure_string_mask_;
    std::vector<TrieNode> full_trie_;
    std::vector<int32_t> full_tok_ids_;
    std::vector<TrieNode> non_pure_trie_;
    std::vector<int32_t> non_pure_tok_ids_;
};

class JsonSchemaMatcher {
public:
    JsonSchemaMatcher(std::shared_ptr<const CompiledJsonSchema> schema,
                      const JsonSchemaVocabIndex* vocab,
                      bool wait_for_trigger = false,
                      int32_t trigger_token_id = -1,
                      std::vector<int32_t> tool_opener_token_ids = {},
                      std::vector<std::string> tool_opener_prefixes = {})
        : schema_(std::move(schema)),
          vocab_(vocab),
          active_(schema_ != nullptr && schema_->valid),
          waiting_for_trigger_(wait_for_trigger && trigger_token_id >= 0),
          trigger_token_id_(trigger_token_id),
          tool_opener_token_ids_(std::move(tool_opener_token_ids)),
          tool_opener_prefixes_(std::move(tool_opener_prefixes)) {
        if (active_) {
            state_ = detail::initial_pda_state(*schema_);
            if (!tool_opener_token_ids_.empty() || !tool_opener_prefixes_.empty()) {
                branch_ = BranchState::Choice;
            }
        }
    }

    bool is_active() const { return active_; }
    bool is_constraining() const { return active_ && !waiting_for_trigger_; }
    int32_t trigger_token_id() const { return trigger_token_id_; }

    void configure_muse_header(int32_t start_id, int32_t msg_id, int32_t eom_id) {
        muse_mode_ = (msg_id >= 0);
        muse_start_id_ = start_id;
        muse_message_id_ = msg_id;
        muse_eom_id_ = eom_id;
        muse_in_header_ = muse_mode_;
        muse_hdr_buf_.clear();
        if (muse_mode_) {
            waiting_for_trigger_ = true;
            trigger_token_id_ = msg_id;
        }
    }

    bool is_accepting() const {
        if (!active_) return false;
        for (const auto& t : state_.threads) {
            if (detail::is_thread_accepting(t)) return true;
        }
        return false;
    }

    bool is_complete() const {
        if (!active_) return false;
        for (const auto& t : state_.threads) {
            if (detail::is_thread_complete(t)) return true;
        }
        return false;
    }

    bool accept_bytes(const std::string& bytes) {
        if (!active_) return false;
        detail::PdaState cur = state_;
        for (unsigned char c : bytes) {
            cur = detail::step_state_byte(*schema_, cur, c);
            if (cur.threads.empty()) return false;
        }
        state_ = std::move(cur);
        return true;
    }

    void on_token(int32_t token_id) {
        if (!active_) return;
        if (waiting_for_trigger_) {
            if (muse_mode_) {
                if ((muse_start_id_ >= 0 && token_id == muse_start_id_) ||
                    (muse_eom_id_ >= 0 && token_id == muse_eom_id_)) {
                    muse_in_header_ = true;
                    muse_hdr_buf_.clear();
                    return;
                }
                if (token_id == muse_message_id_) {
                    if (muse_hdr_buf_.find("to=self") == std::string::npos) {
                        waiting_for_trigger_ = false;
                    }
                    muse_in_header_ = false;
                    muse_hdr_buf_.clear();
                    return;
                }
                if (muse_in_header_ && vocab_) {
                    muse_hdr_buf_ += vocab_->token_bytes(token_id);
                }
                return;
            }
            if (branch_ == BranchState::Choice && is_tool_opener_token(token_id)) {
                release_to_tool_call();
                return;
            }
            if (token_id == trigger_token_id_) {
                waiting_for_trigger_ = false;
            }
            return;
        }
        if (branch_ == BranchState::Choice) {
            if (is_tool_opener_token(token_id)) {
                release_to_tool_call();
                return;
            }
            if (!vocab_) return;
            const std::string& bytes = vocab_->token_bytes(token_id);
            if (bytes.empty()) return;
            size_t ws = 0;
            while (ws < bytes.size() && detail::is_json_ws(static_cast<uint8_t>(bytes[ws]))) {
                ++ws;
            }
            if (ws == bytes.size()) {
                accept_bytes(bytes);
                return;
            }
            std::string rest = bytes.substr(ws);
            for (const auto& p : tool_opener_prefixes_) {
                if (rest.size() >= p.size() && rest.compare(0, p.size(), p) == 0) {
                    release_to_tool_call();
                    return;
                }
            }
            for (const auto& p : tool_opener_prefixes_) {
                if (rest.size() < p.size() && p.compare(0, rest.size(), rest) == 0) {
                    branch_ = BranchState::ToolPrefixMatch;
                    matched_tool_prefix_ = std::move(rest);
                    return;
                }
            }
            branch_ = BranchState::JsonLocked;
            accept_bytes(bytes);
            return;
        }
        if (branch_ == BranchState::ToolPrefixMatch) {
            if (!vocab_) return;
            const std::string& bytes = vocab_->token_bytes(token_id);
            if (bytes.empty()) return;
            matched_tool_prefix_ += bytes;
            for (const auto& p : tool_opener_prefixes_) {
                if (matched_tool_prefix_.size() >= p.size() &&
                    matched_tool_prefix_.compare(0, p.size(), p) == 0) {
                    release_to_tool_call();
                    return;
                }
            }
            for (const auto& p : tool_opener_prefixes_) {
                if (matched_tool_prefix_.size() < p.size() &&
                    p.compare(0, matched_tool_prefix_.size(), matched_tool_prefix_) == 0) {
                    return;
                }
            }
            release_to_tool_call();
            return;
        }
        if (!vocab_) return;
        const std::string& bytes = vocab_->token_bytes(token_id);
        if (bytes.empty()) return;
        accept_bytes(bytes);
    }

    void compute_allowed_mask(std::vector<uint64_t>& out_bits) const {
        if (!active_ || !vocab_ || !vocab_->ready()) {
            out_bits.clear();
            return;
        }
        const size_t nwords = vocab_->num_words();
        if (waiting_for_trigger_) {
            out_bits.assign(nwords, ~0ULL);
            return;
        }
        if (branch_ == BranchState::ToolPrefixMatch) {
            out_bits.assign(nwords, 0ULL);
            for (const auto& p : tool_opener_prefixes_) {
                if (matched_tool_prefix_.size() < p.size() &&
                    p.compare(0, matched_tool_prefix_.size(), matched_tool_prefix_) == 0) {
                    mark_prefix_matches_from(vocab_->full_trie(), vocab_->full_tok_ids(), 0, p,
                                             matched_tool_prefix_.size(), out_bits);
                }
            }
            ensure_non_empty_mask(out_bits);
            return;
        }
        if (branch_ == BranchState::Choice) {
            out_bits.assign(nwords, 0ULL);
            if (!is_complete()) {
                dfs_trie(vocab_->full_trie(), vocab_->full_tok_ids(), 0, state_, out_bits);
            }
            mark_choice_tool_openers(out_bits);
            if (is_accepting()) {
                add_stop_tokens(out_bits);
            }
            ensure_non_empty_mask(out_bits);
            return;
        }
        const uint64_t key = state_.hash();
        auto cit = mask_cache_.find(key);
        if (cit != mask_cache_.end() && cit->second.state == state_) {
            out_bits = cit->second.mask;
            return;
        }

        if (detail::is_pure_unbounded_string_state(*schema_, state_)) {
            out_bits = vocab_->pure_string_mask();
            dfs_trie(vocab_->non_pure_trie(), vocab_->non_pure_tok_ids(), 0, state_, out_bits);
        } else {
            out_bits.assign(nwords, 0ULL);
            if (!is_complete()) {
                dfs_trie(vocab_->full_trie(), vocab_->full_tok_ids(), 0, state_, out_bits);
            }
        }

        if (is_accepting()) {
            add_stop_tokens(out_bits);
        }
        ensure_non_empty_mask(out_bits);

        if (mask_cache_.size() < kJsonSchemaMaxMaskCache) {
            mask_cache_.emplace(key, CacheEntry{state_, out_bits});
        }
    }

    void apply_mask(float* logits, int vocab_size) const {
        if (!is_constraining() || !logits || vocab_size <= 0 || !vocab_ || !vocab_->ready()) return;
        std::vector<uint64_t> mask;
        compute_allowed_mask(mask);
        if (mask.empty()) return;
        const float neg_inf = -std::numeric_limits<float>::infinity();
        const size_t limit = std::min(static_cast<size_t>(vocab_size), vocab_->vocab_size());
        size_t i = 0;
        for (; i + 64 <= limit; i += 64) {
            uint64_t word = mask[i >> 6];
            if (word == ~0ULL) continue;
            if (word == 0ULL) {
                for (size_t k = 0; k < 64; ++k) logits[i + k] = neg_inf;
                continue;
            }
            for (size_t k = 0; k < 64; ++k) {
                if (((word >> k) & 1ULL) == 0ULL) {
                    logits[i + k] = neg_inf;
                }
            }
        }
        for (; i < limit; ++i) {
            if (((mask[i >> 6] >> (i & 63u)) & 1ULL) == 0ULL) {
                logits[i] = neg_inf;
            }
        }
        for (size_t j = limit; j < static_cast<size_t>(vocab_size); ++j) {
            logits[j] = neg_inf;
        }
    }

    static std::shared_ptr<const CompiledJsonSchema> compile_json_object() {
        static const std::shared_ptr<const CompiledJsonSchema> kCached = []() {
            std::string err;
            return compile_schema(json::parse("{\"type\":\"object\"}"), err);
        }();
        return kCached;
    }

    static std::shared_ptr<const CompiledJsonSchema> compile_schema(const json::Value& schema, std::string& out_err) {
        detail::JsonSchemaCompiler compiler(schema);
        return compiler.compile(out_err);
    }

private:
    enum class BranchState : uint8_t {
        JsonLocked,
        Choice,
        ToolPrefixMatch,
        Released
    };

    struct CacheEntry {
        detail::PdaState state;
        std::vector<uint64_t> mask;
    };

    bool is_tool_opener_token(int32_t tid) const {
        for (int32_t id : tool_opener_token_ids_) {
            if (id == tid) return true;
        }
        return false;
    }

    void release_to_tool_call() {
        branch_ = BranchState::Released;
        active_ = false;
        waiting_for_trigger_ = false;
    }

    void add_stop_tokens(std::vector<uint64_t>& out_bits) const {
        for (int32_t sid : vocab_->stop_tokens()) {
            if (sid >= 0 && static_cast<size_t>(sid) < vocab_->vocab_size()) {
                out_bits[static_cast<size_t>(sid) >> 6] |= (1ULL << (static_cast<size_t>(sid) & 63u));
            }
        }
    }

    void ensure_non_empty_mask(std::vector<uint64_t>& out_bits) const {
        for (uint64_t w : out_bits) {
            if (w != 0ULL) return;
        }
        add_stop_tokens(out_bits);
    }

    static void mark_node_tokens(const std::vector<JsonSchemaVocabIndex::TrieNode>& trie,
                                 const std::vector<int32_t>& tok_ids,
                                 uint32_t node_idx,
                                 std::vector<uint64_t>& out_bits) {
        const auto& n = trie[node_idx];
        for (uint32_t k = 0; k < n.tok_count; ++k) {
            int32_t tid = tok_ids[n.tok_start + k];
            out_bits[static_cast<size_t>(tid) >> 6] |= (1ULL << (static_cast<size_t>(tid) & 63u));
        }
    }

    static void mark_subtree_tokens(const std::vector<JsonSchemaVocabIndex::TrieNode>& trie,
                                    const std::vector<int32_t>& tok_ids,
                                    uint32_t node_idx,
                                    std::vector<uint64_t>& out_bits) {
        if (node_idx >= trie.size()) return;
        mark_node_tokens(trie, tok_ids, node_idx, out_bits);
        uint32_t child = trie[node_idx].first_child;
        while (child != 0) {
            mark_subtree_tokens(trie, tok_ids, child, out_bits);
            child = trie[child].next_sibling;
        }
    }

    static void mark_prefix_matches_from(const std::vector<JsonSchemaVocabIndex::TrieNode>& trie,
                                         const std::vector<int32_t>& tok_ids,
                                         uint32_t start_node,
                                         const std::string& target,
                                         size_t offset,
                                         std::vector<uint64_t>& out_bits) {
        uint32_t cur = start_node;
        for (size_t i = offset; i < target.size(); ++i) {
            uint8_t want = static_cast<uint8_t>(target[i]);
            uint32_t child = trie[cur].first_child;
            uint32_t found = 0;
            while (child != 0) {
                if (trie[child].byte_val == want) {
                    found = child;
                    break;
                }
                child = trie[child].next_sibling;
            }
            if (found == 0) return;
            cur = found;
            if (i + 1 == target.size()) {
                mark_subtree_tokens(trie, tok_ids, cur, out_bits);
            } else {
                mark_node_tokens(trie, tok_ids, cur, out_bits);
            }
        }
    }

    void mark_ws_prefixed_tool_openers(const std::vector<JsonSchemaVocabIndex::TrieNode>& trie,
                                       const std::vector<int32_t>& tok_ids,
                                       uint32_t node_idx,
                                       int ws_depth,
                                       std::vector<uint64_t>& out_bits) const {
        for (const auto& p : tool_opener_prefixes_) {
            mark_prefix_matches_from(trie, tok_ids, node_idx, p, 0, out_bits);
        }
        if (ws_depth >= 16) return;
        uint32_t child = trie[node_idx].first_child;
        while (child != 0) {
            if (detail::is_json_ws(trie[child].byte_val)) {
                mark_ws_prefixed_tool_openers(trie, tok_ids, child, ws_depth + 1, out_bits);
            }
            child = trie[child].next_sibling;
        }
    }

    void mark_choice_tool_openers(std::vector<uint64_t>& out_bits) const {
        for (int32_t tid : tool_opener_token_ids_) {
            if (tid >= 0 && static_cast<size_t>(tid) < vocab_->vocab_size()) {
                out_bits[static_cast<size_t>(tid) >> 6] |= (1ULL << (static_cast<size_t>(tid) & 63u));
            }
        }
        if (!tool_opener_prefixes_.empty() && !vocab_->full_trie().empty()) {
            mark_ws_prefixed_tool_openers(vocab_->full_trie(), vocab_->full_tok_ids(), 0, 0, out_bits);
        }
    }

    void dfs_trie(const std::vector<JsonSchemaVocabIndex::TrieNode>& trie,
                  const std::vector<int32_t>& tok_ids,
                  uint32_t node_idx,
                  const detail::PdaState& cur_state,
                  std::vector<uint64_t>& out_bits) const {
        if (node_idx >= trie.size()) return;
        uint32_t child = trie[node_idx].first_child;
        while (child != 0) {
            const auto& cn = trie[child];
            detail::PdaState next = detail::step_state_byte(*schema_, cur_state, cn.byte_val);
            if (!next.threads.empty()) {
                for (uint32_t k = 0; k < cn.tok_count; ++k) {
                    int32_t tid = tok_ids[cn.tok_start + k];
                    out_bits[static_cast<size_t>(tid) >> 6] |= (1ULL << (static_cast<size_t>(tid) & 63u));
                }
                if (cn.first_child != 0) {
                    dfs_trie(trie, tok_ids, child, next, out_bits);
                }
            }
            child = cn.next_sibling;
        }
    }

    std::shared_ptr<const CompiledJsonSchema> schema_;
    const JsonSchemaVocabIndex* vocab_ = nullptr;
    bool active_ = false;
    bool waiting_for_trigger_ = false;
    int32_t trigger_token_id_ = -1;
    bool muse_mode_ = false;
    int32_t muse_start_id_ = -1;
    int32_t muse_message_id_ = -1;
    int32_t muse_eom_id_ = -1;
    bool muse_in_header_ = false;
    std::string muse_hdr_buf_;
    BranchState branch_ = BranchState::JsonLocked;
    std::vector<int32_t> tool_opener_token_ids_;
    std::vector<std::string> tool_opener_prefixes_;
    std::string matched_tool_prefix_;
    detail::PdaState state_;
    mutable std::unordered_map<uint64_t, CacheEntry> mask_cache_;
};

inline bool parse_response_format(const json::Value& req, ResponseFormatConfig& out, std::string& out_err) {
    out = ResponseFormatConfig{};
    out_err.clear();
    if (!req.is_object() || !req.contains("response_format")) {
        return true;
    }
    const auto& rf = req["response_format"];
    if (rf.is_null()) {
        return true;
    }
    if (!rf.is_object()) {
        out_err = "response_format must be a JSON object";
        return false;
    }
    if (!rf.contains("type") || !rf["type"].is_string()) {
        out_err = "response_format.type must be a string";
        return false;
    }
    const std::string& t = rf["type"].str;
    if (t == "text") {
        out.type = ResponseFormatType::Text;
        return true;
    }
    if (t == "json_object") {
        out.type = ResponseFormatType::JsonObject;
        return true;
    }
    if (t == "json_schema") {
        if (!rf.contains("json_schema") || !rf["json_schema"].is_object()) {
            out_err = "response_format.json_schema must be an object";
            return false;
        }
        const auto& js = rf["json_schema"];
        if (js.contains("name")) {
            if (!js["name"].is_string() || js["name"].str.empty()) {
                out_err = "response_format.json_schema.name must be a non-empty string";
                return false;
            }
            out.schema_name = js["name"].str;
        }
        if (js.contains("strict")) {
            if (!js["strict"].is_bool()) {
                out_err = "response_format.json_schema.strict must be a boolean";
                return false;
            }
            out.strict = js["strict"].b;
        }
        if (!js.contains("schema") || !js["schema"].is_object()) {
            out_err = "response_format.json_schema.schema must be a JSON object";
            return false;
        }
        std::string compile_err;
        auto compiled = JsonSchemaMatcher::compile_schema(js["schema"], compile_err);
        if (!compiled) {
            out_err = "invalid response_format.json_schema.schema: " + compile_err;
            return false;
        }
        out.type = ResponseFormatType::JsonSchema;
        out.schema = js["schema"];
        return true;
    }
    out_err = "unsupported response_format.type: '" + t + "' (expected 'text', 'json_object', or 'json_schema')";
    return false;
}

inline bool prompt_opens_think_block(const Tokenizer& tok,
                                     const std::vector<int32_t>& prompt_ids,
                                     int32_t think_start,
                                     int32_t think_end) {
    if (prompt_ids.empty() || think_start < 0) return false;
    for (size_t i = prompt_ids.size(); i > 0; --i) {
        int32_t tid = prompt_ids[i - 1];
        if (tid == think_start) return true;
        if (think_end >= 0 && tid == think_end) return false;
        std::string piece = tok.decode_token(tid, false);
        bool all_ws = !piece.empty();
        for (unsigned char c : piece) {
            if (!detail::is_json_ws(c)) {
                all_ws = false;
                break;
            }
        }
        if (!all_ws) return false;
    }
    return false;
}

enum class ToolGrammarMode {
    JsonOnly,
    JsonOrToolCall,
    SkipJsonForToolCall
};

inline ToolGrammarMode resolve_tool_grammar_mode(const json::Value& req) {
    if (!req.is_object() || !req.contains("tools") || !req["tools"].is_array() || req["tools"].arr.empty()) {
        return ToolGrammarMode::JsonOnly;
    }
    if (req.contains("tool_choice") && !req["tool_choice"].is_null()) {
        const auto& tc = req["tool_choice"];
        if (tc.is_string()) {
            if (tc.str == "none") return ToolGrammarMode::JsonOnly;
            if (tc.str == "required") return ToolGrammarMode::SkipJsonForToolCall;
        } else if (tc.is_object()) {
            return ToolGrammarMode::SkipJsonForToolCall;
        }
    }
    return ToolGrammarMode::JsonOrToolCall;
}

inline void collect_tool_call_openers(const Tokenizer& tok,
                                      std::vector<int32_t>& out_token_ids,
                                      std::vector<std::string>& out_prefixes) {
    out_token_ids.clear();
    out_prefixes.clear();
    auto add_id = [&](int32_t id) {
        if (id >= 0 && std::find(out_token_ids.begin(), out_token_ids.end(), id) == out_token_ids.end()) {
            out_token_ids.push_back(id);
        }
    };
    auto add_prefix = [&](const std::string& p) {
        if (p.empty()) return;
        int32_t sp = tok.find_special_or_vocab(p, -1);
        if (sp >= 0) add_id(sp);
        if (std::find(out_prefixes.begin(), out_prefixes.end(), p) == out_prefixes.end()) {
            out_prefixes.push_back(p);
        }
    };
    add_id(tok.invoke_tool_id);
    if (tok.chat_format == ChatFormat::DeepSeek) {
        add_prefix("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "function_calls>");
        add_prefix("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " function_calls>");
        add_prefix("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" "calls>");
        add_prefix("<\xEF\xBD\x9C" "DSML\xEF\xBD\x9C" " calls>");
    }
}

inline std::unique_ptr<JsonSchemaMatcher> build_request_grammar_matcher(
    const ResponseFormatConfig& cfg,
    const JsonSchemaVocabIndex* vocab,
    const Tokenizer& tok,
    const std::vector<int32_t>& prompt_ids,
    std::string& out_err,
    bool allow_tool_call = false) {
    out_err.clear();
    if (cfg.type == ResponseFormatType::Text) {
        return nullptr;
    }
    std::shared_ptr<const CompiledJsonSchema> compiled;
    if (cfg.type == ResponseFormatType::JsonObject) {
        compiled = JsonSchemaMatcher::compile_json_object();
    } else if (cfg.type == ResponseFormatType::JsonSchema) {
        compiled = JsonSchemaMatcher::compile_schema(cfg.schema, out_err);
    }
    if (!compiled) {
        if (out_err.empty()) out_err = "failed to compile response_format schema";
        return nullptr;
    }
    bool wait_for_trigger = false;
    int32_t trigger_id = -1;
    const int32_t think_start = (tok.thinking_id >= 0) ? tok.thinking_id : tok.think_start_id;
    const int32_t think_end = (tok.thinking_end_id >= 0) ? tok.thinking_end_id : tok.think_end_id;
    if (think_end >= 0) {
        if (prompt_opens_think_block(tok, prompt_ids, think_start, think_end)) {
            wait_for_trigger = true;
            trigger_id = think_end;
        }
    } else if (tok.content_text_id >= 0) {
        if (prompt_ids.empty() || prompt_ids.back() != tok.content_text_id) {
            wait_for_trigger = true;
            trigger_id = tok.content_text_id;
        }
    }
    std::vector<int32_t> tool_ids;
    std::vector<std::string> tool_prefixes;
    if (allow_tool_call) {
        collect_tool_call_openers(tok, tool_ids, tool_prefixes);
    }
    auto matcher = std::make_unique<JsonSchemaMatcher>(
        std::move(compiled), vocab, wait_for_trigger, trigger_id,
        std::move(tool_ids), std::move(tool_prefixes));
    if (tok.chat_template == Tokenizer::ChatTemplate::MuseGlimmer && tok.muse_message_id >= 0 &&
        !tok.prompt_opens_muse_content(prompt_ids)) {
        matcher->configure_muse_header(tok.muse_start_id, tok.muse_message_id, tok.muse_eom_id);
    }
    return matcher;
}

}
