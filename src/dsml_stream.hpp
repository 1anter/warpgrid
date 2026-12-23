#pragma once

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <utility>
#include <vector>

namespace ink {

// Incremental streaming parser for DeepSeek DSML tool-call blocks:
//   <｜DSML｜ invoke name="foo">
//     <｜DSML｜ parameter name="a" string="true">hello</｜DSML｜ parameter>
//     <｜DSML｜ parameter name="b" string="false">42</｜DSML｜ parameter>
//   </｜DSML｜ invoke>
// Emits opening tool-call header immediately when the <invoke ...> tag closes,
// and streams JSON-escaped argument fragments as tokens arrive, holding back
// only a trailing prefix that could match a DSML closing tag (or an incomplete
// UTF-8 sequence inside a string parameter).
class DsmlStreamParser {
public:
    using OpenFn = std::function<void(size_t call_idx, const std::string& name)>;
    using ArgsDeltaFn = std::function<void(size_t call_idx, const std::string& json_frag)>;
    using CompleteFn = std::function<void(const std::string& name, const std::string& full_json_args)>;
    using AllowFn = std::function<bool(const std::string& name)>;

    DsmlStreamParser(AllowFn allow_fn, OpenFn open_fn, ArgsDeltaFn args_fn, CompleteFn complete_fn)
        : allow_fn_(std::move(allow_fn)),
          open_fn_(std::move(open_fn)),
          args_fn_(std::move(args_fn)),
          complete_fn_(std::move(complete_fn)) {}

    void reset(size_t next_call_idx) {
        buf_.clear();
        state_ = State::BetweenCalls;
        call_idx_ = next_call_idx;
        suppress_ = false;
        is_str_ = true;
        param_count_ = 0;
        cur_name_.clear();
        cur_param_name_.clear();
        cur_args_.clear();
        cur_param_raw_.clear();
        utf8_pending_.clear();
    }

    size_t next_call_idx() const { return call_idx_; }

    void feed(const std::string& piece) {
        if (piece.empty()) return;
        buf_ += piece;
        pump();
    }

    // Call when </｜DSML｜ calls> or EOS terminates the DSML block.
    // Any incomplete <invoke> is discarded (matching non-streaming parser).
    void finish() {
        buf_.clear();
        if (state_ != State::BetweenCalls) {
            state_ = State::BetweenCalls;
            cur_name_.clear();
            cur_param_name_.clear();
            cur_args_.clear();
            cur_param_raw_.clear();
            utf8_pending_.clear();
            suppress_ = false;
        }
    }

    static std::string escape_json_chars(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 8);
        for (unsigned char c : s) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) {
                        char hex[7];
                        std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                        out += hex;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        }
        return out;
    }

    static std::string quote_json_str(const std::string& s) {
        return "\"" + escape_json_chars(s) + "\"";
    }

private:
    enum class State { BetweenCalls, InInvoke, InParam };

    static std::string extract_attr(const std::string& tag, const std::string& key) {
        std::string pat = key + "=\"";
        size_t p = tag.find(pat);
        if (p == std::string::npos) return "";
        p += pat.size();
        size_t q = tag.find('"', p);
        if (q == std::string::npos) return "";
        return tag.substr(p, q - p);
    }

    static size_t find_pair(const std::string& s, const char* t1, const char* t2) {
        size_t p1 = s.find(t1);
        size_t p2 = s.find(t2);
        return std::min(p1, p2);
    }

    static size_t hold_prefix_len(const std::string& s, const char* const* tags, size_t ntags) {
        size_t lt = s.rfind('<');
        if (lt == std::string::npos) return 0;
        std::string tail = s.substr(lt);
        for (size_t i = 0; i < ntags; ++i) {
            size_t tlen = std::strlen(tags[i]);
            if (tail.size() < tlen && std::memcmp(tags[i], tail.data(), tail.size()) == 0) {
                return tail.size();
            }
        }
        return 0;
    }

    static std::string take_complete_utf8(std::string& pending) {
        if (pending.empty()) return "";
        size_t n = pending.size();
        size_t back = 0;
        // Walk back up to 3 continuation bytes (10xxxxxx).
        while (back < n && back < 3 &&
               (static_cast<unsigned char>(pending[n - 1 - back]) & 0xC0) == 0x80) {
            ++back;
        }
        if (back < n) {
            unsigned char lead = static_cast<unsigned char>(pending[n - 1 - back]);
            size_t need = 1;
            if ((lead & 0xE0) == 0xC0) need = 2;
            else if ((lead & 0xF0) == 0xE0) need = 3;
            else if ((lead & 0xF8) == 0xF0) need = 4;
            if (need > 1 && (back + 1) < need) {
                size_t cut = n - 1 - back;
                std::string ready = pending.substr(0, cut);
                pending.erase(0, cut);
                return ready;
            }
        }
        std::string ready;
        ready.swap(pending);
        return ready;
    }

    void emit_frag(const std::string& frag) {
        if (frag.empty()) return;
        cur_args_ += frag;
        if (!suppress_) args_fn_(call_idx_, frag);
    }

    void pump() {
        static const char* kInvOpen[] = {"<｜DSML｜ invoke", "<｜DSML｜invoke"};
        static const char* kInvClose[] = {"</｜DSML｜ invoke>", "</｜DSML｜invoke>"};
        static const char* kParOpen[] = {"<｜DSML｜ parameter", "<｜DSML｜parameter"};
        static const char* kParClose[] = {"</｜DSML｜ parameter>", "</｜DSML｜parameter>"};

        while (!buf_.empty()) {
            if (state_ == State::BetweenCalls) {
                size_t inv_s = find_pair(buf_, kInvOpen[0], kInvOpen[1]);
                if (inv_s == std::string::npos) {
                    size_t hold = hold_prefix_len(buf_, kInvOpen, 2);
                    buf_.erase(0, buf_.size() - hold);
                    break;
                }
                size_t inv_gt = buf_.find('>', inv_s);
                if (inv_gt == std::string::npos) {
                    if (inv_s > 0) buf_.erase(0, inv_s);
                    break;
                }
                std::string tag = buf_.substr(inv_s, inv_gt - inv_s + 1);
                buf_.erase(0, inv_gt + 1);
                cur_name_ = extract_attr(tag, "name");
                suppress_ = cur_name_.empty() || (allow_fn_ && !allow_fn_(cur_name_));
                param_count_ = 0;
                cur_args_ = "{";
                if (!suppress_) {
                    open_fn_(call_idx_, cur_name_);
                    args_fn_(call_idx_, "{");
                }
                state_ = State::InInvoke;
            } else if (state_ == State::InInvoke) {
                size_t ps = find_pair(buf_, kParOpen[0], kParOpen[1]);
                size_t ie = find_pair(buf_, kInvClose[0], kInvClose[1]);
                if (ie != std::string::npos && (ps == std::string::npos || ie < ps)) {
                    size_t close_gt = buf_.find('>', ie);
                    size_t adv = (close_gt == std::string::npos) ? buf_.size() : close_gt + 1;
                    buf_.erase(0, adv);
                    emit_frag("}");
                    if (!suppress_) {
                        complete_fn_(cur_name_, cur_args_);
                        ++call_idx_;
                    }
                    cur_name_.clear();
                    cur_args_.clear();
                    suppress_ = false;
                    state_ = State::BetweenCalls;
                } else if (ps != std::string::npos) {
                    size_t pgt = buf_.find('>', ps);
                    if (pgt == std::string::npos) {
                        if (ps > 0) buf_.erase(0, ps);
                        break;
                    }
                    std::string ptag = buf_.substr(ps, pgt - ps + 1);
                    buf_.erase(0, pgt + 1);
                    cur_param_name_ = extract_attr(ptag, "name");
                    std::string pstr = extract_attr(ptag, "string");
                    is_str_ = (pstr != "false");
                    cur_param_raw_.clear();
                    utf8_pending_.clear();
                    if (!cur_param_name_.empty()) {
                        std::string hdr;
                        if (param_count_ > 0) hdr.push_back(',');
                        hdr += quote_json_str(cur_param_name_);
                        hdr.push_back(':');
                        if (is_str_) hdr.push_back('"');
                        emit_frag(hdr);
                        ++param_count_;
                    }
                    state_ = State::InParam;
                } else {
                    size_t h1 = hold_prefix_len(buf_, kParOpen, 2);
                    size_t h2 = hold_prefix_len(buf_, kInvClose, 2);
                    size_t hold = std::max(h1, h2);
                    buf_.erase(0, buf_.size() - hold);
                    break;
                }
            } else { // State::InParam
                size_t pe = find_pair(buf_, kParClose[0], kParClose[1]);
                if (pe != std::string::npos) {
                    std::string chunk = buf_.substr(0, pe);
                    size_t close_gt = buf_.find('>', pe);
                    size_t adv = (close_gt == std::string::npos) ? buf_.size() : close_gt + 1;
                    buf_.erase(0, adv);
                    if (!cur_param_name_.empty()) {
                        if (is_str_) {
                            utf8_pending_ += chunk;
                            if (!utf8_pending_.empty()) {
                                emit_frag(escape_json_chars(utf8_pending_));
                                utf8_pending_.clear();
                            }
                            emit_frag("\"");
                        } else {
                            cur_param_raw_ += chunk;
                            if (!chunk.empty()) emit_frag(chunk);
                            if (cur_param_raw_.find_first_not_of(" \t\r\n") == std::string::npos) {
                                emit_frag("null");
                            }
                        }
                    }
                    cur_param_name_.clear();
                    cur_param_raw_.clear();
                    utf8_pending_.clear();
                    state_ = State::InInvoke;
                } else {
                    size_t hold = hold_prefix_len(buf_, kParClose, 2);
                    size_t emit_len = buf_.size() - hold;
                    if (emit_len > 0) {
                        std::string chunk = buf_.substr(0, emit_len);
                        buf_.erase(0, emit_len);
                        if (!cur_param_name_.empty()) {
                            if (is_str_) {
                                utf8_pending_ += chunk;
                                std::string ready = take_complete_utf8(utf8_pending_);
                                if (!ready.empty()) emit_frag(escape_json_chars(ready));
                            } else {
                                cur_param_raw_ += chunk;
                                emit_frag(chunk);
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    AllowFn allow_fn_;
    OpenFn open_fn_;
    ArgsDeltaFn args_fn_;
    CompleteFn complete_fn_;

    std::string buf_;
    State state_ = State::BetweenCalls;
    size_t call_idx_ = 0;
    bool suppress_ = false;
    bool is_str_ = true;
    int param_count_ = 0;
    std::string cur_name_;
    std::string cur_param_name_;
    std::string cur_args_;
    std::string cur_param_raw_;
    std::string utf8_pending_;
};

} // namespace ink
