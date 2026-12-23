#pragma once
#include "json.hpp"
#include "unicode_tables.hpp"
#include "deepseek_unicode_tables.hpp"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <initializer_list>
#include <queue>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace ink {

// ---------------------------------------------------------------------------
// Unicode character classes for the GGUF (tokenizer.ggml.pre) pre-tokenizers: \p{L}, \p{N}, \s, other.
// Compact sorted range tables (binary search) instead of a regex engine. Non-ASCII code points are letters
// unless listed as numbers / other (punctuation, symbols, combining marks, format, private use); coverage is
// exact for ASCII/Latin-1 and the common blocks (Latin, Greek, Cyrillic, Hebrew, Arabic, Devanagari, Bengali,
// Thai, CJK, general punctuation, symbols, emoji), approximate for the combining marks of other scripts.
// ---------------------------------------------------------------------------
namespace pretok {

enum CharClass : uint8_t { kOther = 0, kLetter = 1, kNumber = 2, kSpace = 3 };

struct CpRange { uint32_t lo, hi; };

// \p{N} (Nd, Nl, No) outside ASCII.
inline constexpr CpRange kNumberRanges[] = {
    {0x00B2, 0x00B3}, {0x00B9, 0x00B9}, {0x00BC, 0x00BE}, {0x0660, 0x0669}, {0x06F0, 0x06F9}, {0x07C0, 0x07C9},
    {0x0966, 0x096F}, {0x09E6, 0x09EF}, {0x09F4, 0x09F9}, {0x0A66, 0x0A6F}, {0x0AE6, 0x0AEF}, {0x0B66, 0x0B6F},
    {0x0B72, 0x0B77}, {0x0BE6, 0x0BF2}, {0x0C66, 0x0C6F}, {0x0C78, 0x0C7E}, {0x0CE6, 0x0CEF}, {0x0D58, 0x0D5E},
    {0x0D66, 0x0D78}, {0x0DE6, 0x0DEF}, {0x0E50, 0x0E59}, {0x0ED0, 0x0ED9}, {0x0F20, 0x0F33}, {0x1040, 0x1049},
    {0x1090, 0x1099}, {0x1369, 0x137C}, {0x16EE, 0x16F0}, {0x17E0, 0x17E9}, {0x17F0, 0x17F9}, {0x1810, 0x1819},
    {0x1946, 0x194F}, {0x19D0, 0x19DA}, {0x1A80, 0x1A89}, {0x1A90, 0x1A99}, {0x1B50, 0x1B59}, {0x1BB0, 0x1BB9},
    {0x1C40, 0x1C49}, {0x1C50, 0x1C59}, {0x2070, 0x2070}, {0x2074, 0x2079}, {0x2080, 0x2089}, {0x2150, 0x2182},
    {0x2185, 0x2189}, {0x2460, 0x249B}, {0x24EA, 0x24FF}, {0x2776, 0x2793}, {0x2CFD, 0x2CFD}, {0x3007, 0x3007},
    {0x3021, 0x3029}, {0x3038, 0x303A}, {0x3192, 0x3195}, {0x3220, 0x3229}, {0x3248, 0x324F}, {0x3251, 0x325F},
    {0x3280, 0x3289}, {0x32B1, 0x32BF}, {0xA620, 0xA629}, {0xA6E6, 0xA6EF}, {0xA830, 0xA835}, {0xA8D0, 0xA8D9},
    {0xA900, 0xA909}, {0xA9D0, 0xA9D9}, {0xA9F0, 0xA9F9}, {0xAA50, 0xAA59}, {0xABF0, 0xABF9}, {0xFF10, 0xFF19},
    {0x10107, 0x10133}, {0x1D7CE, 0x1D7FF}, {0x1F100, 0x1F10C}, {0x1FBF0, 0x1FBF9},
};

// Neither \p{L} nor \p{N} nor \s outside ASCII: controls, punctuation, symbols, marks, format, private use.
inline constexpr CpRange kOtherRanges[] = {
    {0x0080, 0x00A9}, {0x00AB, 0x00B1}, {0x00B4, 0x00B4}, {0x00B6, 0x00B8}, {0x00BB, 0x00BB}, {0x00BF, 0x00BF},
    {0x00D7, 0x00D7}, {0x00F7, 0x00F7}, {0x02C2, 0x02C5}, {0x02D2, 0x02DF}, {0x02E5, 0x02EB}, {0x02ED, 0x02ED},
    {0x02EF, 0x036F}, {0x0375, 0x0375}, {0x037E, 0x037E}, {0x0384, 0x0385}, {0x0387, 0x0387}, {0x03F6, 0x03F6},
    {0x0482, 0x0489}, {0x055A, 0x055F}, {0x0589, 0x058A}, {0x058D, 0x058F}, {0x0591, 0x05C7}, {0x05F3, 0x05F4},
    {0x0600, 0x061F}, {0x064B, 0x065F}, {0x066A, 0x066D}, {0x0670, 0x0670}, {0x06D4, 0x06D4}, {0x06D6, 0x06E4},
    {0x06E7, 0x06ED}, {0x06FD, 0x06FE}, {0x0700, 0x070F}, {0x0711, 0x0711}, {0x0730, 0x074A}, {0x0900, 0x0903},
    {0x093A, 0x093C}, {0x093E, 0x094F}, {0x0951, 0x0957}, {0x0962, 0x0965}, {0x0970, 0x0970}, {0x0981, 0x0983},
    {0x09BC, 0x09BC}, {0x09BE, 0x09CD}, {0x09D7, 0x09D7}, {0x09E2, 0x09E3}, {0x09F2, 0x09F3}, {0x09FA, 0x09FB},
    {0x0E31, 0x0E31}, {0x0E34, 0x0E3A}, {0x0E3F, 0x0E3F}, {0x0E47, 0x0E4F}, {0x0E5A, 0x0E5B}, {0x1AB0, 0x1AFF},
    {0x1DC0, 0x1DFF}, {0x200B, 0x2027}, {0x202A, 0x202E}, {0x2030, 0x205E}, {0x2060, 0x206F}, {0x207A, 0x207E},
    {0x208A, 0x208E}, {0x20A0, 0x20C0}, {0x20D0, 0x20F0}, {0x2100, 0x2101}, {0x2103, 0x2106}, {0x2108, 0x2109},
    {0x2114, 0x2114}, {0x2116, 0x2118}, {0x211E, 0x2123}, {0x2125, 0x2125}, {0x2127, 0x2127}, {0x2129, 0x2129},
    {0x212E, 0x212E}, {0x213A, 0x213B}, {0x2140, 0x2144}, {0x214A, 0x214D}, {0x214F, 0x214F}, {0x218A, 0x218B},
    {0x2190, 0x245F}, {0x249C, 0x24E9}, {0x2500, 0x2775}, {0x2794, 0x2BFF}, {0x2CE5, 0x2CEA}, {0x2CEF, 0x2CF1},
    {0x2CF9, 0x2CFC}, {0x2CFE, 0x2CFF}, {0x2E00, 0x2FFF}, {0x3001, 0x3004}, {0x3008, 0x3020}, {0x302A, 0x3030},
    {0x3036, 0x3037}, {0x303D, 0x303F}, {0x3099, 0x309C}, {0x30A0, 0x30A0}, {0x30FB, 0x30FB}, {0x3190, 0x3191},
    {0x3196, 0x319F}, {0x31C0, 0x31E3}, {0x3200, 0x321E}, {0x322A, 0x3247}, {0x3250, 0x3250}, {0x3260, 0x327F},
    {0x328A, 0x32B0}, {0x32C0, 0x33FF}, {0x4DC0, 0x4DFF}, {0xA490, 0xA4C6}, {0xA4FE, 0xA4FF}, {0xA60D, 0xA60F},
    {0xA66F, 0xA67E}, {0xA6F0, 0xA6F7}, {0xA700, 0xA716}, {0xA720, 0xA721}, {0xA789, 0xA78A}, {0xA828, 0xA82C},
    {0xA836, 0xA839}, {0xA874, 0xA877}, {0xD800, 0xF8FF}, {0xFB29, 0xFB29}, {0xFD3E, 0xFD3F}, {0xFDFC, 0xFDFF},
    {0xFE00, 0xFE6F}, {0xFEFF, 0xFEFF}, {0xFF01, 0xFF0F}, {0xFF1A, 0xFF20}, {0xFF3B, 0xFF40}, {0xFF5B, 0xFF65},
    {0xFFE0, 0xFFEE}, {0xFFF9, 0xFFFD}, {0x1D000, 0x1D24F}, {0x1F000, 0x1F0FF}, {0x1F10D, 0x1FAFF},
    {0x1FB00, 0x1FBEF}, {0xE0000, 0xE007F}, {0xE0100, 0xE01EF}, {0xF0000, 0x10FFFF},
};

template <size_t N>
inline bool in_ranges(const CpRange (&r)[N], uint32_t cp) {
    size_t lo = 0, hi = N;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        if (cp < r[mid].lo) hi = mid;
        else if (cp > r[mid].hi) lo = mid + 1;
        else return true;
    }
    return false;
}

// Unicode White_Space (what \s matches in the HF / llama.cpp pre-tokenizer regexes).
inline bool is_space(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0D) || cp == 0x20 || cp == 0x85 || cp == 0xA0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 || cp == 0x202F || cp == 0x205F ||
           cp == 0x3000;
}

inline uint8_t classify(uint32_t cp) {
    if (cp < 0x80) {
        if ((cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z')) return kLetter;
        if (cp >= '0' && cp <= '9') return kNumber;
        return is_space(cp) ? kSpace : kOther;
    }
    if (is_space(cp)) return kSpace;
    if (in_ranges(kNumberRanges, cp)) return kNumber;
    if (in_ranges(kOtherRanges, cp)) return kOther;
    return kLetter;
}

struct Cp {
    uint32_t cp;
    uint32_t off; // byte offset in the text
    uint8_t len;  // UTF-8 byte length (invalid bytes: 1, class other)
    uint8_t cls;
};

inline void decode_utf8(const std::string& s, std::vector<Cp>& out) {
    out.clear();
    out.reserve(s.size());
    const size_t n = s.size();
    for (size_t i = 0; i < n;) {
        const unsigned char c = (unsigned char)s[i];
        uint32_t cp = c;
        size_t len = 1;
        if (c >= 0xC2 && c <= 0xDF) { len = 2; cp = c & 0x1F; }
        else if (c >= 0xE0 && c <= 0xEF) { len = 3; cp = c & 0x0F; }
        else if (c >= 0xF0 && c <= 0xF4) { len = 4; cp = c & 0x07; }
        bool ok = c < 0x80 || len > 1;
        if (len > 1) {
            if (i + len > n) ok = false;
            for (size_t k = 1; ok && k < len; ++k) {
                const unsigned char cc = (unsigned char)s[i + k];
                if ((cc & 0xC0) != 0x80) ok = false;
                else cp = (cp << 6) | (cc & 0x3F);
            }
        }
        if (!ok) {
            out.push_back({0xFFFD, (uint32_t)i, 1, kOther});
            ++i;
            continue;
        }
        out.push_back({cp, (uint32_t)i, (uint8_t)len, classify(cp)});
        i += len;
    }
}

} // namespace pretok

enum class ChatFormat {
    Inkling,
    DeepSeek
};

// Native C++ Byte-Level BPE Tokenizer + Inkling Chat Template + Reasoning/Tool Parser
class Tokenizer {
public:
    // Split applied before byte-level BPE. Legacy is the Inkling2 / Qwen4 (tokenizer.json) splitter and the
    // default; the others reproduce llama.cpp's tokenizer.ggml.pre regexes exactly (for the classes above):
    //   Gpt2   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
    //   Llama3 (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|
    //          \s*[\r\n]+|\s+(?!\S)|\s+                               (+ ignore_merges: whole-word vocab hit)
    //   Smaug  the Llama3 regex without ignore_merges (smaug-bpe: SmolLM3, dbrx)
    //   Qwen2  the Llama3 regex with \p{N} (one digit per piece) (qwen2, deepseek-r1-qwen)
    //   SmolLM \p{N} pieces first, then the Gpt2 regex on the rest (smollm, starcoder, command-r, ...)
    enum class PreTokenizer { Legacy, Gpt2, Llama3, Smaug, Qwen2, SmolLM };
    PreTokenizer pre_tokenizer = PreTokenizer::Legacy;

    static const char* pre_tokenizer_name(PreTokenizer p) {
        switch (p) {
            case PreTokenizer::Legacy: return "legacy";
            case PreTokenizer::Gpt2: return "gpt2";
            case PreTokenizer::Llama3: return "llama3";
            case PreTokenizer::Smaug: return "llama3-regex";
            case PreTokenizer::Qwen2: return "qwen2";
            case PreTokenizer::SmolLM: return "smollm";
        }
        return "?";
    }

    // Map a GGUF tokenizer.ggml.pre value (llama.cpp names). Unknown values fall back to the Llama-3 regex
    // (without ignore_merges) and set *known = false; a missing value means llama.cpp's GPT-2 style default.
    static PreTokenizer pre_tokenizer_from_gguf(const std::string& pre, bool* known = nullptr) {
        auto any_of = [&](std::initializer_list<const char*> names) {
            for (const char* n : names) if (pre == n) return true;
            return false;
        };
        if (known) *known = true;
        if (any_of({"llama3", "llama-v3", "llama-bpe", "falcon3", "falcon-h1", "pixtral", "midm-2.0", "lfm2"}))
            return PreTokenizer::Llama3;
        if (any_of({"smaug-bpe", "dbrx"})) return PreTokenizer::Smaug;
        if (any_of({"qwen2", "deepseek-r1-qwen", "stablelm2", "megrez"})) return PreTokenizer::Qwen2;
        if (any_of({"smollm", "starcoder", "refact", "command-r", "codeshell", "exaone", "minerva-7b"}))
            return PreTokenizer::SmolLM;
        if (any_of({"gpt-2", "gpt2", "phi-2", "jina-es", "jina-de", "jina-v1-en", "jina-v2-es", "jina-v2-de",
                    "jina-v2-code", "roberta-bpe", "gigachat", "olmo", "mellum", "a.x-4.0", "default"}))
            return PreTokenizer::Gpt2;
        if (known) *known = false;
        return pre.empty() ? PreTokenizer::Gpt2 : PreTokenizer::Smaug;
    }

    static void pretokenize(PreTokenizer p, const std::string& text, std::vector<std::string>& pieces) {
        if (p == PreTokenizer::Legacy) {
            pretokenize_plain(text, pieces);
            return;
        }
        std::vector<pretok::Cp> cps;
        pretok::decode_utf8(text, cps);
        const size_t n = cps.size();
        if (p == PreTokenizer::SmolLM) {
            size_t b = 0;
            for (size_t i = 0; i <= n; ++i) {
                if (i < n && cps[i].cls != pretok::kNumber) continue;
                if (i > b) split_gpt2(text, cps, b, i, pieces);
                if (i < n) emit_piece(text, cps, i, i + 1, pieces);
                b = i + 1;
            }
            return;
        }
        if (p == PreTokenizer::Gpt2) split_gpt2(text, cps, 0, n, pieces);
        else split_llama3(text, cps, 0, n, p == PreTokenizer::Qwen2 ? 1 : 3, pieces);
    }

private:
    std::unordered_map<std::string, int32_t> vocab_;
    std::vector<std::string> id_to_token_;
    std::unordered_map<std::string, int32_t> merges_;
    std::vector<std::pair<std::string, int32_t>> special_tokens_;
    std::vector<std::pair<std::string, int32_t>> non_special_added_tokens_;
    std::unordered_map<int32_t, std::string> special_id_to_str_;
    std::unordered_map<int32_t, std::string> added_id_to_str_;
    bool ignore_merges_ = false;
    bool is_tekken_ = false;
    int32_t tekken_num_special_ = 0;
    std::unordered_map<std::string, int32_t> tekken_bytes_to_rank_;
    std::vector<std::string> tekken_id_to_bytes_;

    static std::string base64_decode(const std::string& in) {
        static const int8_t kDec[256] = {
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
            52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
            -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
            15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
            -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
            41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
            -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
        };
        std::string out;
        out.reserve((in.size() * 3) / 4);
        int val = 0, valb = -8;
        for (unsigned char c : in) {
            if (c == '=') break;
            int8_t d = kDec[c];
            if (d < 0) continue;
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((char)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    void tekken_bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        auto whole = tekken_bytes_to_rank_.find(piece);
        if (whole != tekken_bytes_to_rank_.end()) {
            out.push_back(tekken_num_special_ + whole->second);
            return;
        }
        const size_t n = piece.size();
        if (n == 1) {
            out.push_back(tekken_num_special_ + (int32_t)(unsigned char)piece[0]);
            return;
        }
        std::vector<size_t> pos(n + 1);
        std::vector<int32_t> prev(n), next(n);
        std::vector<uint32_t> ver(n, 0u);
        std::vector<uint8_t> alive(n, 1u);
        for (size_t i = 0; i < n; ++i) {
            pos[i] = i;
            prev[i] = (int32_t)i - 1;
            next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
        }
        pos[n] = n;
        auto span_end = [&](int32_t idx) -> size_t {
            int32_t nx = next[idx];
            return nx >= 0 ? pos[(size_t)nx] : n;
        };
        struct Cand {
            int32_t rank;
            int32_t left;
            uint32_t vl;
            uint32_t vr;
            bool operator>(const Cand& o) const {
                if (rank != o.rank) return rank > o.rank;
                return left > o.left;
            }
        };
        std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
        auto push_pair = [&](int32_t l) {
            if (l < 0 || !alive[(size_t)l]) return;
            int32_t r = next[(size_t)l];
            if (r < 0 || !alive[(size_t)r]) return;
            size_t b = pos[(size_t)l];
            size_t e = span_end(r);
            auto it = tekken_bytes_to_rank_.find(piece.substr(b, e - b));
            if (it != tekken_bytes_to_rank_.end()) {
                pq.push(Cand{it->second, l, ver[(size_t)l], ver[(size_t)r]});
            }
        };
        for (size_t i = 0; i + 1 < n; ++i) push_pair((int32_t)i);
        while (!pq.empty()) {
            Cand c = pq.top();
            pq.pop();
            int32_t l = c.left;
            if (!alive[(size_t)l] || ver[(size_t)l] != c.vl) continue;
            int32_t r = next[(size_t)l];
            if (r < 0 || !alive[(size_t)r] || ver[(size_t)r] != c.vr) continue;
            ver[(size_t)l]++;
            alive[(size_t)r] = 0u;
            int32_t nr = next[(size_t)r];
            next[(size_t)l] = nr;
            if (nr >= 0) prev[(size_t)nr] = l;
            if (prev[(size_t)l] >= 0) push_pair(prev[(size_t)l]);
            if (nr >= 0) push_pair(l);
        }
        for (int32_t cur = 0; cur >= 0; cur = next[(size_t)cur]) {
            if (!alive[(size_t)cur]) continue;
            size_t b = pos[(size_t)cur];
            size_t e = span_end(cur);
            std::string tok = piece.substr(b, e - b);
            auto it = tekken_bytes_to_rank_.find(tok);
            if (it != tekken_bytes_to_rank_.end()) {
                out.push_back(tekken_num_special_ + it->second);
            } else {
                for (unsigned char ch : tok) {
                    out.push_back(tekken_num_special_ + (int32_t)ch);
                }
            }
        }
    }

    // GPT-2 ByteLevel mapping: byte [0..255] <-> UTF-8 string
    std::string byte_to_u8_[256];
    std::unordered_map<std::string, uint8_t> u8_to_byte_;

    void init_byte_table() {
        std::vector<int> bs;
        for (int b = '!'; b <= '~'; ++b) bs.push_back(b);
        for (int b = 0xA1; b <= 0xAC; ++b) bs.push_back(b);
        for (int b = 0xAE; b <= 0xFF; ++b) bs.push_back(b);
        std::vector<int> cs = bs;
        int n = 0;
        for (int b = 0; b < 256; ++b) {
            if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
                bs.push_back(b);
                cs.push_back(256 + n);
                ++n;
            }
        }
        for (size_t i = 0; i < bs.size(); ++i) {
            int cp = cs[i];
            std::string u8;
            if (cp < 0x80) u8.push_back((char)cp);
            else {
                u8.push_back((char)(0xC0 | (cp >> 6)));
                u8.push_back((char)(0x80 | (cp & 0x3F)));
            }
            byte_to_u8_[bs[i]] = u8;
            u8_to_byte_[u8] = (uint8_t)bs[i];
        }
    }

    std::string bytes_to_bpe_str(const std::string& raw) const {
        std::string out;
        out.reserve(raw.size() * 2);
        for (unsigned char c : raw) out += byte_to_u8_[c];
        return out;
    }

    std::string bpe_str_to_bytes(const std::string& s) const {
        std::string out;
        out.reserve(s.size());
        size_t i = 0;
        while (i < s.size()) {
            unsigned char c = (unsigned char)s[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > s.size()) len = 1;
            std::string ch = s.substr(i, len);
            auto it = u8_to_byte_.find(ch);
            if (it != u8_to_byte_.end()) out.push_back((char)it->second);
            else out += ch;
            i += len;
        }
        return out;
    }

    void bpe_encode_piece(const std::string& piece, std::vector<int32_t>& out) const {
        if (piece.empty()) return;
        if (is_tekken_) {
            tekken_bpe_encode_piece(piece, out);
            return;
        }
        std::string bpe;
        if (is_spm_bpe()) {
            bpe.reserve(piece.size() * 2);
            for (char ch : piece) {
                if (ch == ' ') bpe += "\xE2\x96\x81";
                else bpe.push_back(ch);
            }
        } else {
            bpe = bytes_to_bpe_str(piece);
        }
        if (ignore_merges_ || pre_tokenizer == PreTokenizer::Llama3 ||
            (chat_template == ChatTemplate::Gemma4 && piece.find_first_not_of('\n') == std::string::npos)) {
            auto whole = vocab_.find(bpe);
            if (whole != vocab_.end()) {
                out.push_back(whole->second);
                return;
            }
        }
        // Split into UTF-8 symbols
        std::vector<std::string> syms;
        for (size_t i = 0; i < bpe.size(); ) {
            unsigned char c = (unsigned char)bpe[i];
            size_t len = 1;
            if ((c & 0xE0) == 0xC0) len = 2;
            else if ((c & 0xF0) == 0xE0) len = 3;
            else if ((c & 0xF8) == 0xF0) len = 4;
            if (i + len > bpe.size()) len = 1;
            syms.push_back(bpe.substr(i, len));
            i += len;
        }
        if (syms.size() == 1) {
            auto it = vocab_.find(syms[0]);
            if (it != vocab_.end()) {
                out.push_back(it->second);
                return;
            }
        }
        if (syms.size() > 1) {
            const size_t n = syms.size();
            std::vector<int32_t> prev(n), next(n);
            std::vector<uint32_t> ver(n, 0u);
            std::vector<uint8_t> alive(n, 1u);
            for (size_t i = 0; i < n; ++i) {
                prev[i] = (int32_t)i - 1;
                next[i] = (i + 1 < n) ? (int32_t)(i + 1) : -1;
            }
            struct Cand {
                int32_t rank;
                int32_t left;
                uint32_t vl;
                uint32_t vr;
                bool operator>(const Cand& o) const {
                    if (rank != o.rank) return rank > o.rank;
                    return left > o.left;
                }
            };
            std::priority_queue<Cand, std::vector<Cand>, std::greater<Cand>> pq;
            auto push_pair = [&](int32_t l) {
                if (l < 0 || !alive[l]) return;
                int32_t r = next[l];
                if (r < 0 || !alive[r]) return;
                std::string pair;
                pair.reserve(syms[l].size() + 1 + syms[r].size());
                pair.append(syms[l]);
                pair.push_back(' ');
                pair.append(syms[r]);
                auto it = merges_.find(pair);
                if (it != merges_.end()) {
                    pq.push(Cand{it->second, l, ver[l], ver[r]});
                }
            };
            for (size_t i = 0; i + 1 < n; ++i) push_pair((int32_t)i);
            while (!pq.empty()) {
                Cand c = pq.top();
                pq.pop();
                int32_t l = c.left;
                if (!alive[l] || ver[l] != c.vl) continue;
                int32_t r = next[l];
                if (r < 0 || !alive[r] || ver[r] != c.vr) continue;
                syms[l].append(syms[r]);
                ver[l]++;
                alive[r] = 0u;
                int32_t nr = next[r];
                next[l] = nr;
                if (nr >= 0) prev[nr] = l;
                if (prev[l] >= 0) push_pair(prev[l]);
                if (nr >= 0) push_pair(l);
            }
            std::vector<std::string> compacted;
            compacted.reserve(n);
            for (int32_t cur = 0; cur >= 0; cur = next[cur]) {
                if (alive[cur]) compacted.push_back(std::move(syms[cur]));
            }
            syms.swap(compacted);
        }
        for (const auto& s : syms) {
            auto it = vocab_.find(s);
            if (it != vocab_.end()) {
                out.push_back(it->second);
            } else if (is_spm_bpe()) {
                char buf[8];
                for (unsigned char b : s) {
                    std::snprintf(buf, sizeof(buf), "<0x%02X>", (unsigned)b);
                    auto bit = vocab_.find(buf);
                    if (bit != vocab_.end()) out.push_back(bit->second);
                }
            }
        }
    }

    // Qwen4 / Qwen3.5 exact tiktoken pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static uint32_t decode_utf8_cp(const std::string& s, size_t i, size_t& clen) {
        size_t n = s.size();
        unsigned char c0 = (unsigned char)s[i];
        if (c0 < 0x80) { clen = 1; return c0; }
        if ((c0 & 0xE0) == 0xC0 && i + 1 < n && ((unsigned char)s[i + 1] & 0xC0) == 0x80) {
            clen = 2;
            return ((uint32_t)(c0 & 0x1F) << 6) | (uint32_t)((unsigned char)s[i + 1] & 0x3F);
        }
        if ((c0 & 0xF0) == 0xE0 && i + 2 < n &&
            ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80) {
            clen = 3;
            return ((uint32_t)(c0 & 0x0F) << 12) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                   (uint32_t)((unsigned char)s[i + 2] & 0x3F);
        }
        if ((c0 & 0xF8) == 0xF0 && i + 3 < n &&
            ((unsigned char)s[i + 1] & 0xC0) == 0x80 && ((unsigned char)s[i + 2] & 0xC0) == 0x80 &&
            ((unsigned char)s[i + 3] & 0xC0) == 0x80) {
            clen = 4;
            return ((uint32_t)(c0 & 0x07) << 18) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                   ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) | (uint32_t)((unsigned char)s[i + 3] & 0x3F);
        }
        clen = 1;
        return c0;
    }

    static bool u_is_ws(uint32_t cp) {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' ||
               cp == 0x0085 || cp == 0x00A0 || cp == 0x1680 ||
               (cp >= 0x2000 && cp <= 0x200A) || cp == 0x2028 || cp == 0x2029 ||
               cp == 0x202F || cp == 0x205F || cp == 0x3000;
    }

    static bool u_is_number(uint32_t cp) { return unicode_is_number(cp); }
    static bool u_is_mark(uint32_t cp)   { return unicode_is_mark(cp); }
    static bool u_is_letter(uint32_t cp) { return unicode_is_letter(cp); }

public:
    static void pretokenize_qwen4(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto ascii_lower = [](char ch) -> char {
            return (ch >= 'A' && ch <= 'Z') ? (char)(ch + ('a' - 'A')) : ch;
        };
        auto is_lm = [](uint32_t cp) { return u_is_letter(cp) || u_is_mark(cp); };
        auto is_punct = [](uint32_t cp) { return !u_is_ws(cp) && !u_is_letter(cp) && !u_is_mark(cp) && !u_is_number(cp); };

        while (i < n) {
            // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
            if (text[i] == '\'' && i + 1 < n) {
                char c1 = ascii_lower(text[i + 1]);
                if (i + 2 < n) {
                    char c2 = ascii_lower(text[i + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        pieces.push_back(text.substr(i, 3));
                        i += 3;
                        continue;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    pieces.push_back(text.substr(i, 2));
                    i += 2;
                    continue;
                }
            }

            size_t clen = 0;
            uint32_t cp = decode_utf8_cp(text, i, clen);

            // 2. [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
            if (is_lm(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    size_t nlen = 0;
                    uint32_t ncp = decode_utf8_cp(text, j, nlen);
                    if (!is_lm(ncp)) break;
                    j += nlen;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }
            if (cp != '\r' && cp != '\n' && !u_is_number(cp) && i + clen < n) {
                size_t nlen = 0;
                uint32_t ncp = decode_utf8_cp(text, i + clen, nlen);
                if (is_lm(ncp)) {
                    size_t j = i + clen + nlen;
                    while (j < n) {
                        size_t mlen = 0;
                        uint32_t mcp = decode_utf8_cp(text, j, mlen);
                        if (!is_lm(mcp)) break;
                        j += mlen;
                    }
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            // 3. \p{N} (single digit)
            if (u_is_number(cp)) {
                pieces.push_back(text.substr(i, clen));
                i += clen;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            if (cp == ' ' && i + 1 < n) {
                size_t nlen = 0;
                uint32_t ncp = decode_utf8_cp(text, i + 1, nlen);
                if (is_punct(ncp)) {
                    size_t j = i + 1 + nlen;
                    while (j < n) {
                        size_t mlen = 0;
                        uint32_t mcp = decode_utf8_cp(text, j, mlen);
                        if (!is_punct(mcp)) break;
                        j += mlen;
                    }
                    while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            if (is_punct(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!is_punct(mcp)) break;
                    j += mlen;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
            if (u_is_ws(cp)) {
                size_t j = i;
                size_t last_nl_end = i;
                size_t last_ws_start = i;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!u_is_ws(mcp)) break;
                    last_ws_start = j;
                    j += mlen;
                    if (mcp == '\r' || mcp == '\n') last_nl_end = j;
                }
                if (last_nl_end > i) {
                    pieces.push_back(text.substr(i, last_nl_end - i));
                    i = last_nl_end;
                } else if (j == n) {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                } else if (last_ws_start > i) {
                    pieces.push_back(text.substr(i, last_ws_start - i));
                    i = last_ws_start;
                } else {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                }
                continue;
            }

            // Fallback (unreachable)
            pieces.push_back(text.substr(i, clen));
            i += clen;
        }
    }

    // Inkling-2-Mini / OpenAI o200k_base exact pre-tokenizer:
    // [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
    // |\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static void pretokenize_o200k(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto ascii_lower = [](char ch) -> char {
            return (ch >= 'A' && ch <= 'Z') ? (char)(ch + ('a' - 'A')) : ch;
        };
        auto is_lm = [](uint32_t cp) { return unicode_is_letter(cp) || unicode_is_mark(cp); };
        auto is_upper_cls = [&](uint32_t cp) { return is_lm(cp) && !unicode_is_lower(cp); };
        auto is_lower_cls = [&](uint32_t cp) { return is_lm(cp) && !unicode_is_upper_title(cp); };
        auto is_punct_o200k = [](uint32_t cp) { return !u_is_ws(cp) && !unicode_is_letter(cp) && !unicode_is_number(cp); };

        auto match_contraction = [&](size_t pos) -> size_t {
            if (pos < n && text[pos] == '\'' && pos + 1 < n) {
                char c1 = ascii_lower(text[pos + 1]);
                if (pos + 2 < n) {
                    char c2 = ascii_lower(text[pos + 2]);
                    if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                        return pos + 3;
                    }
                }
                if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
                    return pos + 2;
                }
            }
            return pos;
        };

        auto try_branch1 = [&](size_t p) -> size_t {
            size_t j = p;
            size_t last_l_end = 0;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_upper_cls(mcp)) break;
                j += mlen;
                if (is_lower_cls(mcp)) last_l_end = j;
            }
            size_t u_end = j;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_lower_cls(mcp)) break;
                j += mlen;
            }
            if (j > u_end) return match_contraction(j);
            if (last_l_end > p) return match_contraction(last_l_end);
            return 0;
        };

        auto try_branch2 = [&](size_t p) -> size_t {
            size_t j = p;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_upper_cls(mcp)) break;
                j += mlen;
            }
            if (j == p) return 0;
            while (j < n) {
                size_t mlen = 0;
                uint32_t mcp = decode_utf8_cp(text, j, mlen);
                if (!is_lower_cls(mcp)) break;
                j += mlen;
            }
            return match_contraction(j);
        };

        while (i < n) {
            size_t clen = 0;
            uint32_t cp = decode_utf8_cp(text, i, clen);
            bool can_prefix = (cp != '\r' && cp != '\n' && !unicode_is_letter(cp) && !unicode_is_number(cp));

            // 1. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|...)?
            size_t end = 0;
            if (can_prefix && i + clen < n) end = try_branch1(i + clen);
            if (!end) end = try_branch1(i);
            if (end) {
                pieces.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }

            // 2. [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|...)?
            if (can_prefix && i + clen < n) end = try_branch2(i + clen);
            if (!end) end = try_branch2(i);
            if (end) {
                pieces.push_back(text.substr(i, end - i));
                i = end;
                continue;
            }

            // 3. \p{N}{1,3}
            if (unicode_is_number(cp)) {
                size_t j = i + clen;
                int cnt = 1;
                while (j < n && cnt < 3) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!unicode_is_number(mcp)) break;
                    j += mlen;
                    ++cnt;
                }
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // 4.  ?[^\s\p{L}\p{N}]+[\r\n/]*
            if (cp == ' ' && i + 1 < n) {
                size_t nlen = 0;
                uint32_t ncp = decode_utf8_cp(text, i + 1, nlen);
                if (is_punct_o200k(ncp)) {
                    size_t j = i + 1 + nlen;
                    while (j < n) {
                        size_t mlen = 0;
                        uint32_t mcp = decode_utf8_cp(text, j, mlen);
                        if (!is_punct_o200k(mcp)) break;
                        j += mlen;
                    }
                    while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                    continue;
                }
            }
            if (is_punct_o200k(cp)) {
                size_t j = i + clen;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!is_punct_o200k(mcp)) break;
                    j += mlen;
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n' || text[j] == '/')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
                continue;
            }

            // 5. \s*[\r\n]+   6. \s+(?!\S)   7. \s+
            if (u_is_ws(cp)) {
                size_t j = i;
                size_t last_nl_end = i;
                size_t last_ws_start = i;
                while (j < n) {
                    size_t mlen = 0;
                    uint32_t mcp = decode_utf8_cp(text, j, mlen);
                    if (!u_is_ws(mcp)) break;
                    last_ws_start = j;
                    j += mlen;
                    if (mcp == '\r' || mcp == '\n') last_nl_end = j;
                }
                if (last_nl_end > i) {
                    pieces.push_back(text.substr(i, last_nl_end - i));
                    i = last_nl_end;
                } else if (j == n) {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                } else if (last_ws_start > i) {
                    pieces.push_back(text.substr(i, last_ws_start - i));
                    i = last_ws_start;
                } else {
                    pieces.push_back(text.substr(i, j - i));
                    i = j;
                }
                continue;
            }

            pieces.push_back(text.substr(i, clen));
            i += clen;
        }
    }

private:
    // ---- GGUF pre-tokenizers (see PreTokenizer); all helpers work on code points [b, e) ----
    static void emit_piece(const std::string& text, const std::vector<pretok::Cp>& c, size_t i, size_t j,
                           std::vector<std::string>& out) {
        const size_t end = (size_t)c[j - 1].off + c[j - 1].len;
        out.push_back(text.substr(c[i].off, end - c[i].off));
    }

    // Length (in code points) of an English contraction 's 't 're 've 'm 'll 'd at i, 0 when none.
    static size_t contraction_len(const std::vector<pretok::Cp>& c, size_t i, size_t e, bool icase) {
        if (c[i].cp != '\'') return 0;
        auto ch = [&](size_t k) -> uint32_t {
            if (k >= e) return 0;
            uint32_t cp = c[k].cp;
            return (icase && cp >= 'A' && cp <= 'Z') ? cp + 32 : cp;
        };
        const uint32_t a = ch(i + 1), b = ch(i + 2);
        if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
        if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
        return 0;
    }

    // Whitespace alternatives shared by both regex families: "\s+(?!\S)|\s+" (plus "\s*[\r\n]+" first
    // when crlf_first). Returns the end of the match starting at the whitespace code point i.
    static size_t match_space(const std::vector<pretok::Cp>& c, size_t i, size_t e, bool crlf_first) {
        size_t j = i;
        while (j < e && c[j].cls == pretok::kSpace) ++j;
        if (crlf_first) {
            for (size_t k = j; k > i; --k) {
                if (c[k - 1].cp == '\r' || c[k - 1].cp == '\n') return k; // greedy \s* then [\r\n]+
            }
        }
        if (j == e || j - i == 1) return j; // \s+(?!\S) at end of text, else plain \s+ for a single space
        return j - 1;                        // leave the last space to prefix the next word
    }

    static void split_gpt2(const std::string& text, const std::vector<pretok::Cp>& c, size_t b, size_t e,
                           std::vector<std::string>& out) {
        using namespace pretok;
        size_t i = b;
        while (i < e) {
            size_t j = i;
            if (size_t k = contraction_len(c, i, e, false)) {
                j = i + k;
            } else if (c[i].cls == kSpace && c[i].cp != ' ') {
                j = match_space(c, i, e, false);
            } else {
                // " ?\p{L}+ | ?\p{N}+ | ?[^\s\p{L}\p{N}]+": optional single space, then a run of one class
                const size_t s = (c[i].cp == ' ' && i + 1 < e && c[i + 1].cls != kSpace) ? i + 1 : i;
                if (c[s].cls == kSpace) {
                    j = match_space(c, i, e, false);
                } else {
                    const uint8_t cls = c[s].cls;
                    j = s + 1;
                    while (j < e && c[j].cls == cls) ++j;
                }
            }
            emit_piece(text, c, i, j, out);
            i = j;
        }
    }

    static void split_llama3(const std::string& text, const std::vector<pretok::Cp>& c, size_t b, size_t e,
                             int max_digits, std::vector<std::string>& out) {
        using namespace pretok;
        auto is_crlf = [&](size_t k) { return k < e && (c[k].cp == '\r' || c[k].cp == '\n'); };
        auto cls_at = [&](size_t k) -> int { return k < e ? (int)c[k].cls : -1; };
        size_t i = b;
        while (i < e) {
            size_t j = i;
            const uint8_t cls = c[i].cls;
            if (size_t k = contraction_len(c, i, e, true)) {
                j = i + k; // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            } else if (cls == kLetter || (cls != kNumber && !is_crlf(i) && cls_at(i + 1) == kLetter)) {
                j = cls == kLetter ? i + 1 : i + 2; // [^\r\n\p{L}\p{N}]?\p{L}+
                while (j < e && c[j].cls == kLetter) ++j;
            } else if (cls == kNumber) {
                j = i + 1; // \p{N}{1,max_digits}
                while (j < e && c[j].cls == kNumber && (int)(j - i) < max_digits) ++j;
            } else if (cls == kOther || (c[i].cp == ' ' && cls_at(i + 1) == kOther)) {
                j = cls == kOther ? i + 1 : i + 2; // " ?[^\s\p{L}\p{N}]+[\r\n]*"
                while (j < e && c[j].cls == kOther) ++j;
                while (is_crlf(j)) ++j;
            } else {
                j = match_space(c, i, e, true); // \s*[\r\n]+|\s+(?!\S)|\s+
            }
            emit_piece(text, c, i, j, out);
            i = j;
        }
    }

    // Simple GPT-4o / cl100k-style pre-tokenizer splitting ASCII words, numbers, punctuation, whitespace
    static void pretokenize_plain(const std::string& text, std::vector<std::string>& pieces) {
        size_t i = 0, n = text.size();
        auto is_letter = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c >= 0x80; };
        auto is_digit = [](unsigned char c) { return c >= '0' && c <= '9'; };
        auto is_ws = [](unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };

        while (i < n) {
            unsigned char c = (unsigned char)text[i];
            if (c == '\r' || c == '\n') {
                size_t j = i;
                while (j < n && (text[j] == '\r' || text[j] == '\n')) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (c == ' ' && i + 1 < n && is_letter((unsigned char)text[i + 1])) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_letter(c)) {
                size_t j = i + 1;
                while (j < n && is_letter((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_digit(c)) {
                size_t j = i + 1;
                while (j < n && is_digit((unsigned char)text[j]) && (j - i) < 3) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else if (is_ws(c)) {
                size_t j = i + 1;
                while (j < n && text[j] == c && !(j + 1 < n && !is_ws((unsigned char)text[j + 1]))) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            } else {
                size_t j = i + 1;
                while (j < n && !is_letter((unsigned char)text[j]) && !is_digit((unsigned char)text[j]) && !is_ws((unsigned char)text[j])) ++j;
                pieces.push_back(text.substr(i, j - i));
                i = j;
            }
        }
    }

    static size_t ds_decode_utf8(const std::string& s, size_t pos, uint32_t& cp) {
        unsigned char c = (unsigned char)s[pos];
        if (c < 0x80u) { cp = c; return 1; }
        if ((c & 0xE0u) == 0xC0u && pos + 1 < s.size() && ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(c & 0x1Fu) << 6) | (uint32_t)((unsigned char)s[pos + 1] & 0x3Fu);
            return 2;
        }
        if ((c & 0xF0u) == 0xE0u && pos + 2 < s.size() &&
            ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u && ((unsigned char)s[pos + 2] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(c & 0x0Fu) << 12) | ((uint32_t)((unsigned char)s[pos + 1] & 0x3Fu) << 6) |
                 (uint32_t)((unsigned char)s[pos + 2] & 0x3Fu);
            return 3;
        }
        if ((c & 0xF8u) == 0xF0u && pos + 3 < s.size() &&
            ((unsigned char)s[pos + 1] & 0xC0u) == 0x80u && ((unsigned char)s[pos + 2] & 0xC0u) == 0x80u &&
            ((unsigned char)s[pos + 3] & 0xC0u) == 0x80u) {
            cp = ((uint32_t)(c & 0x07u) << 18) | ((uint32_t)((unsigned char)s[pos + 1] & 0x3Fu) << 12) |
                 ((uint32_t)((unsigned char)s[pos + 2] & 0x3Fu) << 6) | (uint32_t)((unsigned char)s[pos + 3] & 0x3Fu);
            return 4;
        }
        cp = c;
        return 1;
    }

    static bool ds_is_ascii_punct(uint32_t cp) {
        return (cp >= 0x21u && cp <= 0x2Fu) || (cp >= 0x3Au && cp <= 0x40u) ||
               (cp >= 0x5Bu && cp <= 0x60u) || (cp >= 0x7Bu && cp <= 0x7Eu);
    }

    static bool ds_is_unicode_number(uint32_t cp) {
        if (cp < 0x80u) return cp >= '0' && cp <= '9';
        return (unicode_cat::classify_non_ascii(cp) & unicode_cat::kNumber) != 0u;
    }

    static bool ds_is_cjk_kana(uint32_t cp) {
        return (cp >= 0x4E00u && cp <= 0x9FA5u) || (cp >= 0x3040u && cp <= 0x309Fu) ||
               (cp >= 0x30A0u && cp <= 0x30FFu);
    }

    static bool ds_is_unicode_space(uint32_t cp) {
        if (cp < 0x80u) return cp == ' ' || (cp >= 0x09u && cp <= 0x0Du);
        return (unicode_cat::classify_non_ascii(cp) & unicode_cat::kSpace) != 0u;
    }

    static bool ds_is_unicode_mark(uint32_t cp) {
        if (cp < 0x80u) return false;
        return (unicode_cat::classify_non_ascii(cp) & unicode_cat::kMark) != 0u;
    }

    static bool ds_is_unicode_punct_or_sym(uint32_t cp) {
        if (cp < 0x80u) return ds_is_ascii_punct(cp);
        return (unicode_cat::classify_non_ascii(cp) & unicode_cat::kPunctSym) != 0u;
    }

    static bool ds_is_unicode_letter(uint32_t cp) {
        if (cp < 0x80u) return (cp >= 'A' && cp <= 'Z') || (cp >= 'a' && cp <= 'z');
        return (unicode_cat::classify_non_ascii(cp) & unicode_cat::kLetter) != 0u;
    }

    // DeepSeek-V4.1 pre_tokenizer Sequence:
    // 1. Split \p{N}{1,3} (Isolated)
    // 2. Split [\u4e00-\u9fa5\u3040-\u309f\u30a0-\u30ff]+ (Isolated)
    // 3. Split [ascii_punct][A-Za-z]+ | [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ |  ?[\p{P}\p{S}]+[\r\n]* | \s*[\r\n]+ | \s+(?!\S) | \s+ (Isolated)
    static void pretokenize_deepseek_step3(const std::string& s, std::vector<std::string>& pieces) {
        size_t i = 0, n = s.size();
        size_t unm_start = n;
        auto flush_unmatched = [&]() {
            if (unm_start < i) {
                pieces.push_back(s.substr(unm_start, i - unm_start));
                unm_start = n;
            }
        };
        while (i < n) {
            uint32_t cp0 = 0;
            size_t l0 = ds_decode_utf8(s, i, cp0);

            if (ds_is_ascii_punct(cp0) && i + l0 < n) {
                unsigned char c1 = (unsigned char)s[i + l0];
                if ((c1 >= 'A' && c1 <= 'Z') || (c1 >= 'a' && c1 <= 'z')) {
                    flush_unmatched();
                    size_t j = i + l0 + 1;
                    while (j < n) {
                        unsigned char cj = (unsigned char)s[j];
                        if ((cj >= 'A' && cj <= 'Z') || (cj >= 'a' && cj <= 'z')) ++j;
                        else break;
                    }
                    pieces.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            {
                bool can_prefix = (cp0 != '\r' && cp0 != '\n' && !ds_is_unicode_letter(cp0) && !ds_is_unicode_punct_or_sym(cp0));
                size_t start_lm = n;
                if (can_prefix && i + l0 < n) {
                    uint32_t cp1 = 0;
                    ds_decode_utf8(s, i + l0, cp1);
                    if (ds_is_unicode_letter(cp1) || ds_is_unicode_mark(cp1)) start_lm = i + l0;
                }
                if (start_lm == n && (ds_is_unicode_letter(cp0) || ds_is_unicode_mark(cp0))) {
                    start_lm = i;
                }
                if (start_lm != n) {
                    flush_unmatched();
                    size_t j = start_lm;
                    while (j < n) {
                        uint32_t cp = 0;
                        size_t len = ds_decode_utf8(s, j, cp);
                        if (ds_is_unicode_letter(cp) || ds_is_unicode_mark(cp)) j += len;
                        else break;
                    }
                    pieces.push_back(s.substr(i, j - i));
                    i = j;
                    continue;
                }
            }

            {
                size_t p3 = (cp0 == ' ') ? (i + 1) : i;
                if (p3 < n) {
                    uint32_t cp_p = 0;
                    size_t lp = ds_decode_utf8(s, p3, cp_p);
                    if (ds_is_unicode_punct_or_sym(cp_p)) {
                        flush_unmatched();
                        size_t j = p3 + lp;
                        while (j < n) {
                            uint32_t cp = 0;
                            size_t len = ds_decode_utf8(s, j, cp);
                            if (ds_is_unicode_punct_or_sym(cp)) j += len;
                            else break;
                        }
                        while (j < n && (s[j] == '\r' || s[j] == '\n')) ++j;
                        pieces.push_back(s.substr(i, j - i));
                        i = j;
                        continue;
                    }
                }
            }

            if (ds_is_unicode_space(cp0)) {
                flush_unmatched();
                size_t j = i + l0;
                size_t last_rn_end = (cp0 == '\r' || cp0 == '\n') ? j : 0;
                size_t last_sp_start = i;
                while (j < n) {
                    uint32_t cp = 0;
                    size_t len = ds_decode_utf8(s, j, cp);
                    if (!ds_is_unicode_space(cp)) break;
                    last_sp_start = j;
                    j += len;
                    if (cp == '\r' || cp == '\n') last_rn_end = j;
                }
                if (last_rn_end > i) {
                    pieces.push_back(s.substr(i, last_rn_end - i));
                    i = last_rn_end;
                } else if (j < n && last_sp_start > i) {
                    pieces.push_back(s.substr(i, last_sp_start - i));
                    i = last_sp_start;
                } else {
                    pieces.push_back(s.substr(i, j - i));
                    i = j;
                }
                continue;
            }

            if (unm_start == n) unm_start = i;
            i += l0;
        }
        flush_unmatched();
    }

    static void pretokenize_deepseek(const std::string& text, std::vector<std::string>& pieces) {
        std::vector<std::string> step1;
        size_t i = 0, n = text.size();
        size_t plain_start = 0;
        while (i < n) {
            uint32_t cp = 0;
            size_t len = ds_decode_utf8(text, i, cp);
            if (ds_is_unicode_number(cp)) {
                if (i > plain_start) step1.push_back(text.substr(plain_start, i - plain_start));
                size_t num_start = i;
                size_t j = i + len;
                int cnt = 1;
                while (cnt < 3 && j < n) {
                    uint32_t cp2 = 0;
                    size_t l2 = ds_decode_utf8(text, j, cp2);
                    if (!ds_is_unicode_number(cp2)) break;
                    j += l2;
                    ++cnt;
                }
                step1.push_back(text.substr(num_start, j - num_start));
                i = j;
                plain_start = j;
            } else {
                i += len;
            }
        }
        if (plain_start < n) step1.push_back(text.substr(plain_start));

        for (const auto& chunk : step1) {
            size_t ci = 0, cn = chunk.size(), cp_start = 0;
            while (ci < cn) {
                uint32_t cp = 0;
                size_t len = ds_decode_utf8(chunk, ci, cp);
                if (ds_is_cjk_kana(cp)) {
                    if (ci > cp_start) pretokenize_deepseek_step3(chunk.substr(cp_start, ci - cp_start), pieces);
                    size_t cjk_start = ci;
                    size_t j = ci + len;
                    while (j < cn) {
                        uint32_t cp2 = 0;
                        size_t l2 = ds_decode_utf8(chunk, j, cp2);
                        if (!ds_is_cjk_kana(cp2)) break;
                        j += l2;
                    }
                    pretokenize_deepseek_step3(chunk.substr(cjk_start, j - cjk_start), pieces);
                    ci = j;
                    cp_start = j;
                } else {
                    ci += len;
                }
            }
            if (cp_start < cn) pretokenize_deepseek_step3(chunk.substr(cp_start), pieces);
        }
    }

public:
    ChatFormat chat_format = ChatFormat::Inkling;
    int32_t think_start_id = -1;
    int32_t think_end_id = -1;
    // ChatML: Qwen2/2.5/3/3.5 (<|im_start|>...); DeepSeekR1: R1 / R1-Distill (<｜User｜>/<｜Assistant｜>);
    // Llama3: <|start_header_id|>...<|eot_id|>.
    enum class ChatTemplate { Inkling, Qwen4, Ergo, ChatML, DeepSeekR1, Llama3, Gemma4, MuseGlimmer, Mistral5 };
    ChatTemplate chat_template = ChatTemplate::Inkling;

    bool is_spm_bpe() const {
        return chat_template == ChatTemplate::Ergo || chat_template == ChatTemplate::Gemma4;
    }

    // True when the loaded vocabulary defines this exact token (special or BPE).
    // Used to pick a chat template that matches the checkpoint's protocol.
    bool has_token(const std::string& t) const { return find_special_or_vocab(t, -1) >= 0; }

    void select_qwen4_chat_template() {
        // Qwen4 wraps ChatML turns and prefills the reasoning delimiters.
        // HF tokenizers normally store these controls in added_tokens.
        const bool supported = has_token("<|im_start|>") && has_token("<|im_end|>") &&
                               has_token("<think>") && has_token("</think>");
        set_chat_template(supported ? ChatTemplate::Qwen4 : ChatTemplate::ChatML);
    }
    // ChatML thinking style: 0 = none (Qwen2/2.5), 1 = Qwen3 (model opens <think>), 2 = Qwen3.5 (prompt opens <think>)
    int chatml_think_mode = 0;
    int32_t bos_id = -1;      // prepended by DeepSeekR1 / Llama3 templates when >= 0
    std::string bos_text;     // textual BOS special token for those templates

    int32_t eos_id = 200006;         // <|content_model_end_sampling|> (or <|im_end|> for Qwen4)
    int32_t eos_alt_id = -1;         // <|endoftext|> for Qwen4
    int32_t end_message_id = 200008; // <|end_message|> (or <|im_end|> for Qwen4)
    int32_t thinking_id = 200007;    // <|content_thinking|> (or <think> for Qwen4)
    int32_t thinking_end_id = -1;    // </think> for Qwen4
    int32_t content_text_id = 200004;// <|content_text|>
    int32_t invoke_tool_id = 200012; // <|content_invoke_tool_json|>
    int32_t message_model_id = 200001;// <|message_model|>
    int32_t tool_call_end_id = -1;    // </tool_call> (Qwen4)
    int32_t tool_response_id = -1;
    int32_t image_token_id = 200054;
    int32_t muse_start_id = -1;
    int32_t muse_message_id = -1;
    int32_t muse_eom_id = -1;

    bool is_stop_token(int32_t id) const {
        return id == eos_id || (eos_alt_id >= 0 && id == eos_alt_id);
    }

    bool uses_think_tags() const {
        return chat_template == ChatTemplate::Qwen4 || chat_template == ChatTemplate::ChatML ||
               chat_template == ChatTemplate::DeepSeekR1 || chat_template == ChatTemplate::Ergo ||
               chat_template == ChatTemplate::Gemma4 || chat_template == ChatTemplate::Mistral5;
    }

    bool prompt_opens_muse_content(const std::vector<int32_t>& ids) const {
        return chat_template == ChatTemplate::MuseGlimmer &&
               muse_message_id >= 0 && !ids.empty() && ids.back() == muse_message_id;
    }

    bool prompt_opens_thinking(const std::vector<int32_t>& ids) const {
        if (ids.empty() || thinking_id < 0) return false;
        if (thinking_end_id >= 0 && ids.back() == thinking_end_id) return false;
        if (ids.back() == thinking_id) return true;
        if (chat_template == ChatTemplate::Qwen4) return false;
        if (chat_template == ChatTemplate::Gemma4) {
            for (size_t back = 1; back <= 4 && back < ids.size(); ++back) {
                if (ids[ids.size() - 1 - back] == thinking_id) {
                    std::string tail;
                    for (size_t j = ids.size() - back; j < ids.size(); ++j) tail += decode_token(ids[j], false);
                    return tail == "thought\n" || tail == "thought";
                }
            }
            return false;
        }
        if (ids.size() >= 2 && ids[ids.size() - 2] == thinking_id) {
            std::string tail = decode_token(ids.back(), false);
            return !tail.empty() && tail.find_first_not_of(" \t\r\n") == std::string::npos;
        }
        return false;
    }

    // Parse a raw tool-call payload according to the active chat template (XML or JSON).
    bool parse_tool_call(const std::string& raw, std::string& fname, std::string& fargs,
                         const json::Value* req_tools = nullptr) const;

    int32_t find_special_or_vocab(const std::string& s, int32_t fallback) const {
        for (const auto& sp : special_tokens_) {
            if (sp.first == s) return sp.second;
        }
        auto it = vocab_.find(s);
        if (it != vocab_.end()) return it->second;
        return fallback;
    }

    void set_chat_template(ChatTemplate tpl) {
        chat_template = tpl;
        if (tpl == ChatTemplate::ChatML || tpl == ChatTemplate::DeepSeekR1 || tpl == ChatTemplate::Llama3) {
            auto find_sp = [&](const std::string& s, int32_t fallback) { return find_special_or_vocab(s, fallback); };
            content_text_id = -1;
            message_model_id = -1;
            image_token_id = -1;
            thinking_id = find_sp("<think>", -1);
            thinking_end_id = find_sp("</think>", -1);
            invoke_tool_id = find_sp("<tool_call>", -1);
            tool_call_end_id = find_sp("</tool_call>", -1);
            if (tpl == ChatTemplate::ChatML) {
                eos_id = find_sp("<|im_end|>", eos_id);
                eos_alt_id = find_sp("<|endoftext|>", -1);
                bos_id = -1;
                bos_text.clear();
            } else if (tpl == ChatTemplate::DeepSeekR1) {
                const std::string bar = "\xEF\xBD\x9C"; // U+FF5C FULLWIDTH VERTICAL LINE
                const std::string sp = "\xE2\x96\x81";  // U+2581 LOWER ONE EIGHTH BLOCK
                bos_text = "<" + bar + "begin" + sp + "of" + sp + "sentence" + bar + ">";
                bos_id = find_sp(bos_text, -1);
                if (bos_id < 0) bos_text.clear();
                eos_id = find_sp("<" + bar + "end" + sp + "of" + sp + "sentence" + bar + ">", eos_id);
                eos_alt_id = find_sp("<|im_end|>", find_sp("<|eot_id|>", -1));
            } else {
                bos_text = "<|begin_of_text|>";
                bos_id = find_sp(bos_text, -1);
                if (bos_id < 0) bos_text.clear();
                eos_id = find_sp("<|eot_id|>", eos_id);
                eos_alt_id = find_sp("<|end_of_text|>", -1);
                thinking_id = -1;
                thinking_end_id = -1;
            }
            end_message_id = eos_id;
            return;
        }
        if (tpl == ChatTemplate::Qwen4) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                return find_special_or_vocab(s, fallback);
            };
            eos_id = find_sp("<|im_end|>", 248046);
            eos_alt_id = find_sp("<|endoftext|>", 248044);
            end_message_id = eos_id;
            thinking_id = find_sp("<think>", -1);
            thinking_end_id = find_sp("</think>", -1);
            content_text_id = -1;
            invoke_tool_id = find_sp("<tool_call>", -1);
            tool_call_end_id = find_sp("</tool_call>", -1);
            message_model_id = -1;
            image_token_id = find_sp("<|image_pad|>", 248056);
            return;
        }
        if (tpl == ChatTemplate::Ergo) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                return find_special_or_vocab(s, fallback);
            };
            eos_id = find_sp("<ctrl100>", 248);
            eos_alt_id = find_sp("<eos>", 1);
            end_message_id = eos_id;
            thinking_id = find_sp("<ctrl1>", -1);
            thinking_end_id = find_sp("<ctrl2>", -1);
            content_text_id = -1;
            invoke_tool_id = find_sp("<ctrl3>", -1);
            tool_call_end_id = find_sp("<ctrl4>", -1);
            message_model_id = -1;
            return;
        }
        if (tpl == ChatTemplate::Gemma4) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                return find_special_or_vocab(s, fallback);
            };
            bos_text = "<bos>";
            bos_id = find_sp(bos_text, 2);
            eos_id = find_sp("<turn|>", 106);
            eos_alt_id = find_sp("<eos>", 1);
            end_message_id = eos_id;
            thinking_id = find_sp("<|channel>", 100);
            thinking_end_id = find_sp("<channel|>", 101);
            content_text_id = -1;
            invoke_tool_id = find_sp("<|tool_call>", 48);
            tool_call_end_id = find_sp("<tool_call|>", 49);
            tool_response_id = find_sp("<|tool_response>", 50);
            message_model_id = -1;
            image_token_id = find_sp("<|image|>", -1);
            return;
        }
        if (tpl == ChatTemplate::MuseGlimmer) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                return find_special_or_vocab(s, fallback);
            };
            bos_text = "<|begin_of_text|>";
            bos_id = find_sp(bos_text, 200000);
            eos_id = find_sp("<|eot|>", 200008);
            eos_alt_id = find_sp("<|end_of_text|>", 200001);
            end_message_id = eos_id;
            thinking_id = -1;
            thinking_end_id = -1;
            content_text_id = -1;
            invoke_tool_id = -1;
            tool_call_end_id = -1;
            tool_response_id = -1;
            message_model_id = -1;
            image_token_id = -1;
            muse_start_id = find_sp("<|start|>", 200022);
            muse_message_id = find_sp("<|message|>", 200023);
            muse_eom_id = find_sp("<|eom|>", 200007);
        }
        if (tpl == ChatTemplate::Mistral5) {
            auto find_sp = [&](const std::string& s, int32_t fallback) -> int32_t {
                return find_special_or_vocab(s, fallback);
            };
            bos_text = "<s>";
            bos_id = find_sp(bos_text, 1);
            eos_id = find_sp("</s>", 2);
            eos_alt_id = -1;
            end_message_id = eos_id;
            thinking_id = find_sp("[THINK]", -1);
            thinking_end_id = find_sp("[/THINK]", -1);
            content_text_id = -1;
            invoke_tool_id = find_sp("[TOOL_CALLS]", -1);
            tool_call_end_id = -1;
            tool_response_id = find_sp("[TOOL_RESULTS]", -1);
            message_model_id = -1;
            image_token_id = find_sp("[IMG]", 10);
        }
    }

    void load(const std::string& path) {
        init_byte_table();
        std::ifstream f(path);
        if (!f) throw std::runtime_error("Cannot open tokenizer.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto root = json::parse(ss.str());

        const auto& model_obj = root["model"];
        ignore_merges_ = model_obj.contains("ignore_merges") && model_obj["ignore_merges"].is_bool() &&
                         model_obj["ignore_merges"].as_bool();
        const auto& vocab = model_obj["vocab"];
        int32_t max_id = 0;
        for (const auto& kv : vocab.obj) {
            int32_t id = kv.second.as_int();
            vocab_[kv.first] = id;
            if (id > max_id) max_id = id;
        }
        const auto& added = root["added_tokens"];
        for (const auto& tok : added.arr) {
            int32_t id = tok["id"].as_int();
            std::string content = tok["content"].as_str();
            bool is_special = tok.contains("special") ? tok["special"].as_bool(false) : true;
            special_tokens_.push_back({content, id});
            if (is_special) {
                special_id_to_str_[id] = content;
            } else {
                added_id_to_str_[id] = content;
                if (!content.empty()) non_special_added_tokens_.push_back({content, id});
            }
            if (id > max_id) max_id = id;
            if (content == "<|content_model_end_sampling|>") eos_id = id;
            else if (content == "<|end_message|>") end_message_id = id;
            else if (content == "<|content_thinking|>") thinking_id = id;
            else if (content == "<|content_text|>") content_text_id = id;
            else if (content == "<|content_invoke_tool_json|>") invoke_tool_id = id;
            else if (content == "<|message_model|>") message_model_id = id;
            else if (content == "<|unused_200054|>" || content == "<｜deepseek_image｜>") image_token_id = id;
        }
        // Sort special tokens longest-first for greedy matching
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        std::sort(non_special_added_tokens_.begin(), non_special_added_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        id_to_token_.resize((size_t)max_id + 1);
        for (const auto& kv : vocab_) id_to_token_[kv.second] = kv.first;
        for (const auto& kv : added_id_to_str_) id_to_token_[kv.first] = kv.second;
        for (const auto& kv : special_id_to_str_) id_to_token_[kv.first] = kv.second;

        const auto& merges = root["model"]["merges"];
        merges_.reserve(merges.arr.size() * 2);
        for (size_t i = 0; i < merges.arr.size(); ++i) {
            if (merges.arr[i].is_string()) {
                merges_[merges.arr[i].as_str()] = (int32_t)i;
            } else if (merges.arr[i].is_array() && merges.arr[i].arr.size() == 2) {
                merges_[merges.arr[i].arr[0].as_str() + " " + merges.arr[i].arr[1].as_str()] = (int32_t)i;
            }
        }
        fprintf(stderr, "[warpgrid] Loaded tokenizer: %zu vocab, %zu merges, %zu special tokens\n",
                vocab_.size(), merges_.size(), special_tokens_.size());
    }

    void load_tekken(const std::string& path) {
        init_byte_table();
        vocab_.clear();
        merges_.clear();
        special_tokens_.clear();
        non_special_added_tokens_.clear();
        special_id_to_str_.clear();
        added_id_to_str_.clear();
        tekken_bytes_to_rank_.clear();
        tekken_id_to_bytes_.clear();
        is_tekken_ = true;

        std::ifstream f(path, std::ios::binary);
        if (!f) throw std::runtime_error("Cannot open tekken.json: " + path);
        std::stringstream ss;
        ss << f.rdbuf();
        auto root = json::parse(ss.str());
        if (!root.is_object()) throw std::runtime_error("tekken.json root is not an object");

        const auto& cfg = root["config"];
        tekken_num_special_ = cfg.is_object() ? cfg["default_num_special_tokens"].as_int(1000) : 1000;
        int32_t default_vocab_size = cfg.is_object() ? cfg["default_vocab_size"].as_int(0) : 0;
        int32_t max_rank = (default_vocab_size > tekken_num_special_) ? (default_vocab_size - tekken_num_special_) : -1;
        int32_t max_id = tekken_num_special_ > 0 ? (tekken_num_special_ - 1) : 0;

        if (root.contains("special_tokens") && root["special_tokens"].is_array()) {
            for (const auto& sp : root["special_tokens"].arr) {
                if (!sp.is_object()) continue;
                int32_t rank = sp["rank"].as_int(-1);
                if (rank < 0) continue;
                std::string s = sp.contains("token_str") && sp["token_str"].is_string() ? sp["token_str"].as_str() : "";
                bool is_ctrl = sp.contains("is_control") ? sp["is_control"].as_bool(true) : true;
                if (!s.empty()) {
                    special_tokens_.push_back({s, rank});
                    if (is_ctrl) {
                        special_id_to_str_[rank] = s;
                    } else {
                        added_id_to_str_[rank] = s;
                        non_special_added_tokens_.push_back({s, rank});
                    }
                }
                if (rank > max_id) max_id = rank;
            }
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        std::sort(non_special_added_tokens_.begin(), non_special_added_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        if (root.contains("vocab") && root["vocab"].is_array()) {
            const auto& v = root["vocab"].arr;
            tekken_bytes_to_rank_.reserve(v.size() * 2);
            for (const auto& entry : v) {
                if (!entry.is_object()) continue;
                int32_t rank = entry["rank"].as_int(-1);
                if (rank < 0) continue;
                if (max_rank > 0 && rank >= max_rank) continue;
                std::string raw = entry.contains("token_bytes") && entry["token_bytes"].is_string()
                    ? base64_decode(entry["token_bytes"].as_str()) : "";
                int32_t id = tekken_num_special_ + rank;
                if (id > max_id) max_id = id;
                if (!raw.empty() && tekken_bytes_to_rank_.find(raw) == tekken_bytes_to_rank_.end()) {
                    tekken_bytes_to_rank_[raw] = rank;
                }
                if ((size_t)id >= tekken_id_to_bytes_.size()) {
                    tekken_id_to_bytes_.resize((size_t)id + 1);
                }
                tekken_id_to_bytes_[(size_t)id] = std::move(raw);
            }
        }
        id_to_token_.resize((size_t)max_id + 1);
        for (const auto& kv : special_id_to_str_) {
            if (kv.first >= 0 && (size_t)kv.first < id_to_token_.size()) id_to_token_[(size_t)kv.first] = kv.second;
        }
        for (const auto& kv : added_id_to_str_) {
            if (kv.first >= 0 && (size_t)kv.first < id_to_token_.size()) id_to_token_[(size_t)kv.first] = kv.second;
        }
        for (size_t id = (size_t)tekken_num_special_; id < tekken_id_to_bytes_.size(); ++id) {
            id_to_token_[id] = tekken_id_to_bytes_[id];
        }
        pre_tokenizer = PreTokenizer::Legacy;
        if (cfg.is_object() && cfg.contains("pattern") && cfg["pattern"].is_string()) {
            const std::string& pat = cfg["pattern"].as_str();
            if (pat.find("'s|'t") != std::string::npos) {
                if (pat.find("\\p{N}{1,3}") == std::string::npos && pat.find("\\p{N}+") == std::string::npos &&
                    pat.find("\\p{N}") != std::string::npos) {
                    pre_tokenizer = PreTokenizer::Qwen2;
                } else {
                    pre_tokenizer = PreTokenizer::Llama3;
                }
            } else if (pat.find("\\p{N}{1,3}") == std::string::npos && pat.find("\\p{N}+") == std::string::npos &&
                       pat.find("\\p{N}") != std::string::npos) {
                pre_tokenizer = PreTokenizer::Qwen2;
            }
        }
        fprintf(stderr, "[warpgrid] Loaded tekken tokenizer: %zu vocab, %zu special tokens (offset=%d)\n",
                tekken_bytes_to_rank_.size(), special_tokens_.size(), tekken_num_special_);
    }

    // Byte-level BPE from GGUF metadata (tokenizer.ggml.model == "gpt2"): tokens[i] is id i,
    // token_types (llama.cpp: 1 normal, 2 unknown, 3 control, 4 user-defined, 5 unused, 6 byte) marks
    // control/user-defined tokens as specials; merges are "a b" strings in rank order.
    void load_from_vocab(const std::vector<std::string>& tokens, const std::vector<double>* token_types,
                         const std::vector<std::string>& merges, bool quiet = false) {
        init_byte_table();
        vocab_.clear();
        merges_.clear();
        special_tokens_.clear();
        non_special_added_tokens_.clear();
        special_id_to_str_.clear();
        vocab_.reserve(tokens.size() * 2);
        for (size_t i = 0; i < tokens.size(); ++i) {
            const std::string& t = tokens[i];
            int tt = (token_types && i < token_types->size()) ? (int)(*token_types)[i] : 1;
            bool special = (tt == 3 || tt == 4);
            // Without types, treat "<|...|>" style tokens as specials (best effort).
            if (!token_types && t.size() > 4 && t.compare(0, 2, "<|") == 0 && t.compare(t.size() - 2, 2, "|>") == 0) special = true;
            if (special && !t.empty()) {
                special_tokens_.push_back({t, (int32_t)i});
                special_id_to_str_[(int32_t)i] = t;
            }
            vocab_.emplace(t, (int32_t)i);
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
        id_to_token_ = tokens;
        merges_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) merges_.emplace(merges[i], (int32_t)i);
        if (!quiet) {
            fprintf(stderr, "[warpgrid] Loaded GGUF tokenizer: %zu vocab, %zu merges, %zu special tokens\n",
                    vocab_.size(), merges_.size(), special_tokens_.size());
        }
    }

    void load_from_vectors(
        const std::vector<std::string>& tokens,
        const std::vector<std::string>& merges,
        const std::vector<int32_t>& token_types,
        int32_t bos,
        int32_t eos,
        ChatFormat fmt = ChatFormat::DeepSeek) {
        init_byte_table();
        vocab_.clear();
        merges_.clear();
        special_tokens_.clear();
        non_special_added_tokens_.clear();
        special_id_to_str_.clear();
        added_id_to_str_.clear();
        id_to_token_.assign(tokens.size(), "");

        chat_format = fmt;
        bos_id = bos;
        eos_id = eos;
        eos_alt_id = -1;
        end_message_id = -1;
        thinking_id = -1;
        thinking_end_id = -1;
        content_text_id = -1;
        invoke_tool_id = -1;
        message_model_id = -1;
        think_start_id = -1;
        think_end_id = -1;
        image_token_id = -1;

        vocab_.reserve(tokens.size() * 2);
        for (size_t i = 0; i < tokens.size(); ++i) {
            int32_t id = (int32_t)i;
            const std::string& t = tokens[i];
            id_to_token_[i] = t;
            int32_t ttype = (i < token_types.size()) ? token_types[i] : 1;
            bool is_special = (ttype == 3 || ttype == 4);
            if (is_special) {
                special_tokens_.push_back({t, id});
                special_id_to_str_[id] = t;
            } else {
                vocab_[t] = id;
            }
            if (t == "<think>") think_start_id = id;
            else if (t == "</think>") think_end_id = id;
            else if (t == "<｜begin▁of▁sentence｜>" && bos_id < 0) bos_id = id;
            else if (t == "<｜end▁of▁sentence｜>" && eos_id < 0) eos_id = id;
            else if (t == "<｜deepseek_image｜>") image_token_id = id;
        }
        std::sort(special_tokens_.begin(), special_tokens_.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        merges_.reserve(merges.size() * 2);
        for (size_t i = 0; i < merges.size(); ++i) {
            merges_[merges[i]] = (int32_t)i;
        }
        fprintf(stderr, "[warpgrid] Loaded GGUF tokenizer: %zu vocab, %zu merges, %zu special tokens\n",
                vocab_.size(), merges_.size(), special_tokens_.size());
    }

    void configure_deepseek_format() {
        chat_format = ChatFormat::DeepSeek;
        bos_id = 0;
        eos_id = 1;
        eos_alt_id = -1;
        end_message_id = -1;
        thinking_id = -1;
        thinking_end_id = -1;
        content_text_id = -1;
        invoke_tool_id = -1;
        message_model_id = -1;
        think_start_id = -1;
        think_end_id = -1;
        image_token_id = -1;
        auto resolve = [&](const std::string& tok) -> int32_t {
            for (const auto& sp : special_tokens_) {
                if (sp.first == tok) return sp.second;
            }
            auto it = vocab_.find(tok);
            return it != vocab_.end() ? it->second : -1;
        };
        int32_t b = resolve("<｜begin▁of▁sentence｜>");
        int32_t e = resolve("<｜end▁of▁sentence｜>");
        if (b >= 0) bos_id = b;
        if (e >= 0) eos_id = e;
        think_start_id = resolve("<think>");
        think_end_id = resolve("</think>");
        image_token_id = resolve("<｜deepseek_image｜>");
    }

    void encode_gemma4_chunk(const std::string& chunk, std::vector<int32_t>& ids) const {
        size_t i = 0;
        while (i < chunk.size()) {
            const bool is_nl = (chunk[i] == '\n');
            size_t j = i + 1;
            while (j < chunk.size() && ((chunk[j] == '\n') == is_nl)) ++j;
            bpe_encode_piece(chunk.substr(i, j - i), ids);
            i = j;
        }
    }

    void encode_into(const std::string& text, std::vector<int32_t>& ids, bool allow_special = true) const {
        if (text.empty()) return;
        const auto& match_tokens = allow_special ? special_tokens_ : non_special_added_tokens_;
        if (match_tokens.empty()) {
            if (chat_template == ChatTemplate::Ergo) {
                bpe_encode_piece(text, ids);
                return;
            }
            if (chat_template == ChatTemplate::Gemma4) {
                encode_gemma4_chunk(text, ids);
                return;
            }
            std::vector<std::string> pieces;
            if (chat_format == ChatFormat::DeepSeek) pretokenize_deepseek(text, pieces);
            else if (pre_tokenizer != PreTokenizer::Legacy) pretokenize(pre_tokenizer, text, pieces);
            else if (chat_template == ChatTemplate::Qwen4) pretokenize_qwen4(text, pieces);
            else pretokenize_o200k(text, pieces);
            for (const auto& pc : pieces) bpe_encode_piece(pc, ids);
            return;
        }
        size_t pos = 0;
        while (pos < text.size()) {
            size_t next_pos = std::string::npos;
            int32_t next_id = -1;
            size_t next_len = 0;
            for (const auto& sp : match_tokens) {
                if (sp.first.empty()) continue;
                size_t p = text.find(sp.first, pos);
                if (p != std::string::npos && (p < next_pos || (p == next_pos && sp.first.size() > next_len))) {
                    next_pos = p;
                    next_id = sp.second;
                    next_len = sp.first.size();
                }
            }
            std::string chunk = (next_pos == std::string::npos) ? text.substr(pos) : text.substr(pos, next_pos - pos);
            if (!chunk.empty()) {
                if (chat_template == ChatTemplate::Ergo) {
                    bpe_encode_piece(chunk, ids);
                } else if (chat_template == ChatTemplate::Gemma4) {
                    encode_gemma4_chunk(chunk, ids);
                } else {
                    std::vector<std::string> pieces;
                    if (chat_format == ChatFormat::DeepSeek) pretokenize_deepseek(chunk, pieces);
                    else if (pre_tokenizer != PreTokenizer::Legacy) pretokenize(pre_tokenizer, chunk, pieces);
                    else if (chat_template == ChatTemplate::Qwen4) pretokenize_qwen4(chunk, pieces);
                    else pretokenize_o200k(chunk, pieces);
                    for (const auto& pc : pieces) bpe_encode_piece(pc, ids);
                }
            }
            if (next_pos == std::string::npos) break;
            ids.push_back(next_id);
            pos = next_pos + next_len;
        }
    }

    std::vector<int32_t> encode(const std::string& text, bool allow_special = true) const {
        std::vector<int32_t> ids;
        encode_into(text, ids, allow_special);
        return ids;
    }

    std::string decode_token(int32_t id, bool skip_special = false) const {
        if (id < 0 || (size_t)id >= id_to_token_.size()) return "";
        auto sit = special_id_to_str_.find(id);
        if (sit != special_id_to_str_.end()) return skip_special ? "" : sit->second;
        auto ait = added_id_to_str_.find(id);
        if (is_spm_bpe()) {
            const std::string& raw = (ait != added_id_to_str_.end()) ? ait->second : id_to_token_[id];
            if (raw.size() == 6 && raw[0] == '<' && raw[1] == '0' && raw[2] == 'x' && raw[5] == '>') {
                unsigned int bv = 0;
                if (std::sscanf(raw.c_str() + 3, "%02X", &bv) == 1) {
                    return std::string(1, (char)(bv & 0xFFu));
                }
            }
            std::string out;
            out.reserve(raw.size());
            for (size_t i = 0; i < raw.size(); ) {
                if (i + 3 <= raw.size() && (unsigned char)raw[i] == 0xE2 &&
                    (unsigned char)raw[i + 1] == 0x96 && (unsigned char)raw[i + 2] == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(raw[i++]);
                }
            }
            return out;
        }
        if (ait != added_id_to_str_.end()) return ait->second;
        if (is_tekken_) {
            if ((size_t)id < tekken_id_to_bytes_.size()) return tekken_id_to_bytes_[(size_t)id];
            return "";
        }
        return bpe_str_to_bytes(id_to_token_[id]);
    }

    size_t vocab_size() const { return id_to_token_.size(); }

    std::vector<uint8_t> build_dry_breaker_table() const {
        std::vector<uint8_t> table(id_to_token_.size(), 0);
        for (size_t id = 0; id < id_to_token_.size(); ++id) {
            std::string piece = decode_token(static_cast<int32_t>(id), false);
            for (char c : piece) {
                if (c == '\n' || c == ':' || c == '"' || c == '*' || c == '{' || c == '}' || c == ';') {
                    table[id] = 1;
                    break;
                }
            }
        }
        return table;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = false) const {
        std::string out;
        for (int32_t id : ids) out += decode_token(id, skip_special);
        return out;
    }

    struct ChatSegment {
        std::string text;
        bool allow_special;
    };

    static std::vector<ChatSegment> render_chat_segments(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::vector<ChatSegment> segs;
        auto emit_special = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto emit_literal = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };

        if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
            json::Value specs;
            specs.type = json::Value::Array;
            for (const auto& t : req["tools"].arr) {
                const auto& fn = t.contains("function") ? t["function"] : t;
                json::Value spec;
                spec["description"] = fn.contains("description") && fn["description"].is_string()
                    ? fn["description"] : json::Value{json::Value::String, false, 0, ""};
                spec["name"] = fn["name"];
                spec["parameters"] = fn.contains("parameters") ? fn["parameters"] : json::Value{json::Value::Object};
                spec["type"] = t.contains("type") && t["type"].is_string()
                    ? t["type"] : json::Value{json::Value::String, false, 0, "function"};
                specs.arr.push_back(std::move(spec));
            }
            emit_special("<|message_system|>tool_declare<|content_xml|>");
            emit_literal(json::dump(specs));
            emit_special("<|end_message|>");
        }

        auto parse_reasoning_effort = [](const json::Value& re, std::string& out) -> bool {
            if (re.is_string()) {
                const std::string& k = re.as_str();
                if (k == "none") { out = "0"; return true; }
                if (k == "minimal") { out = "0.1"; return true; }
                if (k == "low") { out = "0.2"; return true; }
                if (k == "medium") { out = "0.7"; return true; }
                if (k == "high") { out = "0.9"; return true; }
                if (k == "xhigh" || k == "max") { out = "0.99"; return true; }
            } else if (re.is_number()) {
                double v = re.as_double(0.7);
                if (v == 0.0) {
                    out = "0";
                } else {
                    char buf[32];
                    std::snprintf(buf, sizeof(buf), "%.2g", v);
                    out = buf;
                }
                return true;
            }
            return false;
        };

        std::string effort_str = "0.9";
        bool effort_set = false;
        if (req.contains("reasoning_effort")) {
            effort_set = parse_reasoning_effort(req["reasoning_effort"], effort_str);
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (!effort_set && ctk.contains("reasoning_effort")) {
                parse_reasoning_effort(ctk["reasoning_effort"], effort_str);
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                effort_str = "0";
            }
        }

        auto emit_effort = [&]() {
            emit_special("<|message_system|><|content_text|>Thinking effort level: " + effort_str + "<|end_message|>");
        };

        bool effort_emitted = false;
        const auto& msgs = req["messages"];
        std::unordered_map<std::string, std::string> tc_id_to_name;
        size_t img_cursor = 0;
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            if (!effort_emitted && role != "system") {
                emit_effort();
                effort_emitted = true;
            }
            std::string role_tok;
            std::string role_name;
            if (role == "user") role_tok = "<|message_user|>";
            else if (role == "assistant") role_tok = "<|message_model|>";
            else if (role == "system") role_tok = "<|message_system|>";
            else if (role == "tool") role_tok = "<|message_tool|>";
            if (role == "tool") {
                if (m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                    role_name = m["name"].as_str();
                } else if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    auto it = tc_id_to_name.find(m["tool_call_id"].as_str());
                    if (it != tc_id_to_name.end()) role_name = it->second;
                }
            } else if (role == "assistant" && m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                role_name = m["name"].as_str();
            }

            auto emit_role = [&]() {
                emit_special(role_tok);
                emit_literal(role_name);
            };
            auto emit_role_block = [&](const std::string& tag, const std::string& body) {
                emit_role();
                emit_special(tag);
                emit_literal(body);
                emit_special("<|end_message|>");
            };

            bool has_reasoning = (role == "assistant" && m.contains("reasoning_content") &&
                                  m["reasoning_content"].is_string() && !m["reasoning_content"].as_str().empty());
            bool has_tool_calls = (role == "assistant" && m.contains("tool_calls") &&
                                   m["tool_calls"].is_array() && !m["tool_calls"].arr.empty());

            if (has_reasoning) {
                emit_role_block("<|content_thinking|>", m["reasoning_content"].as_str());
            }
            if (m.contains("content") && m["content"].is_string()) {
                const std::string& cs = m["content"].as_str();
                if (!cs.empty() || !(role == "assistant" && (has_tool_calls || has_reasoning))) {
                    emit_role_block("<|content_text|>", cs);
                }
            } else if (m.contains("content") && m["content"].is_array()) {
                for (const auto& part : m["content"].arr) {
                    if (part.is_string()) {
                        emit_role_block("<|content_text|>", part.as_str());
                    } else if (part.is_object() && part.contains("type") && part["type"].is_string() &&
                               (part["type"].as_str() == "image_url" || part["type"].as_str() == "input_image" || part["type"].as_str() == "image")) {
                        int n_tok = 1;
                        if (image_token_counts && img_cursor < image_token_counts->size()) {
                            n_tok = std::max(1, (*image_token_counts)[img_cursor]);
                        }
                        img_cursor++;
                        emit_role();
                        std::string img_seg = "<|content_image|>";
                        for (int k = 0; k < n_tok; ++k) img_seg += "<|unused_200054|>";
                        img_seg += "<|end_message|>";
                        emit_special(img_seg);
                    } else if (part.contains("text") && part["text"].is_string()) {
                        emit_role_block("<|content_text|>", part["text"].as_str());
                    }
                }
            }
            if (has_tool_calls) {
                for (const auto& tc : m["tool_calls"].arr) {
                    const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                    if (!fn.contains("name") || !fn["name"].is_string()) continue;
                    const std::string& fname = fn["name"].as_str();
                    if (tc.contains("id") && tc["id"].is_string() && !tc["id"].as_str().empty()) {
                        tc_id_to_name[tc["id"].as_str()] = fname;
                    }
                    std::string args_json = "{}";
                    if (fn.contains("arguments")) {
                        const auto& a = fn["arguments"];
                        if (a.is_object()) {
                            args_json = json::dump(a);
                        } else if (a.is_string() && !a.as_str().empty()) {
                            try {
                                auto parsed = json::parse(a.as_str());
                                if (parsed.is_object()) args_json = json::dump(parsed);
                            } catch (...) {}
                        }
                    }
                    emit_special("<|message_model|>");
                    emit_literal(fname);
                    emit_special("<|content_invoke_tool_json|>");
                    emit_literal("{\"name\":" + json::escape_str(fname) + ",\"args\":" + args_json + "}");
                    emit_special("<|end_message|>");
                }
            }
            if (role == "assistant") emit_special("<|content_model_end_sampling|>");
        }
        if (!effort_emitted) emit_effort();
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        if (effort_str == "0" && !has_tools) {
            emit_special("<|message_model|><|content_text|>");
        }
        return segs;
    }

    static std::string render_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::string out;
        for (const auto& seg : render_chat_segments(req, image_token_counts)) {
            out += seg.text;
        }
        return out;
    }

    static std::vector<ChatSegment> render_qwen4_chat_segments(
        const json::Value& req,
        const std::vector<int>* image_token_counts = nullptr) {
        std::vector<ChatSegment> segs;
        auto emit_special = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto emit_literal = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };
        size_t img_cursor = 0;

        std::string effort = "high";
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            const std::string& re = req["reasoning_effort"].as_str();
            if (re == "none" || re == "off") effort = "off";
            else if (re == "minimal" || re == "low") effort = "low";
            else if (re == "xhigh" || re == "max") effort = "xhigh";
            else effort = "high";
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
                const std::string& re = ctk["reasoning_effort"].as_str();
                if (re == "none" || re == "off") effort = "off";
                else if (re == "minimal" || re == "low") effort = "low";
                else if (re == "xhigh" || re == "max") effort = "xhigh";
                else effort = "high";
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                effort = "off";
            }
        }

        const auto& msgs = req["messages"];
        auto extract_text = [](const json::Value& v) -> std::string {
            if (v.is_string()) return v.as_str();
            if (v.is_array()) {
                std::string out;
                for (const auto& p : v.arr) {
                    if (p.is_string()) out += p.as_str();
                    else if (p.is_object() && p.contains("text") && p["text"].is_string()) out += p["text"].as_str();
                }
                return out;
            }
            return "";
        };

        // Place static system prompt + tool schemas BEFORE the per-turn reasoning_effort line
        // so RadixPrefixCache retains the entire static prefix even when reasoning_effort changes.
        size_t start_mi = 0;
        std::string lead_sys;
        if (msgs.is_array() && !msgs.arr.empty()) {
            std::string r0 = msgs.arr[0]["role"].as_str();
            if (r0 == "system" || r0 == "developer") {
                lead_sys = msgs.arr[0].contains("content") ? extract_text(msgs.arr[0]["content"]) : "";
                start_mi = 1;
            }
        }
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();

        emit_special("<|im_start|>system\n");
        if (!lead_sys.empty()) {
            emit_literal(lead_sys);
        }
        if (has_tools) {
            if (!lead_sys.empty()) emit_literal("\n\n");
            emit_special("# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                         "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n");
            for (const auto& t : req["tools"].arr) {
                emit_literal(json::dump(t));
                emit_special("\n");
            }
            emit_special("</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n");
            emit_literal("<function={function-name}>\n<parameter={parameter-name}>\n"
                         "{parameter-value}\n</parameter>\n</function>\n");
            emit_special("</tool_call>");
        }
        if (!lead_sys.empty() || has_tools) {
            emit_literal("\n\n");
        }
        emit_literal("Reasoning effort is set to " + effort + ".");
        emit_special("<|im_end|>\n");

        for (size_t mi = start_mi; mi < msgs.arr.size(); ++mi) {
            const auto& m = msgs.arr[mi];
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            std::string content = m.contains("content") ? extract_text(m["content"]) : "";
            if (role == "system" || role == "user") {
                emit_special("<|im_start|>" + role + "\n");
                if (m.contains("content") && m["content"].is_array()) {
                    for (const auto& part : m["content"].arr) {
                        if (part.is_string()) {
                            emit_literal(part.as_str());
                        } else if (part.is_object() && part.contains("type") && part["type"].is_string() &&
                                   (part["type"].as_str() == "image_url" || part["type"].as_str() == "input_image" || part["type"].as_str() == "image")) {
                            int n_tok = 1;
                            if (image_token_counts && img_cursor < image_token_counts->size()) {
                                n_tok = std::max(1, (*image_token_counts)[img_cursor]);
                            }
                            img_cursor++;
                            std::string img_seg = "<|vision_start|>";
                            for (int k = 0; k < n_tok; ++k) img_seg += "<|image_pad|>";
                            img_seg += "<|vision_end|>";
                            emit_special(img_seg);
                        } else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                            emit_literal(part["text"].as_str());
                        }
                    }
                } else {
                    emit_literal(content);
                }
                emit_special("<|im_end|>\n");
            } else if (role == "assistant") {
                auto trim_outer = [](std::string s) -> std::string {
                    size_t a = 0;
                    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
                    size_t b = s.size();
                    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
                    return s.substr(a, b - a);
                };
                std::string reasoning;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    reasoning = trim_outer(m["reasoning_content"].as_str());
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    reasoning = trim_outer(m["reasoning"].as_str());
                }
                std::string trimmed_content = trim_outer(content);
                emit_special("<|im_start|>assistant\n<think>");
                if (!reasoning.empty()) emit_literal(reasoning);
                emit_special("</think>");
                if (!trimmed_content.empty()) emit_literal(trimmed_content);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"].arr) {
                        std::string fname;
                        std::string fargs_str;
                        if (tc.contains("function") && tc["function"].is_object()) {
                            if (tc["function"].contains("name") && tc["function"]["name"].is_string())
                                fname = tc["function"]["name"].as_str();
                            if (tc["function"].contains("arguments")) {
                                fargs_str = tc["function"]["arguments"].is_string()
                                    ? tc["function"]["arguments"].as_str()
                                    : json::dump(tc["function"]["arguments"]);
                            }
                        }
                        if (fname.empty()) continue;
                        emit_special("<tool_call>\n");
                        std::string body = "<function=" + fname + ">\n";
                        try {
                            auto aobj = fargs_str.empty() ? json::Value{} : json::parse(fargs_str);
                            if (aobj.is_object()) {
                                for (const auto& kv : aobj.obj) {
                                    std::string vstr = kv.second.is_string() ? kv.second.as_str() : json::dump(kv.second);
                                    body += "<parameter=" + kv.first + ">\n" + vstr + "\n</parameter>\n";
                                }
                            }
                        } catch (...) {
                            if (!fargs_str.empty()) {
                                body += "<parameter=input>\n" + fargs_str + "\n</parameter>\n";
                            }
                        }
                        body += "</function>\n";
                        emit_literal(body);
                        emit_special("</tool_call>");
                    }
                }
                emit_special("<|im_end|>\n");
            } else if (role == "tool") {
                emit_special("<|im_start|>tool\n");
                emit_literal(content);
                emit_special("\n<|im_end|>\n");
            }
        }
        emit_special("<|im_start|>assistant\n<think>");
        if (effort == "off") {
            emit_special("</think>");
        }
        return segs;
    }

    static std::string chat_extract_text(const json::Value& v) {
        if (v.is_string()) return v.as_str();
        std::string out;
        if (v.is_array()) {
            for (const auto& p : v.arr) {
                if (p.is_string()) out += p.as_str();
                else if (p.is_object() && p.contains("text") && p["text"].is_string()) out += p["text"].as_str();
            }
        }
        return out;
    }

    // Thinking switch shared by the generic templates: reasoning_effort none/off or enable_thinking=false.
    static bool chat_thinking_enabled(const json::Value& req) {
        bool on = true;
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            const std::string& re = req["reasoning_effort"].as_str();
            if (re == "none" || re == "off") on = false;
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("enable_thinking")) on = ctk["enable_thinking"].as_bool(true);
        }
        return on;
    }

    // Qwen2/2.5/3/3.5 ChatML. think_mode: 0 none, 1 Qwen3 (empty think block when disabled),
    // 2 Qwen3.5 (prompt opens "<think>\n" when enabled).
    static std::vector<ChatSegment> render_chatml_segments(const json::Value& req, int think_mode) {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        const auto& msgs = req["messages"];
        bool has_tools = req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        size_t first = 0;
        std::string sys;
        if (!msgs.arr.empty() && msgs.arr[0]["role"].is_string() &&
            (msgs.arr[0]["role"].as_str() == "system" || msgs.arr[0]["role"].as_str() == "developer")) {
            sys = chat_extract_text(msgs.arr[0]["content"]);
            first = 1;
        }
        if (!sys.empty() || has_tools) {
            sp("<|im_start|>system\n");
            lit(sys);
            if (has_tools) {
                lit(std::string(sys.empty() ? "" : "\n\n") +
                    "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                    "You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
                for (const auto& t : req["tools"].arr) lit("\n" + json::dump(t));
                lit("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                    "within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, "
                    "\"arguments\": <args-json-object>}\n</tool_call>");
            }
            sp("<|im_end|>\n");
        }
        for (size_t mi = first; mi < msgs.arr.size(); ++mi) {
            const auto& m = msgs.arr[mi];
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            std::string content = m.contains("content") ? chat_extract_text(m["content"]) : "";
            if (role == "system" || role == "user") {
                sp("<|im_start|>" + role + "\n");
                lit(content);
                sp("<|im_end|>\n");
            } else if (role == "assistant") {
                sp("<|im_start|>assistant\n");
                lit(content);
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"].arr) {
                        const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        if (!fn.contains("name") || !fn["name"].is_string()) continue;
                        std::string args = "{}";
                        if (fn.contains("arguments")) {
                            args = fn["arguments"].is_string() ? fn["arguments"].as_str() : json::dump(fn["arguments"]);
                        }
                        lit("\n");
                        sp("<tool_call>");
                        lit("\n{\"name\": " + json::escape_str(fn["name"].as_str()) + ", \"arguments\": " + args + "}\n");
                        sp("</tool_call>");
                    }
                }
                sp("<|im_end|>\n");
            } else if (role == "tool") {
                bool prev_tool = (mi > first && msgs.arr[mi - 1]["role"].as_str() == "tool");
                bool next_tool = (mi + 1 < msgs.arr.size() && msgs.arr[mi + 1]["role"].as_str() == "tool");
                if (!prev_tool) sp("<|im_start|>user");
                lit("\n");
                sp("<tool_response>");
                lit("\n" + content + "\n");
                sp("</tool_response>");
                if (!next_tool) sp("<|im_end|>\n");
            }
        }
        sp("<|im_start|>assistant\n");
        bool think = chat_thinking_enabled(req);
        if (think_mode == 2) {
            if (think) { sp("<think>"); lit("\n"); }
            else { sp("<think>"); lit("\n\n"); sp("</think>"); lit("\n\n"); }
        } else if (think_mode == 1 && !think) {
            sp("<think>"); lit("\n\n"); sp("</think>"); lit("\n\n");
        }
        return segs;
    }

    // DeepSeek-R1 / R1-Distill: {bos}{system}<｜User｜>u<｜Assistant｜>a<｜end▁of▁sentence｜>...<｜Assistant｜><think>\n
    std::vector<ChatSegment> render_deepseek_r1_segments(const json::Value& req) const {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        const std::string bar = "\xEF\xBD\x9C", us = "\xE2\x96\x81";
        const std::string user_tag = "<" + bar + "User" + bar + ">";
        const std::string asst_tag = "<" + bar + "Assistant" + bar + ">";
        const std::string eos_tag = "<" + bar + "end" + us + "of" + us + "sentence" + bar + ">";
        sp(bos_text);
        const auto& msgs = req["messages"];
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            if (role == "system" || role == "developer") lit(chat_extract_text(m["content"]));
        }
        for (const auto& m : msgs.arr) {
            std::string role = m["role"].as_str();
            std::string content = m.contains("content") ? chat_extract_text(m["content"]) : "";
            if (role == "user" || role == "tool") {
                sp(user_tag);
                lit(content);
            } else if (role == "assistant") {
                // R1 drops prior reasoning from history (strip anything up to </think>).
                size_t te = content.find("</think>");
                if (te != std::string::npos) content = content.substr(te + 8);
                sp(asst_tag);
                lit(content);
                sp(eos_tag);
            }
        }
        sp(asst_tag);
        if (chat_thinking_enabled(req)) { sp("<think>"); lit("\n"); }
        else { sp("<think>"); lit("\n\n"); sp("</think>"); lit("\n\n"); }
        return segs;
    }

    // Llama 3.x: <|begin_of_text|><|start_header_id|>role<|end_header_id|>\n\ncontent<|eot_id|>...
    std::vector<ChatSegment> render_llama3_segments(const json::Value& req) const {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        sp(bos_text);
        for (const auto& m : req["messages"].arr) {
            std::string role = m["role"].as_str();
            if (role == "developer") role = "system";
            if (role == "tool") role = "ipython";
            sp("<|start_header_id|>");
            lit(role);
            sp("<|end_header_id|>");
            lit("\n\n" + (m.contains("content") ? chat_extract_text(m["content"]) : std::string()));
            sp("<|eot_id|>");
        }
        sp("<|start_header_id|>");
        lit("assistant");
        sp("<|end_header_id|>");
        lit("\n\n");
        return segs;
    }

    std::vector<ChatSegment> render_ergo_chat_segments(const json::Value& req) const {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        const bool tool_choice_none = req.contains("tool_choice") && req["tool_choice"].is_string() &&
                                      req["tool_choice"].as_str() == "none";
        const bool has_tools = !tool_choice_none && req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        auto emit_tools_block = [&](bool need_sep) {
            if (!has_tools) return;
            lit(std::string(need_sep ? "\n\n" : "") +
                "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n<tools>");
            for (const auto& t : req["tools"].arr) lit("\n" + json::dump(t));
            lit("\n</tools>\n\nFor each function call, return a json object with function name and arguments "
                "between ");
            sp("<ctrl3>");
            lit(" and ");
            sp("<ctrl4>");
            lit(" tokens:\n");
            sp("<ctrl3>");
            lit("{\"name\": <function-name>, \"arguments\": <args-json-object>}");
            sp("<ctrl4>");
        };

        bool started = false;
        bool tools_emitted = false;
        if (req.contains("messages") && req["messages"].is_array()) {
            bool has_sys = false;
            for (const auto& m : req["messages"].arr) {
                std::string role = m.contains("role") ? m["role"].as_str() : "user";
                if (role == "system" || role == "developer") { has_sys = true; break; }
            }
            if (has_tools && !has_sys) {
                started = true;
                lit("System");
                sp("<ctrl0>");
                emit_tools_block(false);
                sp("<ctrl100>");
                tools_emitted = true;
            }
            for (const auto& m : req["messages"].arr) {
                std::string role = m.contains("role") ? m["role"].as_str() : "user";
                std::string label = "User";
                if (role == "system" || role == "developer") label = "System";
                else if (role == "assistant") label = "Assistant";
                else if (role == "tool" || role == "function") label = "CodeExecutor";
                if (started) lit("\n");
                started = true;
                lit(label);
                sp("<ctrl0>");
                std::string content = m.contains("content") ? chat_extract_text(m["content"]) : std::string();
                if (role == "assistant") {
                    std::string reasoning = m.contains("reasoning_content") ? chat_extract_text(m["reasoning_content"]) : std::string();
                    sp("<ctrl1>");
                    lit(reasoning);
                    sp("<ctrl2>");
                    lit(content);
                    if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                        for (const auto& tc : m["tool_calls"].arr) {
                            if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
                            const auto& fn = tc["function"];
                            std::string fname = fn.contains("name") ? fn["name"].as_str() : "";
                            std::string fargs = "{}";
                            if (fn.contains("arguments")) {
                                fargs = fn["arguments"].is_string() ? fn["arguments"].as_str() : json::dump(fn["arguments"]);
                                if (fargs.empty()) fargs = "{}";
                            }
                            sp("<ctrl3>");
                            lit("{\"name\": " + json::escape_str(fname) + ", \"arguments\": " + fargs + "}");
                            sp("<ctrl4>");
                        }
                    }
                } else {
                    lit(content);
                    if (has_tools && !tools_emitted && (role == "system" || role == "developer")) {
                        emit_tools_block(!content.empty());
                        tools_emitted = true;
                    }
                }
                sp("<ctrl100>");
            }
        }
        if (started) lit("\n");
        lit("Assistant");
        sp("<ctrl0>");
        sp("<ctrl1>");
        return segs;
    }

    static std::string trim_ascii_ws(const std::string& s) {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    }

    static std::string upper_ascii(std::string s) {
        for (char& c : s) if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
        return s;
    }

    static std::string strip_gemma4_thinking(const std::string& text) {
        std::string res;
        size_t pos = 0;
        while (pos < text.size()) {
            size_t end_tag = text.find("<channel|>", pos);
            std::string part = (end_tag == std::string::npos) ? text.substr(pos) : text.substr(pos, end_tag - pos);
            size_t start_tag = part.find("<|channel>");
            if (start_tag != std::string::npos) res += part.substr(0, start_tag);
            else res += part;
            if (end_tag == std::string::npos) break;
            pos = end_tag + 10;
        }
        return trim_ascii_ws(res);
    }

    std::vector<ChatSegment> render_gemma4_segments(const json::Value& req) const {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };
        auto emit_gstr = [&](const std::string& s) {
            sp("<|\"|>");
            lit(s);
            sp("<|\"|>");
        };

        auto emit_arg = [&](auto& self, const json::Value& v, bool escape_keys) -> void {
            if (v.is_null()) {
                lit("null");
            } else if (v.is_string()) {
                emit_gstr(v.as_str());
            } else if (v.is_bool()) {
                lit(v.as_bool() ? "true" : "false");
            } else if (v.is_object()) {
                lit("{");
                std::vector<std::string> keys;
                keys.reserve(v.obj.size());
                for (const auto& kv : v.obj) keys.push_back(kv.first);
                std::sort(keys.begin(), keys.end());
                for (size_t i = 0; i < keys.size(); ++i) {
                    if (i > 0) lit(",");
                    if (escape_keys) emit_gstr(keys[i]);
                    else lit(keys[i]);
                    lit(":");
                    self(self, v.obj.at(keys[i]), escape_keys);
                }
                lit("}");
            } else if (v.is_array()) {
                lit("[");
                for (size_t i = 0; i < v.arr.size(); ++i) {
                    if (i > 0) lit(",");
                    self(self, v.arr[i], escape_keys);
                }
                lit("]");
            } else {
                lit(json::dump(v));
            }
        };

        auto emit_params = [&](auto& self, const json::Value& props) -> void {
            if (!props.is_object()) return;
            std::vector<std::string> keys;
            keys.reserve(props.obj.size());
            for (const auto& kv : props.obj) keys.push_back(kv.first);
            std::sort(keys.begin(), keys.end());
            bool first_prop = true;
            for (const std::string& key : keys) {
                const json::Value& val = props.obj.at(key);
                if (!val.is_object()) continue;
                if (!first_prop) lit(",");
                first_prop = false;
                lit(key + ":{");
                bool add_comma = false;
                if (val.contains("description") && val["description"].is_string() && !val["description"].as_str().empty()) {
                    lit("description:");
                    emit_gstr(val["description"].as_str());
                    add_comma = true;
                }
                std::string utype;
                if (val.contains("type")) {
                    if (val["type"].is_string()) utype = upper_ascii(val["type"].as_str());
                    else if (val["type"].is_array()) {
                        for (const auto& tv : val["type"].arr) {
                            if (tv.is_string() && upper_ascii(tv.as_str()) != "NULL") { utype = upper_ascii(tv.as_str()); break; }
                        }
                    }
                }
                if (utype == "STRING" && val.contains("enum") && val["enum"].is_array() && !val["enum"].arr.empty()) {
                    if (add_comma) lit(","); else add_comma = true;
                    lit("enum:");
                    emit_arg(emit_arg, val["enum"], true);
                } else if (utype == "ARRAY" && val.contains("items") && val["items"].is_object() && !val["items"].obj.empty()) {
                    if (add_comma) lit(","); else add_comma = true;
                    lit("items:{");
                    std::vector<std::string> ikeys;
                    for (const auto& ikv : val["items"].obj) ikeys.push_back(ikv.first);
                    std::sort(ikeys.begin(), ikeys.end());
                    bool ifirst = true;
                    for (const std::string& ik : ikeys) {
                        const json::Value& iv = val["items"].obj.at(ik);
                        if (iv.is_null()) continue;
                        if (!ifirst) lit(",");
                        ifirst = false;
                        if (ik == "properties" && iv.is_object()) {
                            lit("properties:{");
                            self(self, iv);
                            lit("}");
                        } else if (ik == "required" && iv.is_array()) {
                            lit("required:[");
                            for (size_t ri = 0; ri < iv.arr.size(); ++ri) {
                                if (ri > 0) lit(",");
                                emit_gstr(iv.arr[ri].as_str());
                            }
                            lit("]");
                        } else if (ik == "type") {
                            lit("type:");
                            if (iv.is_string()) {
                                emit_gstr(upper_ascii(iv.as_str()));
                            } else if (iv.is_array()) {
                                lit("[");
                                for (size_t ti = 0; ti < iv.arr.size(); ++ti) {
                                    if (ti > 0) lit(",");
                                    emit_gstr(upper_ascii(iv.arr[ti].as_str()));
                                }
                                lit("]");
                            } else {
                                emit_arg(emit_arg, iv, true);
                            }
                        } else {
                            lit(ik + ":");
                            emit_arg(emit_arg, iv, true);
                        }
                    }
                    lit("}");
                }
                if (val.contains("nullable") && val["nullable"].is_bool() && val["nullable"].as_bool()) {
                    if (add_comma) lit(","); else add_comma = true;
                    lit("nullable:true");
                }
                if (utype == "OBJECT") {
                    if (val.contains("properties") && val["properties"].is_object()) {
                        if (add_comma) lit(","); else add_comma = true;
                        lit("properties:{");
                        self(self, val["properties"]);
                        lit("}");
                    }
                    if (val.contains("required") && val["required"].is_array() && !val["required"].arr.empty()) {
                        if (add_comma) lit(","); else add_comma = true;
                        lit("required:[");
                        for (size_t ri = 0; ri < val["required"].arr.size(); ++ri) {
                            if (ri > 0) lit(",");
                            emit_gstr(val["required"].arr[ri].as_str());
                        }
                        lit("]");
                    }
                }
                if (!utype.empty()) {
                    if (add_comma) lit(",");
                    lit("type:");
                    emit_gstr(utype);
                }
                lit("}");
            }
        };

        auto emit_tool_decl = [&](const json::Value& tool) {
            if (!tool.is_object() || !tool.contains("function") || !tool["function"].is_object()) return;
            const json::Value& fn = tool["function"];
            sp("<|tool>");
            lit("declaration:" + fn["name"].as_str() + "{description:");
            emit_gstr(fn.contains("description") ? fn["description"].as_str() : "");
            if (fn.contains("parameters") && fn["parameters"].is_object() && !fn["parameters"].obj.empty()) {
                const json::Value& params = fn["parameters"];
                lit(",parameters:{");
                bool p_comma = false;
                if (params.contains("properties") && params["properties"].is_object() && !params["properties"].obj.empty()) {
                    lit("properties:{");
                    emit_params(emit_params, params["properties"]);
                    lit("}");
                    p_comma = true;
                }
                if (params.contains("required") && params["required"].is_array() && !params["required"].arr.empty()) {
                    if (p_comma) lit(",");
                    lit("required:[");
                    for (size_t ri = 0; ri < params["required"].arr.size(); ++ri) {
                        if (ri > 0) lit(",");
                        emit_gstr(params["required"].arr[ri].as_str());
                    }
                    lit("]");
                    p_comma = true;
                }
                if (params.contains("type") && params["type"].is_string()) {
                    if (p_comma) lit(",");
                    lit("type:");
                    emit_gstr(upper_ascii(params["type"].as_str()));
                }
                lit("}");
            }
            lit("}");
            sp("<tool|>");
        };

        auto emit_tool_response = [&](const std::string& tname, const std::string& body) {
            sp("<|tool_response>");
            bool parsed_obj = false;
            try {
                auto jv = json::parse(body);
                if (jv.is_object()) {
                    lit("response:" + tname + "{");
                    std::vector<std::string> keys;
                    keys.reserve(jv.obj.size());
                    for (const auto& kv : jv.obj) keys.push_back(kv.first);
                    std::sort(keys.begin(), keys.end());
                    for (size_t i = 0; i < keys.size(); ++i) {
                        if (i > 0) lit(",");
                        lit(keys[i] + ":");
                        emit_arg(emit_arg, jv.obj.at(keys[i]), false);
                    }
                    lit("}");
                    parsed_obj = true;
                }
            } catch (...) {}
            if (!parsed_obj) {
                lit("response:" + tname + "{value:");
                emit_gstr(body);
                lit("}");
            }
            sp("<tool_response|>");
        };

        const bool enable_thinking = chat_thinking_enabled(req);
        const bool tool_choice_none = req.contains("tool_choice") && req["tool_choice"].is_string() &&
                                      req["tool_choice"].as_str() == "none";
        const bool has_tools = !tool_choice_none && req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        const auto& msgs = req["messages"].arr;
        size_t start_idx = 0;
        const bool first_is_sys = !msgs.empty() && (msgs[0]["role"].as_str() == "system" || msgs[0]["role"].as_str() == "developer");

        if (!bos_text.empty()) sp(bos_text);
        if (enable_thinking || has_tools || first_is_sys) {
            sp("<|turn>");
            lit("system\n");
            if (enable_thinking) {
                sp("<|think|>");
                lit("\n");
            }
            if (first_is_sys) {
                lit(trim_ascii_ws(chat_extract_text(msgs[0]["content"])));
                start_idx = 1;
            }
            if (has_tools) {
                for (const auto& tool : req["tools"].arr) emit_tool_decl(tool);
            }
            sp("<turn|>");
            lit("\n");
        }

        int last_user_idx = -1;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            if (msgs[i]["role"].as_str() == "user") last_user_idx = (int)i;
        }

        std::string prev_msg_type;
        std::string prev_non_tool_role;
        for (size_t i = start_idx; i < msgs.size(); ++i) {
            const auto& m = msgs[i];
            const std::string raw_role = m["role"].as_str();
            if (raw_role == "tool") continue;
            prev_msg_type.clear();
            const std::string role = (raw_role == "assistant") ? "model" : raw_role;
            const bool continue_same = (role == "model" && prev_non_tool_role == "assistant");
            if (!continue_same) {
                sp("<|turn>");
                lit(role + "\n");
            }
            std::string thinking_text;
            if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                thinking_text = m["reasoning_content"].as_str();
            } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                thinking_text = m["reasoning"].as_str();
            }
            if (!thinking_text.empty() && (int)i > last_user_idx) {
                sp("<|channel>");
                lit("thought\n" + thinking_text + "\n");
                sp("<channel|>");
            }
            const bool has_tcs = m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].arr.empty();
            if (has_tcs) {
                for (const auto& tc : m["tool_calls"].arr) {
                    const auto& fn = tc["function"];
                    sp("<|tool_call>");
                    lit("call:" + fn["name"].as_str() + "{");
                    json::Value args_obj;
                    if (fn.contains("arguments")) {
                        if (fn["arguments"].is_string()) {
                            try { args_obj = json::parse(fn["arguments"].as_str()); } catch (...) {}
                        } else if (fn["arguments"].is_object()) {
                            args_obj = fn["arguments"];
                        }
                    }
                    if (args_obj.is_object()) {
                        std::vector<std::string> keys;
                        keys.reserve(args_obj.obj.size());
                        for (const auto& kv : args_obj.obj) keys.push_back(kv.first);
                        std::sort(keys.begin(), keys.end());
                        for (size_t ki = 0; ki < keys.size(); ++ki) {
                            if (ki > 0) lit(",");
                            lit(keys[ki] + ":");
                            emit_arg(emit_arg, args_obj.obj.at(keys[ki]), false);
                        }
                    }
                    lit("}");
                    sp("<tool_call|>");
                }
                prev_msg_type = "tool_call";
            }
            bool tr_out = false;
            if (has_tcs) {
                for (size_t k = i + 1; k < msgs.size() && msgs[k]["role"].as_str() == "tool"; ++k) {
                    const auto& follow = msgs[k];
                    std::string tname = (follow.contains("name") && follow["name"].is_string() && !follow["name"].as_str().empty())
                                            ? follow["name"].as_str()
                                            : "unknown";
                    if (follow.contains("tool_call_id") && follow["tool_call_id"].is_string()) {
                        const std::string& tcid = follow["tool_call_id"].as_str();
                        for (const auto& tc : m["tool_calls"].arr) {
                            if (tc.contains("id") && tc["id"].is_string() && tc["id"].as_str() == tcid) {
                                tname = tc["function"]["name"].as_str();
                                break;
                            }
                        }
                    }
                    const std::string tbody = follow.contains("content") ? chat_extract_text(follow["content"]) : "";
                    emit_tool_response(tname, tbody);
                    tr_out = true;
                    prev_msg_type = "tool_response";
                }
            }
            std::string content = m.contains("content") ? chat_extract_text(m["content"]) : "";
            content = (role == "model") ? strip_gemma4_thinking(content) : trim_ascii_ws(content);
            if (!content.empty()) lit(content);

            std::string next_nt_role;
            bool next_nt_found = false;
            for (size_t j = i + 1; j < msgs.size(); ++j) {
                if (msgs[j]["role"].as_str() != "tool") {
                    next_nt_role = msgs[j]["role"].as_str();
                    next_nt_found = true;
                    break;
                }
            }
            const bool continues_into_next = (role == "model" && next_nt_role == "assistant" && (!has_tcs || tr_out));
            if (prev_msg_type == "tool_call" && !tr_out) {
                sp("<|tool_response>");
            } else if (continues_into_next) {
            } else if (!(tr_out && content.empty() && !next_nt_found)) {
                sp("<turn|>");
                lit("\n");
            }
            prev_non_tool_role = raw_role;
        }

        if (prev_msg_type != "tool_response" && prev_msg_type != "tool_call") {
            sp("<|turn>");
            lit("model\n");
            if (!enable_thinking) {
                sp("<|channel>");
                lit("thought\n");
                sp("<channel|>");
            }
        } else if (prev_msg_type == "tool_response" && enable_thinking) {
            sp("<|channel>");
            lit("thought\n");
        }
        return segs;
    }

    static std::string muse_glimmer_escape(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '<' && i + 1 < s.size() && s[i + 1] == '|') {
                out += "< |";
                ++i;
            } else if (s.compare(i, 7, "<image>") == 0) {
                out += "< image>";
                i += 6;
            } else if (s.compare(i, 7, "<video>") == 0) {
                out += "< video>";
                i += 6;
            } else {
                out.push_back(s[i]);
            }
        }
        return out;
    }

    static std::string muse_glimmer_escape_header(const std::string& s) {
        std::string out = muse_glimmer_escape(s);
        for (char& c : out) {
            if (c == '\r' || c == '\n') c = ' ';
        }
        return out;
    }

    static std::string muse_glimmer_escape_attr(const std::string& s) {
        std::string h = muse_glimmer_escape_header(s);
        std::string out;
        out.reserve(h.size());
        for (char c : h) {
            if (c == '&') out += "&amp;";
            else if (c == '"') out += "&quot;";
            else if (c == '\'') out += "&#39;";
            else if (c == '<') out += "&lt;";
            else if (c == '>') out += "&gt;";
            else out.push_back(c);
        }
        return out;
    }

    static std::string muse_glimmer_unescape_attr(const std::string& s) {
        std::string out;
        out.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '&') {
                if (s.compare(i, 5, "&amp;") == 0) { out.push_back('&'); i += 4; }
                else if (s.compare(i, 6, "&quot;") == 0) { out.push_back('"'); i += 5; }
                else if (s.compare(i, 5, "&#39;") == 0) { out.push_back('\''); i += 4; }
                else if (s.compare(i, 6, "&apos;") == 0) { out.push_back('\''); i += 5; }
                else if (s.compare(i, 4, "&lt;") == 0) { out.push_back('<'); i += 3; }
                else if (s.compare(i, 4, "&gt;") == 0) { out.push_back('>'); i += 3; }
                else out.push_back(s[i]);
            } else {
                out.push_back(s[i]);
            }
        }
        return out;
    }

    static std::vector<std::pair<std::string, std::string>> parse_atem_tool_calls(
        const std::string& block, const json::Value* req_tools = nullptr) {
        std::vector<std::pair<std::string, std::string>> out;
        auto extract_attr = [](const std::string& tag, const std::string& key) -> std::string {
            for (char qch : {'"', '\''}) {
                std::string pat = key + "=" + qch;
                size_t p = tag.find(pat);
                if (p == std::string::npos) continue;
                p += pat.size();
                size_t q = tag.find(qch, p);
                if (q == std::string::npos) continue;
                return muse_glimmer_unescape_attr(tag.substr(p, q - p));
            }
            return "";
        };
        auto find_param_schema_type = [&](const std::string& tool_name, const std::string& param_name) -> std::string {
            if (!req_tools || !req_tools->is_array()) return "";
            for (const auto& t : req_tools->arr) {
                if (!t.is_object()) continue;
                const json::Value* fn = (t.contains("function") && t["function"].is_object()) ? &t["function"] : &t;
                if (!fn->contains("name") || !(*fn)["name"].is_string() || (*fn)["name"].as_str() != tool_name) continue;
                if (!fn->contains("parameters") || !(*fn)["parameters"].is_object()) return "";
                const auto& params = (*fn)["parameters"];
                if (!params.contains("properties") || !params["properties"].is_object()) return "";
                const auto& props = params["properties"];
                if (!props.contains(param_name) || !props[param_name].is_object()) return "";
                const auto& ps = props[param_name];
                auto extract_type = [](const json::Value& node) -> std::string {
                    if (!node.is_object()) return "";
                    if (node.contains("type")) {
                        if (node["type"].is_string()) return node["type"].as_str();
                        if (node["type"].is_array()) {
                            for (const auto& el : node["type"].arr) {
                                if (el.is_string() && el.as_str() != "null") return el.as_str();
                            }
                        }
                    }
                    for (const char* key : {"anyOf", "oneOf"}) {
                        if (node.contains(key) && node[key].is_array()) {
                            for (const auto& br : node[key].arr) {
                                if (br.is_object() && br.contains("type") && br["type"].is_string() && br["type"].as_str() != "null") {
                                    return br["type"].as_str();
                                }
                            }
                        }
                    }
                    return "";
                };
                return extract_type(ps);
            }
            return "";
        };

        size_t pos = 0;
        while (pos < block.size()) {
            size_t inv_s = block.find("<atem:invoke", pos);
            if (inv_s == std::string::npos) break;
            size_t inv_gt = block.find('>', inv_s);
            if (inv_gt == std::string::npos) break;
            std::string inv_tag = block.substr(inv_s, inv_gt - inv_s + 1);
            std::string tool_name = extract_attr(inv_tag, "name");
            bool self_closing = (inv_gt > inv_s && block[inv_gt - 1] == '/');
            size_t inv_e = inv_gt + 1;
            std::string body;
            if (!self_closing) {
                size_t close_p = block.find("</atem:invoke>", inv_gt + 1);
                if (close_p == std::string::npos) break;
                body = block.substr(inv_gt + 1, close_p - (inv_gt + 1));
                inv_e = close_p + 14;
            }

            json::Value args_obj;
            args_obj.type = json::Value::Object;
            size_t ppos = 0;
            while (ppos < body.size()) {
                size_t ps = body.find("<atem:parameter", ppos);
                if (ps == std::string::npos) break;
                size_t pgt = body.find('>', ps);
                if (pgt == std::string::npos) break;
                std::string ptag = body.substr(ps, pgt - ps + 1);
                std::string pname = extract_attr(ptag, "name");
                size_t pe = body.find("</atem:parameter>", pgt + 1);
                if (pe == std::string::npos) break;
                std::string raw_val = body.substr(pgt + 1, pe - (pgt + 1));
                if (!pname.empty()) {
                    const std::string stype = find_param_schema_type(tool_name, pname);
                    if (stype == "string") {
                        args_obj[pname] = json::Value{json::Value::String, false, 0, raw_val};
                    } else {
                        size_t lo = raw_val.find_first_not_of(" \t\r\n");
                        size_t hi = raw_val.find_last_not_of(" \t\r\n");
                        std::string trimmed = (lo == std::string::npos) ? "" : raw_val.substr(lo, hi - lo + 1);
                        bool try_json = (!stype.empty() && stype != "string") ||
                                        (!trimmed.empty() && (trimmed.front() == '{' || trimmed.front() == '['));
                        if (try_json && !trimmed.empty()) {
                            try {
                                args_obj[pname] = json::parse(trimmed);
                            } catch (...) {
                                args_obj[pname] = json::Value{json::Value::String, false, 0, raw_val};
                            }
                        } else {
                            args_obj[pname] = json::Value{json::Value::String, false, 0, raw_val};
                        }
                    }
                }
                ppos = pe + 17;
            }
            if (!tool_name.empty()) {
                out.emplace_back(std::move(tool_name), json::dump(args_obj));
            }
            pos = inv_e;
        }
        return out;
    }

    static std::vector<ChatSegment> render_muse_glimmer_segments(const json::Value& req) {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) { segs.push_back({s, true}); };
        auto lit = [&](const std::string& s) { if (!s.empty()) segs.push_back({s, false}); };

        bool enable_thinking = chat_thinking_enabled(req);
        bool explicit_thinking = false;
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object() &&
            req["chat_template_kwargs"].contains("enable_thinking")) {
            explicit_thinking = true;
        }
        bool explicit_effort = false;
        std::string effort = "xhigh";
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            effort = req["reasoning_effort"].as_str();
            if (effort == "none" || effort == "off") {
                enable_thinking = false;
            } else {
                explicit_effort = true;
            }
        } else if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
                effort = ctk["reasoning_effort"].as_str();
                if (effort == "none" || effort == "off") {
                    enable_thinking = false;
                } else {
                    explicit_effort = true;
                }
            }
        }
        int think_budget = 0;
        if (req.contains("thinking_budget") && req["thinking_budget"].is_number()) {
            think_budget = std::max(0, static_cast<int>(req["thinking_budget"].as_int()));
        } else if (req.contains("thinking") && req["thinking"].is_object() &&
                   req["thinking"].contains("budget_tokens") && req["thinking"]["budget_tokens"].is_number()) {
            think_budget = std::max(0, static_cast<int>(req["thinking"]["budget_tokens"].as_int()));
        }
        int max_tok = 0;
        if (req.contains("max_tokens") && req["max_tokens"].is_number()) {
            max_tok = static_cast<int>(req["max_tokens"].as_int());
        } else if (req.contains("max_completion_tokens") && req["max_completion_tokens"].is_number()) {
            max_tok = static_cast<int>(req["max_completion_tokens"].as_int());
        }
        const bool has_json_rf = req.contains("response_format") && req["response_format"].is_object() &&
                                 req["response_format"].contains("type") && req["response_format"]["type"].is_string() &&
                                 (req["response_format"]["type"].as_str() == "json_schema" ||
                                  req["response_format"]["type"].as_str() == "json_object");
        if (has_json_rf && !explicit_thinking && !explicit_effort && think_budget <= 0 &&
            max_tok > 0 && max_tok <= 128) {
            enable_thinking = false;
        }
        int strength = 512;
        if (!enable_thinking) {
            effort = "low";
            strength = 8;
        } else if (explicit_effort) {
            if (effort == "low") strength = 8;
            else if (effort == "medium") strength = 32;
            else if (effort == "high") strength = 256;
            else strength = 512;
        } else {
            if (think_budget > 0) {
                if (think_budget <= 32) strength = 8;
                else if (think_budget <= 128) strength = 32;
                else if (think_budget <= 512) strength = 256;
                else strength = 512;
            } else if (max_tok > 0) {
                if (max_tok <= 256) strength = 8;
                else if (max_tok <= 1024) strength = 32;
                else if (max_tok <= 2048) strength = 256;
                else strength = 512;
            }
        }

        std::string instructions;
        std::vector<const json::Value*> rest;
        std::unordered_map<std::string, std::string> tc_id_to_name;
        if (req.contains("messages") && req["messages"].is_array()) {
            const auto& msgs = req["messages"].arr;
            for (size_t i = 0; i < msgs.size(); ++i) {
                const auto& m = msgs[i];
                const std::string role = m["role"].as_str();
                if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                    for (const auto& tc : m["tool_calls"].arr) {
                        if (tc.is_object() && tc.contains("id") && tc["id"].is_string() &&
                            tc.contains("function") && tc["function"].is_object() &&
                            tc["function"].contains("name") && tc["function"]["name"].is_string()) {
                            tc_id_to_name[tc["id"].as_str()] = tc["function"]["name"].as_str();
                        }
                    }
                }
                if (i == 0 && (role == "system" || role == "developer")) {
                    if (m.contains("content")) {
                        auto replace_all = [](std::string s, const std::string& from, const std::string& to) {
                            size_t p = 0;
                            while ((p = s.find(from, p)) != std::string::npos) {
                                s.replace(p, from.size(), to);
                                p += to.size();
                            }
                            return s;
                        };
                        instructions = muse_glimmer_escape(chat_extract_text(m["content"]));
                        instructions = replace_all(std::move(instructions), "Reasoning effort:", "Reasoning strength:");
                        instructions = replace_all(std::move(instructions), "Reasoning Effort:", "Reasoning Strength:");
                        instructions = replace_all(std::move(instructions), "reasoning effort:", "reasoning strength:");
                        instructions = replace_all(std::move(instructions), "REASONING EFFORT:", "REASONING STRENGTH:");
                    }
                } else {
                    rest.push_back(&m);
                }
            }
        }

        const bool tool_choice_none = req.contains("tool_choice") && req["tool_choice"].is_string() &&
                                      req["tool_choice"].as_str() == "none";
        const bool has_tools = !tool_choice_none && req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        sp("<|begin_of_text|>");
        sp("<|start|>");
        lit("system");
        sp("<|message|>");
        std::string sys_body = "You are an open source large language model trained by Meta Superintelligence Labs\n\n"
                               "Knowledge cutoff: 2026-02-28.";
        if (!instructions.empty()) sys_body += "\n\n" + instructions;
        if (has_tools) {
            std::string td;
            td += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
            td += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
            td += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
            td += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
            td += "</atem:invoke>\n</atem:function_calls>\n\n";
            td += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
                  "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n";
            td += "Here are the functions available in JSONSchema format:\n";
            td += "// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
            for (const auto& tool : req["tools"].arr) {
                if (!tool.is_object()) continue;
                const json::Value& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
                if (!fn.contains("name") || !fn["name"].is_string()) continue;
                const std::string fname = fn["name"].as_str();
                const std::string fdesc = (fn.contains("description") && fn["description"].is_string()) ? fn["description"].as_str() : "";
                json::Value schema_obj;
                if (fn.contains("parameters") && fn["parameters"].is_object() && !fn["parameters"].obj.empty()) {
                    schema_obj = fn["parameters"];
                    if (!schema_obj.contains("additionalProperties")) {
                        schema_obj["additionalProperties"] = json::Value{json::Value::Bool, false, 0, ""};
                    }
                } else {
                    schema_obj = json::parse("{\"type\":\"object\",\"properties\":{},\"additionalProperties\":false}");
                }
                td += "\n{\"name\": " + muse_glimmer_escape(json::escape_str(fname)) +
                      ", \"description\": " + muse_glimmer_escape(json::escape_str(fdesc)) +
                      ", \"parameters\": " + muse_glimmer_escape(json::dump(schema_obj)) + "}";
            }
            td += "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n"
                  "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n"
                  "to=example_tool_name_1.example_function_name_1\n\n"
                  "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
                  "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
                  "</atem:invoke>\n</atem:function_calls>\n\n"
                  "to=example_tool_name_2.example_function_name_2\n\n"
                  "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
                  "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n"
                  "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
                  "</atem:invoke>\n</atem:function_calls>\n\n"
                  "Tool Use Constraints:\n"
                  "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, "
                  "emit them across separate messages in the same assistant turn, one per message.";
            sys_body += "\n\n" + td;
        }
        if (req.contains("response_format") && req["response_format"].is_object()) {
            const auto& rf = req["response_format"];
            if (rf.contains("type") && rf["type"].is_string() && rf["type"].as_str() == "json_schema" &&
                rf.contains("json_schema") && rf["json_schema"].is_object() &&
                rf["json_schema"].contains("schema") && rf["json_schema"]["schema"].is_object()) {
                sys_body += "\n\nIn your final response to the user's latest message the output must adhere to the following json schema: " +
                            muse_glimmer_escape(json::dump(rf["json_schema"]["schema"]));
            }
        }
        std::string lower_instr = instructions;
        for (char& c : lower_instr) {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
        }
        if (lower_instr.find("reasoning strength:") == std::string::npos) {
            sys_body += "\n\nReasoning strength: " + std::to_string(strength) + ".";
        }
        std::string recips = "\"self\", \"commentary\"";
        sys_body += "\n\nUse the appropriate recipient for each message:\n\n"
                    "- \"self\": private reasoning and tool planning.\n"
                    "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        if (has_tools) {
            std::string first_fn;
            for (const auto& tool : req["tools"].arr) {
                if (!tool.is_object()) continue;
                const json::Value& fn = (tool.contains("function") && tool["function"].is_object()) ? tool["function"] : tool;
                if (fn.contains("name") && fn["name"].is_string()) { first_fn = fn["name"].as_str(); break; }
            }
            if (!first_fn.empty()) {
                recips += ", \"[func_name] (e.g., " + muse_glimmer_escape_header(first_fn) + ")\"";
            }
            sys_body += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
        }
        recips += ", \"user\"";
        sys_body += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
                    "# Valid recipients: " + recips + ".";
        lit(sys_body);
        sp("<|eot|>");

        auto render_atem_call = [&](const json::Value& tc) -> std::string {
            const json::Value& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
            const std::string fname = (fn.contains("name") && fn["name"].is_string()) ? fn["name"].as_str() : "";
            json::Value args_obj;
            args_obj.type = json::Value::Object;
            if (fn.contains("arguments")) {
                if (fn["arguments"].is_object()) {
                    args_obj = fn["arguments"];
                } else if (fn["arguments"].is_string() && !fn["arguments"].as_str().empty()) {
                    try {
                        auto parsed = json::parse(fn["arguments"].as_str());
                        if (parsed.is_object()) args_obj = std::move(parsed);
                    } catch (...) {}
                }
            }
            std::string s = "<atem:function_calls>\n<atem:invoke name=\"" + muse_glimmer_escape_attr(fname) + "\">\n";
            for (const auto& kv : args_obj.obj) {
                s += "<atem:parameter name=\"" + muse_glimmer_escape_attr(kv.first) + "\">";
                if (kv.second.is_bool()) s += kv.second.b ? "true" : "false";
                else if (kv.second.is_null()) s += "null";
                else if (kv.second.is_string()) s += muse_glimmer_escape(kv.second.as_str());
                else s += muse_glimmer_escape(json::dump(kv.second));
                s += "</atem:parameter>\n";
            }
            s += "</atem:invoke>\n</atem:function_calls>";
            return s;
        };

        for (size_t i = 0; i < rest.size(); ++i) {
            const auto& m = *rest[i];
            const std::string role = m["role"].as_str();
            const std::string body = m.contains("content") ? muse_glimmer_escape(chat_extract_text(m["content"])) : "";
            const bool next_same_role = (i + 1 < rest.size() && (*rest[i + 1])["role"].as_str() == role);
            const char* end_tok = next_same_role ? "<|eom|>" : "<|eot|>";
            if (role == "system" || role == "developer" || role == "user") {
                sp("<|start|>");
                lit(role);
                sp("<|message|>");
                lit(body);
                sp("<|eot|>");
            } else if (role == "assistant") {
                std::string reasoning;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    reasoning = muse_glimmer_escape(m["reasoning_content"].as_str());
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    reasoning = muse_glimmer_escape(m["reasoning"].as_str());
                }
                if (!reasoning.empty()) {
                    sp("<|start|>");
                    lit("assistant to=self");
                    sp("<|message|>");
                    lit(reasoning);
                    sp("<|eom|>");
                }
                if (m.contains("tool_calls") && m["tool_calls"].is_array() && !m["tool_calls"].arr.empty()) {
                    if (!body.empty()) {
                        sp("<|start|>");
                        lit("assistant to=commentary");
                        sp("<|message|>");
                        lit(body);
                        sp("<|eom|>");
                    }
                    const auto& tcs = m["tool_calls"].arr;
                    for (size_t ti = 0; ti < tcs.size(); ++ti) {
                        const auto& tc = tcs[ti];
                        const json::Value& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                        const std::string fname = (fn.contains("name") && fn["name"].is_string()) ? fn["name"].as_str() : "tool";
                        sp("<|start|>");
                        lit("assistant to=" + muse_glimmer_escape_header(fname));
                        sp("<|message|>");
                        lit(render_atem_call(tc));
                        sp((ti + 1 == tcs.size()) ? end_tok : "<|eom|>");
                    }
                } else if (!body.empty() || reasoning.empty()) {
                    sp("<|start|>");
                    lit("assistant to=user");
                    sp("<|message|>");
                    lit(body);
                    sp("<|eot|>");
                }
            } else if (role == "tool") {
                std::string tname;
                if (m.contains("name") && m["name"].is_string() && !m["name"].as_str().empty()) {
                    tname = m["name"].as_str();
                } else if (m.contains("tool_call_id") && m["tool_call_id"].is_string()) {
                    auto it = tc_id_to_name.find(m["tool_call_id"].as_str());
                    if (it != tc_id_to_name.end()) tname = it->second;
                    else tname = m["tool_call_id"].as_str();
                }
                if (tname.empty()) tname = "tool";
                sp("<|start|>");
                lit("tool " + muse_glimmer_escape_header(tname));
                sp("<|message|>");
                lit("<tool_output name=\"" + muse_glimmer_escape_attr(tname) + "\">\n" + body + "\n</tool_output>");
                sp("<|eot|>");
            }
        }

        if (!enable_thinking) {
            if (has_tools) {
                sp("<|start|>");
                lit("assistant to=self");
                sp("<|message|>");
                sp("<|eom|>");
                sp("<|start|>");
                lit("assistant");
            } else {
                sp("<|start|>");
                lit("assistant to=user");
                sp("<|message|>");
            }
        } else {
            sp("<|start|>");
            lit("assistant");
        }
        return segs;
    }

    static std::vector<ChatSegment> render_mistral5_chat_segments(const json::Value& req) {
        std::vector<ChatSegment> segs;
        auto sp = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, true});
        };
        auto lit = [&](const std::string& s) {
            if (!s.empty()) segs.push_back({s, false});
        };
        sp("<s>");
        bool thinking_enabled = true;
        std::string eff;
        auto apply_effort = [&](const std::string& re) {
            if (re == "none" || re == "off") {
                thinking_enabled = false;
                eff.clear();
            } else if (re == "low" || re == "high" || re == "max") {
                thinking_enabled = true;
                eff = re;
            } else if (re == "minimal") {
                thinking_enabled = true;
                eff = "low";
            } else if (re == "medium") {
                thinking_enabled = true;
                eff = "high";
            } else if (re == "xhigh") {
                thinking_enabled = true;
                eff = "max";
            }
        };
        if (req.contains("reasoning_effort") && req["reasoning_effort"].is_string()) {
            apply_effort(req["reasoning_effort"].as_str());
        }
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("reasoning_effort") && ctk["reasoning_effort"].is_string()) {
                apply_effort(ctk["reasoning_effort"].as_str());
            }
            if (ctk.contains("enable_thinking") && !ctk["enable_thinking"].as_bool(true)) {
                thinking_enabled = false;
                eff.clear();
            }
        }
        if (thinking_enabled && !eff.empty()) {
            sp("[MODEL_SETTINGS]");
            lit("{\"reasoning_effort\":\"" + eff + "\"}");
            sp("[/MODEL_SETTINGS]");
        }
        if (req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty()) {
            sp("[AVAILABLE_TOOLS]");
            lit(json::dump(req["tools"]));
            sp("[/AVAILABLE_TOOLS]");
        }
        if (req.contains("messages") && req["messages"].is_array()) {
            for (const auto& m : req["messages"].arr) {
                if (!m.is_object()) continue;
                std::string role = m.contains("role") && m["role"].is_string() ? m["role"].as_str() : "";
                std::string content;
                if (m.contains("content") && m["content"].is_string()) {
                    content = m["content"].as_str();
                } else if (m.contains("content") && m["content"].is_array()) {
                    for (const auto& part : m["content"].arr) {
                        if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                            content += part["text"].as_str();
                        }
                    }
                }
                if (role == "system" || role == "developer") {
                    sp("[SYSTEM_PROMPT]");
                    lit(content);
                    sp("[/SYSTEM_PROMPT]");
                } else if (role == "user") {
                    sp("[INST]");
                    lit(content);
                    sp("[/INST]");
                } else if (role == "assistant") {
                    if (m.contains("reasoning_content") && m["reasoning_content"].is_string() && !m["reasoning_content"].as_str().empty()) {
                        sp("[THINK]");
                        lit(m["reasoning_content"].as_str());
                        sp("[/THINK]");
                    }
                    if (!content.empty()) lit(content);
                    if (m.contains("tool_calls") && m["tool_calls"].is_array()) {
                        for (const auto& tc : m["tool_calls"].arr) {
                            if (!tc.is_object() || !tc.contains("function") || !tc["function"].is_object()) continue;
                            const auto& fn = tc["function"];
                            std::string name = fn.contains("name") && fn["name"].is_string() ? fn["name"].as_str() : "";
                            std::string args = fn.contains("arguments") && fn["arguments"].is_string()
                                ? fn["arguments"].as_str()
                                : (fn.contains("arguments") ? json::dump(fn["arguments"]) : "{}");
                            sp("[TOOL_CALLS]");
                            lit(name);
                            sp("[ARGS]");
                            lit(args);
                        }
                    }
                    sp("</s>");
                } else if (role == "tool") {
                    sp("[TOOL_RESULTS]");
                    lit(content);
                    sp("[/TOOL_RESULTS]");
                }
            }
        }
        if (!thinking_enabled) {
            sp("[THINK]");
            sp("[/THINK]");
        }
        return segs;
    }

    std::vector<int32_t> encode_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) const {
        std::vector<int32_t> ids;
        const auto segs = (chat_template == ChatTemplate::Qwen4) ? render_qwen4_chat_segments(req, image_token_counts)
            : (chat_template == ChatTemplate::Ergo) ? render_ergo_chat_segments(req)
            : (chat_template == ChatTemplate::Gemma4) ? render_gemma4_segments(req)
            : (chat_template == ChatTemplate::MuseGlimmer) ? render_muse_glimmer_segments(req)
            : (chat_template == ChatTemplate::Mistral5) ? render_mistral5_chat_segments(req)
            : (chat_template == ChatTemplate::ChatML) ? render_chatml_segments(req, chatml_think_mode)
            : (chat_template == ChatTemplate::DeepSeekR1) ? render_deepseek_r1_segments(req)
            : (chat_template == ChatTemplate::Llama3) ? render_llama3_segments(req)
            : render_chat_segments(req, image_token_counts);
        for (const auto& seg : segs) {
            encode_into(seg.text, ids, seg.allow_special);
        }
        return ids;
    }

    static std::string render_deepseek_chat(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) {
        std::string out = "<｜begin▁of▁sentence｜>";
        bool enable_thinking = true;
        bool explicit_thinking_mode = false;
        int budget = 75;
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("thinking_mode") && ctk["thinking_mode"].is_string()) {
                enable_thinking = (ctk["thinking_mode"].as_str() == "thinking");
                explicit_thinking_mode = true;
            } else if (ctk.contains("thinking") && ctk["thinking"].is_bool()) {
                enable_thinking = ctk["thinking"].as_bool(true);
                explicit_thinking_mode = true;
            } else if (ctk.contains("enable_thinking") && ctk["enable_thinking"].is_bool()) {
                enable_thinking = ctk["enable_thinking"].as_bool(true);
                explicit_thinking_mode = true;
            }
        }
        if (req.contains("reasoning_effort")) {
            if (req["reasoning_effort"].is_string()) {
                std::string re = req["reasoning_effort"].as_str();
                if (re == "none") {
                    if (!explicit_thinking_mode) enable_thinking = false;
                    budget = 75;
                } else if (re == "minimal" || re == "low") {
                    budget = 50;
                } else if (re == "medium" || re == "high" || re == "xhigh") {
                    budget = 75;
                } else if (re == "max") {
                    budget = 100;
                }
            } else if (req["reasoning_effort"].is_number()) {
                budget = std::clamp(req["reasoning_effort"].as_int(), 1, 100);
            }
        }

        const auto& msgs = req["messages"];
        bool drop_thinking = true;
        if (req.contains("chat_template_kwargs") && req["chat_template_kwargs"].is_object()) {
            const auto& ctk = req["chat_template_kwargs"];
            if (ctk.contains("drop_thinking")) drop_thinking = ctk["drop_thinking"].as_bool(true);
        }
        bool tool_choice_none = req.contains("tool_choice") && req["tool_choice"].is_string() &&
                                req["tool_choice"].as_str() == "none";
        bool tool_choice_required = req.contains("tool_choice") && req["tool_choice"].is_string() &&
                                    req["tool_choice"].as_str() == "required";
        bool has_tools = !tool_choice_none && req.contains("tools") && req["tools"].is_array() && !req["tools"].arr.empty();
        bool effective_drop = drop_thinking && !has_tools;

        auto build_tools_block = [&]() -> std::string {
            if (!has_tools) return "";
            std::string tb;
            tb += "## Tools\n\n"
                  "You have access to a set of tools to help answer the user's question. "
                  "You can invoke tools by writing a \"<｜DSML｜ calls>\" block like the following:\n\n"
                  "<｜DSML｜ calls>\n"
                  "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
                  "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
                  "...\n"
                  "</｜DSML｜ invoke>\n"
                  "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
                  "...\n"
                  "</｜DSML｜ invoke>\n"
                  "</｜DSML｜ calls>\n\n"
                  "String parameters should be specified as is and set `string=\"true\"`. "
                  "For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\n"
                  "If thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\n"
                  "Otherwise, output directly after </think> with tool calls or final response.\n\n"
                  "### Available Tool Schemas\n\n";
            for (size_t i = 0; i < req["tools"].arr.size(); ++i) {
                const auto& t = req["tools"].arr[i];
                const auto& fn = (t.is_object() && t.contains("function") && t["function"].is_object())
                                     ? t["function"]
                                     : t;
                if (i > 0) tb += "\n";
                tb += json::dump(fn);
            }
            tb += "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n";
            if (tool_choice_required) {
                tb += "\nYou MUST call at least one of the available tools above in your response using a <｜DSML｜ calls> block. Do not respond with plain text alone.\n";
            }
            return tb;
        };

        auto render_dsml_tool_calls = [&](const json::Value& tcs) -> std::string {
            if (!tcs.is_array() || tcs.arr.empty()) return "";
            std::string res = "\n\n<｜DSML｜ calls>\n";
            for (const auto& tc : tcs.arr) {
                if (!tc.is_object()) continue;
                const auto& fn = (tc.contains("function") && tc["function"].is_object()) ? tc["function"] : tc;
                std::string name = fn.contains("name") ? fn["name"].as_str() : "";
                res += "<｜DSML｜ invoke name=\"" + name + "\">\n";
                json::Value args_obj;
                if (fn.contains("arguments")) {
                    if (fn["arguments"].is_string()) {
                        try { args_obj = json::parse(fn["arguments"].as_str()); } catch (...) {}
                    } else if (fn["arguments"].is_object()) {
                        args_obj = fn["arguments"];
                    }
                }
                if (args_obj.is_object()) {
                    for (const auto& kv : args_obj.obj) {
                        bool is_str = kv.second.is_string();
                        std::string vstr = is_str ? kv.second.as_str() : json::dump(kv.second);
                        res += "<｜DSML｜ parameter name=\"" + kv.first + "\" string=\""
                             + (is_str ? "true" : "false") + "\">" + vstr + "</｜DSML｜ parameter>\n";
                    }
                }
                res += "</｜DSML｜ invoke>\n";
            }
            res += "</｜DSML｜ calls>";
            return res;
        };

        int last_user_idx = -1;
        for (size_t i = 0; i < msgs.arr.size(); ++i) {
            std::string r = msgs.arr[i]["role"].as_str();
            if (r == "user" || (r == "system" && i > 0)) last_user_idx = static_cast<int>(i);
        }
        bool tools_injected = false;
        bool in_user_turn = false;
        size_t img_cursor = 0;
        for (size_t idx = 0; idx < msgs.arr.size(); ++idx) {
            const auto& m = msgs.arr[idx];
            std::string role = m["role"].as_str();
            if (idx == 0 && (enable_thinking || role == "system" || has_tools)) {
                out += "<｜System｜>";
            }
            if (idx == 0 && enable_thinking) {
                out += "Reasoning Effort: " + std::to_string(budget) +
                       " (range 1-100, the higher the value, the more thorough the reasoning)\n\n";
            }
            std::string content;
            if (m.contains("content") && m["content"].is_string()) {
                content = m["content"].as_str();
            } else if (m.contains("content") && m["content"].is_array()) {
                std::vector<std::string> parts;
                bool has_image_part = false;
                for (const auto& part : m["content"].arr) {
                    if (part.is_string()) {
                        parts.push_back(part.as_str());
                    } else if (part.is_object() && part.contains("type") && part["type"].is_string() &&
                               (part["type"].as_str() == "image_url" || part["type"].as_str() == "input_image" || part["type"].as_str() == "image")) {
                        has_image_part = true;
                        int n_tok = 1;
                        if (image_token_counts && img_cursor < image_token_counts->size()) {
                            n_tok = std::max(1, (*image_token_counts)[img_cursor]);
                        }
                        ++img_cursor;
                        std::string span;
                        span.reserve(static_cast<size_t>(n_tok) * 22u);
                        for (int k = 0; k < n_tok; ++k) span += "<｜deepseek_image｜>";
                        parts.push_back(std::move(span));
                    } else if (part.is_object() && part.contains("text") && part["text"].is_string()) {
                        parts.push_back(part["text"].as_str());
                    }
                }
                const char* sep = has_image_part ? "\n\n" : "";
                for (size_t pi = 0; pi < parts.size(); ++pi) {
                    if (pi > 0 && sep[0] != '\0') content += sep;
                    content += parts[pi];
                }
            }
            if (role == "system") {
                in_user_turn = false;
                if (idx > 0) out += "<｜System｜>";
                out += content;
                if (has_tools && !tools_injected) {
                    out += "\n\n";
                    out += build_tools_block();
                    tools_injected = true;
                }
            } else if (role == "user") {
                if (has_tools && !tools_injected) {
                    out += "\n\n";
                    out += build_tools_block();
                    tools_injected = true;
                }
                if (in_user_turn) {
                    out += "\n\n" + content;
                } else {
                    out += "<｜User｜>" + content;
                    in_user_turn = true;
                }
            } else if (role == "tool") {
                if (has_tools && !tools_injected) {
                    out += "\n\n";
                    out += build_tools_block();
                    tools_injected = true;
                }
                std::string tr = "<tool_result>" + content + "</tool_result>";
                if (in_user_turn) {
                    out += "\n\n" + tr;
                } else {
                    out += "<｜User｜>" + tr;
                    in_user_turn = true;
                }
            } else if (role == "assistant") {
                in_user_turn = false;
                out += "<｜Assistant｜>";
                std::string rc;
                if (m.contains("reasoning_content") && m["reasoning_content"].is_string()) {
                    rc = m["reasoning_content"].as_str();
                } else if (m.contains("thinking") && m["thinking"].is_string()) {
                    rc = m["thinking"].as_str();
                } else if (m.contains("reasoning") && m["reasoning"].is_string()) {
                    rc = m["reasoning"].as_str();
                }
                if (enable_thinking && (!effective_drop || static_cast<int>(idx) > last_user_idx)) {
                    out += "<think>" + rc;
                }
                out += "</think>" + content;
                if (m.contains("tool_calls")) {
                    out += render_dsml_tool_calls(m["tool_calls"]);
                }
                out += "<｜end▁of▁sentence｜>";
            }
        }
        out += "<｜Assistant｜>";
        if (enable_thinking) {
            out += "<think>";
        } else {
            out += "</think>";
        }
        return out;
    }

    static std::vector<std::pair<std::string, std::string>> parse_deepseek_dsml_calls(const std::string& block) {
        std::vector<std::pair<std::string, std::string>> out;
        auto extract_attr = [](const std::string& tag, const std::string& key) -> std::string {
            std::string pat = key + "=\"";
            size_t p = tag.find(pat);
            if (p == std::string::npos) return "";
            p += pat.size();
            size_t q = tag.find('"', p);
            if (q == std::string::npos) return "";
            return tag.substr(p, q - p);
        };
        auto find_tag = [](const std::string& s, size_t from, const char* t1, const char* t2) -> size_t {
            size_t p1 = s.find(t1, from);
            size_t p2 = s.find(t2, from);
            return std::min(p1, p2);
        };

        size_t pos = 0;
        while (pos < block.size()) {
            size_t inv_s = find_tag(block, pos, "<｜DSML｜ invoke", "<｜DSML｜invoke");
            if (inv_s == std::string::npos) break;
            size_t inv_gt = block.find('>', inv_s);
            if (inv_gt == std::string::npos) break;
            std::string inv_tag = block.substr(inv_s, inv_gt - inv_s + 1);
            std::string tool_name = extract_attr(inv_tag, "name");
            size_t inv_e = find_tag(block, inv_gt + 1, "</｜DSML｜ invoke>", "</｜DSML｜invoke>");
            if (inv_e == std::string::npos) break;
            std::string body = block.substr(inv_gt + 1, inv_e - (inv_gt + 1));

            json::Value args_obj;
            args_obj.type = json::Value::Object;
            bool truncated_param = false;
            size_t ppos = 0;
            while (ppos < body.size()) {
                size_t ps = find_tag(body, ppos, "<｜DSML｜ parameter", "<｜DSML｜parameter");
                if (ps == std::string::npos) break;
                size_t pgt = body.find('>', ps);
                if (pgt == std::string::npos) { truncated_param = true; break; }
                std::string ptag = body.substr(ps, pgt - ps + 1);
                std::string pname = extract_attr(ptag, "name");
                std::string pstr = extract_attr(ptag, "string");
                size_t pe = find_tag(body, pgt + 1, "</｜DSML｜ parameter>", "</｜DSML｜parameter>");
                if (pe == std::string::npos) { truncated_param = true; break; }
                std::string raw_val = body.substr(pgt + 1, pe - (pgt + 1));
                if (!pname.empty()) {
                    if (pstr == "false") {
                        try {
                            args_obj[pname] = json::parse(raw_val);
                        } catch (...) {
                            args_obj[pname] = json::Value{json::Value::String, false, 0, raw_val};
                        }
                    } else {
                        args_obj[pname] = json::Value{json::Value::String, false, 0, raw_val};
                    }
                }
                size_t close_gt = body.find('>', pe);
                ppos = (close_gt == std::string::npos) ? body.size() : close_gt + 1;
            }

            if (!tool_name.empty() && !truncated_param) {
                out.emplace_back(tool_name, json::dump(args_obj));
            }
            size_t inv_close_gt = block.find('>', inv_e);
            pos = (inv_close_gt == std::string::npos) ? block.size() : inv_close_gt + 1;
        }
        return out;
    }

    std::string render_chat_for_format(const json::Value& req, const std::vector<int>* image_token_counts = nullptr) const {
        if (chat_format == ChatFormat::DeepSeek) {
            return render_deepseek_chat(req, image_token_counts);
        }
        return render_chat(req);
    }
};

inline std::string extract_complete_utf8_prefix(std::string& pending) {
    if (pending.empty()) return "";
    size_t n = pending.size();
    size_t i = n - 1;
    size_t cont = 0;
    while (i > 0 && cont < 3 && (static_cast<unsigned char>(pending[i]) & 0xC0u) == 0x80u) {
        --i;
        ++cont;
    }
    unsigned char lead = static_cast<unsigned char>(pending[i]);
    size_t expected = 1;
    if ((lead & 0x80u) == 0x00u) expected = 1;
    else if ((lead & 0xE0u) == 0xC0u) expected = 2;
    else if ((lead & 0xF0u) == 0xE0u) expected = 3;
    else if ((lead & 0xF8u) == 0xF0u) expected = 4;
    else expected = 1;

    size_t avail = n - i;
    if (avail < expected) {
        std::string out = pending.substr(0, i);
        pending.erase(0, i);
        return out;
    }
    std::string out = std::move(pending);
    pending.clear();
    return out;
}

inline bool parse_qwen4_xml_tool(const std::string& raw, std::string& fname, std::string& fargs,
                                 const json::Value* tools = nullptr) {
    auto trim_ws = [](std::string s) -> std::string {
        size_t a = s.find_first_not_of(" \t\r\n");
        if (a == std::string::npos) return "";
        size_t b = s.find_last_not_of(" \t\r\n");
        return s.substr(a, b - a + 1);
    };
    size_t fpos = raw.find("<function=");
    if (fpos == std::string::npos) return false;
    size_t fend = raw.find('>', fpos + 10);
    if (fend == std::string::npos) return false;
    fname = trim_ws(raw.substr(fpos + 10, fend - (fpos + 10)));
    if (fname.empty()) return false;

    const json::Value* params_root = nullptr;
    const json::Value* props = nullptr;
    if (tools && tools->is_array()) {
        for (const auto& t : tools->arr) {
            if (!t.is_object()) continue;
            const json::Value* fn = t.contains("function") && t["function"].is_object() ? &t["function"] : &t;
            if (fn->contains("name") && (*fn)["name"].is_string() && (*fn)["name"].as_str() == fname) {
                if (fn->contains("parameters") && (*fn)["parameters"].is_object()) {
                    params_root = &(*fn)["parameters"];
                    if (params_root->contains("properties") && (*params_root)["properties"].is_object()) {
                        props = &(*params_root)["properties"];
                    }
                }
                break;
            }
        }
    }

    auto is_strict_json_number = [](const std::string& s) -> bool {
        if (s.empty()) return false;
        size_t i = 0, n = s.size();
        if (s[i] == '-') {
            ++i;
            if (i == n) return false;
        }
        if (s[i] == '0') {
            ++i;
            if (i < n && s[i] >= '0' && s[i] <= '9') return false;
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return false;
        }
        if (i < n && s[i] == '.') {
            ++i;
            if (i == n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < n && (s[i] == '+' || s[i] == '-')) ++i;
            if (i == n || s[i] < '0' || s[i] > '9') return false;
            while (i < n && s[i] >= '0' && s[i] <= '9') ++i;
        }
        return i == n;
    };

    json::Value args_obj;
    args_obj.type = json::Value::Object;
    size_t cur = fend + 1;
    bool found_fn_close = false;
    while (cur < raw.size()) {
        while (cur < raw.size() && (raw[cur] == ' ' || raw[cur] == '\t' || raw[cur] == '\r' || raw[cur] == '\n')) {
            ++cur;
        }
        if (cur >= raw.size()) break;
        if (raw.compare(cur, 11, "</function>") == 0) {
            size_t tail = cur + 11;
            while (tail < raw.size() && (raw[tail] == ' ' || raw[tail] == '\t' || raw[tail] == '\r' || raw[tail] == '\n')) {
                ++tail;
            }
            if (tail != raw.size()) return false;
            found_fn_close = true;
            break;
        }
        if (raw.compare(cur, 11, "<parameter=") != 0) {
            return false;
        }
        size_t pend = raw.find('>', cur + 11);
        if (pend == std::string::npos) return false;
        std::string pkey = trim_ws(raw.substr(cur + 11, pend - (cur + 11)));
        size_t vstart = pend + 1;
        size_t pclose = std::string::npos;
        size_t search_pos = vstart;
        while (true) {
            size_t cand = raw.find("</parameter>", search_pos);
            if (cand == std::string::npos) break;
            size_t after = cand + 12;
            while (after < raw.size() && (raw[after] == ' ' || raw[after] == '\t' || raw[after] == '\r' || raw[after] == '\n')) {
                ++after;
            }
            if (after < raw.size()) {
                if (raw.compare(after, 11, "<parameter=") == 0) {
                    pclose = cand;
                    break;
                }
                if (raw.compare(after, 11, "</function>") == 0) {
                    size_t tail = after + 11;
                    while (tail < raw.size() && (raw[tail] == ' ' || raw[tail] == '\t' || raw[tail] == '\r' || raw[tail] == '\n')) {
                        ++tail;
                    }
                    if (tail == raw.size()) {
                        pclose = cand;
                        break;
                    }
                }
            }
            search_pos = cand + 12;
        }
        if (pclose == std::string::npos) return false;
        std::string pval = raw.substr(vstart, pclose - vstart);
        if (pval.size() >= 2 && pval[0] == '\r' && pval[1] == '\n') pval.erase(0, 2);
        else if (!pval.empty() && pval[0] == '\n') pval.erase(0, 1);
        if (pval.size() >= 2 && pval[pval.size() - 2] == '\r' && pval.back() == '\n') pval.erase(pval.size() - 2);
        else if (!pval.empty() && pval.back() == '\n') pval.pop_back();

        if (!pkey.empty()) {
            bool schema_string = false;
            bool schema_nullable = false;
            if (props && props->contains(pkey) && (*props)[pkey].is_object()) {
                auto resolve_ref = [&](const std::string& ref) -> const json::Value* {
                    if (!params_root || ref.size() < 2 || ref[0] != '#' || ref[1] != '/') return nullptr;
                    const json::Value* cur_v = params_root;
                    size_t pos = 2;
                    while (pos < ref.size()) {
                        size_t slash = ref.find('/', pos);
                        std::string seg = (slash == std::string::npos) ? ref.substr(pos) : ref.substr(pos, slash - pos);
                        if (!cur_v->is_object() || !cur_v->contains(seg)) return nullptr;
                        cur_v = &(*cur_v)[seg];
                        if (slash == std::string::npos) break;
                        pos = slash + 1;
                    }
                    return cur_v;
                };
                auto inspect_schema = [&](auto& self, const json::Value& sch, bool& has_str, bool& has_null, int depth) -> bool {
                    if (!sch.is_object() || depth > 8) return false;
                    if (sch.contains("$ref") && sch["$ref"].is_string()) {
                        const json::Value* target = resolve_ref(sch["$ref"].as_str());
                        return target ? self(self, *target, has_str, has_null, depth + 1) : false;
                    }
                    if (sch.contains("type")) {
                        const auto& pt = sch["type"];
                        if (pt.is_string()) {
                            if (pt.as_str() == "string") { has_str = true; return true; }
                            if (pt.as_str() == "null") { has_null = true; return true; }
                            return false;
                        }
                        if (pt.is_array() && !pt.arr.empty()) {
                            for (const auto& item : pt.arr) {
                                if (!item.is_string()) return false;
                                if (item.as_str() == "string") has_str = true;
                                else if (item.as_str() == "null") has_null = true;
                                else return false;
                            }
                            return true;
                        }
                        return false;
                    }
                    const json::Value* branches = nullptr;
                    if (sch.contains("anyOf") && sch["anyOf"].is_array()) branches = &sch["anyOf"];
                    else if (sch.contains("oneOf") && sch["oneOf"].is_array()) branches = &sch["oneOf"];
                    if (branches && !branches->arr.empty()) {
                        for (const auto& br : branches->arr) {
                            if (!self(self, br, has_str, has_null, depth + 1)) return false;
                        }
                        return true;
                    }
                    return false;
                };
                bool has_str = false, has_null = false;
                if (inspect_schema(inspect_schema, (*props)[pkey], has_str, has_null, 0) && has_str) {
                    schema_string = true;
                    schema_nullable = has_null;
                }
            }
            json::Value jv;
            bool parsed_json = false;
            std::string trimmed = trim_ws(pval);
            if (schema_string) {
                if (schema_nullable && trimmed == "null") {
                    jv = json::Value{json::Value::Null, false, 0, ""};
                    parsed_json = true;
                }
            } else {
                if (trimmed == "true" || trimmed == "True" || trimmed == "TRUE") {
                    jv = json::Value{json::Value::Bool, true, 0, ""};
                    parsed_json = true;
                } else if (trimmed == "false" || trimmed == "False" || trimmed == "FALSE") {
                    jv = json::Value{json::Value::Bool, false, 0, ""};
                    parsed_json = true;
                } else if (trimmed == "null") {
                    jv = json::Value{json::Value::Null, false, 0, ""};
                    parsed_json = true;
                } else if (!trimmed.empty() && (trimmed[0] == '{' || trimmed[0] == '[')) {
                    try {
                        jv = json::parse(trimmed);
                        parsed_json = true;
                    } catch (...) {}
                } else if (is_strict_json_number(trimmed)) {
                    try {
                        jv = json::parse(trimmed);
                        if (jv.is_number()) parsed_json = true;
                    } catch (...) {}
                }
            }
            if (!parsed_json) {
                jv = json::Value{json::Value::String, false, 0, pval};
            }
            args_obj.obj[pkey] = std::move(jv);
        }
        cur = pclose + 12;
    }
    if (!found_fn_close) return false;
    fargs = json::dump(args_obj);
    return true;
}

inline bool parse_gemma4_tool_call(const std::string& raw, std::string& fname, std::string& fargs) {
    const std::string kQ = "<|\"|>";
    size_t pos = raw.find_first_not_of(" \t\r\n");
    if (pos == std::string::npos) return false;
    if (raw.compare(pos, 5, "call:") == 0) pos += 5;
    size_t brace = raw.find('{', pos);
    if (brace == std::string::npos) return false;
    fname = raw.substr(pos, brace - pos);
    while (!fname.empty() && (fname.back() == ' ' || fname.back() == '\t' || fname.back() == '\r' || fname.back() == '\n')) {
        fname.pop_back();
    }
    if (fname.empty()) return false;

    size_t p = brace;
    auto skip_ws = [&]() {
        while (p < raw.size() && (raw[p] == ' ' || raw[p] == '\t' || raw[p] == '\r' || raw[p] == '\n')) ++p;
    };
    auto parse_gstr = [&](std::string& out) -> bool {
        if (raw.compare(p, kQ.size(), kQ) == 0) {
            p += kQ.size();
            size_t end = raw.find(kQ, p);
            if (end == std::string::npos) return false;
            out = raw.substr(p, end - p);
            p = end + kQ.size();
            return true;
        }
        if (p < raw.size() && raw[p] == '"') {
            ++p;
            out.clear();
            while (p < raw.size() && raw[p] != '"') {
                if (raw[p] == '\\' && p + 1 < raw.size()) {
                    char nx = raw[++p];
                    if (nx == 'n') out.push_back('\n');
                    else if (nx == 't') out.push_back('\t');
                    else if (nx == 'r') out.push_back('\r');
                    else out.push_back(nx);
                    ++p;
                } else {
                    out.push_back(raw[p++]);
                }
            }
            if (p >= raw.size() || raw[p] != '"') return false;
            ++p;
            return true;
        }
        return false;
    };

    auto parse_val = [&](auto& self, json::Value& out, int depth) -> bool {
        if (depth > 32) return false;
        skip_ws();
        if (p >= raw.size()) return false;
        if (raw.compare(p, kQ.size(), kQ) == 0 || raw[p] == '"') {
            std::string s;
            if (!parse_gstr(s)) return false;
            out = json::Value{json::Value::String, false, 0, std::move(s)};
            return true;
        }
        if (raw[p] == '{') {
            ++p;
            out = json::Value{json::Value::Object, false, 0, ""};
            skip_ws();
            if (p < raw.size() && raw[p] == '}') { ++p; return true; }
            while (p < raw.size()) {
                skip_ws();
                std::string key;
                if (raw.compare(p, kQ.size(), kQ) == 0 || raw[p] == '"') {
                    if (!parse_gstr(key)) return false;
                } else {
                    size_t k0 = p;
                    while (p < raw.size() && raw[p] != ':' && raw[p] != '}' && raw[p] != ',' &&
                           raw[p] != ' ' && raw[p] != '\t' && raw[p] != '\r' && raw[p] != '\n') ++p;
                    key = raw.substr(k0, p - k0);
                }
                if (key.empty()) return false;
                skip_ws();
                if (p >= raw.size() || raw[p] != ':') return false;
                ++p;
                json::Value val;
                if (!self(self, val, depth + 1)) return false;
                out.obj[key] = std::move(val);
                skip_ws();
                if (p < raw.size() && raw[p] == ',') { ++p; continue; }
                if (p < raw.size() && raw[p] == '}') { ++p; return true; }
                return false;
            }
            return false;
        }
        if (raw[p] == '[') {
            ++p;
            out = json::Value{json::Value::Array, false, 0, ""};
            skip_ws();
            if (p < raw.size() && raw[p] == ']') { ++p; return true; }
            while (p < raw.size()) {
                json::Value elem;
                if (!self(self, elem, depth + 1)) return false;
                out.arr.push_back(std::move(elem));
                skip_ws();
                if (p < raw.size() && raw[p] == ',') { ++p; continue; }
                if (p < raw.size() && raw[p] == ']') { ++p; return true; }
                return false;
            }
            return false;
        }
        size_t t0 = p;
        while (p < raw.size() && raw[p] != ',' && raw[p] != '}' && raw[p] != ']' &&
               raw[p] != ' ' && raw[p] != '\t' && raw[p] != '\r' && raw[p] != '\n') ++p;
        std::string tok = raw.substr(t0, p - t0);
        if (tok.empty()) return false;
        if (tok == "true") { out = json::Value{json::Value::Bool, true, 0, ""}; return true; }
        if (tok == "false") { out = json::Value{json::Value::Bool, false, 0, ""}; return true; }
        if (tok == "null") { out = json::Value{json::Value::Null, false, 0, ""}; return true; }
        try {
            out = json::parse(tok);
            return out.is_number();
        } catch (...) {
            out = json::Value{json::Value::String, false, 0, std::move(tok)};
            return true;
        }
    };

    json::Value args_obj;
    if (!parse_val(parse_val, args_obj, 0) || !args_obj.is_object()) return false;
    fargs = json::dump(args_obj);
    return true;
}

inline bool Tokenizer::parse_tool_call(const std::string& raw, std::string& fname, std::string& fargs,
                                       const json::Value* req_tools) const {
    size_t first_non_ws = raw.find_first_not_of(" \t\r\n");
    if (first_non_ws == std::string::npos) return false;
    if (chat_template == ChatTemplate::Gemma4 && raw[first_non_ws] != '{') {
        return parse_gemma4_tool_call(raw, fname, fargs);
    }
    if (chat_template == ChatTemplate::Mistral5 && raw[first_non_ws] != '{') {
        const std::string tag = "[ARGS]";
        size_t pos = raw.find(tag, first_non_ws);
        if (pos != std::string::npos) {
            fname = raw.substr(first_non_ws, pos - first_non_ws);
            while (!fname.empty() && (fname.back() == ' ' || fname.back() == '\t' || fname.back() == '\r' || fname.back() == '\n')) {
                fname.pop_back();
            }
            fargs = raw.substr(pos + tag.size());
            size_t a0 = fargs.find_first_not_of(" \t\r\n");
            fargs = (a0 == std::string::npos) ? "{}" : fargs.substr(a0);
            return !fname.empty();
        }
    }
    const bool is_qwen4_xml = (chat_template == ChatTemplate::Qwen4) && (raw[first_non_ws] == '<');
    if (is_qwen4_xml) {
        return parse_qwen4_xml_tool(raw, fname, fargs, req_tools);
    }
    if (raw[first_non_ws] == '<' && raw.find("<atem:invoke", first_non_ws) != std::string::npos) {
        auto calls = parse_atem_tool_calls(raw, req_tools);
        if (!calls.empty()) {
            fname = std::move(calls[0].first);
            fargs = std::move(calls[0].second);
            return true;
        }
        return false;
    }
    auto obj = json::parse(raw);
    fname = obj["name"].as_str();
    if (obj.contains("args")) fargs = json::dump(obj["args"]);
    else if (obj.contains("arguments")) fargs = obj["arguments"].is_string() ? obj["arguments"].as_str() : json::dump(obj["arguments"]);
    else fargs = "{}";
    return true;
}

} // namespace ink
