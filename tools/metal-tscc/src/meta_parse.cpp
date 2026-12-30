#include "meta_parse.hpp"
#include "char_set_eval.hpp"

#include <algorithm>
#include <cstring>
#include <string_view>

namespace tscc {

namespace {

inline bool is_sp(uint8_t c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }
inline bool is_dig(uint8_t c) { return c >= '0' && c <= '9'; }
inline bool is_id0(uint8_t c) { return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_'; }
inline bool is_id(uint8_t c) { return is_id0(c) || is_dig(c); }

inline void skip_ws(const uint8_t* s, size_t& p, size_t end) {
    while (p < end) {
        if (is_sp(s[p])) { ++p; continue; }
        if (p + 1 < end && s[p] == '/' && s[p + 1] == '/') {
            p += 2;
            while (p < end && s[p] != '\n') ++p;
            continue;
        }
        if (p + 1 < end && s[p] == '/' && s[p + 1] == '*') {
            p += 2;
            while (p + 1 < end && !(s[p] == '*' && s[p + 1] == '/')) ++p;
            if (p + 1 < end) p += 2;
            continue;
        }
        break;
    }
}

inline std::string_view read_ident(const uint8_t* s, size_t& p, size_t end) {
    skip_ws(s, p, end);
    size_t st = p;
    if (p < end && is_id0(s[p])) {
        ++p;
        while (p < end && is_id(s[p])) ++p;
    }
    return std::string_view(reinterpret_cast<const char*>(s + st), p - st);
}

inline bool read_u32(const uint8_t* s, size_t& p, size_t end, uint32_t& out) {
    skip_ws(s, p, end);
    if (p >= end) return false;
    if (p + 1 < end && s[p] == '0' && (s[p + 1] == 'x' || s[p + 1] == 'X')) {
        p += 2;
        uint32_t v = 0;
        size_t cnt = 0;
        while (p < end) {
            uint8_t c = s[p];
            uint32_t d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
            else break;
            v = (v << 4) | d;
            ++p; ++cnt;
        }
        if (cnt == 0) return false;
        out = v;
        return true;
    }
    if (!is_dig(s[p])) return false;
    uint32_t v = 0;
    while (p < end && is_dig(s[p])) {
        v = v * 10u + uint32_t(s[p] - '0');
        ++p;
    }
    out = v;
    return true;
}

inline bool read_i32(const uint8_t* s, size_t& p, size_t end, int32_t& out) {
    skip_ws(s, p, end);
    bool neg = false;
    if (p < end && s[p] == '-') { neg = true; ++p; }
    uint32_t mag = 0;
    if (!read_u32(s, p, end, mag)) return false;
    out = neg ? -int32_t(mag) : int32_t(mag);
    return true;
}

// Parse one or more adjacent C string literals with full C escape decoding
bool read_c_string(const uint8_t* s, size_t& p, size_t end, std::string& out) {
    out.clear();
    skip_ws(s, p, end);
    if (p >= end || s[p] != '"') return false;
    while (p < end && s[p] == '"') {
        ++p;
        while (p < end && s[p] != '"') {
            if (s[p] == '\\') {
                ++p;
                if (p >= end) return false;
                uint8_t e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\'': out.push_back('\''); break;
                    case '\\': out.push_back('\\'); break;
                    case '?':  out.push_back('?'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'v':  out.push_back('\v'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'a':  out.push_back('\a'); break;
                    case '0': case '1': case '2': case '3':
                    case '4': case '5': case '6': case '7': {
                        uint32_t val = e - '0';
                        for (int k = 0; k < 2 && p < end && s[p] >= '0' && s[p] <= '7'; ++k) {
                            val = (val << 3) | uint32_t(s[p++] - '0');
                        }
                        out.push_back(static_cast<char>(val & 0xFFu));
                        break;
                    }
                    case 'x': {
                        uint32_t val = 0;
                        while (p < end) {
                            uint8_t c = s[p];
                            uint32_t d;
                            if (c >= '0' && c <= '9') d = c - '0';
                            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
                            else if (c >= 'A' && c <= 'F') d = c - 'A' + 10;
                            else break;
                            val = (val << 4) | d;
                            ++p;
                        }
                        out.push_back(static_cast<char>(val & 0xFFu));
                        break;
                    }
                    default: out.push_back(static_cast<char>(e)); break;
                }
            } else {
                out.push_back(static_cast<char>(s[p++]));
            }
        }
        if (p >= end || s[p] != '"') return false;
        ++p;
        skip_ws(s, p, end);
    }
    return true;
}

inline bool lookup_sym(
    const std::unordered_map<std::string_view, uint32_t>& env,
    const uint8_t* s, size_t& p, size_t end, uint32_t& out
) {
    skip_ws(s, p, end);
    if (p < end && is_dig(s[p])) {
        return read_u32(s, p, end, out);
    }
    auto id = read_ident(s, p, end);
    if (id.empty()) return false;
    auto it = env.find(id);
    if (it == env.end()) return false;
    out = it->second;
    return true;
}

inline bool find_brace_body(const uint8_t* s, size_t decl_start, size_t decl_end, size_t& body_start, size_t& body_end) {
    size_t p = decl_start;
    while (p < decl_end && s[p] != '{') ++p;
    if (p >= decl_end) return false;
    body_start = p + 1;
    body_end = decl_end;
    return true;
}

inline bool parse_bracket_dim(std::string_view header, size_t which, uint32_t& out_num) {
    size_t pos = 0;
    for (size_t i = 0; i <= which; ++i) {
        size_t lb = header.find('[', pos);
        if (lb == std::string_view::npos) return false;
        size_t rb = header.find(']', lb + 1);
        if (rb == std::string_view::npos) return false;
        if (i == which) {
            std::string_view inner = header.substr(lb + 1, rb - lb - 1);
            size_t p = 0;
            return read_u32(reinterpret_cast<const uint8_t*>(inner.data()), p, inner.size(), out_num);
        }
        pos = rb + 1;
    }
    return false;
}

} // namespace

bool parse_file_metadata(
    const uint8_t* src_slab,
    uint32_t file_slab_off,
    uint32_t file_len,
    const SectionMarker* raw_markers,
    uint32_t marker_count,
    ParsedGrammarMeta& out,
    std::string& err
) {
    const uint8_t* base = src_slab + file_slab_off;

    // Sort markers by byte_off
    std::vector<SectionMarker> markers(raw_markers, raw_markers + marker_count);
    std::sort(markers.begin(), markers.end(), [](const SectionMarker& a, const SectionMarker& b) {
        return a.byte_off < b.byte_off;
    });

    // Helper: find matching closing marker (`};` or `}`) after marker index `mi`
    auto find_close = [&](size_t mi, uint32_t want_kind) -> size_t {
        for (size_t j = mi + 1; j < markers.size(); ++j) {
            if (markers[j].kind == want_kind) return markers[j].byte_off;
        }
        return file_len;
    };

    // 1. Parse #defines and enums first so symbol map is complete before parsing small tables
    std::unordered_map<std::string_view, uint32_t> env;
    env.reserve(2048);
    env["ts_builtin_sym_end"] = 0u;
    env["ts_builtin_sym_error"] = 65535u;
    env["true"] = 1u;
    env["false"] = 0u;

    uint32_t required_mask = 0u;
    for (size_t i = 0; i < markers.size(); ++i) {
        const auto& m = markers[i];
        if (m.kind == SEC_DEFINE) {
            size_t p = m.byte_off + 8; // skip "#define "
            size_t line_end = p;
            while (line_end < file_len && base[line_end] != '\n') ++line_end;
            auto name = read_ident(base, p, line_end);
            uint32_t val = 0;
            if (name == "LANGUAGE_VERSION" && read_u32(base, p, line_end, val)) {
                out.abi_version = val; required_mask |= (1u << 0);
            } else if (name == "STATE_COUNT" && read_u32(base, p, line_end, val)) {
                out.state_count = val; required_mask |= (1u << 1);
            } else if (name == "LARGE_STATE_COUNT" && read_u32(base, p, line_end, val)) {
                out.large_state_count = val; required_mask |= (1u << 2);
            } else if (name == "SYMBOL_COUNT" && read_u32(base, p, line_end, val)) {
                out.symbol_count = val; required_mask |= (1u << 3);
            } else if (name == "ALIAS_COUNT" && read_u32(base, p, line_end, val)) {
                out.alias_count = val; required_mask |= (1u << 4);
            } else if (name == "TOKEN_COUNT" && read_u32(base, p, line_end, val)) {
                out.token_count = val; required_mask |= (1u << 5);
            } else if (name == "EXTERNAL_TOKEN_COUNT" && read_u32(base, p, line_end, val)) {
                out.external_token_count = val; required_mask |= (1u << 6);
            } else if (name == "FIELD_COUNT" && read_u32(base, p, line_end, val)) {
                out.field_count = val; required_mask |= (1u << 7);
            } else if (name == "MAX_ALIAS_SEQUENCE_LENGTH" && read_u32(base, p, line_end, val)) {
                out.max_alias_sequence_length = val; required_mask |= (1u << 8);
            } else if (name == "PRODUCTION_ID_COUNT" && read_u32(base, p, line_end, val)) {
                out.production_id_count = val; required_mask |= (1u << 9);
            } else if (name == "MAX_RESERVED_WORD_SET_SIZE" && read_u32(base, p, line_end, val)) {
                out.max_reserved_word_set_size = val;
            } else if (name == "SUPERTYPE_COUNT" && read_u32(base, p, line_end, val)) {
                out.supertype_count = val;
            }
        } else if (m.kind == SEC_ENUM) {
            size_t end_off = find_close(i, SEC_RBRACE_SEMI);
            size_t b0 = 0, b1 = 0;
            if (!find_brace_body(base, m.byte_off, end_off, b0, b1)) {
                err = "Malformed enum declaration";
                return false;
            }
            size_t p = b0;
            uint32_t next_val = 0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                auto ename = read_ident(base, p, b1);
                if (ename.empty()) break;
                skip_ws(base, p, b1);
                uint32_t val = next_val;
                if (p < b1 && base[p] == '=') {
                    ++p;
                    int32_t sv = 0;
                    if (!read_i32(base, p, b1, sv)) {
                        err = "Invalid enum initializer for " + std::string(ename);
                        return false;
                    }
                    val = static_cast<uint32_t>(sv);
                }
                env[ename] = val;
                next_val = val + 1u;
                skip_ws(base, p, b1);
                if (p < b1 && base[p] == ',') ++p;
            }
        }
    }

    // Fail-closed check: must be a real tree-sitter ABI v13, v14, or v15 parser.c
    if (required_mask != ((1u << 10) - 1u)) {
        err = "Not a valid tree-sitter parser.c (missing required #define constants)";
        return false;
    }
    if (out.abi_version != 13u && out.abi_version != 14u && out.abi_version != 15u) {
        err = "Unsupported tree-sitter LANGUAGE_VERSION=" + std::to_string(out.abi_version) + " (expected 13, 14, or 15)";
        return false;
    }
    if (out.state_count == 0 || out.symbol_count == 0 || out.large_state_count > out.state_count) {
        err = "Invalid tree-sitter state/symbol counts";
        return false;
    }

    // Build open-addressed GPU enum hash table and verify ZERO 64-bit hash collisions
    uint32_t cap = 64u;
    while (cap < env.size() * 4u) cap <<= 1u;
    out.gpu_ht.assign(cap, EnumHTEntry{0ull, 0u, 0u});
    out.ht_mask = cap - 1u;
    std::unordered_map<uint64_t, std::string_view> hash_verify;
    hash_verify.reserve(env.size() * 2);
    for (const auto& [k, v] : env) {
        uint64_t h = ts_dual_hash_host(reinterpret_cast<const uint8_t*>(k.data()), k.size());
        auto [it, ins] = hash_verify.emplace(h, k);
        if (!ins && it->second != k) {
            err = "64-bit dual-hash collision between " + std::string(it->second) + " and " + std::string(k);
            return false;
        }
        uint32_t slot = static_cast<uint32_t>(h) & out.ht_mask;
        while (out.gpu_ht[slot].key_hash != 0ull) {
            slot = (slot + 1u) & out.ht_mask;
        }
        out.gpu_ht[slot] = EnumHTEntry{h, v, 0u};
    }

    const uint32_t total_syms = out.symbol_count + out.alias_count;

    // 2. Process all static declarations and the exported tree_sitter_<lang> function
    bool seen_export = false;
    for (size_t i = 0; i < markers.size(); ++i) {
        const auto& m = markers[i];

        if (m.kind == SEC_TS_PUBLIC || m.kind == SEC_FUNC_EXPORT) {
            size_t line_end = m.byte_off;
            while (line_end < file_len && base[line_end] != '\n') ++line_end;
            std::string_view line(reinterpret_cast<const char*>(base + m.byte_off), line_end - m.byte_off);
            size_t fn_pos = line.find("tree_sitter_");
            if (fn_pos == std::string_view::npos) continue;
            // Distinguish forward declaration (`;`) from definition (`{`)
            if (line.find(';') != std::string_view::npos && line.find('{') == std::string_view::npos) continue;
            size_t p = m.byte_off + fn_pos;
            out.export_fn_name = std::string(read_ident(base, p, line_end));

            size_t fn_end = find_close(i, SEC_RBRACE);
            std::string_view fn_body(reinterpret_cast<const char*>(base + m.byte_off), fn_end - m.byte_off);
            size_t lang_pos = fn_body.find("static const TSLanguage language");
            if (lang_pos == std::string_view::npos) {
                lang_pos = fn_body.find("static TSLanguage language");
            }
            if (lang_pos == std::string_view::npos) {
                err = "Export function missing `static [const] TSLanguage language`";
                return false;
            }
            size_t lp = m.byte_off + lang_pos;
            while (lp < fn_end && base[lp] != '{') ++lp;
            if (lp >= fn_end) { err = "Malformed TSLanguage initializer"; return false; }
            ++lp;
            // Parse TSLanguage designated initializers
            while (lp < fn_end) {
                skip_ws(base, lp, fn_end);
                if (lp >= fn_end || base[lp] == '}') break;
                if (base[lp] == ',') { ++lp; continue; }
                if (base[lp] != '.') { ++lp; continue; }
                ++lp;
                auto fld = read_ident(base, lp, fn_end);
                skip_ws(base, lp, fn_end);
                if (lp < fn_end && base[lp] == '=') ++lp;
                skip_ws(base, lp, fn_end);

                if (fld == "keyword_lex_fn") {
                    auto rhs = read_ident(base, lp, fn_end);
                    out.has_keyword_lex_fn = (rhs == "ts_lex_keywords");
                } else if (fld == "keyword_capture_token") {
                    uint32_t sym = 0;
                    if (!lookup_sym(env, base, lp, fn_end, sym)) {
                        err = "Unknown keyword_capture_token";
                        return false;
                    }
                    out.keyword_capture_token = static_cast<uint16_t>(sym);
                } else if (fld == "external_scanner") {
                    if (lp >= fn_end || base[lp] != '{') { err = "Bad external_scanner init"; return false; }
                    ++lp;
                    size_t es_end = lp;
                    while (es_end < fn_end && base[es_end] != '}') ++es_end;
                    // 7 comma-separated items: states, symbol_map, create, destroy, scan, serialize, deserialize
                    std::vector<std::string> items;
                    size_t ep = lp;
                    while (ep < es_end) {
                        skip_ws(base, ep, es_end);
                        if (ep >= es_end) break;
                        size_t it_start = ep;
                        while (ep < es_end && base[ep] != ',') ++ep;
                        size_t it_end = ep;
                        while (it_end > it_start && is_sp(base[it_end - 1])) --it_end;
                        if (it_end > it_start) {
                            items.emplace_back(reinterpret_cast<const char*>(base + it_start), it_end - it_start);
                        }
                        if (ep < es_end && base[ep] == ',') ++ep;
                    }
                    if (items.size() != 7) {
                        err = "Expected 7 fields in external_scanner initializer";
                        return false;
                    }
                    out.has_external_scanner = true;
                    out.ext_fn_create      = items[2];
                    out.ext_fn_destroy     = items[3];
                    out.ext_fn_scan        = items[4];
                    out.ext_fn_serialize   = items[5];
                    out.ext_fn_deserialize = items[6];
                    lp = (es_end < fn_end) ? (es_end + 1) : fn_end;
                } else if (fld == "name") {
                    if (read_c_string(base, lp, fn_end, out.lang_name)) {
                        out.has_lang_name = true;
                    }
                } else if (fld == "metadata") {
                    if (lp < fn_end && base[lp] == '{') {
                        ++lp;
                        while (lp < fn_end && base[lp] != '}') {
                            skip_ws(base, lp, fn_end);
                            if (lp >= fn_end || base[lp] == '}') break;
                            if (base[lp] == ',') { ++lp; continue; }
                            if (base[lp] == '.') {
                                ++lp;
                                auto mf = read_ident(base, lp, fn_end);
                                while (lp < fn_end && base[lp] != '=') ++lp;
                                if (lp < fn_end) ++lp;
                                uint32_t mv = 0;
                                read_u32(base, lp, fn_end, mv);
                                if (mf == "major_version") out.meta_major = static_cast<uint8_t>(mv);
                                else if (mf == "minor_version") out.meta_minor = static_cast<uint8_t>(mv);
                                else if (mf == "patch_version") out.meta_patch = static_cast<uint8_t>(mv);
                            } else {
                                ++lp;
                            }
                        }
                        if (lp < fn_end && base[lp] == '}') ++lp;
                    }
                } else {
                    // Skip to comma or closing brace
                    int depth = 0;
                    while (lp < fn_end) {
                        if (base[lp] == '{') ++depth;
                        else if (base[lp] == '}') { if (depth == 0) break; --depth; }
                        else if (base[lp] == ',' && depth == 0) { ++lp; break; }
                        ++lp;
                    }
                }
            }
            seen_export = true;
            continue;
        }

        if (m.kind != SEC_STATIC) continue;

        // Read declaration header line
        size_t line_end = m.byte_off;
        while (line_end < file_len && base[line_end] != '\n') ++line_end;
        std::string_view hdr(reinterpret_cast<const char*>(base + m.byte_off), line_end - m.byte_off);

        // Functions: ts_lex / ts_lex_keywords
        if (hdr.find("static bool ts_lex(") != std::string_view::npos) {
            size_t fn_end = find_close(i, SEC_RBRACE);
            out.lex_start = file_slab_off + m.byte_off;
            out.lex_end   = file_slab_off + static_cast<uint32_t>(fn_end);
            continue;
        }
        if (hdr.find("static bool ts_lex_keywords(") != std::string_view::npos) {
            size_t fn_end = find_close(i, SEC_RBRACE);
            out.kw_start = file_slab_off + m.byte_off;
            out.kw_end   = file_slab_off + static_cast<uint32_t>(fn_end);
            continue;
        }
        if (hdr.find("static inline bool ") != std::string_view::npos) {
            size_t fn_end = find_close(i, SEC_RBRACE);
            size_t pos = hdr.find("static inline bool ") + 19;
            size_t np = m.byte_off + pos;
            auto fn_name = read_ident(base, np, line_end);
            size_t b0 = 0, b1 = 0;
            if (fn_name.empty() || hdr.find("(int32_t c)") == std::string_view::npos ||
                !find_brace_body(base, m.byte_off, fn_end, b0, b1)) {
                err = "Unsupported static inline bool helper: " + std::string(hdr);
                return false;
            }
            CharRangeInfo cri;
            cri.name = std::string(fn_name);
            cri.name_hash = ts_dual_hash_host(reinterpret_cast<const uint8_t*>(fn_name.data()), fn_name.size());
            cri.is_host_precomputed = true;
            if (!eval_inline_char_set(base, b0, b1, cri.host_pairs, err)) {
                err = "In " + cri.name + ": " + err;
                return false;
            }
            cri.pair_cap = static_cast<uint32_t>(cri.host_pairs.size());
            out.char_ranges.push_back(std::move(cri));
            continue;
        }

        // Data arrays end at `};`
        size_t decl_end = find_close(i, SEC_RBRACE_SEMI);
        size_t b0 = 0, b1 = 0;
        if (!find_brace_body(base, m.byte_off, decl_end, b0, b1)) {
            err = "Malformed static declaration: " + std::string(hdr);
            return false;
        }

        // Huge GPU-materialized tables (just record [b0, b1)!)
        if (hdr.find(" ts_parse_table[") != std::string_view::npos) {
            out.pt_start = file_slab_off + static_cast<uint32_t>(b0);
            out.pt_end   = file_slab_off + static_cast<uint32_t>(b1);
            continue;
        }
        if (hdr.find(" ts_small_parse_table[") != std::string_view::npos) {
            out.spt_start = file_slab_off + static_cast<uint32_t>(b0);
            out.spt_end   = file_slab_off + static_cast<uint32_t>(b1);
            continue;
        }
        if (hdr.find(" ts_parse_actions[") != std::string_view::npos) {
            out.pa_start = file_slab_off + static_cast<uint32_t>(b0);
            out.pa_end   = file_slab_off + static_cast<uint32_t>(b1);
            continue;
        }
        if (hdr.find(" ts_lex_modes[") != std::string_view::npos) {
            out.lm_start = file_slab_off + static_cast<uint32_t>(b0);
            out.lm_end   = file_slab_off + static_cast<uint32_t>(b1);
            if (hdr.find("TSLexerMode") != std::string_view::npos) {
                out.lex_mode_stride = 6u;
            } else if (hdr.find("TSLexMode") != std::string_view::npos) {
                out.lex_mode_stride = 4u;
            } else {
                err = "Unknown ts_lex_modes element type";
                return false;
            }
            continue;
        }
        if (hdr.find(" ts_small_parse_table_map[") != std::string_view::npos) {
            out.sm_start = file_slab_off + static_cast<uint32_t>(b0);
            out.sm_end   = file_slab_off + static_cast<uint32_t>(b1);
            continue;
        }
        if (hdr.find(" ts_primary_state_ids[") != std::string_view::npos) {
            out.pid_start = file_slab_off + static_cast<uint32_t>(b0);
            out.pid_end   = file_slab_off + static_cast<uint32_t>(b1);
            continue;
        }

        // TSCharacterRange arrays (GPU-materialized)
        if (hdr.find("TSCharacterRange ") != std::string_view::npos) {
            size_t pos = hdr.find("TSCharacterRange ") + 17;
            size_t np = m.byte_off + pos;
            auto cr_name = read_ident(base, np, line_end);
            if (cr_name.empty()) { err = "Bad TSCharacterRange name"; return false; }
            uint32_t braces = 0;
            for (size_t k = b0; k < b1; ++k) {
                if (base[k] == '{') ++braces;
            }
            CharRangeInfo cri;
            cri.name = std::string(cr_name);
            cri.name_hash = ts_dual_hash_host(reinterpret_cast<const uint8_t*>(cr_name.data()), cr_name.size());
            cri.src_start = file_slab_off + static_cast<uint32_t>(b0);
            cri.src_end   = file_slab_off + static_cast<uint32_t>(b1);
            cri.pair_cap  = braces;
            out.char_ranges.push_back(std::move(cri));
            continue;
        }

        // Small host-materialized tables:
        if (hdr.find("ts_symbol_names[") != std::string_view::npos) {
            out.symbol_names.assign(total_syms, std::nullopt);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_symbol_names"; return false; }
                ++p;
                uint32_t idx = 0;
                if (!lookup_sym(env, base, p, b1, idx)) { err = "Unknown symbol in ts_symbol_names"; return false; }
                while (p < b1 && base[p] != '=') ++p;
                if (p < b1) ++p;
                skip_ws(base, p, b1);
                if (idx >= out.symbol_names.size()) out.symbol_names.resize(idx + 1);
                if (p + 4 <= b1 && std::memcmp(base + p, "NULL", 4) == 0) {
                    p += 4;
                    out.symbol_names[idx] = std::nullopt;
                } else {
                    std::string s;
                    if (!read_c_string(base, p, b1, s)) { err = "Bad string in ts_symbol_names"; return false; }
                    out.symbol_names[idx] = std::move(s);
                }
            }
            continue;
        }

        if (hdr.find("ts_field_names[") != std::string_view::npos) {
            out.has_field_names = true;
            out.field_names.assign(out.field_count + 1u, std::nullopt);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_field_names"; return false; }
                ++p;
                uint32_t idx = 0;
                if (!lookup_sym(env, base, p, b1, idx)) { err = "Unknown field in ts_field_names"; return false; }
                while (p < b1 && base[p] != '=') ++p;
                if (p < b1) ++p;
                skip_ws(base, p, b1);
                if (idx >= out.field_names.size()) out.field_names.resize(idx + 1);
                if (p + 4 <= b1 && std::memcmp(base + p, "NULL", 4) == 0) {
                    p += 4;
                    out.field_names[idx] = std::nullopt;
                } else {
                    std::string s;
                    if (!read_c_string(base, p, b1, s)) { err = "Bad string in ts_field_names"; return false; }
                    out.field_names[idx] = std::move(s);
                }
            }
            continue;
        }

        if (hdr.find(" ts_symbol_map[") != std::string_view::npos) {
            out.symbol_map.assign(total_syms, 0u);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_symbol_map"; return false; }
                ++p;
                uint32_t idx = 0, val = 0;
                if (!lookup_sym(env, base, p, b1, idx)) { err = "Unknown key in ts_symbol_map"; return false; }
                while (p < b1 && base[p] != '=') ++p;
                if (p < b1) ++p;
                if (!lookup_sym(env, base, p, b1, val)) { err = "Unknown val in ts_symbol_map"; return false; }
                if (idx >= out.symbol_map.size()) out.symbol_map.resize(idx + 1, 0u);
                out.symbol_map[idx] = static_cast<uint16_t>(val);
            }
            continue;
        }

        if (hdr.find(" ts_symbol_metadata[") != std::string_view::npos) {
            out.symbol_metadata.assign(total_syms, TsSymbolMetadataABI{0, 0, 0});
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_symbol_metadata"; return false; }
                ++p;
                uint32_t idx = 0;
                if (!lookup_sym(env, base, p, b1, idx)) { err = "Unknown sym in ts_symbol_metadata"; return false; }
                while (p < b1 && base[p] != '{') ++p;
                if (p < b1) ++p;
                TsSymbolMetadataABI md{0, 0, 0};
                while (p < b1 && base[p] != '}') {
                    skip_ws(base, p, b1);
                    if (p >= b1 || base[p] == '}') break;
                    if (base[p] == ',') { ++p; continue; }
                    if (base[p] == '.') {
                        ++p;
                        auto f = read_ident(base, p, b1);
                        while (p < b1 && base[p] != '=') ++p;
                        if (p < b1) ++p;
                        uint32_t bv = 0;
                        if (!lookup_sym(env, base, p, b1, bv)) { err = "Bad bool in ts_symbol_metadata"; return false; }
                        if (f == "visible") md.visible = static_cast<uint8_t>(bv);
                        else if (f == "named") md.named = static_cast<uint8_t>(bv);
                        else if (f == "supertype") md.supertype = static_cast<uint8_t>(bv);
                    } else {
                        ++p;
                    }
                }
                if (p < b1 && base[p] == '}') ++p;
                if (idx >= out.symbol_metadata.size()) out.symbol_metadata.resize(idx + 1, TsSymbolMetadataABI{0,0,0});
                out.symbol_metadata[idx] = md;
            }
            continue;
        }

        if (hdr.find(" ts_field_map_slices[") != std::string_view::npos) {
            out.has_field_map = true;
            out.field_map_slices.assign(out.production_id_count, TsMapSliceABI{0, 0});
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_field_map_slices"; return false; }
                ++p;
                uint32_t idx = 0;
                if (!read_u32(base, p, b1, idx)) { err = "Bad idx in ts_field_map_slices"; return false; }
                while (p < b1 && base[p] != '{') ++p;
                if (p < b1) ++p;
                TsMapSliceABI sl{0, 0};
                while (p < b1 && base[p] != '}') {
                    skip_ws(base, p, b1);
                    if (p >= b1 || base[p] == '}') break;
                    if (base[p] == ',') { ++p; continue; }
                    if (base[p] == '.') {
                        ++p;
                        auto f = read_ident(base, p, b1);
                        while (p < b1 && base[p] != '=') ++p;
                        if (p < b1) ++p;
                        uint32_t v = 0;
                        read_u32(base, p, b1, v);
                        if (f == "index") sl.index = static_cast<uint16_t>(v);
                        else if (f == "length") sl.length = static_cast<uint16_t>(v);
                    } else ++p;
                }
                if (p < b1 && base[p] == '}') ++p;
                if (idx >= out.field_map_slices.size()) out.field_map_slices.resize(idx + 1, TsMapSliceABI{0,0});
                out.field_map_slices[idx] = sl;
            }
            continue;
        }

        if (hdr.find(" ts_field_map_entries[") != std::string_view::npos) {
            out.has_field_map = true;
            size_t p = b0;
            uint32_t cur = 0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] == '[') {
                    ++p;
                    if (!read_u32(base, p, b1, cur)) { err = "Bad idx in ts_field_map_entries"; return false; }
                    while (p < b1 && base[p] != '=') ++p;
                    if (p < b1) ++p;
                    continue;
                }
                if (base[p] == '{') {
                    ++p;
                    TsFieldMapEntryABI fe{0, 0, 0};
                    skip_ws(base, p, b1);
                    if (p < b1 && base[p] != '}') {
                        uint32_t fid = 0;
                        if (!lookup_sym(env, base, p, b1, fid)) { err = "Bad field_id in ts_field_map_entries"; return false; }
                        fe.field_id = static_cast<uint16_t>(fid);
                        skip_ws(base, p, b1);
                        if (p < b1 && base[p] == ',') {
                            ++p;
                            uint32_t cidx = 0;
                            if (!read_u32(base, p, b1, cidx)) { err = "Bad child_index in ts_field_map_entries"; return false; }
                            fe.child_index = static_cast<uint8_t>(cidx);
                            skip_ws(base, p, b1);
                            if (p < b1 && base[p] == ',') {
                                ++p;
                                skip_ws(base, p, b1);
                                if (p < b1 && base[p] == '.') {
                                    ++p;
                                    auto f = read_ident(base, p, b1);
                                    while (p < b1 && base[p] != '=') ++p;
                                    if (p < b1) ++p;
                                    uint32_t bv = 0;
                                    lookup_sym(env, base, p, b1, bv);
                                    if (f == "inherited") fe.inherited = static_cast<uint8_t>(bv);
                                }
                            }
                        }
                    }
                    while (p < b1 && base[p] != '}') ++p;
                    if (p < b1) ++p;
                    if (cur >= out.field_map_entries.size()) out.field_map_entries.resize(cur + 1, TsFieldMapEntryABI{0,0,0});
                    out.field_map_entries[cur++] = fe;
                    continue;
                }
                ++p;
            }
            if (out.field_map_entries.empty()) out.field_map_entries.push_back(TsFieldMapEntryABI{0,0,0});
            continue;
        }

        if (hdr.find(" ts_alias_sequences[") != std::string_view::npos) {
            uint32_t stride = out.max_alias_sequence_length > 0 ? out.max_alias_sequence_length : 1u;
            out.alias_sequences.assign(static_cast<size_t>(out.production_id_count) * stride, 0u);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { ++p; continue; }
                ++p;
                uint32_t prod = 0;
                if (!read_u32(base, p, b1, prod)) { err = "Bad prod idx in ts_alias_sequences"; return false; }
                while (p < b1 && base[p] != '{') ++p;
                if (p < b1) ++p;
                uint32_t col = 0;
                while (p < b1 && base[p] != '}') {
                    skip_ws(base, p, b1);
                    if (p >= b1 || base[p] == '}') break;
                    if (base[p] == ',') { ++p; continue; }
                    if (base[p] == '[') {
                        ++p;
                        if (!read_u32(base, p, b1, col)) { err = "Bad col in ts_alias_sequences"; return false; }
                        while (p < b1 && base[p] != '=') ++p;
                        if (p < b1) ++p;
                    }
                    uint32_t sym = 0;
                    if (!lookup_sym(env, base, p, b1, sym)) { err = "Unknown sym in ts_alias_sequences"; return false; }
                    if (prod < out.production_id_count && col < stride) {
                        out.alias_sequences[prod * stride + col] = static_cast<uint16_t>(sym);
                    }
                    ++col;
                }
                if (p < b1 && base[p] == '}') ++p;
            }
            continue;
        }

        if (hdr.find(" ts_non_terminal_alias_map[") != std::string_view::npos) {
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                uint32_t v = 0;
                if (!lookup_sym(env, base, p, b1, v)) { err = "Unknown val in ts_non_terminal_alias_map"; return false; }
                out.non_terminal_alias_map.push_back(static_cast<uint16_t>(v));
            }
            if (out.non_terminal_alias_map.empty()) out.non_terminal_alias_map.push_back(0u);
            continue;
        }

        if (hdr.find(" ts_external_scanner_symbol_map[") != std::string_view::npos) {
            out.has_ext_scanner_tables = true;
            out.ext_scanner_symbol_map.assign(out.external_token_count, 0u);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_external_scanner_symbol_map"; return false; }
                ++p;
                uint32_t idx = 0, val = 0;
                if (!lookup_sym(env, base, p, b1, idx)) { err = "Bad idx in ext_scanner_symbol_map"; return false; }
                while (p < b1 && base[p] != '=') ++p;
                if (p < b1) ++p;
                if (!lookup_sym(env, base, p, b1, val)) { err = "Bad val in ext_scanner_symbol_map"; return false; }
                if (idx >= out.ext_scanner_symbol_map.size()) out.ext_scanner_symbol_map.resize(idx + 1, 0u);
                out.ext_scanner_symbol_map[idx] = static_cast<uint16_t>(val);
            }
            continue;
        }

        if (hdr.find(" ts_external_scanner_states[") != std::string_view::npos) {
            out.has_ext_scanner_tables = true;
            uint32_t rows = 1u;
            parse_bracket_dim(hdr, 0, rows);
            uint32_t cols = out.external_token_count > 0 ? out.external_token_count : 1u;
            out.ext_scanner_states.assign(static_cast<size_t>(rows) * cols, 0u);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { ++p; continue; }
                ++p;
                uint32_t r = 0;
                if (!read_u32(base, p, b1, r)) { err = "Bad row in ts_external_scanner_states"; return false; }
                while (p < b1 && base[p] != '{') ++p;
                if (p < b1) ++p;
                uint32_t col = 0;
                while (p < b1 && base[p] != '}') {
                    skip_ws(base, p, b1);
                    if (p >= b1 || base[p] == '}') break;
                    if (base[p] == ',') { ++p; continue; }
                    if (base[p] == '[') {
                        ++p;
                        if (!lookup_sym(env, base, p, b1, col)) { err = "Bad col in ts_external_scanner_states"; return false; }
                        while (p < b1 && base[p] != '=') ++p;
                        if (p < b1) ++p;
                    }
                    uint32_t bv = 0;
                    if (!lookup_sym(env, base, p, b1, bv)) { err = "Bad bool in ts_external_scanner_states"; return false; }
                    if (r < rows && col < cols) {
                        out.ext_scanner_states[r * cols + col] = static_cast<uint8_t>(bv ? 1u : 0u);
                    }
                    ++col;
                }
                if (p < b1 && base[p] == '}') ++p;
            }
            continue;
        }

        if (hdr.find(" ts_reserved_words[") != std::string_view::npos) {
            out.has_reserved_words = true;
            uint32_t rows = 1u;
            parse_bracket_dim(hdr, 0, rows);
            uint32_t cols = out.max_reserved_word_set_size > 0 ? out.max_reserved_word_set_size : 1u;
            out.reserved_words.assign(static_cast<size_t>(rows) * cols, 0u);
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { ++p; continue; }
                ++p;
                uint32_t r = 0;
                if (!read_u32(base, p, b1, r)) { err = "Bad row in ts_reserved_words"; return false; }
                while (p < b1 && base[p] != '{') ++p;
                if (p < b1) ++p;
                uint32_t col = 0;
                while (p < b1 && base[p] != '}') {
                    skip_ws(base, p, b1);
                    if (p >= b1 || base[p] == '}') break;
                    if (base[p] == ',') { ++p; continue; }
                    if (base[p] == '[') {
                        ++p;
                        if (!read_u32(base, p, b1, col)) { err = "Bad col in ts_reserved_words"; return false; }
                        while (p < b1 && base[p] != '=') ++p;
                        if (p < b1) ++p;
                    }
                    uint32_t sym = 0;
                    if (!lookup_sym(env, base, p, b1, sym)) { err = "Bad sym in ts_reserved_words"; return false; }
                    if (r < rows && col < cols) {
                        out.reserved_words[r * cols + col] = static_cast<uint16_t>(sym);
                    }
                    ++col;
                }
                if (p < b1 && base[p] == '}') ++p;
            }
            continue;
        }

        if (hdr.find(" ts_supertype_symbols[") != std::string_view::npos) {
            out.has_supertypes = true;
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                uint32_t sym = 0;
                if (!lookup_sym(env, base, p, b1, sym)) { err = "Bad sym in ts_supertype_symbols"; return false; }
                out.supertype_symbols.push_back(static_cast<uint16_t>(sym));
            }
            if (out.supertype_symbols.size() < out.supertype_count) {
                out.supertype_symbols.resize(out.supertype_count, 0u);
            }
            continue;
        }

        if (hdr.find(" ts_supertype_map_slices[") != std::string_view::npos) {
            out.has_supertypes = true;
            out.supertype_map_slices.assign(out.symbol_count, TsMapSliceABI{0, 0});
            size_t p = b0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] != '[') { err = "Expected [ in ts_supertype_map_slices"; return false; }
                ++p;
                uint32_t idx = 0;
                if (!lookup_sym(env, base, p, b1, idx)) { err = "Bad sym in ts_supertype_map_slices"; return false; }
                while (p < b1 && base[p] != '{') ++p;
                if (p < b1) ++p;
                TsMapSliceABI sl{0, 0};
                while (p < b1 && base[p] != '}') {
                    skip_ws(base, p, b1);
                    if (p >= b1 || base[p] == '}') break;
                    if (base[p] == ',') { ++p; continue; }
                    if (base[p] == '.') {
                        ++p;
                        auto f = read_ident(base, p, b1);
                        while (p < b1 && base[p] != '=') ++p;
                        if (p < b1) ++p;
                        uint32_t v = 0;
                        read_u32(base, p, b1, v);
                        if (f == "index") sl.index = static_cast<uint16_t>(v);
                        else if (f == "length") sl.length = static_cast<uint16_t>(v);
                    } else ++p;
                }
                if (p < b1 && base[p] == '}') ++p;
                if (idx >= out.supertype_map_slices.size()) out.supertype_map_slices.resize(idx + 1, TsMapSliceABI{0,0});
                out.supertype_map_slices[idx] = sl;
            }
            continue;
        }

        if (hdr.find(" ts_supertype_map_entries[") != std::string_view::npos) {
            out.has_supertypes = true;
            size_t p = b0;
            uint32_t cur = 0;
            while (p < b1) {
                skip_ws(base, p, b1);
                if (p >= b1) break;
                if (base[p] == ',') { ++p; continue; }
                if (base[p] == '[') {
                    ++p;
                    if (!read_u32(base, p, b1, cur)) { err = "Bad idx in ts_supertype_map_entries"; return false; }
                    while (p < b1 && base[p] != '=') ++p;
                    if (p < b1) ++p;
                    continue;
                }
                uint32_t sym = 0;
                if (!lookup_sym(env, base, p, b1, sym)) { err = "Bad sym in ts_supertype_map_entries"; return false; }
                if (cur >= out.supertype_map_entries.size()) out.supertype_map_entries.resize(cur + 1, 0u);
                out.supertype_map_entries[cur++] = static_cast<uint16_t>(sym);
            }
            if (out.supertype_map_entries.empty()) out.supertype_map_entries.push_back(0u);
            continue;
        }

        // Any other top-level static declaration -> fail closed!
        err = "Unsupported top-level static declaration (not a standard tree-sitter parser.c): " + std::string(hdr);
        return false;
    }

    // Verify all mandatory sections were found
    if (!seen_export || out.export_fn_name.empty()) {
        err = "Missing exported tree_sitter_<lang>(void) function";
        return false;
    }
    if (out.pt_end <= out.pt_start || out.spt_end <= out.spt_start ||
        out.pa_end <= out.pa_start || out.lm_end <= out.lm_start ||
        out.lex_end <= out.lex_start) {
        err = "Missing required tree-sitter parse/lex sections";
        return false;
    }
    if ((out.abi_version >= 15u && out.lex_mode_stride != 6u) ||
        (out.abi_version < 15u && out.lex_mode_stride != 4u)) {
        err = "Mismatch between LANGUAGE_VERSION and ts_lex_modes element type";
        return false;
    }

    return true;
}

} // namespace tscc
