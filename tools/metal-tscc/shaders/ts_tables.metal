#include "ts_common.h"

// Helper: parse a uint16_t value token:
//   ACTIONS(k), STATE(k), SMALL_STATE(k), decimal/hex integer, or enum identifier
TS_INLINE bool parse_u16_token(
    const device uint8_t*     src,
    thread uint32_t&          p,
    uint32_t                  end,
    const device EnumHTEntry* ht,
    uint32_t                  ht_base,
    uint32_t                  ht_mask,
    uint32_t                  large_state_count,
    thread uint16_t&          out_val
) {
    p = ts_skip_ws(src, p, end);
    if (p >= end) return false;

    if (ts_is_digit(src[p])) {
        uint32_t v = 0u;
        if (!ts_parse_u32(src, p, end, v)) return false;
        out_val = uint16_t(v);
        return true;
    }

    if (src[p] == 'A' && ts_match_lit(src, p, end, "ACTIONS(", 8u)) {
        p += 8u;
        uint32_t v = 0u;
        if (!ts_parse_u32(src, p, end, v)) return false;
        p = ts_skip_ws(src, p, end);
        if (p < end && src[p] == ')') ++p;
        out_val = uint16_t(v);
        return true;
    }

    if (src[p] == 'S') {
        if (ts_match_lit(src, p, end, "STATE(", 6u)) {
            p += 6u;
            uint32_t v = 0u;
            if (!ts_parse_u32(src, p, end, v)) return false;
            p = ts_skip_ws(src, p, end);
            if (p < end && src[p] == ')') ++p;
            out_val = uint16_t(v);
            return true;
        }
        if (ts_match_lit(src, p, end, "SMALL_STATE(", 12u)) {
            p += 12u;
            uint32_t v = 0u;
            if (!ts_parse_u32(src, p, end, v)) return false;
            p = ts_skip_ws(src, p, end);
            if (p < end && src[p] == ')') ++p;
            out_val = uint16_t(v - large_state_count);
            return true;
        }
    }

    if (ts_is_ident_start(src[p])) {
        uint32_t id_start = p;
        while (p < end && ts_is_ident_cont(src[p])) ++p;
        uint64_t h = ts_dual_hash_dev(src, id_start, p - id_start);
        uint32_t val = 0u;
        if (!ts_ht_lookup(ht, ht_base, ht_mask, h, val)) return false;
        out_val = uint16_t(val);
        return true;
    }

    return false;
}

// Fast inline decimal parse
TS_INLINE uint32_t fast_u32(const device uint8_t* src, thread uint32_t& p, uint32_t end) {
    uint32_t v = 0u;
    while (p < end) {
        uint8_t c = src[p];
        if (c < '0' || c > '9') break;
        v = v * 10u + uint32_t(c - '0');
        ++p;
    }
    return v;
}

// Fast inline identifier dual-hash + HT lookup
TS_INLINE bool fast_ident_lookup(
    const device uint8_t*     src,
    thread uint32_t&          p,
    uint32_t                  end,
    const device EnumHTEntry* ht,
    uint32_t                  ht_base,
    uint32_t                  ht_mask,
    thread uint16_t&          out_val
) {
    uint32_t djb = 5381u;
    uint32_t fnv = 2166136261u;
    uint32_t start = p;
    while (p < end) {
        uint8_t c = src[p];
        if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_')) break;
        djb = ((djb << 5u) + djb) + uint32_t(c);
        fnv ^= uint32_t(c);
        fnv *= 16777619u;
        ++p;
    }
    if (p == start) return false;
    uint64_t h = (uint64_t(djb) << 32u) | uint64_t(fnv);
    if (h == 0ull) h = 1ull;
    uint32_t val = 0u;
    if (!ts_ht_lookup(ht, ht_base, ht_mask, h, val)) return false;
    out_val = uint16_t(val);
    return true;
}

// ============================================================================
// GPU Stage 2A: Single-pass coalesced ts_parse_table materializer (96 MB -> u16)
// ============================================================================
kernel void k_mat_parse_table(
    const device uint8_t*     src        [[buffer(0)]],
    const device FileGPUDesc* files      [[buffer(1)]],
    const device EnumHTEntry* ht         [[buffer(2)]],
    const device ChunkJob*    chunks     [[buffer(3)]],
    device uint16_t*          out_pt     [[buffer(4)]],
    device atomic_uint*       err_buf    [[buffer(5)]],
    constant uint32_t&        num_chunks [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    FileGPUDesc fd = files[cj.file_id];

    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    uint32_t cur_row = cj.aux;
    const uint32_t pt_base = fd.out_pt_u16_off;
    const uint32_t sym_cnt = fd.symbol_count;
    const uint32_t pt_len  = fd.out_pt_u16_len;

    while (p < end) {
        // Fast skip leading spaces (we own this entire line because line_start < end!)
        while (p < sec_end && src[p] == ' ') ++p;
        if (p >= sec_end) break;
        if (src[p] != '[') {
            while (p < sec_end && src[p] != '\n') ++p;
            if (p < sec_end) ++p;
            continue;
        }
        ++p; // skip '['

        uint8_t c0 = src[p];
        if (c0 == 'S' && p + 6u < sec_end && src[p + 1u] == 'T' && src[p + 5u] == '(') {
            // Row header: [STATE(r)] = {
            p += 6u;
            uint32_t row_id = fast_u32(src, p, sec_end);
            if (row_id >= fd.large_state_count) {
                ts_record_err(err_buf, TS_ERR_PARSE_TABLE_OOB, cj.file_id, p - fd.src_off);
                return;
            }
            cur_row = row_id;
            while (p < sec_end && src[p] != '\n') ++p;
            if (p < sec_end) ++p;
            continue;
        }
        if (c0 >= '0' && c0 <= '9') {
            // Row header: [r] = { (or numeric index)
            uint32_t idx = fast_u32(src, p, sec_end);
            while (p < sec_end && src[p] != '=') ++p;
            if (p < sec_end) ++p;
            while (p < sec_end && src[p] == ' ') ++p;
            if (p < sec_end && src[p] == '{') {
                if (idx >= fd.large_state_count) {
                    ts_record_err(err_buf, TS_ERR_PARSE_TABLE_OOB, cj.file_id, p - fd.src_off);
                    return;
                }
                cur_row = idx;
                while (p < sec_end && src[p] != '\n') ++p;
                if (p < sec_end) ++p;
                continue;
            }
            // Rare numeric symbol entry
            uint16_t val = 0u;
            if (!parse_u16_token(src, p, sec_end, ht, fd.ht_base, fd.ht_mask, fd.large_state_count, val)) {
                ts_record_err(err_buf, TS_ERR_UNKNOWN_ENUM, cj.file_id, p - fd.src_off);
                return;
            }
            uint32_t flat = cur_row * sym_cnt + idx;
            if (flat < pt_len) out_pt[pt_base + flat] = val;
            while (p < sec_end && src[p] != '\n') ++p;
            if (p < sec_end) ++p;
            continue;
        }

        // Hot path (99.9% of lines): [sym_ident] = ACTIONS(v), or STATE(v),
        uint16_t sym = 0u;
        if (!fast_ident_lookup(src, p, sec_end, ht, fd.ht_base, fd.ht_mask, sym)) {
            ts_record_err(err_buf, TS_ERR_UNKNOWN_ENUM, cj.file_id, p - fd.src_off);
            return;
        }
        // Skip "] = "
        while (p < sec_end && src[p] != '=') ++p;
        if (p < sec_end) ++p;
        while (p < sec_end && src[p] == ' ') ++p;

        uint16_t val = 0u;
        uint8_t vc = (p < sec_end) ? src[p] : 0u;
        if (vc == 'A' && p + 8u < sec_end && src[p + 7u] == '(') {
            p += 8u;
            val = uint16_t(fast_u32(src, p, sec_end));
        } else if (vc == 'S' && p + 6u < sec_end && src[p + 5u] == '(') {
            p += 6u;
            val = uint16_t(fast_u32(src, p, sec_end));
        } else {
            if (!parse_u16_token(src, p, sec_end, ht, fd.ht_base, fd.ht_mask, fd.large_state_count, val)) {
                ts_record_err(err_buf, TS_ERR_UNKNOWN_ENUM, cj.file_id, p - fd.src_off);
                return;
            }
        }

        uint32_t flat = cur_row * sym_cnt + uint32_t(sym);
        if (flat >= pt_len) {
            ts_record_err(err_buf, TS_ERR_PARSE_TABLE_OOB, cj.file_id, p - fd.src_off);
            return;
        }
        out_pt[pt_base + flat] = val;

        while (p < sec_end && src[p] != '\n') ++p;
        if (p < sec_end) ++p;
    }
}

// ============================================================================
// GPU Stage 2B: Single-pass coalesced ts_small_parse_table materializer (45.6 MB -> u16)
// ============================================================================
kernel void k_mat_small_parse_table(
    const device uint8_t*     src        [[buffer(0)]],
    const device FileGPUDesc* files      [[buffer(1)]],
    const device EnumHTEntry* ht         [[buffer(2)]],
    const device ChunkJob*    chunks     [[buffer(3)]],
    device uint16_t*          out_spt    [[buffer(4)]],
    device atomic_uint*       err_buf    [[buffer(5)]],
    constant uint32_t&        num_chunks [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    FileGPUDesc fd = files[cj.file_id];

    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    uint32_t cur = cj.aux;
    const uint32_t spt_base = fd.out_spt_u16_off;
    const uint32_t spt_len  = fd.out_spt_u16_len;

    while (p < end) {
        while (p < sec_end && src[p] == ' ') ++p;
        if (p >= sec_end) break;
        uint8_t c = src[p];
        if (c == '\n') { ++p; continue; }
        if (c == '}' || c == ';') {
            while (p < sec_end && src[p] != '\n') ++p;
            if (p < sec_end) ++p;
            continue;
        }

        if (c == '[') {
            ++p;
            cur = fast_u32(src, p, sec_end);
            while (p < sec_end && src[p] != '=') ++p;
            if (p < sec_end) ++p;
            while (p < sec_end && src[p] == ' ') ++p;
        }

        // Parse 1 or 2 comma-separated tokens on this line
        while (p < sec_end) {
            while (p < sec_end && (src[p] == ' ' || src[p] == ',' || src[p] == '\r')) ++p;
            if (p >= sec_end || src[p] == '\n') {
                if (p < sec_end) ++p;
                break;
            }
            uint8_t tc = src[p];
            uint16_t val = 0u;
            if (tc >= '0' && tc <= '9') {
                val = uint16_t(fast_u32(src, p, sec_end));
            } else if (tc == 'A' && p + 8u < sec_end && src[p + 7u] == '(') {
                p += 8u;
                val = uint16_t(fast_u32(src, p, sec_end));
                if (p < sec_end && src[p] == ')') ++p;
            } else if (tc == 'S' && p + 6u < sec_end && src[p + 5u] == '(') {
                p += 6u;
                val = uint16_t(fast_u32(src, p, sec_end));
                if (p < sec_end && src[p] == ')') ++p;
            } else {
                if (!fast_ident_lookup(src, p, sec_end, ht, fd.ht_base, fd.ht_mask, val)) {
                    if (!parse_u16_token(src, p, sec_end, ht, fd.ht_base, fd.ht_mask, fd.large_state_count, val)) {
                        ts_record_err(err_buf, TS_ERR_UNKNOWN_ENUM, cj.file_id, p - fd.src_off);
                        return;
                    }
                }
            }
            if (cur >= spt_len) {
                ts_record_err(err_buf, TS_ERR_SMALL_TABLE_OOB, cj.file_id, p - fd.src_off);
                return;
            }
            out_spt[spt_base + cur] = val;
            ++cur;
        }
    }
}

// Pack 8-byte TSParseActionEntry into uint64_t (little-endian Apple ARM64):
//   .entry: count@0(u8), reusable@1(u8), 0..0
//   .shift: type@0=0, pad@1=0, state@2(u16), extra@4(u8), repetition@5(u8), pad@6..7=0
//   .reduce: type@0=1, child_count@1(u8), symbol@2(u16), dynamic_precedence@4(i16), production_id@6(u16)
//   .accept: type@0=2
//   .recover: type@0=3
TS_INLINE uint64_t pack_pa_entry(uint8_t count, uint8_t reusable) {
    return uint64_t(count) | (uint64_t(reusable) << 8u);
}

TS_INLINE uint64_t pack_pa_shift(uint16_t state, uint8_t extra, uint8_t repetition) {
    return (uint64_t(state) << 16u) | (uint64_t(extra) << 32u) | (uint64_t(repetition) << 40u);
}

TS_INLINE uint64_t pack_pa_reduce(uint8_t child_count, uint16_t symbol, int16_t dyn_prec, uint16_t prod_id) {
    uint16_t dp_bits = uint16_t(dyn_prec);
    return 1ull
        | (uint64_t(child_count) << 8u)
        | (uint64_t(symbol) << 16u)
        | (uint64_t(dp_bits) << 32u)
        | (uint64_t(prod_id) << 48u);
}

// ============================================================================
// GPU Stage 2C: Materialize ts_parse_actions (5.5 MB -> 8B TSParseActionEntry)
// ============================================================================
kernel void k_mat_parse_actions(
    const device uint8_t*     src        [[buffer(0)]],
    const device FileGPUDesc* files      [[buffer(1)]],
    const device EnumHTEntry* ht         [[buffer(2)]],
    const device ChunkJob*    chunks     [[buffer(3)]],
    device uint64_t*          out_pa     [[buffer(4)]],
    device atomic_uint*       err_buf    [[buffer(5)]],
    constant uint32_t&        num_chunks [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    FileGPUDesc fd = files[cj.file_id];

    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    while (p < end) {
        uint32_t line_start = p;
        while (p < sec_end && src[p] != '\n') ++p;
        uint32_t line_end = p;
        if (p < sec_end) ++p;

        uint32_t q = ts_skip_ws(src, line_start, line_end);
        if (q >= line_end || src[q] != '[') continue;
        ++q;
        uint32_t idx = 0u;
        if (!ts_parse_u32(src, q, line_end, idx)) {
            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, line_start - fd.src_off);
            return;
        }

        // Parse .entry = {.count = N, .reusable = true/false}
        uint32_t cnt = 0u;
        uint8_t reusable = 0u;
        while (q < line_end && !ts_match_lit(src, q, line_end, ".count", 6u)) ++q;
        if (q >= line_end) {
            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, line_start - fd.src_off);
            return;
        }
        q += 6u;
        while (q < line_end && src[q] != '=') ++q;
        if (q < line_end) ++q;
        if (!ts_parse_u32(src, q, line_end, cnt)) {
            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, line_start - fd.src_off);
            return;
        }

        while (q < line_end && !ts_match_lit(src, q, line_end, ".reusable", 9u)) ++q;
        if (q >= line_end) {
            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, line_start - fd.src_off);
            return;
        }
        q += 9u;
        while (q < line_end && src[q] != '=') ++q;
        if (q < line_end) ++q;
        q = ts_skip_ws(src, q, line_end);
        if (ts_match_lit(src, q, line_end, "true", 4u)) {
            reusable = 1u;
            q += 4u;
        } else if (ts_match_lit(src, q, line_end, "false", 5u)) {
            reusable = 0u;
            q += 5u;
        } else {
            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, line_start - fd.src_off);
            return;
        }

        if (idx >= fd.out_pa_entry_len) {
            ts_record_err(err_buf, TS_ERR_ACTIONS_OOB, cj.file_id, line_start - fd.src_off);
            return;
        }
        out_pa[fd.out_pa_entry_off + idx] = pack_pa_entry(uint8_t(cnt), reusable);

        // Skip closing "}}," of entry struct
        while (q < line_end && src[q] != ',') ++q;
        if (q < line_end) ++q;

        // Parse cnt action macros
        for (uint32_t a = 0u; a < cnt; ++a) {
            q = ts_skip_ws(src, q, line_end);
            while (q < line_end && src[q] == ',') { ++q; q = ts_skip_ws(src, q, line_end); }
            if (q >= line_end) {
                ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, line_start - fd.src_off);
                return;
            }
            uint64_t packed = 0ull;
            if (ts_match_lit(src, q, line_end, "SHIFT(", 6u)) {
                q += 6u;
                uint32_t st = 0u;
                if (!ts_parse_u32(src, q, line_end, st)) {
                    ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                    return;
                }
                while (q < line_end && src[q] != ')') ++q;
                if (q < line_end) ++q;
                packed = pack_pa_shift(uint16_t(st), 0u, 0u);
            } else if (ts_match_lit(src, q, line_end, "SHIFT_REPEAT(", 13u)) {
                q += 13u;
                uint32_t st = 0u;
                if (!ts_parse_u32(src, q, line_end, st)) {
                    ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                    return;
                }
                while (q < line_end && src[q] != ')') ++q;
                if (q < line_end) ++q;
                packed = pack_pa_shift(uint16_t(st), 0u, 1u);
            } else if (ts_match_lit(src, q, line_end, "SHIFT_EXTRA()", 13u)) {
                q += 13u;
                packed = pack_pa_shift(0u, 1u, 0u);
            } else if (ts_match_lit(src, q, line_end, "REDUCE(", 7u)) {
                q += 7u;
                uint16_t sym = 0u;
                if (!parse_u16_token(src, q, line_end, ht, fd.ht_base, fd.ht_mask, fd.large_state_count, sym)) {
                    ts_record_err(err_buf, TS_ERR_UNKNOWN_ENUM, cj.file_id, q - fd.src_off);
                    return;
                }
                while (q < line_end && src[q] != ',') ++q;
                if (q < line_end) ++q;
                uint32_t child_cnt = 0u;
                if (!ts_parse_u32(src, q, line_end, child_cnt)) {
                    ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                    return;
                }
                int32_t dyn_prec = 0;
                uint32_t prod_id = 0u;
                q = ts_skip_ws(src, q, line_end);
                if (q < line_end && src[q] == ',') {
                    ++q;
                    q = ts_skip_ws(src, q, line_end);
                    if (q < line_end && src[q] == '.') {
                        // Variadic named form (ABI v13 / older v14): .production_id = N, .dynamic_precedence = M
                        while (q < line_end && src[q] != ')') {
                            q = ts_skip_ws(src, q, line_end);
                            if (q >= line_end || src[q] == ')') break;
                            if (src[q] == ',') { ++q; continue; }
                            if (src[q] != '.') {
                                ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                                return;
                            }
                            ++q;
                            if (ts_match_lit(src, q, line_end, "production_id", 13u)) {
                                q += 13u;
                                while (q < line_end && src[q] != '=') ++q;
                                if (q < line_end) ++q;
                                if (!ts_parse_u32(src, q, line_end, prod_id)) {
                                    ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                                    return;
                                }
                            } else if (ts_match_lit(src, q, line_end, "dynamic_precedence", 18u)) {
                                q += 18u;
                                while (q < line_end && src[q] != '=') ++q;
                                if (q < line_end) ++q;
                                if (!ts_parse_i32(src, q, line_end, dyn_prec)) {
                                    ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                                    return;
                                }
                            } else {
                                ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                                return;
                            }
                        }
                    } else {
                        // Positional 4-arg form (newer ABI v14 / v15): dyn_prec, prod_id
                        if (!ts_parse_i32(src, q, line_end, dyn_prec)) {
                            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                            return;
                        }
                        while (q < line_end && src[q] != ',') ++q;
                        if (q < line_end) ++q;
                        if (!ts_parse_u32(src, q, line_end, prod_id)) {
                            ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                            return;
                        }
                    }
                }
                while (q < line_end && src[q] != ')') ++q;
                if (q < line_end) ++q;
                packed = pack_pa_reduce(uint8_t(child_cnt), sym, int16_t(dyn_prec), uint16_t(prod_id));
            } else if (ts_match_lit(src, q, line_end, "RECOVER()", 9u)) {
                q += 9u;
                packed = 3ull;
            } else if (ts_match_lit(src, q, line_end, "ACCEPT_INPUT()", 14u)) {
                q += 14u;
                packed = 2ull;
            } else {
                ts_record_err(err_buf, TS_ERR_ACTION_SYNTAX, cj.file_id, q - fd.src_off);
                return;
            }

            uint32_t dst_idx = idx + 1u + a;
            if (dst_idx >= fd.out_pa_entry_len) {
                ts_record_err(err_buf, TS_ERR_ACTIONS_OOB, cj.file_id, q - fd.src_off);
                return;
            }
            out_pa[fd.out_pa_entry_off + dst_idx] = packed;
        }
    }
}

// ============================================================================
// GPU Stage 2D: Materialize ts_lex_modes (3.85 MB -> 4B TSLexMode or 6B TSLexerMode)
// ============================================================================
kernel void k_mat_lex_modes(
    const device uint8_t*     src        [[buffer(0)]],
    const device FileGPUDesc* files      [[buffer(1)]],
    const device ChunkJob*    chunks     [[buffer(2)]],
    device uint8_t*           out_lm     [[buffer(3)]],
    device atomic_uint*       err_buf    [[buffer(4)]],
    constant uint32_t&        num_chunks [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    FileGPUDesc fd = files[cj.file_id];

    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    while (p < end) {
        uint32_t line_start = p;
        while (p < sec_end && src[p] != '\n') ++p;
        uint32_t line_end = p;
        if (p < sec_end) ++p;

        uint32_t q = ts_skip_ws(src, line_start, line_end);
        if (q >= line_end || src[q] != '[') continue;
        ++q;
        uint32_t st = 0u;
        if (!ts_parse_u32(src, q, line_end, st) || st >= fd.state_count) {
            ts_record_err(err_buf, TS_ERR_LEX_MODES_OOB, cj.file_id, line_start - fd.src_off);
            return;
        }

        while (q < line_end && src[q] != '{') ++q;
        if (q >= line_end) {
            ts_record_err(err_buf, TS_ERR_LEX_MODE_SYNTAX, cj.file_id, line_start - fd.src_off);
            return;
        }
        ++q;

        uint16_t lex_state = 0u;
        uint16_t ext_state = 0u;
        uint16_t res_id = 0u;

        q = ts_skip_ws(src, q, line_end);
        if (q < line_end && src[q] == '(') {
            // {(TSStateId)(-1),} or {(TSStateId)(-1)}
            while (q < line_end && src[q] != ')') ++q;
            if (q < line_end) ++q;
            q = ts_skip_ws(src, q, line_end);
            if (q < line_end && src[q] == '(') ++q;
            int32_t sval = 0;
            if (!ts_parse_i32(src, q, line_end, sval)) {
                ts_record_err(err_buf, TS_ERR_LEX_MODE_SYNTAX, cj.file_id, q - fd.src_off);
                return;
            }
            lex_state = uint16_t(sval);
        } else {
            // Designated initializers: .lex_state = N, .external_lex_state = N, .reserved_word_set_id = N
            while (q < line_end && src[q] != '}') {
                q = ts_skip_ws(src, q, line_end);
                if (q >= line_end || src[q] == '}') break;
                if (src[q] == ',') { ++q; continue; }
                if (src[q] != '.') {
                    ts_record_err(err_buf, TS_ERR_LEX_MODE_SYNTAX, cj.file_id, q - fd.src_off);
                    return;
                }
                ++q;
                uint32_t field_kind = 0u;
                if (ts_match_lit(src, q, line_end, "lex_state", 9u)) {
                    field_kind = 1u; q += 9u;
                } else if (ts_match_lit(src, q, line_end, "external_lex_state", 18u)) {
                    field_kind = 2u; q += 18u;
                } else if (ts_match_lit(src, q, line_end, "reserved_word_set_id", 20u)) {
                    field_kind = 3u; q += 20u;
                } else {
                    ts_record_err(err_buf, TS_ERR_LEX_MODE_SYNTAX, cj.file_id, q - fd.src_off);
                    return;
                }
                while (q < line_end && src[q] != '=') ++q;
                if (q < line_end) ++q;
                int32_t v = 0;
                if (!ts_parse_i32(src, q, line_end, v)) {
                    ts_record_err(err_buf, TS_ERR_LEX_MODE_SYNTAX, cj.file_id, q - fd.src_off);
                    return;
                }
                if (field_kind == 1u) lex_state = uint16_t(v);
                else if (field_kind == 2u) ext_state = uint16_t(v);
                else res_id = uint16_t(v);
            }
        }

        uint32_t dst = fd.out_lm_byte_off + st * fd.out_lm_stride;
        out_lm[dst + 0u] = uint8_t(lex_state & 0xFFu);
        out_lm[dst + 1u] = uint8_t((lex_state >> 8u) & 0xFFu);
        out_lm[dst + 2u] = uint8_t(ext_state & 0xFFu);
        out_lm[dst + 3u] = uint8_t((ext_state >> 8u) & 0xFFu);
        if (fd.out_lm_stride == 6u) {
            out_lm[dst + 4u] = uint8_t(res_id & 0xFFu);
            out_lm[dst + 5u] = uint8_t((res_id >> 8u) & 0xFFu);
        }
    }
}

// ============================================================================
// GPU Stage 2E: Materialize ts_small_parse_table_map (1.87 MB -> uint32_t)
// ============================================================================
kernel void k_mat_small_map(
    const device uint8_t*     src        [[buffer(0)]],
    const device FileGPUDesc* files      [[buffer(1)]],
    const device ChunkJob*    chunks     [[buffer(2)]],
    device uint32_t*          out_sm     [[buffer(3)]],
    device atomic_uint*       err_buf    [[buffer(4)]],
    constant uint32_t&        num_chunks [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    FileGPUDesc fd = files[cj.file_id];

    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    while (p < end) {
        uint32_t line_start = p;
        while (p < sec_end && src[p] != '\n') ++p;
        uint32_t line_end = p;
        if (p < sec_end) ++p;

        uint32_t q = ts_skip_ws(src, line_start, line_end);
        if (q >= line_end || src[q] != '[') continue;
        ++q;
        q = ts_skip_ws(src, q, line_end);
        uint32_t idx = 0u;
        if (ts_match_lit(src, q, line_end, "SMALL_STATE(", 12u)) {
            q += 12u;
            uint32_t st = 0u;
            if (!ts_parse_u32(src, q, line_end, st) || st < fd.large_state_count) {
                ts_record_err(err_buf, TS_ERR_SMALL_MAP_OOB, cj.file_id, line_start - fd.src_off);
                return;
            }
            idx = st - fd.large_state_count;
        } else {
            if (!ts_parse_u32(src, q, line_end, idx)) {
                ts_record_err(err_buf, TS_ERR_SMALL_MAP_OOB, cj.file_id, line_start - fd.src_off);
                return;
            }
        }
        while (q < line_end && src[q] != '=') ++q;
        if (q >= line_end) continue;
        ++q;
        uint32_t off = 0u;
        if (!ts_parse_u32(src, q, line_end, off) || idx >= fd.out_sm_u32_len) {
            ts_record_err(err_buf, TS_ERR_SMALL_MAP_OOB, cj.file_id, line_start - fd.src_off);
            return;
        }
        out_sm[fd.out_sm_u32_off + idx] = off;
    }
}

// ============================================================================
// GPU Stage 2F: Materialize ts_primary_state_ids (uint16_t)
// ============================================================================
kernel void k_mat_primary_ids(
    const device uint8_t*     src        [[buffer(0)]],
    const device FileGPUDesc* files      [[buffer(1)]],
    const device ChunkJob*    chunks     [[buffer(2)]],
    device uint16_t*          out_pid    [[buffer(3)]],
    device atomic_uint*       err_buf    [[buffer(4)]],
    constant uint32_t&        num_chunks [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    FileGPUDesc fd = files[cj.file_id];

    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    while (p < end) {
        uint32_t line_start = p;
        while (p < sec_end && src[p] != '\n') ++p;
        uint32_t line_end = p;
        if (p < sec_end) ++p;

        uint32_t q = ts_skip_ws(src, line_start, line_end);
        if (q >= line_end || src[q] != '[') continue;
        ++q;
        q = ts_skip_ws(src, q, line_end);
        if (ts_match_lit(src, q, line_end, "STATE(", 6u)) q += 6u;
        uint32_t idx = 0u;
        if (!ts_parse_u32(src, q, line_end, idx) || idx >= fd.state_count) {
            ts_record_err(err_buf, TS_ERR_PRIMARY_ID_OOB, cj.file_id, line_start - fd.src_off);
            return;
        }
        while (q < line_end && src[q] != '=') ++q;
        if (q >= line_end) continue;
        ++q;
        uint32_t val = 0u;
        if (!ts_parse_u32(src, q, line_end, val)) {
            ts_record_err(err_buf, TS_ERR_PRIMARY_ID_OOB, cj.file_id, line_start - fd.src_off);
            return;
        }
        out_pid[fd.out_pid_u16_off + idx] = uint16_t(val);
    }
}

// ============================================================================
// GPU Stage 2G: Materialize TSCharacterRange arrays (1 GPU thread per array)
// ============================================================================
kernel void k_mat_char_ranges(
    const device uint8_t*       src        [[buffer(0)]],
    const device CharRangeDesc* descs      [[buffer(1)]],
    device int32_t*             out_cr     [[buffer(2)]],
    device uint32_t*            out_counts [[buffer(3)]],
    device atomic_uint*         err_buf    [[buffer(4)]],
    constant uint32_t&          num_crs    [[buffer(5)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_crs) return;
    CharRangeDesc d = descs[tid];
    if (d.src_start == d.src_end) return; // host-precomputed static inline char set
    uint32_t p = d.src_start;
    uint32_t end = d.src_end;
    uint32_t count = 0u;

    while (p < end) {
        while (p < end && src[p] != '{') ++p;
        if (p >= end) break;
        ++p;
        int32_t lo = 0, hi = 0;
        if (!ts_parse_char_or_int(src, p, end, lo)) {
            ts_record_err(err_buf, TS_ERR_CHAR_RANGE_OOB, d.file_id, p);
            return;
        }
        while (p < end && src[p] != ',') ++p;
        if (p < end) ++p;
        if (!ts_parse_char_or_int(src, p, end, hi)) {
            ts_record_err(err_buf, TS_ERR_CHAR_RANGE_OOB, d.file_id, p);
            return;
        }
        while (p < end && src[p] != '}') ++p;
        if (p < end) ++p;

        if (count >= d.pair_cap) {
            ts_record_err(err_buf, TS_ERR_CHAR_RANGE_OOB, d.file_id, p);
            return;
        }
        out_cr[(d.out_pair_off + count) * 2u + 0u] = lo;
        out_cr[(d.out_pair_off + count) * 2u + 1u] = hi;
        ++count;
    }

    out_counts[tid] = count;
}
