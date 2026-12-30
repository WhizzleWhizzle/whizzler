#include "ts_common.h"

// SWAR: returns bitmask with high bit (0x80) set in each byte equal to `needle`
TS_INLINE uint32_t swar_eq_byte(uint32_t w, uint8_t needle) {
    uint32_t pat = uint32_t(needle) * 0x01010101u;
    uint32_t x = w ^ pat;
    return (x - 0x01010101u) & ~x & 0x80808080u;
}

TS_INLINE uint32_t find_file_for_pos(
    const device FileScanRange* files,
    uint32_t nfiles,
    uint32_t pos
) {
    uint32_t lo = 0u, hi = nfiles;
    while (lo + 1u < hi) {
        uint32_t mid = (lo + hi) >> 1u;
        if (files[mid].slab_off <= pos) lo = mid;
        else hi = mid;
    }
    return lo;
}

TS_INLINE void check_and_record_marker(
    const device uint8_t*       src,
    const device FileScanRange* files,
    uint32_t                    nfiles,
    uint32_t                    p,
    device SectionMarker*       markers,
    device atomic_uint*         marker_cnts,
    device atomic_uint*         err_buf
) {
    uint8_t c0 = src[p];
    if (c0 != '#' && c0 != 'e' && c0 != 's' && c0 != '}' && c0 != 'T' && c0 != 'c') return;

    uint32_t fi = find_file_for_pos(files, nfiles, p);
    FileScanRange fr = files[fi];
    uint32_t sec_end = fr.slab_off + fr.byte_len;
    if (p < fr.slab_off || p >= sec_end) return;

    uint32_t kind = 0u;
    if (c0 == '#') {
        if (ts_match_lit(src, p, sec_end, "#define ", 8u)) kind = SEC_DEFINE;
    } else if (c0 == 'e') {
        if (ts_match_lit(src, p, sec_end, "enum ", 5u)) kind = SEC_ENUM;
        else if (ts_match_lit(src, p, sec_end, "extern const TSLanguage *tree_sitter_", 37u)) kind = SEC_FUNC_EXPORT;
    } else if (c0 == 's') {
        if (ts_match_lit(src, p, sec_end, "static ", 7u)) kind = SEC_STATIC;
    } else if (c0 == '}') {
        if (p + 1u < sec_end && src[p + 1u] == ';') kind = SEC_RBRACE_SEMI;
        else if (p + 1u >= sec_end || src[p + 1u] == '\n' || src[p + 1u] == '\r') kind = SEC_RBRACE;
    } else if (c0 == 'T') {
        if (ts_match_lit(src, p, sec_end, "TS_PUBLIC ", 10u)) kind = SEC_TS_PUBLIC;
    } else if (c0 == 'c') {
        if (ts_match_lit(src, p, sec_end, "const TSLanguage *tree_sitter_", 30u)) kind = SEC_FUNC_EXPORT;
        else if (ts_match_lit(src, p, sec_end, "const TSCharacterRange ", 23u)) kind = SEC_STATIC;
    }

    if (kind != 0u) {
        uint32_t idx = atomic_fetch_add_explicit(&marker_cnts[fi], 1u, memory_order_relaxed);
        if (idx < fr.marker_cap) {
            markers[fr.marker_base + idx].byte_off = p - fr.slab_off;
            markers[fr.marker_base + idx].kind = kind;
        } else {
            ts_record_err(err_buf, TS_ERR_MARKER_OVERFLOW, fi, p - fr.slab_off);
        }
    }
}

// ============================================================================
// GPU Stage 0: Coalesced 16-byte SWAR section scanner (1 thread per 16 bytes!)
// Adjacent SIMD lanes load adjacent 16B vectors -> full M1 Max memory bandwidth.
// ============================================================================
kernel void k_find_sections(
    const device uint4*         src_u4      [[buffer(0)]],
    const device uint8_t*       src         [[buffer(1)]],
    const device FileScanRange* files       [[buffer(2)]],
    device SectionMarker*       markers     [[buffer(3)]],
    device atomic_uint*         marker_cnts [[buffer(4)]],
    device atomic_uint*         err_buf     [[buffer(5)]],
    constant uint32_t&          num_u4      [[buffer(6)]],
    constant uint32_t&          nfiles      [[buffer(7)]],
    constant uint32_t&          slab_bytes  [[buffer(8)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_u4) return;
    uint32_t base = tid * 16u;

    // Check file-start offset 0 (first byte of a file has no preceding '\n')
    // Files are 64-byte aligned, so check only when (base & 63u) == 0u
    if ((base & 63u) == 0u) {
        uint32_t fi = find_file_for_pos(files, nfiles, base);
        if (files[fi].slab_off == base) {
            check_and_record_marker(src, files, nfiles, base, markers, marker_cnts, err_buf);
        }
    }

    uint4 v = src_u4[tid];
    uint32_t m0 = swar_eq_byte(v.x, '\n');
    uint32_t m1 = swar_eq_byte(v.y, '\n');
    uint32_t m2 = swar_eq_byte(v.z, '\n');
    uint32_t m3 = swar_eq_byte(v.w, '\n');
    if ((m0 | m1 | m2 | m3) == 0u) return;

    uint32_t masks[4] = { m0, m1, m2, m3 };
    for (uint32_t lane = 0u; lane < 4u; ++lane) {
        uint32_t m = masks[lane];
        while (m != 0u) {
            uint32_t bit = ctz(m);
            m &= m - 1u;
            uint32_t nl_pos = base + lane * 4u + (bit >> 3u);
            uint32_t p = nl_pos + 1u;
            if (p < slab_bytes) {
                uint8_t c0 = src[p];
                // 99.98% of newlines are followed by ' ' (indented table lines) -> instant skip!
                if (c0 != ' ' && c0 != '\n' && c0 != '\t') {
                    check_and_record_marker(src, files, nfiles, p, markers, marker_cnts, err_buf);
                }
            }
        }
    }
}

// ============================================================================
// GPU Stage 1A: Fast SWAR pre-scan of ts_parse_table for row headers (`= {`)
// ============================================================================
kernel void k_scan_parse_table(
    const device uint8_t*  src        [[buffer(0)]],
    const device ChunkJob* chunks     [[buffer(1)]],
    device ChunkScanOut*   out        [[buffer(2)]],
    constant uint32_t&     num_chunks [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }
    if (p >= end) {
        out[tid] = { 0u, 0u, 0u, 0u };
        return;
    }

    // Extend scan_end to the end of the last line owned by this chunk
    uint32_t scan_end = end;
    if (scan_end > p && src[scan_end - 1u] != '\n') {
        while (scan_end < sec_end && src[scan_end] != '\n') ++scan_end;
    }

    // In ts_parse_table, '{' ONLY appears at the end of row header lines `[STATE(r)] = {` or `[r] = {`!
    // Scan backwards from scan_end to find the LAST '{' in [p, scan_end) — usually zero '{' in 512B!
    uint32_t has_row = 0u;
    uint32_t last_row = 0u;

    uint32_t q = scan_end;
    while (q > p && (q & 3u) != 0u && has_row == 0u) {
        --q;
        if (src[q] == '{') { has_row = 1u; }
    }
    while (q >= p + 4u && has_row == 0u) {
        q -= 4u;
        uint32_t w = *reinterpret_cast<const device uint32_t*>(src + q);
        uint32_t m = swar_eq_byte(w, '{');
        if (m != 0u) {
            for (int32_t b = 3; b >= 0; --b) {
                if (src[q + uint32_t(b)] == '{') {
                    q = q + uint32_t(b);
                    has_row = 1u;
                    break;
                }
            }
        }
    }
    while (q > p && has_row == 0u) {
        --q;
        if (src[q] == '{') { has_row = 1u; }
    }

    if (has_row != 0u) {
        // Walk back to start of this line to parse `[STATE(r)]` or `[r]`
        uint32_t ls = q;
        while (ls > cj.sec_start && src[ls - 1u] != '\n') --ls;
        uint32_t k = ls;
        while (k < q && src[k] != '[') ++k;
        if (k < q) {
            ++k;
            while (k < q && src[k] == ' ') ++k;
            if (k + 6u <= q && src[k] == 'S' && src[k + 5u] == '(') k += 6u;
            ts_parse_u32(src, k, q, last_row);
        }
    }

    out[tid] = { has_row, last_row, 0u, 0u };
}

// ============================================================================
// GPU Stage 1B: Fast SWAR pre-scan of ts_small_parse_table (count commas & last `[offset] =`)
// ============================================================================
kernel void k_scan_small_parse_table(
    const device uint8_t*  src        [[buffer(0)]],
    const device ChunkJob* chunks     [[buffer(1)]],
    device ChunkScanOut*   out        [[buffer(2)]],
    constant uint32_t&     num_chunks [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }
    if (p >= end) {
        out[tid] = { 0u, 0u, 0u, 0u };
        return;
    }

    uint32_t scan_end = end;
    if (scan_end > p && src[scan_end - 1u] != '\n') {
        while (scan_end < sec_end && src[scan_end] != '\n') ++scan_end;
    }

    // In ts_small_parse_table, EVERY value ends with ',' and '[' ONLY starts `[offset] =`!
    // Scan backwards from scan_end: count ',' until we hit the last '[' (if any) in [p, scan_end).
    uint32_t commas = 0u;
    uint32_t has_reset = 0u;
    uint32_t base_off = 0u;

    uint32_t q = scan_end;
    while (q > p && (q & 3u) != 0u && has_reset == 0u) {
        --q;
        uint8_t c = src[q];
        if (c == ',') ++commas;
        else if (c == '[') {
            uint32_t k = q + 1u;
            ts_parse_u32(src, k, scan_end, base_off);
            has_reset = 1u;
        }
    }
    while (q >= p + 4u && has_reset == 0u) {
        q -= 4u;
        uint32_t w = *reinterpret_cast<const device uint32_t*>(src + q);
        uint32_t mb = swar_eq_byte(w, '[');
        uint32_t mc = swar_eq_byte(w, ',');
        if (mb != 0u) {
            for (int32_t b = 3; b >= 0; --b) {
                uint8_t c = src[q + uint32_t(b)];
                if (c == ',') ++commas;
                else if (c == '[') {
                    uint32_t k = q + uint32_t(b) + 1u;
                    ts_parse_u32(src, k, scan_end, base_off);
                    has_reset = 1u;
                    break;
                }
            }
        } else if (mc != 0u) {
            commas += popcount(mc);
        }
    }
    while (q > p && has_reset == 0u) {
        --q;
        uint8_t c = src[q];
        if (c == ',') ++commas;
        else if (c == '[') {
            uint32_t k = q + 1u;
            ts_parse_u32(src, k, scan_end, base_off);
            has_reset = 1u;
        }
    }

    out[tid] = { has_reset, has_reset ? (base_off + commas) : commas, 0u, 0u };
}

// ============================================================================
// GPU Stage 1C: Pre-scan ts_parse_actions chunks to find exact array length per file
// ============================================================================
kernel void k_scan_parse_actions(
    const device uint8_t*  src        [[buffer(0)]],
    const device ChunkJob* chunks     [[buffer(1)]],
    device atomic_uint*    pa_lens    [[buffer(2)]],
    constant uint32_t&     num_chunks [[buffer(3)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
    uint32_t p = cj.start_off;
    uint32_t end = cj.end_off;
    uint32_t sec_end = cj.sec_end;

    if (p > cj.sec_start) {
        while (p < end && src[p - 1u] != '\n') ++p;
    }

    uint32_t local_max = 0u;

    while (p < end) {
        uint32_t line_start = p;
        while (p < sec_end && src[p] != '\n') ++p;
        uint32_t line_end = p;
        if (p < sec_end) ++p;

        uint32_t q = ts_skip_ws(src, line_start, line_end);
        if (q >= line_end || src[q] != '[') continue;
        ++q;
        uint32_t idx = 0u;
        if (!ts_parse_u32(src, q, line_end, idx)) continue;

        uint32_t cnt = 0u;
        while (q + 6u < line_end) {
            if (src[q] == '.' && ts_match_lit(src, q, line_end, ".count", 6u)) {
                q += 6u;
                while (q < line_end && src[q] != '=') ++q;
                if (q < line_end) ++q;
                ts_parse_u32(src, q, line_end, cnt);
                break;
            }
            ++q;
        }
        uint32_t needed = idx + 1u + cnt;
        if (needed > local_max) local_max = needed;
    }

    if (local_max > 0u) {
        atomic_fetch_max_explicit(&pa_lens[cj.file_id], local_max, memory_order_relaxed);
    }
}

// ============================================================================
// GPU Stage 1D: Scan ts_lex & ts_lex_keywords chunks for every "case N:" and "default:"
// ============================================================================
kernel void k_scan_lex_cases(
    const device uint8_t*  src         [[buffer(0)]],
    const device ChunkJob* chunks      [[buffer(1)]],
    device LexCaseAnchor*  anchors     [[buffer(2)]],
    device atomic_uint*    anchor_cnt  [[buffer(3)]],
    device atomic_uint*    err_buf     [[buffer(4)]],
    constant uint32_t&     num_chunks  [[buffer(5)]],
    constant uint32_t&     anchor_cap  [[buffer(6)]],
    uint tid [[thread_position_in_grid]]
) {
    if (tid >= num_chunks) return;
    ChunkJob cj = chunks[tid];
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
        if (q >= line_end) continue;

        if (src[q] == 'c' && ts_match_lit(src, q, line_end, "case ", 5u)) {
            uint32_t k = q + 5u;
            uint32_t cid = 0u;
            if (ts_parse_u32(src, k, line_end, cid)) {
                k = ts_skip_ws(src, k, line_end);
                if (k < line_end && src[k] == ':') {
                    uint32_t slot = atomic_fetch_add_explicit(anchor_cnt, 1u, memory_order_relaxed);
                    if (slot < anchor_cap) {
                        anchors[slot].file_id  = cj.file_id;
                        anchors[slot].fn_kind  = cj.aux;
                        anchors[slot].case_id  = cid;
                        anchors[slot].byte_off = q;
                    } else {
                        ts_record_err(err_buf, TS_ERR_CASE_OVERFLOW, cj.file_id, q);
                    }
                }
            }
        } else if (src[q] == 'd' && ts_match_lit(src, q, line_end, "default:", 8u)) {
            uint32_t slot = atomic_fetch_add_explicit(anchor_cnt, 1u, memory_order_relaxed);
            if (slot < anchor_cap) {
                anchors[slot].file_id  = cj.file_id;
                anchors[slot].fn_kind  = cj.aux;
                anchors[slot].case_id  = 0xFFFFFFFFu;
                anchors[slot].byte_off = q;
            } else {
                ts_record_err(err_buf, TS_ERR_CASE_OVERFLOW, cj.file_id, q);
            }
        }
    }
}
