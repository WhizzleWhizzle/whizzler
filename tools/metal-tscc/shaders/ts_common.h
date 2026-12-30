#ifndef TS_COMMON_H
#define TS_COMMON_H

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#define TS_INLINE inline
#define TS_DEVICE device
#define TS_CONST  constant
#define TS_THREAD thread
#else
#include <cstdint>
#include <cstddef>
#define TS_INLINE static inline
#define TS_DEVICE
#define TS_CONST
#define TS_THREAD
#endif

// Chunk size for GPU table scanning & materialization (512B -> tight SIMD L1/L2 coalescing across 32 cores)
#ifdef __METAL_VERSION__
static constant uint32_t TS_CHUNK_BYTES = 512u;
static constant uint32_t TS_MAX_MARKERS_PER_FILE = 512u;
#else
static constexpr uint32_t TS_CHUNK_BYTES = 512u;
static constexpr uint32_t TS_MAX_MARKERS_PER_FILE = 512u;
#endif

// GPU Stage 0 section marker kinds
enum SectionMarkerKind : uint32_t {
    SEC_DEFINE      = 1u,
    SEC_ENUM        = 2u,
    SEC_STATIC      = 3u,
    SEC_RBRACE_SEMI = 4u,
    SEC_RBRACE      = 5u,
    SEC_TS_PUBLIC   = 6u,
    SEC_FUNC_EXPORT = 7u,
};

// GPU error codes (fail closed on any non-zero error)
enum TsGpuError : uint32_t {
    TS_ERR_OK                  = 0u,
    TS_ERR_UNKNOWN_ENUM        = 1u,
    TS_ERR_PARSE_TABLE_OOB     = 2u,
    TS_ERR_SMALL_TABLE_OOB     = 3u,
    TS_ERR_ACTIONS_OOB         = 4u,
    TS_ERR_LEX_MODES_OOB       = 5u,
    TS_ERR_SMALL_MAP_OOB       = 6u,
    TS_ERR_PRIMARY_ID_OOB      = 7u,
    TS_ERR_CHAR_RANGE_OOB      = 8u,
    TS_ERR_LEX_CODE_OVERFLOW   = 9u,
    TS_ERR_LEX_FIXUP_OVERFLOW  = 10u,
    TS_ERR_LEX_ADV_OVERFLOW    = 11u,
    TS_ERR_LEX_EXPR_OVERFLOW   = 12u,
    TS_ERR_LEX_SYNTAX          = 13u,
    TS_ERR_LEX_UNKNOWN_CR      = 14u,
    TS_ERR_LEX_UNKNOWN_SYM     = 15u,
    TS_ERR_MARKER_OVERFLOW     = 16u,
    TS_ERR_CASE_OVERFLOW       = 17u,
    TS_ERR_ACTION_SYNTAX       = 18u,
    TS_ERR_LEX_MODE_SYNTAX     = 19u,
};

// Case symbolic fixup kinds emitted by GPU Stage 3
enum CaseFixupKind : uint32_t {
    FIXUP_B_NEXT_ADV      = 1u,
    FIXUP_B_NEXT_SKIP     = 2u,
    FIXUP_B_EPILOGUE      = 3u,
    FIXUP_BL_SET_CONTAINS = 4u,
    FIXUP_BL_ADV_MAP      = 5u,
    FIXUP_ADRP_CHAR_RANGE = 6u,
    FIXUP_ADD_CHAR_RANGE  = 7u,
    FIXUP_ADRP_ADV_TABLE  = 8u,
    FIXUP_ADD_ADV_TABLE   = 9u,
};

// Open-addressed dual-hash enum table entry (16 bytes)
struct EnumHTEntry {
    uint64_t key_hash; // 0 = empty; computed hash 0 is mapped to 1
    uint32_t value;
    uint32_t pad;
};

// GPU Stage 0 input per file (16 bytes)
struct FileScanRange {
    uint32_t slab_off;
    uint32_t byte_len;
    uint32_t marker_base;
    uint32_t marker_cap;
};

// GPU Stage 0 output marker (8 bytes)
struct SectionMarker {
    uint32_t byte_off; // relative to file start
    uint32_t kind;
};

// Per-file GPU descriptor (160 bytes, 8-byte aligned)
struct FileGPUDesc {
    uint32_t src_off;
    uint32_t src_len;
    uint32_t symbol_count;
    uint32_t state_count;

    uint32_t large_state_count;
    uint32_t abi_version;
    uint32_t ht_base;
    uint32_t ht_mask;

    // Absolute byte ranges inside src_slab [start, end)
    uint32_t pt_start;
    uint32_t pt_end;
    uint32_t spt_start;
    uint32_t spt_end;

    uint32_t pa_start;
    uint32_t pa_end;
    uint32_t lm_start;
    uint32_t lm_end;

    uint32_t sm_start;
    uint32_t sm_end;
    uint32_t pid_start;
    uint32_t pid_end;

    uint32_t lex_start;
    uint32_t lex_end;
    uint32_t kw_start;
    uint32_t kw_end;

    // Output offsets inside unified GPU buffers
    uint32_t out_pt_u16_off;
    uint32_t out_pt_u16_len;
    uint32_t out_spt_u16_off;
    uint32_t out_spt_u16_len;

    uint32_t out_pa_entry_off;
    uint32_t out_pa_entry_len;
    uint32_t out_lm_byte_off;
    uint32_t out_lm_stride; // 4 (v14) or 6 (v15)

    uint32_t out_sm_u32_off;
    uint32_t out_sm_u32_len;
    uint32_t out_pid_u16_off;
    uint32_t cr_base;

    uint32_t cr_count;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

// TSCharacterRange descriptor (32 bytes)
struct CharRangeDesc {
    uint64_t name_hash;
    uint32_t src_start;
    uint32_t src_end;
    uint32_t out_pair_off; // index in int32_t pairs (each pair = 2 int32_t)
    uint32_t pair_cap;
    uint32_t cr_local_idx;
    uint32_t file_id;
};

// Chunk job descriptor (16 bytes)
struct ChunkJob {
    uint32_t file_id;
    uint32_t start_off; // absolute offset in src_slab
    uint32_t end_off;   // chunk end (exclusive)
    uint32_t sec_start; // section start (absolute)
    uint32_t sec_end;   // section end (absolute)
    uint32_t aux;       // Stage 2: init_row / start_idx; Stage 1 lex_scan: fn_kind (0=lex,1=kw)
    uint32_t pad0;
    uint32_t pad1;
};

// Output of chunk pre-scan (16 bytes)
struct ChunkScanOut {
    uint32_t has_reset;
    uint32_t value; // pt: last_row; spt: end_idx if has_reset else token_count
    uint32_t max_idx; // for pa: max(idx + 1 + count)
    uint32_t pad;
};

// Lex case anchor output from GPU Stage 1 (16 bytes)
struct LexCaseAnchor {
    uint32_t file_id;
    uint32_t fn_kind;  // 0 = ts_lex, 1 = ts_lex_keywords
    uint32_t case_id;  // 0xFFFFFFFF = default:
    uint32_t byte_off; // absolute offset in src_slab right after "case N:" (or at "default:")
};

// Lex case codegen job for GPU Stage 3 (48 bytes)
struct LexCaseJob {
    uint32_t file_id;
    uint32_t fn_kind;
    uint32_t case_id;
    uint32_t body_start;

    uint32_t body_end;
    uint32_t code_base;
    uint32_t code_cap;
    uint32_t fixup_base;

    uint32_t fixup_cap;
    uint32_t adv_base;
    uint32_t adv_cap;
    uint32_t pad;
};

// Lex case codegen result from GPU Stage 3 (16 bytes)
struct LexCaseResult {
    uint32_t code_words;
    uint32_t fixup_count;
    uint32_t adv_words;
    uint32_t error_code;
};

// Symbolic fixup inside a compiled case body (16 bytes)
struct CaseFixup {
    uint32_t word_off; // word index relative to job.code_base
    uint32_t kind;     // CaseFixupKind
    uint32_t aux;      // CHAR_RANGE: cr_local_idx; ADV_TABLE: pair offset relative to job.adv_base
    uint32_t aux2;     // ADV_TABLE: pair count
};

// Shared dual-hash: (djb2_32 << 32) | fnv1a_32; never returns 0.
#ifdef __METAL_VERSION__
TS_INLINE uint64_t ts_dual_hash_dev(const device uint8_t* s, uint32_t off, uint32_t len) {
    uint32_t djb = 5381u;
    uint32_t fnv = 2166136261u;
    for (uint32_t i = 0u; i < len; ++i) {
        uint32_t c = s[off + i];
        djb = ((djb << 5u) + djb) + c;
        fnv ^= c;
        fnv *= 16777619u;
    }
    uint64_t h = (uint64_t(djb) << 32u) | uint64_t(fnv);
    return h == 0ull ? 1ull : h;
}

TS_INLINE bool ts_ht_lookup(
    const device EnumHTEntry* ht,
    uint32_t ht_base,
    uint32_t ht_mask,
    uint64_t key_hash,
    thread uint32_t& out_val
) {
    uint32_t slot = uint32_t(key_hash) & ht_mask;
    for (uint32_t probe = 0u; probe <= ht_mask; ++probe) {
        EnumHTEntry e = ht[ht_base + slot];
        if (e.key_hash == 0ull) return false;
        if (e.key_hash == key_hash) {
            out_val = e.value;
            return true;
        }
        slot = (slot + 1u) & ht_mask;
    }
    return false;
}

TS_INLINE bool ts_is_space(uint8_t c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

TS_INLINE bool ts_is_digit(uint8_t c) {
    return c >= '0' && c <= '9';
}

TS_INLINE bool ts_is_ident_start(uint8_t c) {
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

TS_INLINE bool ts_is_ident_cont(uint8_t c) {
    return ts_is_ident_start(c) || ts_is_digit(c);
}

TS_INLINE uint32_t ts_skip_ws(const device uint8_t* src, uint32_t p, uint32_t end) {
    while (p < end && ts_is_space(src[p])) ++p;
    return p;
}

TS_INLINE bool ts_match_lit(const device uint8_t* src, uint32_t p, uint32_t end, constant char* lit, uint32_t n) {
    if (p + n > end) return false;
    for (uint32_t i = 0u; i < n; ++i) {
        if (src[p + i] != uint8_t(lit[i])) return false;
    }
    return true;
}

TS_INLINE bool ts_parse_u32(const device uint8_t* src, thread uint32_t& p, uint32_t end, thread uint32_t& out) {
    p = ts_skip_ws(src, p, end);
    if (p >= end) return false;
    if (p + 1u < end && src[p] == '0' && (src[p + 1u] == 'x' || src[p + 1u] == 'X')) {
        p += 2u;
        uint32_t v = 0u;
        uint32_t digits = 0u;
        while (p < end) {
            uint8_t c = src[p];
            uint32_t d;
            if (c >= '0' && c <= '9') d = uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') d = uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = uint32_t(c - 'A' + 10);
            else break;
            v = (v << 4u) | d;
            ++p;
            ++digits;
        }
        if (digits == 0u) return false;
        out = v;
        return true;
    }
    if (!ts_is_digit(src[p])) return false;
    uint32_t v = 0u;
    while (p < end && ts_is_digit(src[p])) {
        v = v * 10u + uint32_t(src[p] - '0');
        ++p;
    }
    out = v;
    return true;
}

TS_INLINE bool ts_parse_i32(const device uint8_t* src, thread uint32_t& p, uint32_t end, thread int32_t& out) {
    p = ts_skip_ws(src, p, end);
    bool neg = false;
    if (p < end && src[p] == '-') {
        neg = true;
        ++p;
    }
    uint32_t mag = 0u;
    if (!ts_parse_u32(src, p, end, mag)) return false;
    out = neg ? -int32_t(mag) : int32_t(mag);
    return true;
}

// Parse C character literal '...' or hex/dec integer literal into int32_t
TS_INLINE bool ts_parse_char_or_int(const device uint8_t* src, thread uint32_t& p, uint32_t end, thread int32_t& out) {
    p = ts_skip_ws(src, p, end);
    if (p >= end) return false;
    if (src[p] == '\'') {
        ++p;
        if (p >= end) return false;
        uint32_t ch = 0u;
        if (src[p] == '\\') {
            ++p;
            if (p >= end) return false;
            uint8_t esc = src[p++];
            switch (esc) {
                case 'n':  ch = '\n'; break;
                case 'r':  ch = '\r'; break;
                case 't':  ch = '\t'; break;
                case 'f':  ch = '\f'; break;
                case 'v':  ch = '\v'; break;
                case 'b':  ch = '\b'; break;
                case 'a':  ch = '\a'; break;
                case '\\': ch = '\\'; break;
                case '\'': ch = '\''; break;
                case '"':  ch = '"';  break;
                case '?':  ch = '?';  break;
                case '0': case '1': case '2': case '3':
                case '4': case '5': case '6': case '7': {
                    ch = uint32_t(esc - '0');
                    for (uint32_t k = 0u; k < 2u && p < end && src[p] >= '0' && src[p] <= '7'; ++k) {
                        ch = (ch << 3u) | uint32_t(src[p++] - '0');
                    }
                    break;
                }
                case 'x': {
                    ch = 0u;
                    while (p < end) {
                        uint8_t c = src[p];
                        uint32_t d;
                        if (c >= '0' && c <= '9') d = uint32_t(c - '0');
                        else if (c >= 'a' && c <= 'f') d = uint32_t(c - 'a' + 10);
                        else if (c >= 'A' && c <= 'F') d = uint32_t(c - 'A' + 10);
                        else break;
                        ch = (ch << 4u) | d;
                        ++p;
                    }
                    break;
                }
                default: ch = esc; break;
            }
        } else {
            ch = src[p++];
        }
        if (p >= end || src[p] != '\'') return false;
        ++p;
        out = int32_t(ch);
        return true;
    }
    return ts_parse_i32(src, p, end, out);
}

TS_INLINE void ts_record_err(device atomic_uint* err_buf, uint32_t code, uint32_t file_id, uint32_t off) {
    uint32_t prev = atomic_fetch_add_explicit(&err_buf[0], 1u, memory_order_relaxed);
    if (prev == 0u) {
        atomic_store_explicit(&err_buf[1], code, memory_order_relaxed);
        atomic_store_explicit(&err_buf[2], file_id, memory_order_relaxed);
        atomic_store_explicit(&err_buf[3], off, memory_order_relaxed);
    }
}
#else
TS_INLINE uint64_t ts_dual_hash_host(const uint8_t* s, size_t len) {
    uint32_t djb = 5381u;
    uint32_t fnv = 2166136261u;
    for (size_t i = 0; i < len; ++i) {
        uint32_t c = s[i];
        djb = ((djb << 5u) + djb) + c;
        fnv ^= c;
        fnv *= 16777619u;
    }
    uint64_t h = (static_cast<uint64_t>(djb) << 32u) | static_cast<uint64_t>(fnv);
    return h == 0ull ? 1ull : h;
}
#endif

#endif // TS_COMMON_H
