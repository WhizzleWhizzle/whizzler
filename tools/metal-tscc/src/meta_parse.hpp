#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "ts_common.h"

namespace tscc {

// ============================================================================
// Exact Apple ARM64 Tree-Sitter ABI Layout Verification (static_asserts)
// ============================================================================
struct TsLexerABI {
    int32_t  lookahead;
    uint16_t result_symbol;
    void     (*advance)(void*, bool);
    void     (*mark_end)(void*);
    uint32_t (*get_column)(void*);
    bool     (*is_at_included_range_start)(const void*);
    bool     (*eof)(const void*);
    void     (*log)(const void*, const char*, ...);
};
static_assert(sizeof(TsLexerABI) == 56, "TSLexer size");
static_assert(offsetof(TsLexerABI, lookahead) == 0, "TSLexer.lookahead");
static_assert(offsetof(TsLexerABI, result_symbol) == 4, "TSLexer.result_symbol");
static_assert(offsetof(TsLexerABI, advance) == 8, "TSLexer.advance");
static_assert(offsetof(TsLexerABI, mark_end) == 16, "TSLexer.mark_end");
static_assert(offsetof(TsLexerABI, eof) == 40, "TSLexer.eof");

struct TsFieldMapEntryABI {
    uint16_t field_id;
    uint8_t  child_index;
    uint8_t  inherited;
};
static_assert(sizeof(TsFieldMapEntryABI) == 4, "TSFieldMapEntry size");

struct TsMapSliceABI {
    uint16_t index;
    uint16_t length;
};
static_assert(sizeof(TsMapSliceABI) == 4, "TSMapSlice size");

struct TsSymbolMetadataABI {
    uint8_t visible;
    uint8_t named;
    uint8_t supertype;
};
static_assert(sizeof(TsSymbolMetadataABI) == 3, "TSSymbolMetadata size");

struct TsLexModeV14ABI {
    uint16_t lex_state;
    uint16_t external_lex_state;
};
static_assert(sizeof(TsLexModeV14ABI) == 4, "TSLexMode v14 size");

struct TsLexerModeV15ABI {
    uint16_t lex_state;
    uint16_t external_lex_state;
    uint16_t reserved_word_set_id;
};
static_assert(sizeof(TsLexerModeV15ABI) == 6, "TSLexerMode v15 size");

struct TsLanguageV14ABI {
    uint32_t version;
    uint32_t symbol_count;
    uint32_t alias_count;
    uint32_t token_count;
    uint32_t external_token_count;
    uint32_t state_count;
    uint32_t large_state_count;
    uint32_t production_id_count;
    uint32_t field_count;
    uint16_t max_alias_sequence_length;
    uint64_t parse_table;
    uint64_t small_parse_table;
    uint64_t small_parse_table_map;
    uint64_t parse_actions;
    uint64_t symbol_names;
    uint64_t field_names;
    uint64_t field_map_slices;
    uint64_t field_map_entries;
    uint64_t symbol_metadata;
    uint64_t public_symbol_map;
    uint64_t alias_map;
    uint64_t alias_sequences;
    uint64_t lex_modes;
    uint64_t lex_fn;
    uint64_t keyword_lex_fn;
    uint16_t keyword_capture_token;
    struct {
        uint64_t states;
        uint64_t symbol_map;
        uint64_t create;
        uint64_t destroy;
        uint64_t scan;
        uint64_t serialize;
        uint64_t deserialize;
    } external_scanner;
    uint64_t primary_state_ids;
};
static_assert(sizeof(TsLanguageV14ABI) == 232, "TSLanguage v14 size");
static_assert(offsetof(TsLanguageV14ABI, parse_table) == 40, "v14.parse_table");
static_assert(offsetof(TsLanguageV14ABI, lex_modes) == 136, "v14.lex_modes");
static_assert(offsetof(TsLanguageV14ABI, lex_fn) == 144, "v14.lex_fn");
static_assert(offsetof(TsLanguageV14ABI, keyword_lex_fn) == 152, "v14.keyword_lex_fn");
static_assert(offsetof(TsLanguageV14ABI, keyword_capture_token) == 160, "v14.keyword_capture_token");
static_assert(offsetof(TsLanguageV14ABI, external_scanner) == 168, "v14.external_scanner");
static_assert(offsetof(TsLanguageV14ABI, primary_state_ids) == 224, "v14.primary_state_ids");

struct TsLanguageV15ABI {
    TsLanguageV14ABI base;
    uint64_t name;
    uint64_t reserved_words;
    uint16_t max_reserved_word_set_size;
    uint32_t supertype_count;
    uint64_t supertype_symbols;
    uint64_t supertype_map_slices;
    uint64_t supertype_map_entries;
    uint8_t  major_version;
    uint8_t  minor_version;
    uint8_t  patch_version;
};
static_assert(sizeof(TsLanguageV15ABI) == 288, "TSLanguage v15 size");
static_assert(offsetof(TsLanguageV15ABI, name) == 232, "v15.name");
static_assert(offsetof(TsLanguageV15ABI, reserved_words) == 240, "v15.reserved_words");
static_assert(offsetof(TsLanguageV15ABI, max_reserved_word_set_size) == 248, "v15.max_reserved_word_set_size");
static_assert(offsetof(TsLanguageV15ABI, supertype_count) == 252, "v15.supertype_count");
static_assert(offsetof(TsLanguageV15ABI, supertype_symbols) == 256, "v15.supertype_symbols");
static_assert(offsetof(TsLanguageV15ABI, supertype_map_slices) == 264, "v15.supertype_map_slices");
static_assert(offsetof(TsLanguageV15ABI, supertype_map_entries) == 272, "v15.supertype_map_entries");
static_assert(offsetof(TsLanguageV15ABI, major_version) == 280, "v15.major_version");

struct CharRangeInfo {
    std::string name;
    uint64_t name_hash = 0;
    uint32_t src_start = 0; // absolute offset in src_slab (0 == src_end if host_precomputed)
    uint32_t src_end = 0;
    uint32_t pair_cap = 0;
    bool is_host_precomputed = false;
    std::vector<std::pair<int32_t, int32_t>> host_pairs;
};

struct ParsedGrammarMeta {
    // Required constants
    uint32_t abi_version = 0;
    uint32_t state_count = 0;
    uint32_t large_state_count = 0;
    uint32_t symbol_count = 0;
    uint32_t alias_count = 0;
    uint32_t token_count = 0;
    uint32_t external_token_count = 0;
    uint32_t field_count = 0;
    uint32_t max_alias_sequence_length = 0;
    uint32_t production_id_count = 0;
    uint32_t max_reserved_word_set_size = 0;
    uint32_t supertype_count = 0;

    // Exported symbol & TSLanguage properties
    std::string export_fn_name;
    bool has_keyword_lex_fn = false;
    uint16_t keyword_capture_token = 0;
    bool has_external_scanner = false;
    std::string ext_fn_create;
    std::string ext_fn_destroy;
    std::string ext_fn_scan;
    std::string ext_fn_serialize;
    std::string ext_fn_deserialize;

    bool has_lang_name = false;
    std::string lang_name;
    uint8_t meta_major = 0;
    uint8_t meta_minor = 0;
    uint8_t meta_patch = 0;

    // Section byte ranges (absolute offsets inside src_slab) for GPU Stages 1-3
    uint32_t pt_start = 0, pt_end = 0;
    uint32_t spt_start = 0, spt_end = 0;
    uint32_t pa_start = 0, pa_end = 0;
    uint32_t lm_start = 0, lm_end = 0;
    uint32_t sm_start = 0, sm_end = 0;
    uint32_t pid_start = 0, pid_end = 0;
    uint32_t lex_start = 0, lex_end = 0;
    uint32_t kw_start = 0, kw_end = 0;
    uint32_t lex_mode_stride = 4; // 4 (v14) or 6 (v15)

    // Enum hash table for GPU
    std::vector<EnumHTEntry> gpu_ht;
    uint32_t ht_mask = 0;

    // TSCharacterRange descriptors for GPU
    std::vector<CharRangeInfo> char_ranges;

    // Small tables materialized cleanly on host
    std::vector<std::optional<std::string>> symbol_names;
    bool has_field_names = false;
    std::vector<std::optional<std::string>> field_names;
    std::vector<uint16_t> symbol_map;
    std::vector<TsSymbolMetadataABI> symbol_metadata;
    bool has_field_map = false;
    std::vector<TsMapSliceABI> field_map_slices;
    std::vector<TsFieldMapEntryABI> field_map_entries;
    std::vector<uint16_t> alias_sequences;
    std::vector<uint16_t> non_terminal_alias_map;

    bool has_ext_scanner_tables = false;
    std::vector<uint16_t> ext_scanner_symbol_map;
    std::vector<uint8_t>  ext_scanner_states;

    bool has_reserved_words = false;
    std::vector<uint16_t> reserved_words;

    bool has_supertypes = false;
    std::vector<uint16_t> supertype_symbols;
    std::vector<TsMapSliceABI> supertype_map_slices;
    std::vector<uint16_t> supertype_map_entries;
};

// Parse metadata & section ranges for one grammar from GPU Stage 0 markers.
// Fails closed with false + error string on non-tree-sitter files or unsupported constructs.
bool parse_file_metadata(
    const uint8_t* src_slab,
    uint32_t file_slab_off,
    uint32_t file_len,
    const SectionMarker* markers,
    uint32_t marker_count,
    ParsedGrammarMeta& out,
    std::string& err
);

} // namespace tscc
