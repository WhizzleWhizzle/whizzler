#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tscc {

enum MachOSectId : uint8_t {
    SECT_TEXT       = 1u, // __TEXT,__text
    SECT_CONST      = 2u, // __TEXT,__const
    SECT_CSTRING    = 3u, // __TEXT,__cstring
    SECT_DATA_CONST = 4u, // __DATA_CONST,__const
};

enum MachORelocKind : uint8_t {
    MREL_BRANCH26  = 1u,
    MREL_PAGE21    = 2u,
    MREL_PAGEOFF12 = 3u,
    MREL_UNSIGNED8 = 4u, // 64-bit pointer in __DATA_CONST,__const
};

struct MachOSymDef {
    std::string name;      // without leading '_' (writer prepends '_')
    uint8_t     sect;      // MachOSectId or 0 for undefined extern
    bool        is_extern; // true => N_EXT (either defined extdef or undef)
    uint64_t    sect_off;  // offset relative to start of its section
    bool        is_private_extern = false; // true => N_PEXT (0x10) alongside N_EXT | N_SECT
};

struct MachORelocEntry {
    uint32_t       sect_off; // byte offset within its section
    uint32_t       sym_idx;  // index into MachOObjectInput::symbols
    MachORelocKind kind;
};

struct MachOObjectInput {
    std::vector<uint8_t> text_bytes;
    std::vector<uint8_t> const_bytes;
    std::vector<uint8_t> cstring_bytes;
    std::vector<uint8_t> data_const_bytes;

    std::vector<MachOSymDef>     symbols;
    std::vector<MachORelocEntry> text_relocs;
    std::vector<MachORelocEntry> data_const_relocs;
};

struct MachOEmitStats {
    bool   ok = false;
    size_t total_bytes = 0;
    size_t text_bytes = 0;
    size_t const_bytes = 0;
    size_t cstring_bytes = 0;
    size_t data_const_bytes = 0;
    size_t reloc_count = 0;
    size_t sym_count = 0;
    std::string error;
};

MachOEmitStats build_macho_arm64(const MachOObjectInput& in, std::vector<uint8_t>& out_buf);
bool write_bytes_atomic(const std::string& path, const std::vector<uint8_t>& data, std::string& err);

} // namespace tscc
