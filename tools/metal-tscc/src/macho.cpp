#include "macho.hpp"
#include "io_util.hpp"

#include <cstring>
#include <mach-o/arm64/reloc.h>
#include <mach-o/loader.h>
#include <mach-o/nlist.h>
#include <mach-o/reloc.h>

namespace tscc {

namespace {

inline uint64_t align_up64(uint64_t v, uint64_t a) {
    return (v + a - 1ull) & ~(a - 1ull);
}

inline uint32_t align_up32(uint32_t v, uint32_t a) {
    return (v + a - 1u) & ~(a - 1u);
}

inline void append_raw(std::vector<uint8_t>& buf, const void* p, size_t n) {
    if (n == 0) return;
    const auto* b = static_cast<const uint8_t*>(p);
    buf.insert(buf.end(), b, b + n);
}

inline void pad_to(std::vector<uint8_t>& buf, size_t target) {
    if (buf.size() < target) buf.resize(target, 0u);
}

} // namespace

MachOEmitStats build_macho_arm64(const MachOObjectInput& in, std::vector<uint8_t>& out_buf) {
    MachOEmitStats st;
    out_buf.clear();

    // Always emit 4 sections in canonical order:
    //   1: __TEXT,__text
    //   2: __TEXT,__const
    //   3: __TEXT,__cstring
    //   4: __DATA_CONST,__const
    const uint32_t nsects = 4u;

    const uint64_t text_sz       = in.text_bytes.size();
    const uint64_t const_sz      = in.const_bytes.size();
    const uint64_t cstring_sz    = in.cstring_bytes.size();
    const uint64_t data_const_sz = in.data_const_bytes.size();

    const uint64_t text_vm       = 0ull;
    const uint64_t const_vm      = align_up64(text_vm + text_sz, 8ull);
    const uint64_t cstring_vm    = align_up64(const_vm + const_sz, 1ull);
    const uint64_t data_const_vm = align_up64(cstring_vm + cstring_sz, 8ull);
    const uint64_t seg_vmsize    = align_up64(data_const_vm + data_const_sz, 8ull);

    const uint64_t sect_vm[5] = { 0ull, text_vm, const_vm, cstring_vm, data_const_vm };

    // Partition symbols into LC_DYSYMTAB order: local -> extdef -> undef
    struct SymRec {
        uint32_t orig_idx;
        uint8_t  n_type;
        uint8_t  n_sect;
        uint64_t n_value;
        uint32_t strx;
    };
    std::vector<SymRec> locals, extdefs, undefs;
    locals.reserve(in.symbols.size());
    extdefs.reserve(8);
    undefs.reserve(8);

    std::vector<uint8_t> strtab;
    strtab.reserve(in.symbols.size() * 20u + 128u);
    strtab.push_back(0u); // strx 0 is ""

    auto add_sym_name = [&](const std::string& name) -> uint32_t {
        uint32_t off = static_cast<uint32_t>(strtab.size());
        strtab.push_back(static_cast<uint8_t>('_'));
        strtab.insert(strtab.end(), name.begin(), name.end());
        strtab.push_back(0u);
        return off;
    };

    for (uint32_t i = 0; i < in.symbols.size(); ++i) {
        const auto& s = in.symbols[i];
        uint32_t strx = add_sym_name(s.name);
        if (s.sect == 0u) {
            undefs.push_back({ i, static_cast<uint8_t>(N_UNDF | N_EXT), NO_SECT, 0ull, strx });
        } else {
            uint64_t vm = sect_vm[s.sect] + s.sect_off;
            if (s.is_extern) {
                uint8_t ntype = static_cast<uint8_t>(N_SECT | N_EXT | (s.is_private_extern ? N_PEXT : 0u));
                extdefs.push_back({ i, ntype, s.sect, vm, strx });
            } else {
                locals.push_back({ i, static_cast<uint8_t>(N_SECT), s.sect, vm, strx });
            }
        }
    }

    while ((strtab.size() & 7u) != 0u) strtab.push_back(0u);

    std::vector<uint32_t> sym_remap(in.symbols.size(), 0u);
    std::vector<struct nlist_64> nlists;
    const uint32_t n_local  = static_cast<uint32_t>(locals.size());
    const uint32_t n_extdef = static_cast<uint32_t>(extdefs.size());
    const uint32_t n_undef  = static_cast<uint32_t>(undefs.size());
    const uint32_t n_total  = n_local + n_extdef + n_undef;
    nlists.reserve(n_total);

    auto push_group = [&](const std::vector<SymRec>& grp) {
        for (const auto& r : grp) {
            sym_remap[r.orig_idx] = static_cast<uint32_t>(nlists.size());
            struct nlist_64 nl{};
            nl.n_un.n_strx = r.strx;
            nl.n_type      = r.n_type;
            nl.n_sect      = r.n_sect;
            nl.n_desc      = 0u;
            nl.n_value     = r.n_value;
            nlists.push_back(nl);
        }
    };
    push_group(locals);
    push_group(extdefs);
    push_group(undefs);

    auto build_relocs = [&](const std::vector<MachORelocEntry>& src) {
        std::vector<struct relocation_info> out;
        out.reserve(src.size());
        for (const auto& r : src) {
            struct relocation_info mi{};
            mi.r_address   = static_cast<int32_t>(r.sect_off);
            mi.r_symbolnum = sym_remap[r.sym_idx];
            mi.r_extern    = 1u;
            if (r.kind == MREL_BRANCH26) {
                mi.r_pcrel  = 1u;
                mi.r_length = 2u;
                mi.r_type   = ARM64_RELOC_BRANCH26;
            } else if (r.kind == MREL_PAGE21) {
                mi.r_pcrel  = 1u;
                mi.r_length = 2u;
                mi.r_type   = ARM64_RELOC_PAGE21;
            } else if (r.kind == MREL_PAGEOFF12) {
                mi.r_pcrel  = 0u;
                mi.r_length = 2u;
                mi.r_type   = ARM64_RELOC_PAGEOFF12;
            } else {
                // MREL_UNSIGNED8 (64-bit pointer relocation)
                mi.r_pcrel  = 0u;
                mi.r_length = 3u; // 8 bytes
                mi.r_type   = ARM64_RELOC_UNSIGNED;
            }
            out.push_back(mi);
        }
        return out;
    };

    auto text_relocs       = build_relocs(in.text_relocs);
    auto data_const_relocs = build_relocs(in.data_const_relocs);

    // Load command layout
    const uint32_t seg_cmdsize = static_cast<uint32_t>(sizeof(struct segment_command_64) + nsects * sizeof(struct section_64));
    const uint32_t bv_cmdsize  = static_cast<uint32_t>(sizeof(struct build_version_command));
    const uint32_t sym_cmdsize = static_cast<uint32_t>(sizeof(struct symtab_command));
    const uint32_t dys_cmdsize = static_cast<uint32_t>(sizeof(struct dysymtab_command));
    const uint32_t sizeofcmds  = seg_cmdsize + bv_cmdsize + sym_cmdsize + dys_cmdsize;

    const uint32_t seg_fileoff         = align_up32(static_cast<uint32_t>(sizeof(struct mach_header_64)) + sizeofcmds, 8u);
    const uint32_t text_fileoff        = seg_fileoff + static_cast<uint32_t>(text_vm);
    const uint32_t const_fileoff       = seg_fileoff + static_cast<uint32_t>(const_vm);
    const uint32_t cstring_fileoff     = seg_fileoff + static_cast<uint32_t>(cstring_vm);
    const uint32_t data_const_fileoff  = seg_fileoff + static_cast<uint32_t>(data_const_vm);

    const uint32_t text_reloff         = align_up32(seg_fileoff + static_cast<uint32_t>(seg_vmsize), 8u);
    const uint32_t data_const_reloff   = text_reloff + static_cast<uint32_t>(text_relocs.size() * sizeof(struct relocation_info));
    const uint32_t sym_fileoff         = align_up32(data_const_reloff + static_cast<uint32_t>(data_const_relocs.size() * sizeof(struct relocation_info)), 8u);
    const uint32_t str_fileoff         = sym_fileoff + static_cast<uint32_t>(nlists.size() * sizeof(struct nlist_64));
    const uint32_t total_file_sz       = str_fileoff + static_cast<uint32_t>(strtab.size());

    out_buf.reserve(total_file_sz);

    // 1. Mach-O 64 header
    struct mach_header_64 hdr{};
    hdr.magic      = MH_MAGIC_64;
    hdr.cputype    = CPU_TYPE_ARM64;
    hdr.cpusubtype = CPU_SUBTYPE_ARM64_ALL;
    hdr.filetype   = MH_OBJECT;
    hdr.ncmds      = 4u;
    hdr.sizeofcmds = sizeofcmds;
    hdr.flags      = 0u;
    hdr.reserved   = 0u;
    append_raw(out_buf, &hdr, sizeof(hdr));

    // 2. LC_SEGMENT_64 (unnamed single segment per MH_OBJECT convention)
    struct segment_command_64 seg{};
    seg.cmd      = LC_SEGMENT_64;
    seg.cmdsize  = seg_cmdsize;
    seg.vmaddr   = 0ull;
    seg.vmsize   = seg_vmsize;
    seg.fileoff  = seg_fileoff;
    seg.filesize = seg_vmsize;
    seg.maxprot  = VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE;
    seg.initprot = VM_PROT_READ | VM_PROT_WRITE | VM_PROT_EXECUTE;
    seg.nsects   = nsects;
    seg.flags    = 0u;
    append_raw(out_buf, &seg, sizeof(seg));

    // Section 1: __TEXT,__text
    struct section_64 s_text{};
    std::strncpy(s_text.sectname, "__text", sizeof(s_text.sectname));
    std::strncpy(s_text.segname,  "__TEXT", sizeof(s_text.segname));
    s_text.addr   = text_vm;
    s_text.size   = text_sz;
    s_text.offset = (text_sz > 0) ? text_fileoff : 0u;
    s_text.align  = 2u; // 4-byte align
    s_text.reloff = text_relocs.empty() ? 0u : text_reloff;
    s_text.nreloc = static_cast<uint32_t>(text_relocs.size());
    s_text.flags  = S_REGULAR | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS;
    append_raw(out_buf, &s_text, sizeof(s_text));

    // Section 2: __TEXT,__const
    struct section_64 s_const{};
    std::strncpy(s_const.sectname, "__const", sizeof(s_const.sectname));
    std::strncpy(s_const.segname,  "__TEXT",  sizeof(s_const.segname));
    s_const.addr   = const_vm;
    s_const.size   = const_sz;
    s_const.offset = (const_sz > 0) ? const_fileoff : 0u;
    s_const.align  = 3u; // 8-byte align
    s_const.reloff = 0u;
    s_const.nreloc = 0u;
    s_const.flags  = S_REGULAR;
    append_raw(out_buf, &s_const, sizeof(s_const));

    // Section 3: __TEXT,__cstring
    struct section_64 s_cstr{};
    std::strncpy(s_cstr.sectname, "__cstring", sizeof(s_cstr.sectname));
    std::strncpy(s_cstr.segname,  "__TEXT",    sizeof(s_cstr.segname));
    s_cstr.addr   = cstring_vm;
    s_cstr.size   = cstring_sz;
    s_cstr.offset = (cstring_sz > 0) ? cstring_fileoff : 0u;
    s_cstr.align  = 0u; // 1-byte align
    s_cstr.reloff = 0u;
    s_cstr.nreloc = 0u;
    s_cstr.flags  = S_CSTRING_LITERALS;
    append_raw(out_buf, &s_cstr, sizeof(s_cstr));

    // Section 4: __DATA_CONST,__const
    struct section_64 s_dconst{};
    std::strncpy(s_dconst.sectname, "__const",      sizeof(s_dconst.sectname));
    std::strncpy(s_dconst.segname,  "__DATA_CONST", sizeof(s_dconst.segname));
    s_dconst.addr   = data_const_vm;
    s_dconst.size   = data_const_sz;
    s_dconst.offset = (data_const_sz > 0) ? data_const_fileoff : 0u;
    s_dconst.align  = 3u; // 8-byte align
    s_dconst.reloff = data_const_relocs.empty() ? 0u : data_const_reloff;
    s_dconst.nreloc = static_cast<uint32_t>(data_const_relocs.size());
    s_dconst.flags  = S_REGULAR;
    append_raw(out_buf, &s_dconst, sizeof(s_dconst));

    // 3. LC_BUILD_VERSION
    struct build_version_command bv{};
    bv.cmd      = LC_BUILD_VERSION;
    bv.cmdsize  = bv_cmdsize;
    bv.platform = PLATFORM_MACOS;
    bv.minos    = 0x000e0000u; // macOS 14.0
    bv.sdk      = 0x000f0000u; // SDK 15.0
    bv.ntools   = 0u;
    append_raw(out_buf, &bv, sizeof(bv));

    // 4. LC_SYMTAB
    struct symtab_command sym{};
    sym.cmd     = LC_SYMTAB;
    sym.cmdsize = sym_cmdsize;
    sym.symoff  = nlists.empty() ? 0u : sym_fileoff;
    sym.nsyms   = n_total;
    sym.stroff  = str_fileoff;
    sym.strsize = static_cast<uint32_t>(strtab.size());
    append_raw(out_buf, &sym, sizeof(sym));

    // 5. LC_DYSYMTAB
    struct dysymtab_command dys{};
    dys.cmd        = LC_DYSYMTAB;
    dys.cmdsize    = dys_cmdsize;
    dys.ilocalsym  = 0u;
    dys.nlocalsym  = n_local;
    dys.iextdefsym = n_local;
    dys.nextdefsym = n_extdef;
    dys.iundefsym  = n_local + n_extdef;
    dys.nundefsym  = n_undef;
    append_raw(out_buf, &dys, sizeof(dys));

    // Payloads
    pad_to(out_buf, text_fileoff);
    append_raw(out_buf, in.text_bytes.data(), in.text_bytes.size());

    pad_to(out_buf, const_fileoff);
    append_raw(out_buf, in.const_bytes.data(), in.const_bytes.size());

    pad_to(out_buf, cstring_fileoff);
    append_raw(out_buf, in.cstring_bytes.data(), in.cstring_bytes.size());

    pad_to(out_buf, data_const_fileoff);
    append_raw(out_buf, in.data_const_bytes.data(), in.data_const_bytes.size());

    // Relocations
    if (!text_relocs.empty()) {
        pad_to(out_buf, text_reloff);
        append_raw(out_buf, text_relocs.data(), text_relocs.size() * sizeof(struct relocation_info));
    }
    if (!data_const_relocs.empty()) {
        pad_to(out_buf, data_const_reloff);
        append_raw(out_buf, data_const_relocs.data(), data_const_relocs.size() * sizeof(struct relocation_info));
    }

    // Symtab & Strtab
    pad_to(out_buf, sym_fileoff);
    if (!nlists.empty()) {
        append_raw(out_buf, nlists.data(), nlists.size() * sizeof(struct nlist_64));
    }
    pad_to(out_buf, str_fileoff);
    append_raw(out_buf, strtab.data(), strtab.size());

    st.ok               = true;
    st.total_bytes      = out_buf.size();
    st.text_bytes       = text_sz;
    st.const_bytes      = const_sz;
    st.cstring_bytes    = cstring_sz;
    st.data_const_bytes = data_const_sz;
    st.reloc_count      = text_relocs.size() + data_const_relocs.size();
    st.sym_count        = n_total;
    return st;
}

bool write_bytes_atomic(const std::string& path, const std::vector<uint8_t>& data, std::string& err) {
    return write_raw_atomic(path, data.data(), data.size(), 0644, err);
}

} // namespace tscc
