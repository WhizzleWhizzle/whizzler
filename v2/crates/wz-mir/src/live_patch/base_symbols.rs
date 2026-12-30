use object::{
    Architecture as A, File, Object as _, ObjectKind as K, ObjectSection as _, ObjectSymbol as _,
    ObjectSymbolTable as _, SectionIndex, SectionKind, SymbolFlags, SymbolIndex, SymbolKind as SK,
    elf,
};
use rustc_hash::{FxHashMap, FxHasher};
use std::hash::Hasher;

#[derive(Debug)]
struct Index<'a> {
    file: File<'a>,
    text: FxHashMap<SectionIndex, (u64, u64)>,
    heads: Vec<usize>,
    // (next entry in this bucket, index in the original symbol table)
    entries: Vec<(usize, SymbolIndex)>,
    dynamic_start: usize,
}

#[derive(Debug)]
enum Definition {
    Local(bool),
    Global(u64, bool),
    Conflict,
}

#[derive(Debug, Default)]
pub(super) struct BaseCodeSymbols<'a>(Option<Index<'a>>);

impl<'a> BaseCodeSymbols<'a> {
    pub(super) fn from_binary_bytes(bytes: &'a [u8]) -> Self {
        Self(parse(bytes))
    }
    pub(super) fn contains_symbol(&self, name: &str) -> bool {
        self.contains(name, false)
    }
    pub(super) fn contains_unique(&self, name: &str) -> bool {
        self.contains(name, true)
    }
    fn contains(&self, name: &str, strict: bool) -> bool {
        matches!(
            self.0.as_ref().and_then(|i| lookup(i, name.as_bytes(), strict)),
            Some(Definition::Local(true) | Definition::Global(_, true))
        )
    }
}

fn normalized(raw: &[u8], macho: bool) -> &[u8] {
    if macho {
        raw.strip_prefix(b"_").unwrap_or(raw)
    } else {
        raw
    }
}

fn hash(name: &[u8]) -> usize {
    let mut h = FxHasher::default();
    h.write(name);
    h.finish() as usize
}

fn parse(bytes: &[u8]) -> Option<Index<'_>> {
    let f = File::parse(bytes).ok()?;
    let (macho, k) = (matches!(f, File::MachO64(_)), f.kind());
    if !f.is_little_endian()
        || !matches!(f.architecture(), A::X86_64 | A::Aarch64)
        || !matches!(f, File::MachO64(_) | File::Elf64(_))
        || !(k == K::Executable || (!macho && k == K::Dynamic && f.entry() != 0))
    {
        return None;
    }
    let mut text = FxHashMap::default();
    for s in f.sections() {
        if s.kind() == SectionKind::Text
            && s.size() > 0
            && (macho
                || !s
                    .name()
                    .is_ok_and(|n| n == ".plt" || n.starts_with(".plt.")))
            && let Some(e) = s.address().checked_add(s.size())
        {
            text.insert(s.index(), (s.address(), e));
        }
    }
    if text.is_empty() {
        return None;
    }
    let mut entries = Vec::new();
    let mut dynamic_start = 0;
    let dyns = (!macho)
        .then(|| f.dynamic_symbols())
        .into_iter()
        .flatten()
        .map(|s| (s, true));
    for (s, d) in f.symbols().map(|s| (s, false)).chain(dyns) {
        if (d && !s.is_global()) || s.is_undefined() {
            continue;
        }
        let Ok(raw) = s.name_bytes() else { continue };
        let name = normalized(raw, macho);
        if !name.is_empty() {
            entries.push((hash(name), s.index()));
            if !d {
                dynamic_start = entries.len();
            }
        }
    }
    // Reuse the hash slots as links. Prepend in reverse so lookup sees all
    // regular definitions in file order before any ELF dynamic exports.
    let mut heads = vec![entries.len(); entries.len().next_power_of_two()];
    let mask = heads.len() - 1;
    for (i, (link, _)) in entries.iter_mut().enumerate().rev() {
        *link = std::mem::replace(&mut heads[*link & mask], i);
    }
    Some(Index {
        file: f,
        text,
        heads,
        entries,
        dynamic_start,
    })
}

fn lookup(index: &Index<'_>, name: &[u8], strict: bool) -> Option<Definition> {
    use Definition::*;
    let macho = matches!(index.file, File::MachO64(_));
    let dyns = index.file.dynamic_symbol_table();
    let mut found = None;
    let mut saw_export = false;
    let mut i = index.heads[hash(name) & (index.heads.len() - 1)];
    while let Some(&(next, id)) = index.entries.get(i) {
        let d = i >= index.dynamic_start;
        i = next;
        let s = if d {
            dyns.as_ref()?.symbol_by_index(id).ok()?
        } else {
            index.file.symbol_by_index(id).ok()?
        };
        // The query is UTF-8. Invalid names cannot compare equal to it.
        if normalized(s.name_bytes().ok()?, macho) != name {
            continue;
        }
        let kind = s.kind();
        if matches!(kind, SK::Section | SK::File) {
            continue;
        }
        let a = s.address();
        let k = if macho {
            matches!(kind, SK::Text | SK::Unknown)
        } else {
            matches!(s.flags(), SymbolFlags::Elf { st_info, .. } if st_info & 0xf == elf::STT_FUNC)
        };
        let ok = a != 0
            && k
            && s.section_index()
                .and_then(|i| index.text.get(&i))
                .is_some_and(|&(lo, hi)| a >= lo && a < hi);
        // A matching ELF export may repeat the regular definition.
        // Never let a global hide a second regular definition in strict mode.
        if strict && found.is_some() && (!d || saw_export) {
            return Some(Conflict);
        }
        saw_export = d;
        let global = s.is_global();
        found = Some(match (found, global) {
            (None, false) => Local(ok),
            (None, true) => Global(a, ok),
            (Some(Local(_)), false) => Local(false),
            // A regular global overrides locals. An export seen only in the
            // dynamic table cannot disambiguate a regular local definition.
            (Some(Local(_)), true) if d => Conflict,
            (Some(Local(_)), true) => Global(a, ok),
            (Some(Global(addr, valid)), true) if (addr, valid) != (a, ok) => Conflict,
            (Some(prev), _) => prev,
        });
    }
    found
}

#[cfg(test)]
#[test]
fn elf64_and_macho64_rules() {
    use object::{
        BinaryFormat as BF,
        Endianness::Little,
        SymbolScope as Sc, macho,
        write::{Object, StandardSection as S, Symbol, SymbolSection as SS},
    };
    use {
        SK::{Data, Text},
        Sc::{Compilation, Dynamic},
    };
    let img = |f, a, syms: &[(&str, u8, u64)]| {
        let mut o = Object::new(f, a, Little);
        let (t, d) = (o.section_id(S::Text), o.section_id(S::Data));
        for id in [t, d] {
            o.append_section_data(id, &[0; 0x100], 16);
        }
        let m = [
            (Text, Dynamic, SS::Section(t)),
            (Text, Compilation, SS::Section(t)),
            (Data, Dynamic, SS::Section(d)),
            (Data, Compilation, SS::Section(d)),
            (Text, Sc::Unknown, SS::Undefined),
            (SK::Unknown, Dynamic, SS::Section(t)),
        ];
        for &(n, g, value) in syms {
            let (kind, scope, section) = m[g as usize];
            o.add_symbol(Symbol {
                name: n.into(),
                value,
                size: u64::from(g != 4) * 8,
                kind,
                scope,
                weak: false,
                section,
                flags: if kind == SK::Unknown {
                    SymbolFlags::Elf {
                        st_info: (elf::STB_GLOBAL << 4) | elf::STT_NOTYPE,
                        st_other: elf::STV_DEFAULT,
                    }
                } else {
                    SymbolFlags::None
                },
            });
        }
        o.write().unwrap()
    };
    let p = |b: &[u8], o, v: &[u8]| {
        let mut r = b.to_vec();
        r[o..o + v.len()].copy_from_slice(v);
        r
    };
    fn idx(bytes: &[u8]) -> BaseCodeSymbols<'_> {
        BaseCodeSymbols::from_binary_bytes(bytes)
    }
    let mut s = vec![
        ("_Z1", 0, 16),
        ("l", 1, 24),
        ("dl", 1, 32),
        ("dl", 1, 40),
        ("ml", 1, 48),
        ("ml", 3, 16),
        ("ov", 1, 56),
        ("ov", 1, 64),
        ("ov", 0, 72),
        ("dg", 0, 80),
        ("dg", 0, 88),
        ("da", 2, 24),
        ("z", 0, 0),
        ("u", 4, 0),
        ("nt", 5, 96),
    ];
    let chk = |b: &[u8], ex: &[&str]| {
        let i = idx(b);
        assert!(i.contains_unique("_Z1") && i.contains_unique("l"));
        assert!(!i.contains_unique("ov") && !i.contains_unique("dl"));
        for k in ["_Z1", "l", "ov"] {
            assert!(i.contains_symbol(k));
        }
        for k in ["dl", "ml", "dg", "da", "z", "u", "no"]
            .into_iter()
            .chain(ex.iter().copied())
        {
            assert!(!i.contains_symbol(k));
        }
        // Put every candidate in one bucket. Only exact names may participate.
        let mut collided = i;
        let index = collided.0.as_mut().unwrap();
        index.heads = vec![0];
        for (i, (next, _)) in index.entries.iter_mut().enumerate() {
            *next = i + 1;
        }
        for k in ["_Z1", "l", "ov"] {
            assert!(collided.contains_symbol(k));
        }
        for k in ["", "no", "dl", "ml", "dg", "da", "z", "u"] {
            assert!(!collided.contains_symbol(k));
        }
    };
    let rel = img(BF::Elf, A::X86_64, &s);
    let so = p(&rel, 16, &elf::ET_DYN.to_le_bytes());
    let (pie, exe) = (
        p(&so, 24, &16u64.to_le_bytes()),
        p(&rel, 16, &elf::ET_EXEC.to_le_bytes()),
    );
    for b in [&pie, &exe] {
        chk(b, &["Z1", "nt"]);
    }
    // ELF64: reuse .symtab as .dynsym, then add a dynamic export of
    // the regular local "l" at the same address. It must become ambiguous.
    let file = File::parse(&exe[..]).unwrap();
    let shoff = u64::from_le_bytes(exe[40..48].try_into().unwrap()) as usize;
    let sym = shoff + 64 * file.section_by_name(".symtab").unwrap().index().0;
    let dyn_only = p(&exe, sym + 4, &elf::SHT_DYNSYM.to_le_bytes());
    let exports = idx(&dyn_only);
    assert!(exports.contains_symbol("_Z1"));
    assert!(!exports.contains_symbol("l"));
    #[cfg(unix)]
    use wz_patcher::live_loader::symbols::{BaseSymbolResolver, SymbolLookup};
    #[cfg(unix)]
    let resolve = |bytes: &[u8], name| {
        BaseSymbolResolver::from_binary_bytes_with_slide(bytes, 0x1000)
            .unwrap()
            .resolve(name, BF::Elf)
    };
    assert!(exports.contains_unique("_Z1"));
    #[cfg(unix)]
    {
        assert_eq!(resolve(&dyn_only, "_Z1"), SymbolLookup::Found(0x1010));
        assert_eq!(resolve(&exe, "dl"), SymbolLookup::Ambiguous("dl".into()));
        assert_eq!(resolve(&exe, "dg"), SymbolLookup::Ambiguous("dg".into()));
        assert_eq!(resolve(&exe, "ov"), SymbolLookup::Found(0x1048));
    }

    let data = file.section_by_name(".data").unwrap();
    let header = shoff + 64 * data.index().0;
    let offset = data.file_range().unwrap().0 as usize;
    let local = file.symbols().find(|s| s.name().ok() == Some("l")).unwrap();
    let table = file.section_by_name(".symtab").unwrap().data().unwrap();
    let start = 24 * local.index().0;
    let mut both = p(&exe, header, &dyn_only[sym..sym + 64]);
    both[header + 24..header + 32].copy_from_slice(&(offset as u64).to_le_bytes());
    both[header + 32..header + 40].copy_from_slice(&48u64.to_le_bytes());
    both[offset + 24..offset + 48].copy_from_slice(&table[start..start + 24]);
    both[offset + 28] = (elf::STB_GLOBAL << 4) | elf::STT_FUNC;
    let mixed = idx(&both);
    assert!(mixed.contains_symbol("_Z1"));
    assert!(!mixed.contains_symbol("l"));
    #[cfg(unix)]
    assert_eq!(resolve(&both, "l"), SymbolLookup::Ambiguous("l".into()));

    let global = file.symbols().find(|s| s.name().ok() == Some("_Z1")).unwrap();
    let start = 24 * global.index().0;
    both[offset + 24..offset + 48].copy_from_slice(&table[start..start + 24]);
    assert!(idx(&both).contains_unique("_Z1"));
    #[cfg(unix)]
    assert_eq!(resolve(&both, "_Z1"), SymbolLookup::Found(0x1010));
    both[offset + 32..offset + 40].copy_from_slice(&32u64.to_le_bytes());
    assert!(!idx(&both).contains_symbol("_Z1"));
    #[cfg(unix)]
    assert_eq!(resolve(&both, "_Z1"), SymbolLookup::Ambiguous("_Z1".into()));
    s.pop();
    let m0 = img(BF::MachO, A::Aarch64, &s);
    let (m1, m2) = (
        p(&m0, 12, &macho::MH_EXECUTE.to_le_bytes()),
        p(&m0, 12, &macho::MH_DYLIB.to_le_bytes()),
    );
    chk(&m1, &["__Z1"]);
    for b in [&rel[..], &so, &m0, &m2, &[][..], b"bad", &m1[..40]] {
        assert!(!idx(b).contains_symbol("_Z1"));
    }
}
