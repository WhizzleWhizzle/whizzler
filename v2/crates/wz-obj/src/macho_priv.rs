//! Object-local spelling of already approved Mach-O linker-private names.
use std::borrow::Cow;
use std::fmt::Write as _;

use rustc_hash::FxHashSet;

use crate::model::SymbolDecl;

#[derive(Default)]
pub(crate) struct PrivateNames<'a> {
    pub(crate) claimed: FxHashSet<Cow<'a, str>>,
    reserved_indices: FxHashSet<usize>,
    next: usize,
    scratch: String,
}

impl<'a> PrivateNames<'a> {
    pub(crate) fn seed(&mut self, decl: &'a SymbolDecl) {
        let (raw, verbatim) = decl.raw_name_and_verbatim();
        if verbatim && let Some(rest) = raw.strip_prefix("l_") {
            self.claimed.insert(Cow::Borrowed(rest));
        }
        // Cover verbatim l_dN, normalized L_dN and opportunistic rewrites of
        // bare dN, even when their declarations come after the compact data.
        let suffix = raw.strip_prefix("l_").or_else(|| raw.strip_prefix("L_")).unwrap_or(raw);
        if let Some(digits) = suffix.strip_prefix('d')
            && let Ok(index) = digits.parse::<usize>()
        {
            self.reserved_indices.insert(index);
        }
    }

    // MachoWriter copies the suffix immediately. Reuse one buffer per object.
    // Monotonic indices cannot collide with each other or the wz_* unwind labels.
    pub(crate) fn next_data_suffix(&mut self) -> &str {
        while self.reserved_indices.contains(&self.next) {
            self.next += 1;
        }
        self.scratch.clear();
        write!(self.scratch, "d{}", self.next).unwrap();
        self.next += 1;
        &self.scratch
    }
}

#[cfg(test)]
mod tests {
    use object::{Object as _, ObjectSection as _, ObjectSymbol as _, RelocationTarget};
    use wz_target::TargetSpec;

    use crate::model::{
        DataObject, Linkage, ObjSymbolId, ObjectModule, ObjectOptions, RelocKind, Relocation,
        SectionKind, SymbolDecl, SymbolKind, Visibility,
    };
    use crate::write_object;

    #[test]
    fn compact_names_avoid_later_claims_and_preserve_relocations() {
        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut module = ObjectModule::new(target);
        for (id, name, linkage, verbatim) in [
            (1, "__wz_rodata_123", Linkage::Local, false),
            (2, "__wz_other_456", Linkage::Local, false),
            (3, "l_d0", Linkage::Global, true),
            (4, "L_d1", Linkage::Local, false),
            (5, "d2", Linkage::Local, false),
            (6, "__wz_retained", Linkage::Local, false),
            (7, "__wz_global", Linkage::Global, false),
            (8, "__wz_verbatim", Linkage::Local, true),
            (9, "__wzs_other", Linkage::Local, false),
        ] {
            module.data.push(DataObject {
                symbol: SymbolDecl {
                    id: ObjSymbolId(id),
                    name: name.to_owned(),
                    linkage,
                    visibility: Visibility::Default,
                    kind: SymbolKind::Data,
                    weak_import: false,
                    verbatim_name: verbatim,
                },
                section: SectionKind::Data,
                bytes: vec![0; 8],
                zero_fill_len: 0,
                align: 8,
                relocs: Vec::new(),
                address_significant: id != 5,
                comdat: None,
                section_override: None,
            });
        }
        module.retained_symbols.push(ObjSymbolId(6));
        module.data[1].relocs.push(Relocation {
            offset: 0,
            symbol: ObjSymbolId(1),
            kind: RelocKind::Abs64,
            addend: 0,
        });
        let opts = ObjectOptions::default();
        let bytes = write_object(&target, &module, &opts).unwrap();
        assert_eq!(bytes, write_object(&target, &module, &opts).unwrap());
        let file = object::File::parse(bytes.as_slice()).unwrap();
        let names: Vec<_> = file.symbols().map(|s| s.name().unwrap()).collect();
        for expected in [
            "l_d0", "l_d1", "l_d2", "l_d3", "l_d4", "___wz_retained",
            "___wz_global", "__wz_verbatim", "l___wzs_other",
        ] {
            assert_eq!(names.iter().filter(|&&s| s == expected).count(), 1, "{names:?}");
        }
        let section = file.section_by_name("__data").unwrap();
        let (_, reloc) = section.relocations().next().unwrap();
        let RelocationTarget::Symbol(index) = reloc.target() else {
            panic!("expected a symbol relocation");
        };
        let symbol = file.symbol_by_index(index).unwrap();
        assert!(symbol.is_local());
        // `prepare_module` sorts data by symbol name: `__wz_other_456` gets `l_d3`,
        // so relocation target `__wz_rodata_123` (id 1) gets `l_d4`.
        assert_eq!(symbol.name().unwrap(), "l_d4");
    }
}
