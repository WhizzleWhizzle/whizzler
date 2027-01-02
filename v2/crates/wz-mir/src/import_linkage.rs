//! Foreign statics with an explicit linkage, such as `#[linkage = "extern_weak"]`.
//!
//! The value of such a static is the address of the foreign symbol, or null when the program
//! links without one.
use rustc_hir::def_id::DefId;
use rustc_middle::ty::Instance;
use wz_ir::{DataId, DataReloc, DataSection, GlobalRef, Linkage};

use crate::cx::WzCodegenCx;
use crate::rustc_compat::linkage_from_rustc;

impl WzCodegenCx<'_> {
    /// The data object behind a static, declared on first use.
    pub fn static_data(&self, def_id: DefId) -> DataId {
        if let Some(&known) = self.state.borrow().static_by_def_id.get(&def_id) {
            return known;
        }
        let linkage = self
            .tcx
            .is_foreign_item(def_id)
            .then(|| self.tcx.codegen_fn_attrs(def_id).import_linkage)
            .flatten();
        match linkage {
            Some(linkage) => self.import_address(def_id, linkage_from_rustc(linkage)),
            None => self.get_or_declare_static(def_id),
        }
    }

    /// Defines a private object that holds the address of the foreign symbol.
    fn import_address(&self, def_id: DefId, linkage: Linkage) -> DataId {
        let instance = Instance::mono(self.tcx, def_id);
        let name = self.normalize_symbol_name(self.tcx.symbol_name(instance).name);
        let (align, _) = self.static_align_and_writable(def_id, None);
        let size = self.tcx.data_layout.pointer_size().bytes() as usize;
        let state = &mut *self.state.borrow_mut();
        let module = &mut state.module;
        let symbol = *state.data_by_name.entry(name.to_owned()).or_insert_with(|| {
            let symbol = module.add_data_object(name, 1, DataSection::Data, Vec::new());
            module.data_objects[symbol.index()].linkage = linkage;
            state.extern_data.insert(symbol);
            symbol
        });
        let holder = module.add_data_object(
            &format!("_rust_extern_with_linkage_{name}"),
            align,
            DataSection::Data,
            vec![0; size],
        );
        let object = &mut module.data_objects[holder.index()];
        object.linkage = Linkage::Internal;
        object.writable = true;
        object.relocs = vec![DataReloc::abs_ptr(0, GlobalRef::Data(symbol), 0)];
        state.static_by_def_id.insert(def_id, holder);
        holder
    }
}
