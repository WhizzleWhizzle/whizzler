use super::*;
use crate::model::{
    DataObject, MsvcHandlerType, MsvcTryBlockMapEntry, MsvcUnwindMapEntry, Visibility,
};

fn test_sym(id: u32, name: &str, linkage: Linkage, kind: SymbolKind) -> SymbolDecl {
    SymbolDecl {
        id: ObjSymbolId(id),
        name: name.to_owned(),
        linkage,
        visibility: Visibility::Default,
        kind,
        weak_import: false,
        verbatim_name: false,
    }
}

fn non_leaf_unwind(seh: Option<MsvcSehFuncInfo>) -> UnwindRecord {
    UnwindRecord::Win64Unwind {
        begin_offset: 0,
        prolog_size: 4,
        frame_reg: 0,
        frame_offset: 0,
        codes: vec![Win64UnwindCode::AllocSmall {
            prolog_offset: 4,
            size: 32,
        }],
        handler: seh.as_ref().map(|_| ObjSymbolId(900)),
        eh_handler: seh.is_some(),
        unwind_handler: seh.is_some(),
        seh_func_info: seh,
        chained_parent: None,
    }
}

#[test]
fn plan_coff_comdats_enforces_priority_budget_and_atomic_seh_groups() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let make_fn = |id, name, linkage, len, comdat: Option<&str>, unwind| DefinedFunction {
        symbol: test_sym(id, name, linkage, SymbolKind::Function),
        bytes: vec![0xc3; len],
        align: 16,
        relocs: Vec::new(),
        unwind,
        cold: false,
        address_significant: false,
        comdat: comdat.map(str::to_owned),
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    };

    let seh = MsvcSehFuncInfo {
        magic_number: crate::model::MSVC_EH_MAGIC_NUMBER,
        max_state: 1,
        unwind_map: vec![MsvcUnwindMapEntry {
            to_state: -1,
            action: Some(ObjSymbolId(1)),
        }],
        try_blocks: vec![MsvcTryBlockMapEntry {
            try_low: 0,
            try_high: 0,
            catch_high: 0,
            handlers: vec![MsvcHandlerType {
                adjectives: 0,
                type_desc: None,
                catch_obj_disp: 0,
                catch_handler: ObjSymbolId(2),
                disp_frame: 0,
            }],
        }],
        ip_to_state: Vec::new(),
        disp_unwind_help: 0,
        eh_flags: 1,
    };

    // Alphabetical order places `?catch$`/`?dtor$` BEFORE `_RNv_parent`.
    let module = PreparedModule {
        functions: std::borrow::Cow::Owned(vec![
            make_fn(
                1,
                "?dtor$0@0@_RNv_parent",
                Linkage::Local,
                8,
                None,
                Some(non_leaf_unwind(None)),
            ),
            make_fn(
                2,
                "?catch$1@0@_RNv_parent",
                Linkage::Local,
                8,
                None,
                Some(non_leaf_unwind(None)),
            ),
            make_fn(
                3,
                "_RNv_parent",
                Linkage::Global,
                128,
                None,
                Some(non_leaf_unwind(Some(seh))),
            ),
            make_fn(
                4,
                "small_leaf",
                Linkage::Global,
                4,
                None,
                Some(UnwindRecord::Win64Unwind {
                    begin_offset: 0,
                    prolog_size: 0,
                    frame_reg: 0,
                    frame_offset: 0,
                    codes: Vec::new(),
                    handler: None,
                    eh_handler: false,
                    unwind_handler: false,
                    seh_func_info: None,
                    chained_parent: None,
                }),
            ),
            make_fn(
                5,
                "weak_fn",
                Linkage::Weak,
                8,
                Some("weak_fn"),
                Some(non_leaf_unwind(None)),
            ),
        ]),
        function_aliases: std::borrow::Cow::Borrowed(&[]),
        data: std::borrow::Cow::Owned(vec![
            DataObject {
                symbol: test_sym(10, "big_ro", Linkage::Global, SymbolKind::Data),
                section: SectionKind::Rodata,
                bytes: vec![1u8; 256],
                zero_fill_len: 0,
                align: 1,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            },
            DataObject {
                symbol: test_sym(11, "tiny_ro", Linkage::Global, SymbolKind::Data),
                section: SectionKind::Rodata,
                bytes: vec![2u8; 4],
                zero_fill_len: 0,
                align: 1,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            },
        ]),
        data_aliases: std::borrow::Cow::Borrowed(&[]),
        extern_symbols: std::borrow::Cow::Owned(vec![test_sym(
            900,
            "__CxxFrameHandler3",
            Linkage::External,
            SymbolKind::Function,
        )]),
        debug_info: None,
        personality: None,
        retained_symbols: &[],
        dllexport_symbols: &[],
        embedded_wzir: None,
    };

    let opts = ObjectOptions {
        emit_per_symbol_comdats: true,
        ..ObjectOptions::default()
    };

    // Fixed reserved = 12 + 64 = 76; Priority 1 (`weak_fn`: .text + .pdata, plain .xdata shared) = 2.
    // SEH parent group cost = 3 text + 3 pdata + 1 xdata = 7. `small_leaf` cost = 1 (no .pdata).
    // Cap = 86 (budget 8): Priority 2 takes SEH (7) + `small_leaf` (1); Priority 3 data spills.
    let plan86 = plan_coff_comdats(&target, &module, &opts, 86);
    assert_eq!(
        plan86.func_groups[4].as_ref().map(|(_, k)| *k),
        Some(ComdatKind::Any),
        "weak_fn must stay Priority 1 ComdatKind::Any"
    );
    let parent_key = ComdatGroupKey::Func(ObjSymbolId(3));
    assert_eq!(
        plan86.func_groups[0],
        Some((parent_key.clone(), ComdatKind::NoDuplicates))
    );
    assert_eq!(
        plan86.func_groups[1],
        Some((parent_key.clone(), ComdatKind::NoDuplicates))
    );
    assert_eq!(
        plan86.func_groups[2],
        Some((parent_key.clone(), ComdatKind::NoDuplicates))
    );
    assert!(
        plan86.func_groups[3].is_some(),
        "small_leaf (cost 1) fits in remaining Priority 2 budget"
    );
    assert!(
        plan86.data_groups[0].is_none(),
        "big_ro must spill when Priority 2 consumes budget"
    );
    assert!(plan86.data_groups[1].is_none(), "tiny_ro must spill");
    // Leader `_RNv_parent` (index 2) must be emitted BEFORE its funclets (indices 0, 1).
    let pos_parent = plan86.func_emit_order.iter().position(|&i| i == 2).unwrap();
    let pos_dtor = plan86.func_emit_order.iter().position(|&i| i == 0).unwrap();
    let pos_catch = plan86.func_emit_order.iter().position(|&i| i == 1).unwrap();
    assert!(pos_parent < pos_dtor && pos_parent < pos_catch);

    // Cap = 87 (budget 9): Priority 2 takes SEH (7) + `small_leaf` (1); Priority 3 gives
    // the last slot to `big_ro` (256B) over `tiny_ro` (4B).
    let plan87 = plan_coff_comdats(&target, &module, &opts, 87);
    assert_eq!(
        plan87.func_groups[2],
        Some((parent_key, ComdatKind::NoDuplicates))
    );
    assert!(plan87.func_groups[3].is_some());
    assert!(
        plan87.data_groups[0].is_some(),
        "big_ro must win Priority 3 slot over tiny_ro"
    );
    assert!(plan87.data_groups[1].is_none(), "tiny_ro must spill");

    // Tighter cap (76 + 2 + 5 = 83) cannot fit the 7-section SEH group atomically:
    // entire parent+funclet group must spill together while `small_leaf` (1) + `big_ro` (1) + `tiny_ro` (1) fit.
    let tight = plan_coff_comdats(&target, &module, &opts, 83);
    assert!(tight.func_groups[0].is_none());
    assert!(tight.func_groups[1].is_none());
    assert!(tight.func_groups[2].is_none());
    assert!(tight.func_groups[3].is_some());
    assert!(tight.data_groups[0].is_some());
    assert!(tight.data_groups[1].is_some());
}

#[test]
fn coff_directive_arg_quotes_spaces_embedded_quotes_and_trailing_backslashes() {
    let mut plain = Vec::new();
    append_coff_directive_arg(&mut plain, "_RNvCs_plain");
    assert_eq!(plain, b"_RNvCs_plain");

    let mut quoted = Vec::new();
    append_coff_directive_arg(&mut quoted, r#"foo "bar" baz\"#);
    assert_eq!(quoted, br#""foo \"bar\" baz\\""#);

    let mut bs_before_quote = Vec::new();
    append_coff_directive_arg(&mut bs_before_quote, r#"a\\"b"#);
    assert_eq!(bs_before_quote, br#""a\\\\\"b""#);

    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let bad = PreparedModule {
        functions: std::borrow::Cow::Owned(vec![DefinedFunction {
            symbol: test_sym(1, "bad\nsym", Linkage::Global, SymbolKind::Function),
            bytes: vec![0xC3],
            align: 16,
            relocs: Vec::new(),
            unwind: None,
            cold: false,
            address_significant: true,
            comdat: None,
            section_override: None,
            line_entries: Vec::new(),
            local_vars: Vec::new(),
        }]),
        function_aliases: std::borrow::Cow::Borrowed(&[]),
        data: std::borrow::Cow::Borrowed(&[]),
        data_aliases: std::borrow::Cow::Borrowed(&[]),
        extern_symbols: std::borrow::Cow::Borrowed(&[]),
        debug_info: None,
        personality: None,
        retained_symbols: &[ObjSymbolId(1)],
        dllexport_symbols: &[],
        embedded_wzir: None,
    };
    let err = emit_coff(&target, &bad, &ObjectOptions::default()).unwrap_err();
    assert!(err.to_string().contains("control characters"));
}

#[test]
fn plan_coff_comdats_assigns_priority1_any_for_weak_without_explicit_comdat() {
    let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
    let make_fn = |id, name, linkage, len, unwind| DefinedFunction {
        symbol: test_sym(id, name, linkage, SymbolKind::Function),
        bytes: vec![0xc3; len],
        align: 16,
        relocs: Vec::new(),
        unwind,
        cold: false,
        address_significant: false,
        comdat: None,
        section_override: None,
        line_entries: Vec::new(),
        local_vars: Vec::new(),
    };

    let seh = MsvcSehFuncInfo {
        magic_number: crate::model::MSVC_EH_MAGIC_NUMBER,
        max_state: 1,
        unwind_map: vec![MsvcUnwindMapEntry {
            to_state: -1,
            action: Some(ObjSymbolId(1)),
        }],
        try_blocks: Vec::new(),
        ip_to_state: Vec::new(),
        disp_unwind_help: 0,
        eh_flags: 1,
    };

    let module = PreparedModule {
        functions: std::borrow::Cow::Owned(vec![
            make_fn(
                1,
                "?dtor$0@0@weak_parent",
                Linkage::Local,
                8,
                Some(non_leaf_unwind(None)),
            ),
            make_fn(
                2,
                "weak_parent",
                Linkage::Weak,
                64,
                Some(non_leaf_unwind(Some(seh))),
            ),
            make_fn(
                3,
                "weak_standalone",
                Linkage::Weak,
                16,
                Some(non_leaf_unwind(None)),
            ),
            make_fn(
                4,
                "strong_fn",
                Linkage::Global,
                32,
                Some(non_leaf_unwind(None)),
            ),
        ]),
        function_aliases: std::borrow::Cow::Borrowed(&[]),
        data: std::borrow::Cow::Owned(vec![
            DataObject {
                symbol: test_sym(10, "weak_ro", Linkage::Weak, SymbolKind::Data),
                section: SectionKind::Rodata,
                bytes: vec![1u8; 16],
                zero_fill_len: 0,
                align: 8,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            },
            DataObject {
                symbol: test_sym(11, "strong_ro", Linkage::Global, SymbolKind::Data),
                section: SectionKind::Rodata,
                bytes: vec![2u8; 16],
                zero_fill_len: 0,
                align: 8,
                relocs: Vec::new(),
                address_significant: false,
                comdat: None,
                section_override: None,
            },
        ]),
        data_aliases: std::borrow::Cow::Borrowed(&[]),
        extern_symbols: std::borrow::Cow::Owned(vec![test_sym(
            900,
            "__CxxFrameHandler3",
            Linkage::External,
            SymbolKind::Function,
        )]),
        debug_info: None,
        personality: None,
        retained_symbols: &[],
        dllexport_symbols: &[],
        embedded_wzir: None,
    };

    let weak_parent_key = ComdatGroupKey::Func(ObjSymbolId(2));
    let weak_standalone_key = ComdatGroupKey::Func(ObjSymbolId(3));
    let strong_fn_key = ComdatGroupKey::Func(ObjSymbolId(4));
    let weak_ro_key = ComdatGroupKey::Data(ObjSymbolId(10));
    let strong_ro_key = ComdatGroupKey::Data(ObjSymbolId(11));

    // 1. With `emit_per_symbol_comdats = false`: weak items (and attached funclets) still get
    //    Priority 1 `ComdatKind::Any`, while strong items remain non-COMDAT.
    let plan_off = plan_coff_comdats(&target, &module, &ObjectOptions::default(), 1000);
    assert_eq!(plan_off.func_groups[0], Some((weak_parent_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_off.func_groups[1], Some((weak_parent_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_off.func_groups[2], Some((weak_standalone_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_off.func_groups[3], None);
    assert_eq!(plan_off.data_groups[0], Some((weak_ro_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_off.data_groups[1], None);
    let pos_parent = plan_off.func_emit_order.iter().position(|&i| i == 1).unwrap();
    let pos_dtor = plan_off.func_emit_order.iter().position(|&i| i == 0).unwrap();
    assert!(pos_parent < pos_dtor, "weak parent must be emitted before its SEH funclet");

    // 2. With `emit_per_symbol_comdats = true`: weak items keep `ComdatKind::Any`, while
    //    strong items receive `ComdatKind::NoDuplicates`.
    let opts_on = ObjectOptions {
        emit_per_symbol_comdats: true,
        ..ObjectOptions::default()
    };
    let plan_on = plan_coff_comdats(&target, &module, &opts_on, 1000);
    assert_eq!(plan_on.func_groups[0], Some((weak_parent_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_on.func_groups[1], Some((weak_parent_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_on.func_groups[2], Some((weak_standalone_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_on.func_groups[3], Some((strong_fn_key, ComdatKind::NoDuplicates)));
    assert_eq!(plan_on.data_groups[0], Some((weak_ro_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_on.data_groups[1], Some((strong_ro_key, ComdatKind::NoDuplicates)));

    // 3. Even when the section budget is exhausted, Priority 1 weak COMDATs remain `Any`
    //    while Priority 2/3 strong symbols spill cleanly.
    let plan_tight = plan_coff_comdats(&target, &module, &opts_on, 80);
    assert_eq!(plan_tight.func_groups[0], Some((weak_parent_key.clone(), ComdatKind::Any)));
    assert_eq!(plan_tight.func_groups[1], Some((weak_parent_key, ComdatKind::Any)));
    assert_eq!(plan_tight.func_groups[2], Some((weak_standalone_key, ComdatKind::Any)));
    assert_eq!(plan_tight.func_groups[3], None);
    assert_eq!(plan_tight.data_groups[0], Some((weak_ro_key, ComdatKind::Any)));
    assert_eq!(plan_tight.data_groups[1], None);
}
