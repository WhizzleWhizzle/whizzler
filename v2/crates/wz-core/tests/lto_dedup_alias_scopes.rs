//! Functions that promise different things about aliasing are different functions to LTO.
use whizzler_core::lto::{LtoInputModule, dedup_identical_functions};
use wz_ir::{AliasScopeTable, BlockId, Opcode, parse_module};

/// A crate with a private copy of the same function, whose load was promised `scopes`.
fn crate_with(name: &str, scopes: (u64, u64)) -> LtoInputModule {
    let text = r#"target = "aarch64-apple-darwin"
func @_ZN4core4copy17h0000000000000000E(%from: ptr, %to: ptr) [cc=rust linkage=internal] {
bb0:
  %value: i64 = load %from, align 8
  store %to, %value, align 8
  ret
}
"#;
    let mut ir = parse_module(text).unwrap_or_else(|err| panic!("{err:?}"));
    let func = &mut ir.functions[0];
    func.meta.address_significant = false;
    let load = func
        .block_insts(BlockId::new(0))
        .find(|id| func.insts[id.index()].op == Opcode::Load)
        .unwrap();
    func.alias_scopes = Some(Box::new(AliasScopeTable {
        entries: vec![BlockId::new(0)],
        insts: Vec::new(),
    }));
    func.set_inst_alias_scope(load, scopes.0, scopes.1);
    LtoInputModule {
        crate_name: name.into(),
        is_local: true,
        ir,
        meta: Default::default(),
    }
}

#[test]
fn copies_with_different_alias_scopes_stay_apart() {
    let same =
        |second| dedup_identical_functions(&mut [crate_with("a", (1, 0)), crate_with("b", second)]);
    assert_eq!(same((1, 0)), 1);
    assert_eq!(same((0, 1)), 0);
    assert_eq!(same((0, 0)), 0);
}
