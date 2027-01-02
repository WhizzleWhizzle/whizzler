//! Rust 1.101 compact format arguments. Only the private output descriptor may
//! contain a stack pointer. Never pass that descriptor to a String operation.
use super::*;
use crate::passes::util::{resolve_immutable_rodata_slice, resolve_rodata_ptr, split_block_before};
use wz_ir::{Arch, CallingConv, FunctionBuilder, Signature};

#[path = "fmt_pad_direct.rs"]
mod pad_direct;
#[path = "fmt_to_string_buf.rs"]
mod to_string_buf;

const LIMIT: usize = 128;
const PTR: TypeId = TypeId::PTR;
const WORD: TypeId = TypeId::I64;

#[derive(Clone, Copy)]
enum Kind {
    Decimal(TypeId, bool),
    Hex(TypeId),
    Text(usize),
}

#[derive(Default)]
pub(super) struct Facts {
    inner: FxHashSet<FuncId>,
    kinds: FxHashMap<FuncId, Kind>,
    drops: FxHashSet<FuncId>,
    trusted_readers: FxHashMap<FuncId, usize>,
    readers: FxHashSet<(FuncId, usize)>,
    pub(super) oom: Option<(FuncId, bool)>,
    pub(super) sbo_alloc: Option<FuncId>,
    pub(super) pad_callees: FxHashSet<FuncId>,
    pub(super) fmt_write_callees: FxHashSet<FuncId>,
}

// Match complete v0 paths, including the primitive self type and trait.
// The crate disambiguator varies with the toolchain and target.
fn disamb(s: &str) -> Option<&str> {
    let (hash, rest) = s.split_once('_')?;
    (hash.len() <= 11 && hash.bytes().all(|b| b.is_ascii_alphanumeric())).then_some(rest)
}

fn strip_wzm_suffix(name: &str) -> &str {
    let Some((prefix, rest)) = name.rsplit_once("__wzm") else {
        return name;
    };
    let Some((m_digits, tail)) = rest.split_once('_') else {
        return name;
    };
    if m_digits.is_empty() || !m_digits.bytes().all(|b| b.is_ascii_digit()) {
        return name;
    }
    let Some(after_tag) = tail.strip_prefix('f') else {
        return name;
    };
    let ok = match after_tag.split_once('_') {
        Some((a, b)) => {
            !a.is_empty()
                && !b.is_empty()
                && a.bytes().all(|c| c.is_ascii_digit())
                && b.bytes().all(|c| c.is_ascii_digit())
        }
        None => !after_tag.is_empty() && after_tag.bytes().all(|c| c.is_ascii_digit()),
    };
    if ok { prefix } else { name }
}

fn rust_name(name: &str) -> Option<&str> {
    let base = name.split_once(".__wz").map_or(name, |(p, _)| p);
    let clean = strip_wzm_suffix(base);
    clean.strip_prefix("_R").or_else(|| clean.strip_prefix("__R"))
}

fn inner(name: &str, sig: &Signature) -> bool {
    sig.calling_conv == CallingConv::Rust && !sig.variadic
        && sig.params == [PTR; 3] && sig.returns.is_empty()
        && matches!(sig.sret_index(), None | Some(0))
        && rust_name(name).and_then(|s| s.strip_prefix("NvNvNtCs")).and_then(disamb)
            == Some("5alloc3fmt6format12format_inner")
}

fn formatter(name: &str, sig: &Signature) -> Option<Kind> {
    if sig.calling_conv != CallingConv::Rust || sig.variadic
        || sig.params != [PTR; 2] || sig.returns != [TypeId::I1]
    {
        return None;
    }
    let path = disamb(rust_name(name)?.strip_prefix("NvXs")?)?;
    if let Some(s) = path.strip_prefix("NtNtNtCs") {
        return match disamb(s)?.strip_prefix("4core3fmt3num3imp")? {
            "hNtB9_7Display3fmt" => Some(Kind::Decimal(TypeId::I8, false)),
            "tNtB9_7Display3fmt" => Some(Kind::Decimal(TypeId::I16, false)),
            "mNtB9_7Display3fmt" => Some(Kind::Decimal(TypeId::I32, false)),
            "yNtB9_7Display3fmt" | "jNtB9_7Display3fmt" => Some(Kind::Decimal(WORD, false)),
            "lNtB9_7Display3fmt" => Some(Kind::Decimal(TypeId::I32, true)),
            "xNtB9_7Display3fmt" | "iNtB9_7Display3fmt" => Some(Kind::Decimal(WORD, true)),
            _ => None,
        };
    }
    if let Some(s) = path.strip_prefix("NtNtCs") {
        return match disamb(s)?.strip_prefix("4core3fmt3num")? {
            "mNtB7_8LowerHex3fmt" => Some(Kind::Hex(TypeId::I32)),
            "yNtB7_8LowerHex3fmt" | "jNtB7_8LowerHex3fmt" => Some(Kind::Hex(WORD)),
            _ => None,
        };
    }
    let s = disamb(path.strip_prefix("NtCs")?)?;
    if let Some(rest) = s.strip_prefix("4core3fmtReNtB6_7Display3fmt") {
        if !rest.is_empty() {
            let krate = disamb(rest.strip_prefix("Cs")?)?;
            let n = krate.bytes().take_while(u8::is_ascii_digit).count();
            if krate[..n].parse::<usize>().ok()? != krate.len() - n {
                return None;
            }
        }
        return Some(Kind::Text(0));
    }
    let core = s.strip_prefix("5alloc6stringNtB5_6StringNtNtCs")?;
    (disamb(core)? == "4core3fmt7Display3fmt").then_some(Kind::Text(8))
}

fn direct(f: &Function, i: &Inst) -> Option<FuncId> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
        return None;
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    match cd.target {
        CallTarget::Direct(id) if cd.funclet.is_none() => Some(id),
        _ => None,
    }
}

fn direct_allow_cleanup_funclet(f: &Function, i: &Inst) -> Option<FuncId> {
    if !matches!(i.op, Opcode::Call | Opcode::Invoke | Opcode::TailCall) {
        return None;
    }
    let cd = f.aux_calls.get(i.aux as usize)?;
    let ok_funclet = cd
        .funclet
        .is_none_or(|tok| def(f, tok).is_some_and(|pad| pad.op == Opcode::CleanupPad));
    match cd.target {
        CallTarget::Direct(id) if ok_funclet => Some(id),
        _ => None,
    }
}

fn def(f: &Function, v: ValueId) -> Option<&Inst> {
    let m = f.value_meta(v)?;
    if m.flags.contains(ValueFlags::IS_PARAM) {
        return None;
    }
    f.insts.get(m.def as usize).filter(|i| i.result == v)
}

fn int(f: &Function, raw: u32) -> Option<u128> {
    const_int_of(f, ValueId::new(raw)).map(|(n, _)| n)
}

fn zero_test(f: &Function, cmp: &Inst, cap: ValueId) -> Option<bool> {
    if cmp.op != Opcode::ICmp {
        return None;
    }
    let &[a, b] = f.inst_raw_operands(cmp) else { return None };
    if !(a == cap.raw() && int(f, b) == Some(0) || b == cap.raw() && int(f, a) == Some(0)) {
        return None;
    }
    match ICmpPred::from_u16(cmp.aux)? {
        ICmpPred::Eq => Some(true),
        ICmpPred::Ne => Some(false),
        _ => None,
    }
}

// Require the canonical Vec<u8> diamond, or a trivial wrapper around it.
// In particular the buffer-only summary alone doesn't establish the zero test.
fn drop_body(f: &Function, s: &HeapOptSummary, known: &FxHashSet<FuncId>) -> Option<()> {
    let p = f.params[0];
    let entry = BlockId::new(0);
    let mut cap: Option<ValueId> = None;
    let mut ptr: Option<ValueId> = None;
    let mut guard = None;
    let mut called = false;
    for bb in [entry, BlockId::new(1), BlockId::new(2)] {
        if bb.index() >= f.blocks.len() {
            break;
        }
        for id in f.block_insts(bb) {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            match i.op {
                Opcode::ConstInt | Opcode::ConstZero | Opcode::Return => {}
                Opcode::PtrOffset if ops[0] == p.raw() && int(f, ops[1]) == Some(8) => {}
                Opcode::Load if !i.flags.contains(InstFlags::VOLATILE) => {
                    let addr = ValueId::new(ops[0]);
                    if addr == p && f.value_type(i.result) == Some(WORD) {
                        cap = Some(i.result);
                    } else if def(f, addr)?.op == Opcode::PtrOffset
                        && f.value_type(i.result) == Some(PTR)
                    {
                        ptr = Some(i.result);
                    } else {
                        return None;
                    }
                }
                Opcode::ICmp => {}
                Opcode::Branch if bb == entry && f.blocks.len() == 3 => {
                    let eq = zero_test(f, def(f, ValueId::new(ops[0]))?, cap?)?;
                    let zero = BlockId::new(ops[if eq { 1 } else { 2 }]);
                    let free = BlockId::new(ops[if eq { 2 } else { 1 }]);
                    if zero == free || free == entry || zero == entry
                        || f.insts[f.blocks[zero.index()].last_inst.index()].op != Opcode::Return
                    {
                        return None;
                    }
                    guard = Some(free);
                }
                Opcode::Call | Opcode::TailCall if !called => {
                    let cid = direct(f, i)?;
                    if (f.blocks.len() == 1 && known.contains(&cid) && ops == [p.raw()])
                        || (guard == Some(bb)
                            && s.dealloc_callees.contains(&cid)
                            && ops.len() == 3
                            && ops[0] == ptr?.raw()
                            && ops[1] == cap?.raw()
                            && int(f, ops[2]) == Some(1))
                    {
                        called = true;
                    } else {
                        return None;
                    }
                }
                _ => return None,
            }
        }
    }
    (called && f.blocks.len() <= 3).then_some(())
}

type Uses = FxHashMap<ValueId, Vec<InstId>>;

fn uses(f: &Function) -> Uses {
    let mut map = Uses::default();
    for id in collect_live_insts(f) {
        for_each_inst_value_use(f, &f.insts[id.index()], |v| map.entry(v).or_default().push(id));
    }
    map
}

fn users(map: &Uses, v: ValueId) -> &[InstId] {
    map.get(&v).map_or(&[], Vec::as_slice)
}

fn is_std_bytes_drop(name: &str, sig: &Signature) -> bool {
    if sig.calling_conv != CallingConv::Rust
        || sig.variadic
        || sig.params != [PTR]
        || !sig.returns.is_empty()
    {
        return false;
    }
    let Some(r) = rust_name(name) else { return false };
    if let Some(s) = r.strip_prefix("INvNtCs") {
        let Some(rest) = disamb(s).and_then(|s| s.strip_prefix("4core3ptr9drop_glue")) else {
            return false;
        };
        if let Some(inner) = rest.strip_prefix("INtNtCs").and_then(disamb) {
            return inner.starts_with("5alloc3vec3VechEE");
        }
        if let Some(inner) = rest.strip_prefix("NtNtCs").and_then(disamb) {
            return inner.starts_with("5alloc6string6StringE")
                || inner.starts_with("5alloc6string13FromUtf8ErrorE");
        }
        return false;
    }
    if let Some(s) = r.strip_prefix("NvXs").and_then(disamb)
        && let Some(s) = s.strip_prefix("NtCs").and_then(disamb)
        && let Some(s) = s.strip_prefix("5alloc7raw_vecINtB5_6RawVechENtNtNtCs").and_then(disamb)
    {
        return s.starts_with("4core3ops4drop4Drop4drop");
    }
    false
}

fn is_assert_failed_name(name: &str) -> bool {
    let Some(r) = rust_name(name) else { return false };
    let rest = r
        .strip_prefix("INvNtCs")
        .or_else(|| r.strip_prefix("NvNtCs"))
        .and_then(disamb);
    rest.is_some_and(|s| s.starts_with("4core9panicking13assert_failed"))
}

fn trusted_str_reader(name: &str, sig: &Signature) -> Option<usize> {
    if sig.calling_conv != CallingConv::Rust || sig.variadic {
        return None;
    }
    let r = rust_name(name)?;
    // `serde_json::value::Value::pointer(&self, pointer: &str) -> Option<&Value>`
    if sig.params == [PTR, PTR, WORD]
        && sig.returns == [PTR]
        && let Some(s) = r.strip_prefix("NvMs").and_then(disamb)
        && let Some(s) = s.strip_prefix("NtCs").and_then(disamb)
        && s == "10serde_json5valueNtB5_5Value7pointer"
    {
        return Some(1);
    }
    // `url::ParseOptions::parse(sret, &self, input: &str)`
    if sig.params == [PTR, PTR, PTR, WORD]
        && sig.returns.is_empty()
        && let Some(s) = r.strip_prefix("NvMCs").and_then(disamb)
        && s == "3urlNtB2_12ParseOptions5parse"
    {
        return Some(2);
    }
    None
}

fn libc_read(m: &Module, cid: FuncId, k: usize) -> bool {
    if let (Some(name), Some(sig)) = (m.func_name(cid), m.func_signature(cid))
        && trusted_str_reader(name, sig) == Some(k)
    {
        return true;
    }
    let Some(e) = m.extern_func(cid) else { return false };
    let name = e.name.strip_prefix('_').unwrap_or(&e.name);
    !e.sig.variadic && e.sig.params == [PTR, PTR, WORD]
        && heap_opt_ext::is_known_nocapture_extern(m, cid, k)
        && match name {
            "memcmp" | "bcmp" => k < 2 && e.sig.returns == [TypeId::I32],
            "memcpy" | "memmove" => k == 1 && e.sig.returns == [PTR],
            _ => false,
        }
}

// Also exclude address observations (including ptrtoint and pointer equality).
// readonly + nocapture alone would allow a callee to inspect alignment.
fn read_use(m: &Module, f: &Function, i: &Inst, v: ValueId) -> bool {
    let ops = f.inst_raw_operands(i);
    match i.op {
        Opcode::Load => ops[0] == v.raw() && !i.flags.contains(InstFlags::VOLATILE),
        Opcode::Memcpy | Opcode::Memmove => ops[1] == v.raw() && ops[0] != v.raw()
            && !i.flags.contains(InstFlags::VOLATILE),
        _ => direct(f, i).is_some_and(|cid| {
            let args = call_arg_slice(f, i);
            args.contains(&v.raw()) && args.iter().enumerate()
                .all(|(k, &a)| a != v.raw() || libc_read(m, cid, k))
        }),
    }
}

fn only_reads(m: &Module, f: &Function, map: &Uses, root: ValueId) -> bool {
    let mut work = vec![root];
    while let Some(v) = work.pop() {
        for &id in users(map, v) {
            let i = &f.insts[id.index()];
            if i.op == Opcode::PtrOffset && f.inst_raw_operands(i)[0] == v.raw() {
                work.push(i.result);
            } else if !read_use(m, f, i, v) {
                return false;
            }
        }
    }
    true
}

fn precompute_oom_and_alloc(m: &Module, s: &HeapOptSummary, facts: &mut Facts) {
    let mut best_oom: Option<(u8, u32, FuncId, bool)> = None;
    let mut check_id = |id: FuncId| {
        if pad_direct::is_formatter_pad(m, id) {
            facts.pad_callees.insert(id);
        }
        if crate::passes::const_specialize::fmt_write_direct::is_plain_fmt_write_callee(m, id) {
            facts.fmt_write_callees.insert(id);
        }
        let Some(sig) = m.func_signature(id) else { return };
        if !sig.variadic
            && sig.params == [WORD, WORD]
            && sig.returns.is_empty()
            && sig.param_attrs.iter().all(|a| *a == wz_ir::ParamAttrs::PLAIN)
            && let Some(raw_name) = m.func_name(id)
        {
            let name = strip_wzm_suffix(raw_name);
            let mangled = name.trim_start_matches('_');
            let hit = if matches!(name, "__rust_alloc_error_handler" | "___rust_alloc_error_handler")
                || (mangled.starts_with('R') && name.ends_with("7___rustc26___rust_alloc_error_handler"))
            {
                Some((0u8, true))
            } else if matches!(name, "handle_alloc_error" | "alloc::alloc::handle_alloc_error")
                || (mangled.starts_with('R') && name.ends_with("5alloc5alloc18handle_alloc_error"))
                || (mangled.starts_with("ZN") && name.contains("5alloc5alloc18handle_alloc_error"))
            {
                Some((1u8, false))
            } else if name == "alloc::raw_vec::handle_error"
                || (mangled.starts_with('R') && name.ends_with("5alloc7raw_vec12handle_error"))
                || (mangled.starts_with("ZN") && name.contains("5alloc7raw_vec12handle_error"))
            {
                Some((2u8, false))
            } else {
                None
            };
            if let Some((tier, sf)) = hit {
                let cand = (tier, id.raw(), id, sf);
                if best_oom.is_none_or(|prev| (cand.0, cand.1) < (prev.0, prev.1)) {
                    best_oom = Some(cand);
                }
            }
        }
    };
    for e in &m.extern_funcs {
        check_id(e.id);
    }
    for f in &m.functions {
        check_id(f.id);
    }
    facts.oom = best_oom.map(|(_, _, id, sf)| (id, sf));
    facts.sbo_alloc = s
        .alloc_callees
        .iter()
        .copied()
        .filter(|&id| {
            let sig_ok = m.func_signature(id).is_some_and(|sig| {
                !sig.variadic
                    && sig.params == [WORD, WORD]
                    && sig.returns == [PTR]
                    && sig.param_attrs.iter().all(|a| *a == wz_ir::ParamAttrs::PLAIN)
            });
            sig_ok && m.func_name(id).is_some_and(|n| strip_wzm_suffix(n).ends_with("rust_alloc"))
        })
        .min_by_key(|id| id.raw());
}

impl Facts {
    pub(super) fn compute(m: &Module, s: &HeapOptSummary) -> Self {
        let mut facts = Self::default();
        if matches!(m.target.arch, Arch::AArch64 | Arch::X86_64) {
            precompute_oom_and_alloc(m, s, &mut facts);
        }
        if !matches!(m.target.arch, Arch::AArch64 | Arch::X86_64) {
            return facts;
        }
        for e in &m.extern_funcs {
            if inner(&e.name, &e.sig) {
                facts.inner.insert(e.id);
            }
        }
        for f in &m.functions {
            if inner(&f.name, &f.sig) {
                facts.inner.insert(f.id);
            }
        }
        if facts.inner.is_empty() {
            return facts;
        }
        for e in &m.extern_funcs {
            if let Some(k) = formatter(&e.name, &e.sig) {
                facts.kinds.insert(e.id, k);
            }
            if is_std_bytes_drop(&e.name, &e.sig) {
                facts.drops.insert(e.id);
            }
        }
        let mut seen = FxHashSet::default();
        for f in &m.functions {
            if let Some(k) = formatter(&f.name, &f.sig) {
                facts.kinds.insert(f.id, k);
            }
            if is_std_bytes_drop(&f.name, &f.sig) {
                facts.drops.insert(f.id);
            }
            if !facts.candidate(f) {
                continue;
            }
            for cd in &f.aux_calls {
                let CallTarget::Direct(cid) = cd.target else { continue };
                if !seen.insert(cid) { continue; }
                let Some(g) = m.defined_func(cid) else { continue };
                // Parallel workers receive a module without its defined functions.
                // Record the exact argument while the LTO name and ABI are available.
                if let Some(k) = trusted_str_reader(&g.name, &g.sig) {
                    facts.trusted_readers.insert(cid, k);
                }
                if !matches!(
                    g.meta.linkage,
                    Linkage::Internal | Linkage::Private | Linkage::AvailableExternally
                )
                    || g.blocks.is_empty() || g.insts.len() > 2048
                {
                    continue;
                }
                let mut map = None;
                for (k, &param) in g.params.iter().enumerate() {
                    if g.value_type(param) == Some(PTR)
                        && check_callee_does_not_capture_param(m, None, cid, k)
                        && only_reads(m, g, map.get_or_insert_with(|| uses(g)), param)
                    {
                        facts.readers.insert((cid, k));
                    }
                }
            }
        }
        for _ in 0..2 {
            for &cid in &s.buffer_only_drop_glue {
                if let Some(g) = m.defined_func(cid)
                    && drop_body(g, s, &facts.drops).is_some()
                {
                    facts.drops.insert(cid);
                }
            }
        }
        facts
    }

    fn candidate(&self, f: &Function) -> bool {
        !self.inner.is_empty() && f.aux_calls.iter().any(|cd| {
            matches!(cd.target, CallTarget::Direct(cid) if self.inner.contains(&cid))
        })
    }
}

fn original_ptr(f: &Function, mut v: ValueId) -> Option<ValueId> {
    for _ in 0..8 {
        match f.value_type(v)? {
            PTR => return Some(v),
            WORD => {
                let i = def(f, v)?;
                if !matches!(i.op, Opcode::PtrToInt | Opcode::Bitcast) {
                    return None;
                }
                v = ValueId::new(f.inst_raw_operands(i)[0]);
            }
            _ => return None,
        }
    }
    None
}

fn function_id(f: &Function, mut v: ValueId) -> Option<FuncId> {
    for _ in 0..8 {
        let i = def(f, v)?;
        let op = *f.inst_raw_operands(i).first()?;
        match i.op {
            Opcode::AddrOfGlobal if i.flags.contains(InstFlags::GLOBAL_IS_FUNC) => {
                return Some(FuncId::new(op));
            }
            Opcode::PtrToInt | Opcode::Bitcast if matches!(f.value_type(v)?, WORD | PTR) => {
                v = ValueId::new(op);
            }
            _ => return None,
        }
    }
    None
}

enum Piece {
    Literal(usize, usize),
    Arg(ValueId, Kind, usize),
}

struct Plan {
    id: InstId,
    out: ValueId,
    template: ValueId,
    pieces: Vec<Piece>,
    dynamic: bool,
    frees: FxHashSet<InstId>,
    caps: Vec<InstId>,
}

struct Proof<'a> {
    f: &'a Function,
    m: &'a Module,
    s: &'a HeapOptSummary,
    effects: Option<&'a FxHashMap<FuncId, FnEffectSummary>>,
    uses: Uses,
    cfg: CfgInfo,
    dom: DomTree,
    site: InstId,
}

impl Proof<'_> {
    // Start at every materialization, including addresses unrelated in SSA.
    // Refuse to lose an alias at a phi, integer conversion or unknown offset.
    fn accesses(&self, slot: SlotId) -> Option<Vec<(InstId, ValueId, u64)>> {
        let f = self.f;
        let mut result = Vec::new();
        let mut work = Vec::new();
        for id in collect_live_insts(f) {
            let i = &f.insts[id.index()];
            if i.op == Opcode::AddrOfSlot && f.inst_raw_operands(i) == [slot.raw()] {
                work.push(i.result);
            }
        }
        while let Some(p) = work.pop() {
            let (base, off) = slot_and_const_offset(f, p)?;
            if base != slot { return None; }
            for &id in users(&self.uses, p) {
                let i = &f.insts[id.index()];
                if matches!(i.op, Opcode::PtrOffset | Opcode::Bitcast)
                    && f.inst_raw_operands(i)[0] == p.raw()
                {
                    work.push(i.result);
                } else {
                    result.push((id, p, off));
                }
            }
        }
        Some(result)
    }

    // Every write is a whole word. Walk backwards through a straight-line
    // predecessor chain, stopping at the most recent definition of each word.
    fn arguments(&self, slot: SlotId) -> Option<Vec<ValueId>> {
        let f = self.f;
        let layout = &f.slots[slot.index()];
        if layout.scalable || layout.align < 8 || !(16..=128).contains(&layout.size)
            || !layout.size.is_multiple_of(16)
        {
            return None;
        }
        let mut stores = FxHashMap::default();
        for (id, p, off) in self.accesses(slot)? {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            if i.op == Opcode::Store && !i.flags.contains(InstFlags::VOLATILE)
                && ops[0] == p.raw() && ops[1] != p.raw() && off < layout.size as u64
                && off.is_multiple_of(8) && matches!(f.value_type(ValueId::new(ops[1]))?, PTR | WORD)
            {
                stores.insert(id, (off as usize / 8, ValueId::new(ops[1])));
            } else if off != 0 || !self.s.format.inner.contains(&direct(f, i)?)
                || !matches!(call_arg_slice(f, i), [a,b,c] if *c == p.raw() && *a != *c && *b != *c)
            {
                return None;
            }
        }
        let mut words = vec![None; layout.size as usize / 8];
        let mut cur = self.site;
        let mut bb = f.inst_links[cur.index()].block;
        let mut left = words.len();
        for _ in 0..512 {
            cur = f.inst_links[cur.index()].prev;
            if cur.is_invalid() {
                let &[pred] = self.cfg.preds(bb) else { return None };
                if !self.dom.strictly_dominates(pred, bb) { return None; }
                bb = pred;
                cur = f.blocks[bb.index()].last_inst;
            }
            let i = &f.insts[cur.index()];
            if matches!(i.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && f.inst_raw_operands(i).first() == Some(&slot.raw())
            {
                return None;
            }
            if let Some(&(k, v)) = stores.get(&cur) && words[k].is_none() {
                words[k] = Some(v);
                left -= 1;
                if left == 0 { return words.into_iter().collect(); }
            }
        }
        None
    }

    fn parse(&self) -> Option<Plan> {
        let f = self.f;
        let i = &f.insts[self.site.index()];
        let &[a, b, c] = call_arg_slice(f, i) else { return None };
        let (out, template) = (ValueId::new(a), ValueId::new(b));
        let (slot, 0) = slot_and_const_offset(f, out)? else { return None };
        let (args, 0) = slot_and_const_offset(f, ValueId::new(c))? else { return None };
        let layout = &f.slots[slot.index()];
        if i.result.is_valid() || slot == args || layout.scalable || layout.size != 24
            || layout.align < 8 || !self.cfg.is_reachable(f.inst_links[self.site.index()].block)
        {
            return None;
        }
        let (data, start) = resolve_rodata_ptr(f, template)?;
        let len = self.m.data_object(data)?.bytes.len().checked_sub(start)?;
        if len > 256 { return None; }
        let bytes = resolve_immutable_rodata_slice(f, self.m, template, 0, len)?;
        let words = self.arguments(args)?;
        let mut pairs = words.as_chunks::<2>().0.iter();
        let mut plan = Plan {
            id: self.site, out, template, pieces: Vec::new(), dynamic: false,
            frees: FxHashSet::default(), caps: Vec::new(),
        };
        let mut pos = 0;
        let mut bound = 0;
        loop {
            let tag = *bytes.get(pos)?;
            pos += 1;
            match tag {
                0 if pos == len && pairs.next().is_none() => break,
                1..=191 => {
                    let n = tag as usize;
                    std::str::from_utf8(bytes.get(pos..pos + n)?).ok()?;
                    plan.pieces.push(Piece::Literal(pos, n));
                    bound += n;
                    pos += n;
                }
                0xc0 | 0xc3 => {
                    let pair = pairs.next()?;
                    let addr = original_ptr(f, pair[0])?;
                    let kind = *self.s.format.kinds.get(&function_id(f, pair[1])?)?;
                    let width = match (tag, kind) {
                        (0xc0, Kind::Decimal(..)) => 20,
                        (0xc0, Kind::Text(_)) => {
                            plan.dynamic = true;
                            0
                        }
                        (0xc3, Kind::Hex(ty)) => {
                            let &[0x20, 0, 0, 0x69, lo, hi] = bytes.get(pos..pos + 6)? else {
                                return None;
                            };
                            pos += 6;
                            let w = u16::from_le_bytes([lo, hi]) as usize;
                            if !(ty.int_bits()? as usize / 4..=64).contains(&w) { return None; }
                            w
                        }
                        _ => return None,
                    };
                    bound += width;
                    plan.pieces.push(Piece::Arg(addr, kind, width));
                }
                _ => return None,
            }
            if bound > LIMIT { return None; }
        }
        self.output(slot, &mut plan)?;
        Some(plan)
    }

    fn after(&self, id: InstId) -> bool {
        let f = self.f;
        let site = &f.insts[self.site.index()];
        let from = f.inst_links[self.site.index()].block;
        let to = f.inst_links[id.index()].block;
        if site.op == Opcode::Invoke {
            let normal = BlockId::new(f.inst_raw_operands(site)[0]);
            return normal != from && self.cfg.preds(normal) == [from]
                && self.dom.dominates(normal, to);
        }
        if from != to { return self.dom.dominates(from, to); }
        f.block_insts(from).find(|&x| x == self.site || x == id) == Some(self.site)
    }

    fn drop_call(&self, i: &Inst, p: ValueId) -> bool {
        direct_allow_cleanup_funclet(self.f, i).is_some_and(|cid| {
            self.s.format.drops.contains(&cid) && !i.result.is_valid()
                && matches!(i.op, Opcode::Call | Opcode::Invoke)
                && call_arg_slice(self.f, i) == [p.raw()]
        })
    }

    fn cleanup(&self, slot: SlotId, fields: &[FxHashSet<ValueId>; 3]) -> Option<InstId> {
        let f = self.f;
        let layout = &f.slots[slot.index()];
        if layout.scalable || layout.size != 24 || layout.align < 8 { return None; }
        let mut stores = [None; 3];
        let mut drop = None;
        for (id, p, off) in self.accesses(slot)? {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            if off == 0 && self.drop_call(i, p) && drop.is_none() {
                drop = Some(id);
            } else if i.op == Opcode::Store && !i.flags.contains(InstFlags::VOLATILE)
                && ops[0] == p.raw() && matches!(off, 0 | 8 | 16)
            {
                let k = off as usize / 8;
                if !fields[k].contains(&ValueId::new(ops[1])) || stores[k].replace(id).is_some() {
                    return None;
                }
            } else {
                return None;
            }
        }
        let id = drop?;
        let mut cur = f.inst_links[id.index()].prev;
        let mut count = 0;
        while cur.is_valid() {
            let i = &f.insts[cur.index()];
            if matches!(i.op, Opcode::LifetimeStart | Opcode::LifetimeEnd)
                && f.inst_raw_operands(i).first() == Some(&slot.raw())
            {
                break;
            }
            if stores.contains(&Some(cur)) {
                count += 1;
                if count == 3 { return Some(id); }
            }
            cur = f.inst_links[cur.index()].prev;
        }
        None
    }

    // Accepts a 16-byte `(ptr@0, len@8)` slice descriptor slot created solely to pass
    // `&[u8]` / `&str` into a `[cold]` `core::panicking::assert_failed` call.
    fn panic_slice_slot(&self, slot: SlotId, fields: &[FxHashSet<ValueId>; 3]) -> bool {
        let f = self.f;
        let layout = &f.slots[slot.index()];
        if layout.scalable || layout.size != 16 || layout.align < 8 {
            return false;
        }
        let mut saw_ptr = false;
        let mut saw_panic = false;
        let Some(accs) = self.accesses(slot) else { return false };
        for (id, p, off) in accs {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            if i.op == Opcode::Store && !i.flags.contains(InstFlags::VOLATILE) && ops[0] == p.raw()
            {
                if off == 0 && fields[1].contains(&ValueId::new(ops[1])) {
                    saw_ptr = true;
                } else if off == 8 && fields[2].contains(&ValueId::new(ops[1])) {
                    // matching len store
                } else {
                    return false;
                }
            } else if off == 0
                && f.blocks[f.inst_links[id.index()].block.index()].cold
                && direct(f, i)
                    .and_then(|cid| self.m.func_name(cid))
                    .is_some_and(is_assert_failed_name)
            {
                saw_panic = true;
            } else {
                return false;
            }
        }
        saw_ptr && saw_panic
    }

    // The nonzero edge may do exactly one free and rejoin the zero edge.
    // Do not change a branch that selects a different phi value or side effect.
    fn guard(
        &self, cmp: &Inst, cap: ValueId, slot: SlotId, roots: &FxHashSet<ValueId>,
    ) -> Option<InstId> {
        let f = self.f;
        let eq = zero_test(f, cmp, cap)?;
        let &[branch] = users(&self.uses, cmp.result) else { return None };
        let term = &f.insts[branch.index()];
        if term.op != Opcode::Branch { return None; }
        let ops = f.inst_raw_operands(term);
        let origin = f.inst_links[branch.index()].block;
        let raw_join = BlockId::new(ops[if eq { 1 } else { 2 }]);
        let free = BlockId::new(ops[if eq { 2 } else { 1 }]);
        if free == raw_join || free == origin || self.cfg.preds(free) != [origin] {
            return None;
        }
        // Windows MSVC SEH lowering often routes the empty `cap == 0` branch through a
        // 1-instruction trampoline (`bb_empty: jmp bb_join`) alongside `bb_free: dealloc; jmp bb_join`.
        let (join, zero_pred) = if self.cfg.preds(raw_join) == [origin] {
            let mut jmp_tgt = None;
            let mut pure_tramp = true;
            for tid in f.block_insts(raw_join) {
                let ti = &f.insts[tid.index()];
                match ti.op {
                    Opcode::ConstZero
                    | Opcode::ConstInt
                    | Opcode::LifetimeStart
                    | Opcode::LifetimeEnd => {}
                    Opcode::Jump => {
                        let tops = f.inst_raw_operands(ti);
                        if tops.len() == 1 {
                            jmp_tgt = Some(BlockId::new(tops[0]));
                        } else {
                            pure_tramp = false;
                        }
                    }
                    _ => pure_tramp = false,
                }
            }
            if pure_tramp && let Some(tgt) = jmp_tgt && tgt != free && tgt != origin {
                (tgt, raw_join)
            } else {
                (raw_join, origin)
            }
        } else {
            (raw_join, origin)
        };
        for id in f.block_insts(join) {
            let phi = &f.insts[id.index()];
            if phi.op != Opcode::Phi { break; }
            let args = f.phi_incomings(phi);
            let incoming = |bb| args.iter().find(|x| x.0 == bb).map(|x| x.1);
            if incoming(zero_pred)? != incoming(free)? { return None; }
        }
        let mut call = None;
        let mut reload = None;
        for id in f.block_insts(free) {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            match i.op {
                Opcode::ConstZero | Opcode::ConstInt | Opcode::LifetimeStart | Opcode::LifetimeEnd => {}
                // Inlined drops can defer loading the pointer until cap != 0,
                // especially on unwind. Only accept the descriptor's own address
                // calculation and a nonvolatile +8 load already proven by output().
                Opcode::AddrOfSlot | Opcode::PtrOffset | Opcode::Bitcast
                    if matches!(slot_and_const_offset(f, i.result), Some((s, 0 | 8)) if s == slot) => {}
                Opcode::Load if call.is_none() && reload.is_none() && roots.contains(&i.result) => {
                    reload = Some(i.result);
                }
                Opcode::Jump if ops == [join.raw()] => {}
                Opcode::Call if call.is_none() && i.result.is_invalid()
                    && self.s.dealloc_callees.contains(&direct_allow_cleanup_funclet(f, i)?)
                    && ops.len() == 3 && roots.contains(&ValueId::new(ops[0]))
                    && reload.is_none_or(|v| v.raw() == ops[0] && users(&self.uses, v) == [id])
                    && ops[1] == cap.raw() && int(f, ops[2]) == Some(1) =>
                {
                    call = Some(id);
                }
                _ => return None,
            }
        }
        call
    }

    fn safe_reader(&self, i: &Inst, p: ValueId) -> bool {
        if i.op == Opcode::TailCall { return false; }
        if read_use(self.m, self.f, i, p) { return true; }
        let Some(cid) = direct(self.f, i) else { return false };
        let args = call_arg_slice(self.f, i);
        if let Some(&k) = self.s.format.trusted_readers.get(&cid)
            && args.get(k) == Some(&p.raw())
            && args.iter().enumerate().all(|(j, &a)| j == k || a != p.raw())
        {
            return true;
        }
        let Some(e) = self.effects.and_then(|all| all.get(&cid)) else { return false };
        args.contains(&p.raw()) && args.iter().enumerate().all(|(k, &a)| {
            a != p.raw() || (self.s.format.readers.contains(&(cid, k))
                && e.nocapture_params.get(k) == Some(&true)
                && (e.readonly || e.param_write_end.get(k) == Some(&Some(0))))
        })
    }

    fn output(&self, slot: SlotId, plan: &mut Plan) -> Option<()> {
        let f = self.f;
        let mut fields: [FxHashSet<ValueId>; 3] = Default::default();
        for (id, p, off) in self.accesses(slot)? {
            let i = &f.insts[id.index()];
            let ops = f.inst_raw_operands(i);
            if id == self.site && p == plan.out { continue; }
            if !self.after(id) { return None; }
            if off == 0 && self.drop_call(i, p) {
                plan.frees.insert(id);
            } else if i.op == Opcode::Load && !i.flags.contains(InstFlags::VOLATILE)
                && ops[0] == p.raw() && matches!(off, 0 | 8 | 16)
                && f.value_type(i.result)? == if off == 8 { PTR } else { WORD }
            {
                fields[off as usize / 8].insert(i.result);
                if off == 0 { plan.caps.push(id); }
            } else {
                return None;
            }
        }
        // Length is an unchanged scalar. Only cap and addresses carry ownership
        // or identity. No phi/select or integer escape of either is allowed.
        let [caps, roots, _] = &fields;
        let mut cleanups = FxHashSet::default();
        let mut required = FxHashSet::default();
        let mut work: Vec<_> = caps.iter().chain(roots).copied().collect();
        while let Some(v) = work.pop() {
            for &id in users(&self.uses, v) {
                let i = &f.insts[id.index()];
                let ops = f.inst_raw_operands(i);
                if i.op == Opcode::Store && ops[1] == v.raw() {
                    let dst_slot = slot_of_ptr_const_offset(f, ValueId::new(ops[0]))?;
                    if !caps.contains(&v) && self.panic_slice_slot(dst_slot, &fields) {
                        continue;
                    }
                    cleanups.insert(dst_slot);
                } else if caps.contains(&v) && i.op == Opcode::ICmp {
                    plan.frees.insert(self.guard(i, v, slot, roots)?);
                } else if direct_allow_cleanup_funclet(f, i)
                    .is_some_and(|cid| self.s.dealloc_callees.contains(&cid))
                {
                    required.insert(id);
                } else if caps.contains(&v) {
                    return None;
                } else if i.op == Opcode::PtrOffset && ops[0] == v.raw() {
                    work.push(i.result);
                } else if !self.safe_reader(i, v) {
                    return None;
                }
            }
        }
        if cleanups.len() > 8 || !required.is_subset(&plan.frees) { return None; }
        for dst in cleanups {
            plan.frees.insert(self.cleanup(dst, &fields)?);
        }
        Some(())
    }
}

pub(super) fn run(
    f: &mut Function,
    m: &Module,
    summary: Option<&HeapOptSummary>,
    effects: Option<&FxHashMap<FuncId, FnEffectSummary>>,
) -> bool {
    let local;
    let s = if let Some(s) = summary {
        s
    } else {
        if !f.aux_calls.iter().any(|cd| matches!(cd.target, CallTarget::Direct(cid)
            if m.func_name(cid).is_some_and(|n| strip_wzm_suffix(n).ends_with("12format_inner"))))
        {
            return false;
        }
        local = HeapOptSummary::compute(m);
        &local
    };
    if !s.format.candidate(f) { return false; }
    let sites: Vec<_> = collect_live_insts(f).into_iter().filter(|id| {
        let i = &f.insts[id.index()];
        matches!(i.op, Opcode::Call | Opcode::Invoke)
            && direct(f, i).is_some_and(|cid| s.format.inner.contains(&cid))
    }).take(8).collect();
    let mut changed = false;
    for site in sites {
        let cfg = CfgInfo::compute(f);
        let dom = DomTree::compute(f, &cfg);
        let proof = Proof { f, m, s, effects, uses: uses(f), cfg, dom, site };
        if let Some(plan) = proof.parse() {
            emit(f, plan);
            changed = true;
        }
    }
    if changed {
        let _ = prune_dead_blocks_and_eh_pads(f);
        f.recompute_cfg();
    }
    changed
}

/// `-O3` pass specializing non-escaping `alloc::fmt::format::format_inner` calls onto
/// a 128-byte stack buffer. Runs after `HeapOptPass` / `ColdSlotPromotePass` + `SROA` so
/// `String` output slots copied into cold unwind `drop_glue` slots are already scalarized.
pub struct FormatOptPass;

impl FunctionPass for FormatOptPass {
    fn name(&self) -> &'static str {
        "format-opt"
    }

    fn run(
        &self,
        func: &mut Function,
        module: Option<&Module>,
        cfg: &OptPipelineConfig,
        analyses: &mut FunctionAnalysisCache,
    ) -> Result<PreservedAnalyses, String> {
        if cfg.level != OptLevel::Aggressive || crate::optimize_for_size(cfg.level) {
            return Ok(PreservedAnalyses::ALL);
        }
        if func.blocks.is_empty() || func.aux_calls.is_empty() {
            return Ok(PreservedAnalyses::ALL);
        }
        let Some(module) = module else {
            return Ok(PreservedAnalyses::ALL);
        };
        let summary = analyses.heap_opt_summary_arc();
        let summary_ref = summary.as_deref();
        if !func.slots.iter().any(|s| !s.scalable && s.size == 24) {
            return Ok(PreservedAnalyses::ALL);
        }
        let effects_arc = analyses.module_effects_arc();
        let effects_ref = effects_arc.as_deref();
        let mut changed = false;
        if summary_ref.is_none_or(|s| s.format.candidate(func)) {
            changed |= run(func, module, summary_ref, effects_ref);
        }
        changed |= pad_direct::run(func, module, summary_ref);
        changed |= to_string_buf::run(func, module, summary_ref, effects_ref);
        if changed {
            Ok(PreservedAnalyses::NONE)
        } else {
            Ok(PreservedAnalyses::ALL)
        }
    }
}

fn word(b: &mut FunctionBuilder<'_>, n: usize) -> ValueId {
    b.const_int(WORD, n as u128)
}

fn offset(b: &mut FunctionBuilder<'_>, ptr: ValueId, n: usize) -> ValueId {
    let delta = word(b, n);
    b.ptr_offset(ptr, delta)
}

fn bin(b: &mut FunctionBuilder<'_>, op: Opcode, x: ValueId, y: ValueId) -> ValueId {
    b.binop(op, InstFlags::NONE, x, y)
}

fn number(b: &mut FunctionBuilder<'_>, addr: ValueId, ty: TypeId, signed: bool) -> ValueId {
    let x = b.load(addr, ty, 1);
    if ty == WORD { x } else {
        b.cast(if signed { Opcode::SExt } else { Opcode::ZExt }, x, WORD)
    }
}

fn decimal(b: &mut FunctionBuilder<'_>, x: ValueId, signed: bool) -> (ValueId, ValueId) {
    let slot = b.create_slot(20, 1);
    let start = b.addr_of_slot(slot);
    let zero = word(b, 0);
    let one = word(b, 1);
    let ten = word(b, 10);
    let end = word(b, 20);
    let ascii = word(b, 48);
    let neg = signed.then(|| b.icmp(ICmpPred::Slt, x, zero));
    let magnitude = if let Some(sign) = neg {
        // Modular negation handles i64::MIN.
        let minus = bin(b, Opcode::Sub, zero, x);
        b.select(sign, minus, x)
    } else { x };
    let pre = b.current_block();
    let region = b.func().blocks[pre.index()].region;
    let digits = b.create_block();
    let done = b.create_block();
    b.func_mut().blocks[digits.index()].region = region;
    b.func_mut().blocks[done.index()].region = region;
    b.jump(digits);
    b.switch_to_block(digits);
    let (count_phi, count) = b.phi(WORD, &[(pre, end)]);
    let (val_phi, value) = b.phi(WORD, &[(pre, magnitude)]);
    let pos = bin(b, Opcode::Sub, count, one);
    let next = bin(b, Opcode::UDiv, value, ten);
    let prod = bin(b, Opcode::Mul, next, ten);
    let rem = bin(b, Opcode::Sub, value, prod);
    let digit = bin(b, Opcode::Add, rem, ascii);
    let ch = b.cast(Opcode::Trunc, digit, TypeId::I8);
    let dst = b.ptr_offset(start, pos);
    b.store(dst, ch, 1);
    b.add_phi_incoming(count_phi, digits, pos);
    b.add_phi_incoming(val_phi, digits, next);
    let more = b.icmp(ICmpPred::Ne, next, zero);
    b.branch(more, digits, done);
    b.switch_to_block(done);
    let first = if let Some(sign) = neg {
        // A signed magnitude has at most 19 digits, leaving room for '-'.
        let before = bin(b, Opcode::Sub, pos, one);
        let ptr = b.ptr_offset(start, before);
        let minus = b.const_int(TypeId::I8, 45);
        b.store(ptr, minus, 1);
        b.select(sign, before, pos)
    } else { pos };
    let src = b.ptr_offset(start, first);
    let len = bin(b, Opcode::Sub, end, first);
    (src, len)
}

fn hex(b: &mut FunctionBuilder<'_>, dst: ValueId, x: ValueId, width: usize) {
    if width > 16 {
        let pad = word(b, width - 16);
        let zero = b.const_int(TypeId::I8, 48);
        b.memset(dst, zero, pad, 1, false);
    }
    let mask = word(b, 15);
    let ten = word(b, 10);
    let zero = word(b, 48);
    let alpha = word(b, 87);
    for j in 0..width.min(16) {
        let shift = word(b, j * 4);
        let bits = bin(b, Opcode::LShr, x, shift);
        let n = bin(b, Opcode::And, bits, mask);
        let numeric = b.icmp(ICmpPred::Ult, n, ten);
        let base = b.select(numeric, zero, alpha);
        let ascii = bin(b, Opcode::Add, n, base);
        let ch = b.cast(Opcode::Trunc, ascii, TypeId::I8);
        let p = offset(b, dst, width - 1 - j);
        b.store(p, ch, 1);
    }
}

fn emit(f: &mut Function, plan: Plan) {
    let id = plan.id;
    // Old load metadata may describe a heap capacity. Rebuild those loads
    // without range facts before changing the descriptor representation.
    for cap in plan.caps {
        let i = f.insts[cap.index()];
        let addr = ValueId::new(f.inst_raw_operands(&i)[0]);
        let fresh = insert_load_before(f, cap, addr, WORD, 8);
        replace_all_uses_with(f, i.result, fresh);
        unlink_inst_clean(f, cap);
    }
    let entry = f.inst_links[id.index()].block;
    let entry_region = f.blocks[entry.index()].region;
    let slow = split_block_before(f, entry, id);
    let join = if !plan.dynamic {
        neutralize_void_call_or_invoke(f, id);
        for drop in plan.frees {
            neutralize_void_call_or_invoke(f, drop);
        }
        slow
    } else if f.insts[id.index()].op == Opcode::Invoke {
        let normal = BlockId::new(f.inst_raw_operands(&f.insts[id.index()])[0]);
        let merge = f.create_block();
        f.blocks[merge.index()].region = entry_region;
        rename_phi_pred(f, normal, slow, merge);
        replace_terminator_target(f, slow, normal, merge);
        append_jump(f, merge, normal);
        merge
    } else {
        let after = f.inst_links[id.index()].next;
        let merge = split_block_before(f, slow, after);
        append_jump(f, slow, merge);
        merge
    };
    let mut b = FunctionBuilder::new(f);
    b.switch_to_block(entry);
    let buf = b.create_slot(LIMIT as u32, 8);
    let out = b.addr_of_slot(buf);
    let zero = word(&mut b, 0);
    let limit = word(&mut b, LIMIT);
    let mut total = zero;
    let mut fits = None;
    let mut parts = Vec::new();
    for piece in plan.pieces {
        let (src, len, width) = match piece {
            Piece::Literal(off, n) => (offset(&mut b, plan.template, off), word(&mut b, n), 0),
            Piece::Arg(p, Kind::Decimal(ty, signed), _) => {
                let x = number(&mut b, p, ty, signed);
                let (src, n) = decimal(&mut b, x, signed);
                (src, n, 0)
            }
            Piece::Arg(p, Kind::Hex(ty), w) => (number(&mut b, p, ty, false), word(&mut b, w), w),
            Piece::Arg(p, Kind::Text(off), _) => {
                let data = offset(&mut b, p, off);
                let size = offset(&mut b, p, off + 8);
                let src = b.load(data, PTR, 1);
                let n = b.load(size, WORD, 1);
                let ok = b.icmp(ICmpPred::Ule, n, limit);
                fits = Some(match fits {
                    None => ok,
                    Some(prev) => bin(&mut b, Opcode::And, prev, ok),
                });
                (src, n, 0)
            }
        };
        parts.push((total, src, len, width));
        total = bin(&mut b, Opcode::Add, total, len);
    }
    if let Some(ok) = fits {
        // On the true edge at most eight lengths are <=128 apiece and
        // the static part is <=128, so the modular sum cannot have wrapped.
        let small = b.icmp(ICmpPred::Ule, total, limit);
        let fast = bin(&mut b, Opcode::And, ok, small);
        let write = b.create_block();
        b.func_mut().blocks[write.index()].region = entry_region;
        b.branch(fast, write, slow);
        b.switch_to_block(write);
    }
    for (cursor, src, len, width) in parts {
        let dst = b.ptr_offset(out, cursor);
        if width == 0 {
            b.memcpy(dst, src, len, 1, false);
        } else {
            hex(&mut b, dst, src, width);
        }
    }
    let ptr = offset(&mut b, plan.out, 8);
    let len = offset(&mut b, plan.out, 16);
    b.store(plan.out, zero, 8);
    b.store(ptr, out, 8);
    b.store(len, total, 8);
    b.jump(join);
    b.finish();
}

#[cfg(test)]
mod tests {
    use super::*;
    use wz_ir::{
        DataSection, InterpConfig, InterpError, InterpStatus, InterpValue, Interpreter,
        ModuleBuilder, ParamAttrs, TargetSpec, verify_module,
    };

    const INNER: &str = "_RNvNvNtCs2W0zrHI5lMA_5alloc3fmt6format12format_inner";
    const DEC: &str = "_RNvXsi_NtNtNtCsfPyaJjaLHKj_4core3fmt3num3impjNtB9_7Display3fmt";
    const SIGN: &str = "_RNvXsd_NtNtNtCsfPyaJjaLHKj_4core3fmt3num3impxNtB9_7Display3fmt";
    const HEX: &str = "_RNvXsC_NtNtCsfPyaJjaLHKj_4core3fmt3numyNtB7_8LowerHex3fmt";
    const STR: &str = "_RNvXs1i_NtCsfPyaJjaLHKj_4core3fmtReNtB6_7Display3fmtCskDAlKknf23V_10systems100";
    const PATH: &[u8] = b"\x01/\xc0\x05/path\0";

    #[derive(Clone, Copy)]
    enum Use { Copy, Escape, Observe, Write, Mutate, Overlap, Cleanup, Reader, ExtraLoad, Alias }

    fn fixture(bytes: &[u8], name: &str, text: bool, invoke: bool, usage: Use) -> (Module, FuncId) {
        let mut mb = ModuleBuilder::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let template = mb.add_data("template", 1, DataSection::Rodata, bytes.to_vec());
        let inner = mb.declare_extern(
            INNER,
            Signature::new(vec![PTR; 3], vec![], CallingConv::Rust)
                .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN, ParamAttrs::PLAIN]),
        );
        let sig = Signature::new(vec![PTR; 2], vec![TypeId::I1], CallingConv::Rust);
        let fmt = mb.declare_extern(name, sig.clone());
        let string = mb.declare_extern(STR, sig);
        let free = mb.declare_extern(
            "__rust_dealloc", Signature::new(vec![PTR, WORD, WORD], vec![], CallingConv::Rust),
        );
        let glue = mb.declare_function("drop_bytes", vec![PTR], vec![], CallingConv::Rust);
        {
            let mut g = mb.build_function(glue);
            g.func_mut().meta.linkage = Linkage::Internal;
            let first = g.create_block();
            let done = g.create_block();
            let release = g.create_block();
            g.switch_to_block(first);
            let p = g.param(0);
            let cap = g.load(p, WORD, 8);
            let zero = word(&mut g, 0);
            let empty = g.icmp(ICmpPred::Eq, cap, zero);
            g.branch(empty, done, release);
            g.switch_to_block(done);
            g.ret(&[]);
            g.switch_to_block(release);
            let addr = offset(&mut g, p, 8);
            let data = g.load(addr, PTR, 8);
            let one = word(&mut g, 1);
            g.call(free, &[data, cap, one], TypeId::VOID, None, None);
            g.ret(&[]);
            g.finish();
        }
        let pers = mb.declare_extern(
            "rust_eh_personality", Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let reader = if matches!(usage, Use::Reader | Use::ExtraLoad | Use::Alias) {
            let sig = Signature::new(vec![PTR, PTR, WORD], vec![PTR], CallingConv::Rust);
            let observe = mb.declare_extern("observe_path", sig.clone());
            let id = mb.declare_function_sig(
                "__RNvMs0_NtCsaUB7MeEZP4D_10serde_json5valueNtB5_5Value7pointer", sig,
            );
            let mut g = mb.build_function(id);
            let start = g.create_block();
            g.switch_to_block(start);
            let args = [g.param(0), g.param(1), g.param(2)];
            let val = g.call(observe, &args, PTR, None, None).unwrap();
            g.ret(&[val]);
            g.finish();
            Some(id)
        } else {
            None
        };
        let entry = mb.declare_function(
            "test", vec![WORD, PTR, WORD, PTR], vec![WORD], CallingConv::Rust,
        );
        let mut b = mb.build_function(entry);
        let start = b.create_block();
        b.switch_to_block(start);
        let (x, src, n, dst) = (b.param(0), b.param(1), b.param(2), b.param(3));
        let result = b.create_slot(24, 8);
        let output = b.addr_of_slot(result);
        let args = b.create_slot(if text { 32 } else { 16 }, 8);
        let base = b.addr_of_slot(args);
        let arg = if text {
            let desc = b.create_slot(16, 8);
            let p = b.addr_of_slot(desc);
            let len = offset(&mut b, p, 8);
            b.store(p, src, 8);
            b.store(len, n, 8);
            let fp = b.addr_of_func(string);
            let fun = offset(&mut b, base, 8);
            b.store(base, p, 8);
            b.store(fun, fp, 8);
            offset(&mut b, base, 16)
        } else { base };
        let num = b.create_slot(8, 8);
        let p = b.addr_of_slot(num);
        b.store(p, x, 8);
        let fun = offset(&mut b, arg, 8);
        let fp = b.addr_of_func(fmt);
        let bits = b.cast(Opcode::PtrToInt, fp, WORD);
        b.store(arg, p, 8);
        b.store(fun, bits, 8);
        if matches!(usage, Use::Overlap) {
            let byte = b.const_int(TypeId::I8, 0);
            b.store(fun, byte, 1);
        }
        let tpl = b.addr_of_data(template);
        let argv = [output, tpl, base];
        if invoke {
            b.func_mut().meta.personality = Some(pers);
            let normal = b.create_block();
            let cleanup = b.create_block();
            b.invoke(inner, &argv, TypeId::VOID, normal, cleanup, None, None);
            b.switch_to_block(cleanup);
            let (_, exn) = b.landingpad(PTR, pers, true, vec![]);
            b.resume(exn);
            b.switch_to_block(normal);
        } else {
            b.call(inner, &argv, TypeId::VOID, None, None);
        }
        let data = offset(&mut b, output, 8);
        let size = offset(&mut b, output, 16);
        let ptr = b.load(data, PTR, 8);
        let len = b.load(size, WORD, 8);
        if let Some(reader) = reader {
            let normal = b.create_block();
            let cleanup = b.create_block();
            let release = b.create_block();
            let resume = b.create_block();
            b.func_mut().blocks[cleanup.index()].cold = true;
            let doc = if matches!(usage, Use::Alias) { ptr } else { src };
            b.invoke(reader, &[doc, ptr, len], PTR, normal, cleanup, None, None);

            b.switch_to_block(cleanup);
            let (_, exn) = b.landingpad(PTR, pers, true, vec![]);
            let cap = b.load(output, WORD, 8);
            let zero = word(&mut b, 0);
            let nonempty = b.icmp(ICmpPred::Ne, cap, zero);
            b.branch(nonempty, release, resume);

            b.switch_to_block(release);
            if matches!(usage, Use::ExtraLoad) {
                b.load(src, WORD, 1);
            }
            let descriptor = b.addr_of_slot(result);
            let addr = offset(&mut b, descriptor, 8);
            let reloaded = b.load(addr, PTR, 8);
            let one = word(&mut b, 1);
            b.call(free, &[reloaded, cap, one], TypeId::VOID, None, None);
            b.jump(resume);

            b.switch_to_block(resume);
            b.resume(exn);
            b.switch_to_block(normal);
        }
        let cap = b.load(output, WORD, 8);
        match usage {
            Use::Escape => { b.store(dst, ptr, 1); }
            Use::Write => { b.store(size, x, 8); }
            Use::Mutate => { b.store(ptr, x, 1); }
            Use::Reader | Use::ExtraLoad | Use::Alias => {}
            _ => { b.memcpy(dst, ptr, len, 1, false); }
        }
        if matches!(usage, Use::Cleanup) {
            let slot = b.create_slot(24, 8);
            let q = b.addr_of_slot(slot);
            let a = offset(&mut b, q, 8);
            let z = offset(&mut b, q, 16);
            b.store(q, cap, 8);
            b.store(a, ptr, 8);
            b.store(z, len, 8);
            b.call(glue, &[q], TypeId::VOID, None, None);
            b.ret(&[len]);
            b.finish();
            return (mb.finish(), entry);
        }
        let zero = word(&mut b, 0);
        let one = word(&mut b, 1);
        let empty = b.icmp(ICmpPred::Eq, cap, zero);
        let dealloc = b.create_block();
        let done = b.create_block();
        b.branch(empty, done, dealloc);
        b.switch_to_block(dealloc);
        b.call(free, &[ptr, cap, one], TypeId::VOID, None, None);
        b.jump(done);
        b.switch_to_block(done);
        b.ret(&[if matches!(usage, Use::Observe) { cap } else { len }]);
        b.finish();
        (mb.finish(), entry)
    }

    fn has_format_inner(m: &Module, fid: FuncId) -> bool {
        let f = m.defined_func(fid).unwrap();
        collect_live_insts(f).into_iter().any(|id| {
            let i = &f.insts[id.index()];
            matches!(i.op, Opcode::Call | Opcode::Invoke)
                && direct(f, i).is_some_and(|cid| m.func_name(cid) == Some(INNER))
        })
    }

    fn run_opt(m: &mut Module) -> bool {
        let s = HeapOptSummary::compute(m);
        let idx = m.functions.iter().position(|f| f.name == "test").unwrap();
        let mut f = m.functions[idx].clone();
        let changed = run(&mut f, m, Some(&s), None);
        m.functions[idx] = f;
        verify_module(m).unwrap();
        changed
    }

    fn eval_fmt(m: &Module, fid: FuncId, x: u64, src_bytes: &[u8]) -> Result<Vec<u8>, InterpError> {
        let mut interp = Interpreter::new(m, InterpConfig::default());
        let src_ptr = interp.memory_mut().alloc_external(src_bytes, 1, false);
        let dst_ptr = interp.memory_mut().alloc_external(&[0u8; 256], 1, true);
        let res = interp.run(
            fid,
            &[
                InterpValue::i64(x as i64),
                InterpValue::Ptr(src_ptr),
                InterpValue::i64(src_bytes.len() as i64),
                InterpValue::Ptr(dst_ptr),
            ],
        )?;
        let InterpStatus::Returned(vals) = res.status else {
            panic!("expected Returned, got {:?}", res.status);
        };
        let InterpValue::Int { bits: len, .. } = vals[0] else {
            panic!("expected i64 length, got {:?}", vals[0]);
        };
        Ok(interp
            .memory()
            .read_alloc_bytes(dst_ptr.alloc.unwrap())
            .unwrap()[..len as usize]
            .to_vec())
    }

    #[test]
    fn specializes_decimal_signed_hex_and_cleanup_and_rejects_unsound_uses() {
        // Unsigned `/{}/path` (Call and Invoke)
        for invoke in [false, true] {
            let (mut m, fid) = fixture(PATH, DEC, false, invoke, Use::Copy);
            assert!(run_opt(&mut m), "must specialize /{{}}/path (invoke={invoke})");
            assert!(!has_format_inner(&m, fid));
            for x in [0u64, 1, 9, 10, 42, u64::MAX] {
                let got = eval_fmt(&m, fid, x, &[]).unwrap();
                assert_eq!(got, format!("/{x}/path").into_bytes());
            }
        }
        // Signed `/{}/path` including i64::MIN
        let (mut m, fid) = fixture(PATH, SIGN, false, false, Use::Copy);
        assert!(run_opt(&mut m));
        assert!(!has_format_inner(&m, fid));
        for x in [0i64, 1, -1, -42, i64::MAX, i64::MIN] {
            let got = eval_fmt(&m, fid, x as u64, &[]).unwrap();
            assert_eq!(got, format!("/{x}/path").into_bytes());
        }
        // Zero-padded lowercase hex `{:016x}` and `{:032x}`
        let hex16 = b"\xc3\x20\x00\x00\x69\x10\x00\x00";
        let (mut m, fid) = fixture(hex16, HEX, false, false, Use::Copy);
        assert!(run_opt(&mut m));
        assert!(!has_format_inner(&m, fid));
        for x in [0u64, 0xdead_beef, u64::MAX] {
            let got = eval_fmt(&m, fid, x, &[]).unwrap();
            assert_eq!(got, format!("{x:016x}").into_bytes());
        }
        let hex32 = b"\xc3\x20\x00\x00\x69\x20\x00\x00";
        let (mut m, fid) = fixture(hex32, HEX, false, false, Use::Copy);
        assert!(run_opt(&mut m));
        assert_eq!(eval_fmt(&m, fid, 0x1234, &[]).unwrap(), format!("{:032x}", 0x1234u64).into_bytes());
        // Cleanup drop-glue reconstruction path
        let (mut m, fid) = fixture(PATH, DEC, false, true, Use::Cleanup);
        assert!(run_opt(&mut m));
        assert!(!has_format_inner(&m, fid));
        assert_eq!(eval_fmt(&m, fid, 7, &[]).unwrap(), b"/7/path");
        // Dynamic `&str` template `../{}?ref={}` fits stack fast path when <= 128 B
        let dyn_tpl = b"\x03../\xc0\x05?ref=\xc0\x00";
        let (mut m, fid) = fixture(dyn_tpl, DEC, true, true, Use::Copy);
        assert!(run_opt(&mut m));
        assert!(has_format_inner(&m, fid), "dynamic template must retain fallback");
        assert_eq!(eval_fmt(&m, fid, 99, b"foo/bar").unwrap(), b"../foo/bar?ref=99");
        // Cross-crate LTO disambiguated `__wzm<M>_f<F>` suffix on `<&str as Display>::fmt`
        let (mut m, fid) = fixture(dyn_tpl, DEC, true, true, Use::Copy);
        for ext in &mut m.extern_funcs {
            if ext.name == STR {
                ext.name.push_str("__wzm12_f362");
            }
        }
        assert!(run_opt(&mut m), "must specialize with LTO __wzm suffix on Display::fmt");
        assert_eq!(eval_fmt(&m, fid, 77, b"baz").unwrap(), b"../baz?ref=77");
        // Unsound uses must be rejected
        for bad in [Use::Escape, Use::Observe, Use::Write, Use::Mutate, Use::Overlap] {
            let (mut m, fid) = fixture(PATH, DEC, false, false, bad);
            assert!(!run_opt(&mut m));
            assert!(has_format_inner(&m, fid));
        }
    }

    #[test]
    fn specializes_invoke_with_guarded_unwind_reload_and_detached_reader() {
        use wz_ir::{ExternAction, ShadowMemory};

        // Mirror the parallel pipeline, where only the summary retains defined callees.
        fn optimize(m: &mut Module, fid: FuncId) -> bool {
            let summary = HeapOptSummary::compute(m);
            let mut functions = std::mem::take(&mut m.functions);
            let f = functions.iter_mut().find(|f| f.id == fid).unwrap();
            let changed = run(f, m, Some(&summary), None);
            m.functions = functions;
            verify_module(m).unwrap();
            changed
        }

        // Model the original external formatter using Rust's Display implementation.
        fn format_path(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
            let [InterpValue::Ptr(out), _, InterpValue::Ptr(argv)] = args else { panic!() };
            let refs = mem.read_alloc_provenance(argv.alloc.unwrap()).unwrap();
            let &(0, num) = refs.first().unwrap() else { panic!() };
            let x = u64::from_le_bytes(mem.read_alloc_bytes(num).unwrap().try_into().unwrap());
            let text = format!("/{x}/path");
            let data = mem.alloc_external(text.as_bytes(), 1, true);
            let n = (text.len() as u64).to_le_bytes();
            let mut desc = [0u8; 24];
            desc[..8].copy_from_slice(&n);
            desc[16..].copy_from_slice(&n);
            let tmp = mem.alloc_external_with_relocs(&desc, 8, false, &[(8, data)])?;
            mem.copy_alloc_with_provenance(out.alloc.unwrap(), tmp.alloc.unwrap(), 24)?;
            Ok(ExternAction::Return(vec![]))
        }

        fn observe(mem: &mut ShadowMemory, args: &[InterpValue]) -> Result<ExternAction, InterpError> {
            let [InterpValue::Ptr(doc), InterpValue::Ptr(p), len] = args else { panic!() };
            let expected = mem.read_alloc_bytes(doc.alloc.unwrap()).unwrap();
            let bytes = mem.read_alloc_bytes(p.alloc.unwrap()).unwrap();
            let n = len.as_u64().unwrap() as usize;
            assert_eq!(&bytes[p.offset as usize..][..n], &expected[1..]);
            if expected[0] != 0 {
                Ok(ExternAction::Unwind { exn_ptr: *doc, selector: 0 })
            } else {
                Ok(ExternAction::Return(vec![InterpValue::Ptr(*doc)]))
            }
        }

        let (mut m, fid) = fixture(PATH, DEC, false, true, Use::Reader);
        verify_module(&m).unwrap();
        let original = m.clone();
        assert!(has_format_inner(&original, fid));
        assert!(optimize(&mut m, fid));
        assert!(!has_format_inner(&m, fid));
        let f = m.defined_func(fid).unwrap();
        assert!(!collect_live_insts(f).into_iter().any(|id| {
            direct(f, &f.insts[id.index()]).and_then(|cid| m.func_name(cid)) == Some("__rust_dealloc")
        }));

        for x in [0u64, 9, 10, 99, 100, u64::MAX] {
            for unwind in [false, true] {
                let mut expected = vec![u8::from(unwind)];
                expected.extend_from_slice(format!("/{x}/path").as_bytes());
                for module in [&original, &m] {
                    let mut vm = Interpreter::new(module, InterpConfig::default());
                    vm.register_extern("observe_path", observe);
                    vm.register_extern(INNER, format_path);
                    vm.register_extern("__rust_dealloc", |mem, args| {
                        let InterpValue::Ptr(p) = args[0] else { panic!() };
                        mem.mark_alloc_dead(p.alloc.unwrap());
                        Ok(ExternAction::Return(vec![]))
                    });
                    let doc = vm.memory_mut().alloc_external(&expected, 8, false);
                    let args = [
                        InterpValue::i64(x as i64), InterpValue::Ptr(doc),
                        InterpValue::i64(0), InterpValue::Ptr(doc),
                    ];
                    let status = vm.run(fid, &args).unwrap().status;
                    if unwind {
                        assert_eq!(status, InterpStatus::Unwound { exn_ptr: doc, selector: 0 });
                    } else {
                        let len = InterpValue::i64((expected.len() - 1) as i64);
                        assert_eq!(status, InterpStatus::Returned(vec![len]));
                    }
                }
            }
        }
        for usage in [Use::ExtraLoad, Use::Alias] {
            let (mut bad, fid) = fixture(PATH, DEC, false, true, usage);
            assert!(!optimize(&mut bad, fid));
            assert!(has_format_inner(&bad, fid));
        }
    }

    #[test]
    fn format_opt_fires_after_heap_opt_cold_slot_promote_and_sroa() {
        use crate::passes::{
            CfgSimplifyPass, DseAdcePass, HeapOptPass, InstCombinePass, SccpPass, SroaMem2RegPass,
        };
        use crate::pipeline::OptPipeline;

        let target = TargetSpec::parse("aarch64-apple-darwin").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let template = mb.add_data("template", 1, DataSection::Rodata, PATH.to_vec());
        let inner = mb.declare_extern(
            INNER,
            Signature::new(vec![PTR; 3], vec![], CallingConv::Rust)
                .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN, ParamAttrs::PLAIN]),
        );
        let dec = mb.declare_extern(
            DEC,
            Signature::new(vec![PTR; 2], vec![TypeId::I1], CallingConv::Rust),
        );
        let free = mb.declare_extern(
            "__rust_dealloc",
            Signature::new(vec![PTR, WORD, WORD], vec![], CallingConv::Rust),
        );
        let reader = mb.declare_extern(
            "_RNvMs0_NtCsaUB7MeEZP4D_10serde_json5valueNtB5_5Value7pointer",
            Signature::new(vec![PTR, PTR, WORD], vec![PTR], CallingConv::Rust),
        );
        let pers = mb.declare_extern(
            "rust_eh_personality",
            Signature::new(vec![], vec![TypeId::I32], CallingConv::C),
        );
        let glue = mb.declare_function(
            "_RINvNtCsfPyaJjaLHKj_4core3ptr9drop_glueINtNtCs2W0zrHI5lMA_5alloc3vec3VechEECskDAlKknf23V_10systems100",
            vec![PTR],
            vec![],
            CallingConv::Rust,
        );
        {
            let mut g = mb.build_function(glue);
            g.func_mut().meta.linkage = Linkage::Internal;
            let first = g.create_block();
            let done = g.create_block();
            let release = g.create_block();
            g.switch_to_block(first);
            let p = g.param(0);
            let cap = g.load(p, WORD, 8);
            let zero = word(&mut g, 0);
            let empty = g.icmp(ICmpPred::Eq, cap, zero);
            g.branch(empty, done, release);
            g.switch_to_block(done);
            g.ret(&[]);
            g.switch_to_block(release);
            let addr = offset(&mut g, p, 8);
            let data = g.load(addr, PTR, 8);
            let one = word(&mut g, 1);
            g.call(free, &[data, cap, one], TypeId::VOID, None, None);
            g.ret(&[]);
            g.finish();
        }
        let caller = mb.declare_function(
            "json_pointer_like",
            vec![PTR, WORD],
            vec![PTR],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(caller);
            b.func_mut().meta.personality = Some(pers);
            let bb0 = b.create_block();
            let bb_ok = b.create_block();
            let bb_after_ptr = b.create_block();
            let bb_free = b.create_block();
            let bb_done = b.create_block();
            let bb_unwind = b.create_block();
            let bb_unwind_ptr = b.create_block();
            b.func_mut().blocks[bb_unwind.index()].cold = true;
            b.func_mut().blocks[bb_unwind_ptr.index()].cold = true;
            b.switch_to_block(bb0);
            let (doc, idx) = (b.param(0), b.param(1));
            let sret = b.create_slot(24, 8);
            let owned = b.create_slot(24, 8);
            let args = b.create_slot(16, 8);
            let num = b.create_slot(8, 8);
            let num_p = b.addr_of_slot(num);
            b.store(num_p, idx, 8);
            let args_p = b.addr_of_slot(args);
            let fp = b.addr_of_func(dec);
            b.store(args_p, num_p, 8);
            let args_fn = offset(&mut b, args_p, 8);
            b.store(args_fn, fp, 8);
            let sret_p = b.addr_of_slot(sret);
            let tpl = b.addr_of_data(template);
            b.invoke(inner, &[sret_p, tpl, args_p], TypeId::VOID, bb_ok, bb_unwind, None, None);

            b.switch_to_block(bb_ok);
            let owned_p = b.addr_of_slot(owned);
            let c24 = word(&mut b, 24);
            b.memcpy(owned_p, sret_p, c24, 8, false);
            let ptr_f = offset(&mut b, owned_p, 8);
            let len_f = offset(&mut b, owned_p, 16);
            let data = b.load(ptr_f, PTR, 8);
            let len = b.load(len_f, WORD, 8);
            let (_, val) = b.invoke(
                reader,
                &[doc, data, len],
                PTR,
                bb_after_ptr,
                bb_unwind_ptr,
                None,
                None,
            );
            let val = val.unwrap();

            b.switch_to_block(bb_after_ptr);
            let cap = b.load(owned_p, WORD, 8);
            let data2 = b.load(ptr_f, PTR, 8);
            let zero = word(&mut b, 0);
            let is_empty = b.icmp(ICmpPred::Eq, cap, zero);
            b.branch(is_empty, bb_done, bb_free);

            b.switch_to_block(bb_free);
            let one = word(&mut b, 1);
            b.call(free, &[data2, cap, one], TypeId::VOID, None, None);
            b.jump(bb_done);

            b.switch_to_block(bb_done);
            b.ret(&[val]);

            b.switch_to_block(bb_unwind);
            let (_, exn0) = b.landingpad(PTR, pers, true, vec![]);
            b.resume(exn0);

            b.switch_to_block(bb_unwind_ptr);
            let (_, exn1) = b.landingpad(PTR, pers, true, vec![]);
            b.call(glue, &[owned_p], TypeId::VOID, None, None);
            b.resume(exn1);
            b.finish();
        }
        let mut m = mb.finish();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(HeapOptPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(FormatOptPass);
        pipe.add_function_pass(SroaMem2RegPass);
        pipe.add_function_pass(InstCombinePass);
        pipe.add_function_pass(SccpPass);
        pipe.add_function_pass(CfgSimplifyPass);
        pipe.add_function_pass(DseAdcePass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        assert!(
            !has_format_inner(&m, caller),
            "FormatOptPass must eliminate format_inner after HeapOptPass cold-slot promotion + SROA"
        );
    }

    #[test]
    fn eliminates_format_inner_with_win64_seh_cleanup_pad_drop_glue() {
        use crate::pipeline::{OptPipeline, OptPipelineConfig};
        use wz_target::OptLevel;

        let target = TargetSpec::parse("x86_64-pc-windows-msvc").unwrap();
        let mut mb = ModuleBuilder::new(target);
        let template = mb.add_data("tpl_seh", 1, DataSection::Rodata, b"\x07/users/\xc0\x05/role\x00".to_vec());
        let inner = mb.declare_extern(INNER, Signature::new(vec![PTR; 3], vec![], CallingConv::Rust));
        let dec = mb.declare_extern(DEC, Signature::new(vec![PTR; 2], vec![TypeId::I1], CallingConv::Rust));
        let free = mb.declare_extern("___rust_dealloc", Signature::new(vec![PTR, WORD, WORD], vec![], CallingConv::C));
        let pers = mb.declare_extern("__CxxFrameHandler3", Signature::new(vec![], vec![], CallingConv::C));
        let glue = mb.declare_extern(
            "_RINvNtCs3Mbqmm7sLvX_4core3ptr9drop_glueINtNtCsbcuKvCLKbtn_5alloc3vec3VechEECsfslrzzTsmuI_10systems100.__wzs_ti_c_dc38a7757291bbe7",
            Signature::new(vec![PTR], vec![], CallingConv::Rust),
        );
        let reader = mb.declare_function(
            "_RNvMs0_NtCsiiGVEXL01Uk_10serde_json5valueNtB5_5Value7pointer",
            vec![PTR, PTR, WORD],
            vec![PTR],
            CallingConv::Rust,
        );
        {
            let mut b = mb.build_function(reader);
            let bb = b.create_block();
            b.switch_to_block(bb);
            let p = b.param(0);
            b.ret(&[p]);
            b.finish();
        }
        let caller = mb.declare_function("caller_seh", vec![PTR, WORD], vec![PTR], CallingConv::Rust);
        {
            let mut b = mb.build_function(caller);
            b.func_mut().meta.personality = Some(pers);
            let [entry, bb_ok, bb_after_ptr, bb_free, bb_empty, bb_done, bb_unwind, bb_unwind_ptr] =
                std::array::from_fn(|_| b.create_block());
            b.switch_to_block(entry);
            let (doc, idx) = (b.param(0), b.param(1));
            let idx_slot = b.create_slot(8, 8);
            let args_slot = b.create_slot(16, 8);
            let sret = b.create_slot(24, 8);
            let idx_p = b.addr_of_slot(idx_slot);
            b.store(idx_p, idx, 8);
            let args_p = b.addr_of_slot(args_slot);
            let fn_p = b.addr_of_func(dec);
            let args1 = offset(&mut b, args_p, 8);
            b.store(args_p, idx_p, 8);
            b.store(args1, fn_p, 8);
            let sret_p = b.addr_of_slot(sret);
            let tpl = b.addr_of_data(template);
            b.invoke(inner, &[sret_p, tpl, args_p], TypeId::VOID, bb_ok, bb_unwind, None, None);

            b.switch_to_block(bb_ok);
            let ptr_f = offset(&mut b, sret_p, 8);
            let len_f = offset(&mut b, sret_p, 16);
            let data = b.load(ptr_f, PTR, 8);
            let len = b.load(len_f, WORD, 8);
            let (_, val) = b.invoke(
                reader,
                &[doc, data, len],
                PTR,
                bb_after_ptr,
                bb_unwind_ptr,
                None,
                None,
            );
            let val = val.unwrap();

            b.switch_to_block(bb_after_ptr);
            let cap = b.load(sret_p, WORD, 8);
            let zero = word(&mut b, 0);
            let is_empty = b.icmp(ICmpPred::Eq, cap, zero);
            b.branch(is_empty, bb_empty, bb_free);

            b.switch_to_block(bb_empty);
            b.jump(bb_done);

            b.switch_to_block(bb_free);
            let data2 = b.load(ptr_f, PTR, 8);
            let one = word(&mut b, 1);
            b.call(free, &[data2, cap, one], TypeId::VOID, None, None);
            b.jump(bb_done);

            b.switch_to_block(bb_done);
            b.ret(&[val]);

            b.switch_to_block(bb_unwind);
            let (_, cp0) = b.cleanup_pad(None, &[]);
            b.cleanup_ret(cp0, None);

            b.switch_to_block(bb_unwind_ptr);
            let (_, cp1) = b.cleanup_pad(None, &[]);
            b.call(glue, &[sret_p], TypeId::VOID, None, Some(cp1));
            b.cleanup_ret(cp1, Some(bb_unwind));
            b.finish();
        }
        let mut m = mb.finish();
        verify_module(&m).unwrap();
        let cfg = OptPipelineConfig::for_level(OptLevel::Aggressive, target);
        let mut pipe = OptPipeline::empty(cfg);
        pipe.add_function_pass(FormatOptPass);
        pipe.run_module(&mut m, None).unwrap();
        verify_module(&m).unwrap();
        assert!(
            !has_format_inner(&m, caller),
            "FormatOptPass must eliminate format_inner when unwind drop_glue is inside Win64 SEH CleanupPad"
        );
    }
}
