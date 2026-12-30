use super::*;
use std::cell::Cell;
use wz_ir::verify_module;
use wz_target::TargetSpec;

thread_local! {
    static OOM: Cell<usize> = const { Cell::new(usize::MAX) };
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

fn runtime_alloc(mem: &mut ShadowMemory, a: &[V]) -> Host {
    if LOG.with_borrow(|l| l.heap.len()) == OOM.get() {
        OOM.set(usize::MAX);
        return Ok(ExternAction::Return(vec![V::Ptr(Pointer::NULL)]));
    }
    alloc(mem, a)
}

fn runtime_random(_: &mut ShadowMemory, _: &[V]) -> Host {
    CALLS.set(CALLS.get() + 1);
    Ok(ExternAction::Return(vec![V::i64(123), V::i64(456)]))
}

struct Fixture {
    m: Module,
    ctor: FuncId,
    caller: FuncId,
    site: InstId,
    root: Id,
    arg: Id,
}

impl Fixture {
    fn new(target: &str, random: bool, hash: bool) -> Self {
        let mut m = Module::new(TargetSpec::parse(target).unwrap());
        let alloc = m.declare_extern_func("___rust_alloc",
            Signature::new(vec![T::I64, T::I64], vec![T::PTR], CallingConv::C));
        m.declare_extern_func("___rust_dealloc",
            Signature::new(vec![T::PTR, T::I64, T::I64], vec![], CallingConv::C));
        let rand = m.declare_extern_func("RandomState::new",
            Signature::new(vec![], vec![T::I64, T::I64], CallingConv::Rust));
        let text = ro(&mut m, b"hello".to_vec(), 1, vec![]);
        let table = ro(&mut m, vec![0; 16], 8,
            vec![DataReloc::abs_ptr(0, GlobalRef::Data(text), 1)]);
        let sig = Signature::new(vec![T::PTR, T::PTR], vec![], CallingConv::Rust)
            .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN]);
        let ctor = m.define_function("construct", sig, None);
        let mut b = start(m.defined_func_mut(ctor).unwrap());
        let n = ci(&mut b, 32);
        let al = ci(&mut b, 8);
        let [x, y, z] = std::array::from_fn(|_| b.call(alloc, &[n, al], T::PTR, None, None).unwrap());
        b.store(b.param(0), x, 8);
        b.store(x, y, 8);
        b.store(y, z, 8);
        let inside = at(&mut b, x, 8);
        b.store(z, inside, 8);
        let data = b.addr_of_data(text);
        b.store(inside, data, 8);
        let code = b.addr_of_func(ctor);
        let dst = at(&mut b, y, 8);
        b.store(dst, code, 8);
        let addr = b.load(b.param(1), T::PTR, 8);
        let byte = b.load(addr, T::I8, 1);
        let out = b.param(0);
        let tail = at(&mut b, out, 12);
        b.store(tail, byte, 1);
        if random {
            let pair = b.call(rand, &[], T::pair(T::I64, T::I64).unwrap(), None, None).unwrap();
            let mut lo = b.extract_result(pair, 0);
            let hi = b.extract_result(pair, 1);
            if hash { lo = b.binop(Opcode::Xor, InstFlags::NONE, lo, n); }
            let l = at(&mut b, z, 16);
            let h = at(&mut b, z, 24);
            b.store(l, lo, 8);
            b.store(h, hi, 8);
        }
        b.ret(&[]);
        b.finish();
        let caller = m.define_function("caller",
            Signature::new(vec![], vec![T::I64], CallingConv::Rust), None);
        let mut b = start(m.defined_func_mut(caller).unwrap());
        let slot = b.create_slot(16, 8);
        let root = b.addr_of_slot(slot);
        let high = at(&mut b, root, 8);
        let fill = ci(&mut b, u64::MAX);
        b.store(high, fill, 8);
        let input = b.create_slot(16, 8);
        let arg = b.addr_of_slot(input);
        let src = b.addr_of_data(table);
        let len = ci(&mut b, 16);
        b.memcpy(arg, src, len, 8, false);
        let site = InstId::from_usize(b.func().insts.len());
        b.call(ctor, &[root, arg], T::VOID, None, None);
        let result = b.load(high, T::I64, 8);
        b.ret(&[result]);
        b.finish();
        verify_module(&m).unwrap();
        Self { m, ctor, caller, site, root, arg }
    }

    fn plan(&self) -> Option<GraphPlan> {
        let f = self.m.defined_func(self.caller)?;
        let args = extract_graph_args_bundle(&self.m, f, &[self.arg.raw()])?;
        eval_graph_plan(&self.m, self.ctor, (16, 8), &args)
    }

    fn fold(&mut self) {
        let plan = self.plan().unwrap();
        assert_eq!(plan.nodes.len(), 3);
        assert_eq!(plan.heap.len(), 4);
        assert_eq!(plan.spans, [(0, 8), (12, 1)]);
        emit_graph_folded_call(&mut self.m, self.caller, self.site, self.root, &plan).unwrap();
        verify_module(&self.m).unwrap();
    }

    fn execute(&self, fail: usize) -> Vec<Vec<u8>> {
        OOM.set(fail);
        CALLS.set(0);
        LOG.set(Ledger::default());
        let mut vm = Interpreter::new(&self.m, InterpConfig::default());
        vm.register_extern("___rust_alloc", runtime_alloc);
        vm.register_extern("___rust_dealloc", dealloc);
        vm.register_extern("RandomState::new", runtime_random);
        let out = vm.run(self.caller, &[]).unwrap();
        assert_eq!(out.status, InterpStatus::Returned(vec![V::int(0xffff_ff65_ffff_ffff, 64)]));
        let log = LOG.take();
        if fail == 2 {
            assert_eq!(log.heap.len(), 5);
            assert_eq!(log.freed, [log.heap[1].id, log.heap[0].id]);
        }
        let live: Vec<_> = log.heap.iter().filter(|h| h.live).collect();
        assert_eq!(live.len(), 3);
        let mem = vm.memory();
        // Canonicalize only relocated addresses. Raw virtual bases differ
        // because the folded module contains extra globals and stack slots.
        live.iter().map(|h| {
            assert_eq!((h.size, h.align), (32, 8));
            let mut bytes = mem.read_alloc_bytes(h.id).unwrap().to_vec();
            for (p, id) in mem.read_alloc_provenance(h.id).unwrap() {
                let offset = word(&bytes, p).unwrap() - mem.alloc_base_addr(id).unwrap();
                let tag = match mem.alloc_origin(id).unwrap() {
                    AllocOrigin::External => live.iter().position(|x| x.id == id).unwrap() as u64 + 1,
                    AllocOrigin::GlobalData(d) => 100 + u64::from(d.raw()),
                    AllocOrigin::FunctionCode(f) => 200 + u64::from(f.raw()),
                    _ => panic!("unexpected stack pointer"),
                };
                bytes[p..p + 8].copy_from_slice(&((tag << 32) | offset).to_le_bytes());
            }
            bytes
        }).collect()
    }
}

#[test]
fn cycle_and_static_edges() {
    for target in ["aarch64-apple-darwin", "x86_64-unknown-linux-gnu"] {
        let mut f = Fixture::new(target, false, false);
        let original = f.execute(usize::MAX);
        f.fold();
        assert_eq!(f.execute(usize::MAX), original);
    }
}

#[test]
fn reverse_cleanup_before_fallback() {
    let mut f = Fixture::new("aarch64-apple-darwin", true, false);
    let original = f.execute(usize::MAX);
    f.fold();
    assert_eq!(f.execute(2), original);
    assert_eq!(CALLS.get(), 1);
}

#[test]
fn runtime_keys_and_hash_rejection() {
    let mut f = Fixture::new("x86_64-unknown-linux-gnu", true, false);
    let original = f.execute(usize::MAX);
    let plan = f.plan().unwrap();
    assert_eq!((plan.tokens.len(), plan.patches.len()), (1, 2));
    f.fold();
    assert_eq!(f.execute(usize::MAX), original);
    assert_eq!(CALLS.get(), 1);
    assert!(Fixture::new("aarch64-apple-darwin", true, true).plan().is_none());
}

#[test]
fn undef_padding_and_scalar_lifetime_slot_fold() {
    let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
    let alloc_fn = m.declare_extern_func("___rust_alloc",
        Signature::new(vec![T::I64, T::I64], vec![T::PTR], CallingConv::C));
    m.declare_extern_func("___rust_dealloc",
        Signature::new(vec![T::PTR, T::I64, T::I64], vec![], CallingConv::C));
    let text = ro(&mut m, b"abc".to_vec(), 1, vec![]);
    let sig = Signature::new(vec![T::PTR, T::PTR], vec![], CallingConv::Rust)
        .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN]);
    let ctor = m.define_function("ctor_undef", sig, None);
    let mut b = start(m.defined_func_mut(ctor).unwrap());
    let n = ci(&mut b, 16);
    let al = ci(&mut b, 8);
    let buf = b.call(alloc_fn, &[n, al], T::PTR, None, None).unwrap();
    let in_p = b.param(1);
    let src_ptr = b.load(in_p, T::PTR, 8);
    let p8 = at(&mut b, in_p, 8);
    let src_len = b.load(p8, T::I64, 8);
    let ch = b.load(src_ptr, T::I8, 1);
    let pad = b.const_undef(T::I64);
    b.store(buf, pad, 8);
    b.store(buf, ch, 1);
    let b8 = at(&mut b, buf, 8);
    b.store(b8, src_len, 8);
    b.store(b.param(0), buf, 8);
    b.ret(&[]);
    b.finish();
    let caller = m.define_function("caller_scalar",
        Signature::new(vec![], vec![T::I64], CallingConv::Rust), None);
    let mut b = start(m.defined_func_mut(caller).unwrap());
    let sret_slot = b.create_slot(8, 8);
    let root = b.addr_of_slot(sret_slot);
    let inp_slot = b.create_slot(16, 8);
    b.lifetime_start(inp_slot);
    let inp = b.addr_of_slot(inp_slot);
    let s_addr = b.addr_of_data(text);
    b.store(inp, s_addr, 8);
    let inp8 = at(&mut b, inp, 8);
    let three = ci(&mut b, 3);
    b.store(inp8, three, 8);
    let site = InstId::from_usize(b.func().insts.len());
    b.call(ctor, &[root, inp], T::VOID, None, None);
    b.lifetime_end(inp_slot);
    let p = b.load(root, T::PTR, 8);
    let q = at(&mut b, p, 8);
    let out_len = b.load(q, T::I64, 8);
    b.ret(&[out_len]);
    b.finish();
    verify_module(&m).unwrap();
    let args = extract_graph_args_bundle(&m, m.defined_func(caller).unwrap(), &[inp.raw()]).unwrap();
    let plan = eval_graph_plan(&m, ctor, (8, 8), &args).unwrap();
    emit_graph_folded_call(&mut m, caller, site, root, &plan).unwrap();
    verify_module(&m).unwrap();
    LOG.set(Ledger::default());
    let mut vm = Interpreter::new(&m, InterpConfig::default());
    vm.register_extern("___rust_alloc", alloc);
    vm.register_extern("___rust_dealloc", dealloc);
    let out = vm.run(caller, &[]).unwrap();
    assert_eq!(out.status, InterpStatus::Returned(vec![V::i64(3)]));
}

#[test]
fn wide_vec_copy_and_inlined_tls_random_state_keys() {
    for hash_key in [false, true] {
        let mut m = Module::new(TargetSpec::parse("aarch64-apple-darwin").unwrap());
        let alloc_fn = m.declare_extern_func("___rust_alloc",
            Signature::new(vec![T::I64, T::I64], vec![T::PTR], CallingConv::C));
        m.declare_extern_func("___rust_dealloc",
            Signature::new(vec![T::PTR, T::I64, T::I64], vec![], CallingConv::C));
        let hmk = m.declare_extern_func("_RNvNtNtCsiQAwIXzT94P_3std3sys6random19hashmap_random_keys",
            Signature::new(vec![], vec![T::I64, T::I64], CallingConv::Rust));
        let slow = m.declare_extern_func("_RINv16get_or_init_slow_11RandomState3new4KEYS",
            Signature::new(vec![T::PTR, T::PTR], vec![T::PTR], CallingConv::Rust));
        let keys_did = m.add_data_object(
            "_RNv11RandomState3new4KEYS0s_023___RUST_STD_INTERNAL_VAL", 8, DataSection::Tls, vec![0; 24]);
        m.data_objects[keys_did.index()].writable = true;
        let sig = Signature::new(vec![T::PTR, T::PTR], vec![], CallingConv::Rust)
            .with_param_attrs(vec![ParamAttrs::SRET, ParamAttrs::PLAIN]);
        let ctor = m.define_function("ctor_vec_tls", sig, None);
        let mut b = start(m.defined_func_mut(ctor).unwrap());
        let n = ci(&mut b, 16);
        let al = ci(&mut b, 8);
        let a = b.call(alloc_fn, &[n, al], T::PTR, None, None).unwrap();
        let c = b.call(alloc_fn, &[n, al], T::PTR, None, None).unwrap();
        let tmp = b.create_slot(16, 16);
        let tp = b.addr_of_slot(tmp);
        b.store(tp, a, 8);
        let tp8 = at(&mut b, tp, 8);
        b.store(tp8, c, 8);
        let vec_pair = b.load(tp, T::V128_I8, 16);
        b.store(b.param(0), vec_pair, 16);
        let keys_p = b.addr_of_data(keys_did);
        let st_p = at(&mut b, keys_p, 16);
        let st = b.load(st_p, T::I8, 1);
        let zero8 = b.const_int(T::I8, 0);
        let is_zero = b.icmp(ICmpPred::Eq, st, zero8);
        let cur_bb = b.current_block();
        let [slow_bb, merge_bb] = std::array::from_fn(|_| b.create_block());
        b.branch(is_zero, slow_bb, merge_bb);
        b.switch_to_block(slow_bb);
        let null_p = b.const_zero(T::PTR);
        let init_p = b.call(slow, &[keys_p, null_p], T::PTR, None, None).unwrap();
        b.jump(merge_bb);
        b.switch_to_block(merge_bb);
        let (_, kp) = b.phi(T::PTR, &[(cur_bb, keys_p), (slow_bb, init_p)]);
        let kv = b.load(kp, T::V128_I8, 16);
        b.store(a, kv, 16);
        let k0 = b.load(kp, T::I64, 8);
        let one = ci(&mut b, 1);
        let k0_next = b.add(k0, one);
        b.store(kp, k0_next, 8);
        if hash_key {
            let mixed = b.binop(Opcode::Xor, InstFlags::NONE, k0, one);
            b.store(c, mixed, 8);
        } else {
            let ch = b.load(b.param(1), T::I8, 1);
            b.store(c, ch, 1);
        }
        let _ = hmk;
        b.ret(&[]);
        b.finish();
        verify_module(&m).unwrap();
        let args = GraphArgsBundle {
            args: vec![GraphArgSpec::Ptr(0, 0)],
            inputs: vec![Input { bytes: b"pat".to_vec(), align: 1, links: vec![], is_rodata: true }],
        };
        let res = eval_graph_plan_result(&m, ctor, (16, 8), &args);
        if hash_key {
            assert!(res.is_err(), "hash use of TLS RandomState key must be rejected");
        } else {
            let plan = res.expect("V128 copy + inlined TLS RandomState must fold cleanly");
            assert_eq!((plan.nodes.len(), plan.heap.len(), plan.tokens.len(), plan.patches.len()), (2, 2, 1, 2));
        }
    }
}
