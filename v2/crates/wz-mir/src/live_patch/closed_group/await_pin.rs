//! Recognize the pin introduced by rustc's lowering of an ordinary .await.
use super::{TerminatorKind, TyCtxt, hir};
use rustc_middle::mir::visit::{PlaceContext, Visitor};
use rustc_middle::mir::{Body, CallSource, Local, Location, Operand};
use rustc_span::DesugaringKind;

struct Uses {
    local: Local,
    count: usize,
}

impl<'tcx> Visitor<'tcx> for Uses {
    fn visit_local(&mut self, local: Local, context: PlaceContext, _: Location) {
        if local == self.local && context.is_use() {
            self.count += 1;
        }
    }
}

// This only discharges the unsafe-call check. Both calls still go through
// the ordinary instance, argument, result and escape checks in scan.
pub(super) fn prove<'tcx>(
    tcx: TyCtxt<'tcx>,
    body: &Body<'tcx>,
    term: &TerminatorKind<'tcx>,
) -> bool {
    let TerminatorKind::Call {
        func,
        args,
        destination,
        target: Some(next),
        call_source: CallSource::Normal,
        fn_span,
        ..
    } = term else {
        return false;
    };
    let Some((pin, _)) = func.const_fn_def() else { return false };
    let Some(local) = destination.as_local() else { return false };
    let lang = tcx.lang_items();
    if Some(pin) != lang.new_unchecked_fn()
        || args.len() != 1
        || !matches!(
            body.coroutine_kind(),
            Some(hir::CoroutineKind::Desugared(hir::CoroutineDesugaring::Async, _))
        )
        || fn_span.is_dummy()
        || !fn_span.is_desugaring(DesugaringKind::Await)
    {
        return false;
    }

    // rustc marks both calls with the very same await keyword span.
    // Check the outer expansion itself, never a macro's source callsite.
    // StateTransform eliminates get_context before CFG simplification.
    let block = &body.basic_blocks[*next];
    let TerminatorKind::Call {
        func,
        args,
        call_source: CallSource::Normal,
        fn_span: poll_span,
        ..
    } = &block.terminator().kind else {
        return false;
    };
    let Some((poll, _)) = func.const_fn_def() else { return false };
    if Some(poll) != lang.future_poll_fn()
        || poll_span != fn_span
        || args.len() != 2
        || !matches!(&args[0].node, Operand::Move(p) if p.as_local() == Some(local))
        || body.basic_blocks.predecessors()[*next].len() != 1
    {
        return false;
    }

    // The sole use in the successor must be that move. In particular
    // no intervening statement may overwrite, copy or borrow the pin.
    let mut uses = Uses { local, count: 0 };
    uses.visit_basic_block_data(*next, block);
    uses.count == 1
}

#[cfg(test)]
mod tests {
    use super::super::tests::fixture;

    const APP: &str = "async fn work() -> u32 { 10 }
        fn main() { drop(framework::Service(work).call()); }";

    const LIB: &str = r#"
        use std::{future::Future, pin::Pin};
        pub struct Service<H>(pub H);
        #[inline(never)] unsafe fn scalar(n: u8) -> u8 { n }
        macro_rules! handler {
            () => {
                impl<H: 'static> Service<H> {
                    pub fn call<F>(self) -> Pin<Box<dyn Future<Output=u32>>>
                    where H: Fn() -> F, F: Future<Output=u32> + 'static {
                        Box::pin(async move {
                            std::future::ready(()).await;
                            /* extra */
                            (self.0)().await
                        })
                    }
                }
            };
        }
        handler!();
    "#;

    #[test]
    fn recognizes_upstream_macro_await() {
        let (roots, private) = fixture(APP, &APP.replace("10", "11"), |_, _| Ok(()), Some(LIB))
            .unwrap();
        assert_eq!(roots, ["call"]);
        assert!(private >= 3);
    }

    #[test]
    fn upstream_await_does_not_authorize_other_unsafe_calls() {
        for (extra, name) in [
            ("let mut n = 1u8; let _ = unsafe { Pin::new_unchecked(&mut n) };", "new_unchecked"),
            ("let mut f = std::future::ready(());
              let mut cx = std::task::Context::from_waker(std::task::Waker::noop());
              let _ = Future::poll(unsafe { Pin::new_unchecked(&mut f) }, &mut cx);",
             "new_unchecked"),
            ("let _ = unsafe { scalar(1) };", "scalar"),
        ] {
            let lib = LIB.replace("/* extra */", extra);
            let err = fixture(APP, &APP.replace("10", "11"), |_, _| Ok(()), Some(&lib))
                .unwrap_err();
            let msg = format!("{err:?}");
            assert!(msg.contains("unsafe call") && msg.contains(name), "{msg}");
        }
    }
}
