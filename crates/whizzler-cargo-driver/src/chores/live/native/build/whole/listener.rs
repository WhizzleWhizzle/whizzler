//! Recognize only a serial loop whose complete durable state is the listening
//! socket. The source has no annotation, extra dependency or launcher API.
use super::analysis::Facts;
use super::same;
use std::{collections::BTreeMap, ops::Range};
use syn::{Expr, Item, Pat, Stmt, spanned::Spanned};

pub(super) fn adapt(
    facts: &Facts,
    app: &str,
    slots: &BTreeMap<String, String>,
    file: &syn::File,
    text: &str,
) -> Option<(Range<usize>, String)> {
    let main = file.items.iter().find_map(|i| match i {
        Item::Fn(f) if f.sig.ident == "main" => Some(f),
        _ => None,
    })?;
    let [
        Stmt::Local(binding),
        print,
        Stmt::Expr(Expr::ForLoop(event), _),
    ] = &*main.block.stmts
    else {
        return None;
    };
    let (Pat::Ident(socket), Pat::Ident(client)) = (&binding.pat, &*event.pat) else {
        return None;
    };
    let socket = &socket.ident;
    let client = &client.ident;
    if !same(
        &text[binding.span().byte_range()],
        &format!(r#"let {socket}=std::net::TcpListener::bind("127.0.0.1:0").unwrap();"#),
    ) || !same(
        &text[print.span().byte_range()],
        &format!(r#"println!("{{}}",{socket}.local_addr().unwrap());"#),
    ) || !same(
        &text[event.expr.span().byte_range()],
        &format!("{socket}.incoming()"),
    ) {
        return None;
    }
    let [Stmt::Expr(Expr::Call(call), _)] = &*event.body.stmts else {
        return None;
    };
    let Expr::Path(path) = &*call.func else {
        return None;
    };
    let entry = path.path.get_ident()?;
    if !same(
        &text[event.span().byte_range()],
        &format!("for {client} in {socket}.incoming() {{ {entry}(&mut {client}.unwrap()); }}"),
    ) {
        return None;
    }
    // Reject forks, escaping streams, side channels and other owners.
    // The only calls out of the serial handler are to a verified action
    // or to support functions for borrowing, framing and writing a reply.
    let owner = format!("{app}::{entry}");
    if !facts.signatures.contains_key(&owner)
        || facts.blocked.contains_key(&owner)
        || facts.calls.get(&owner)?.iter().any(|callee| {
            if callee
                .strip_prefix(&format!("{app}::"))
                .is_some_and(|n| slots.contains_key(n))
            {
                return false;
            }
            ![
                "core::",
                "alloc::",
                "std::io::buffered::",
                "std::io::BufRead::",
                "std::io::Write::",
                "std::io::impls::",
                "std::net::tcp::",
            ]
            .iter()
            .any(|lib| callee.starts_with(lib))
                || callee.contains("try_clone")
                || callee.contains("::bind")
                || callee.contains("::connect")
        })
    {
        return None;
    }
    // Only the loop is replaced. The inherited descriptor is checked before
    // acknowledging the new child, and accept starts after the driver's grant.
    Some((
        main.block.span().byte_range(),
        format!(
            r#"{{
        let __wz_listener = ::wz_native_gate::listener::inherited();
        ::wz_native_gate::start();
        ::std::println!("{{}}",__wz_listener.local_addr().unwrap());
        ::wz_native_gate::listener::run(__wz_listener, {entry});
    }}"#
        ),
    ))
}
