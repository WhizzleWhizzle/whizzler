//! Versioned conversion rules for the one exclusively managed live record.
//! The rule and converter are immutable inputs of a session. No snapshots
//! of application state are written to disk.
use super::{Files, Record};
use std::{io, path::Path};
use toml_edit::DocumentMut;

pub(in super::super) const RULES: &str = "whizzler-live.toml";
const CONVERTER: &str = "whizzler-convert.rs";

fn reject() -> io::Error {
    io::Error::other("invalid native migration rule or unproven live record")
}

pub(super) fn conversion(files: &Files, record: Option<&Record>) -> io::Result<String> {
    let record = record.ok_or_else(reject)?;
    let raw = String::from_utf8(files.read(Path::new(RULES))?).map_err(|_| reject())?;
    let doc = raw.parse::<DocumentMut>().map_err(|_| reject())?;
    let root = record.root();
    if doc.get("version").and_then(|v| v.as_integer()) != Some(1)
        || doc.get("root").and_then(|v| v.as_str()) != Some(root.as_str())
        || doc.get("from").and_then(|v| v.as_str()) != Some("u32")
        || doc.get("to").and_then(|v| v.as_str()) != Some("u64")
        || doc.iter().any(|(k, _)| {
            !matches!(
                k,
                "version" | "root" | "from" | "to" | "scale" | "converter"
            )
        })
    {
        return Err(reject());
    }
    if let Some(path) = doc.get("converter") {
        if doc.contains_key("scale") || path.as_str() != Some(CONVERTER) {
            return Err(reject());
        }
        let raw = String::from_utf8(files.read(Path::new(CONVERTER))?).map_err(|_| reject())?;
        check_converter(&raw)?;
        return Ok(format!("mod __wz_convert {{\n{raw}\n}}"));
    }
    let scale = match doc.get("scale") {
        None => 1,
        Some(v) => v.as_integer().filter(|n| *n > 0).ok_or_else(reject)?,
    };
    Ok(format!(
        r#"mod __wz_convert {{
        pub fn forward(n:u32)->Option<u64> {{ u64::from(n).checked_mul({scale}) }}
        pub fn reverse(n:u64)->Option<u32> {{ <u32 as ::std::convert::TryFrom<u64>>::try_from(n/{scale}).ok() }}
    }}"#
    ))
}

// Converters run in a publication critical section. Accept two typed
// scalar expressions, with no captures, user calls, loops or macros.
// The generated host also type-checks them as concrete function pointers.
fn check_converter(raw: &str) -> io::Result<()> {
    let file = syn::parse_file(raw).map_err(|_| reject())?;
    if file.shebang.is_some() || !file.attrs.is_empty() || file.items.len() != 2 {
        return Err(reject());
    }
    for (name, from, to) in [("forward", "u32", "u64"), ("reverse", "u64", "u32")] {
        let f = file
            .items
            .iter()
            .find_map(|item| match item {
                syn::Item::Fn(f) if f.sig.ident == name => Some(f),
                _ => None,
            })
            .ok_or_else(reject)?;
        let start = f.block.brace_token.span.open().byte_range().start;
        use syn::spanned::Spanned;
        let sig = &raw[f.span().byte_range().start..start];
        let required = format!("pub fn {name}(n: {from}) -> Option<{to}>");
        if !f.attrs.is_empty()
            || super::tokens(sig)?.to_string() != super::tokens(&required)?.to_string()
            || !matches!(f.block.stmts.as_slice(), [syn::Stmt::Expr(expr, None)] if scalar(expr))
        {
            return Err(reject());
        }
    }
    Ok(())
}

fn scalar(e: &syn::Expr) -> bool {
    use syn::{BinOp as B, Expr as E};
    match e {
        E::Path(p) => {
            p.attrs.is_empty()
                && p.qself.is_none()
                && (p.path.is_ident("n") || p.path.is_ident("None"))
        }
        E::Lit(l) => l.attrs.is_empty() && matches!(l.lit, syn::Lit::Int(_)),
        E::Paren(p) => p.attrs.is_empty() && scalar(&p.expr),
        E::Binary(b) => {
            b.attrs.is_empty()
                && matches!(
                    b.op,
                    B::Div(_) | B::Rem(_) | B::Add(_) | B::Sub(_) | B::Mul(_)
                )
                && scalar(&b.left)
                && scalar(&b.right)
        }
        E::MethodCall(m) => {
            m.attrs.is_empty()
                && m.turbofish.is_none()
                && matches!(
                    m.method.to_string().as_str(),
                    "checked_add"
                        | "checked_sub"
                        | "checked_div"
                        | "checked_mul"
                        | "checked_rem"
                        | "ok"
                )
                && scalar(&m.receiver)
                && m.args.iter().all(scalar)
        }
        E::Call(c) => {
            c.attrs.is_empty()
                && matches!(c.func.as_ref(),E::Path(p) if p.attrs.is_empty() && p.qself.is_none() && p.path.leading_colon.is_none() &&
            p.path.segments.iter().all(|s|s.arguments.is_empty()) &&
            matches!(p.path.segments.iter().map(|s|s.ident.to_string()).collect::<Vec<_>>().join("::").as_str(),"Some"|"u64::from"|"u32::try_from"))
                && c.args.len() == 1
                && c.args.iter().all(scalar)
        }
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::check_converter;
    #[test]
    fn reject_effects_in_converters() {
        let pair = "pub fn forward(n:u32)->Option<u64>{u64::from(n).checked_mul(2)}\npub fn reverse(n:u64)->Option<u32>{u32::try_from(n/2).ok()}";
        assert!(check_converter(pair).is_ok());
        for body in [
            "loop {}",
            "std::process::exit(1)",
            "forward(n)",
            "{ log(n); None }",
            "panic!()",
        ] {
            assert!(check_converter(&pair.replace("u64::from(n).checked_mul(2)", body)).is_err());
        }
    }
}
