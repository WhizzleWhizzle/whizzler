//! Generate both sides from the same signature. The generated export owns
//! every value while running, even if it suspends or the host cancels it.

use syn::{FnArg, ItemFn, Pat, ReturnType, Type};

#[derive(Debug)]
pub(super) struct Bridge {
    args: Vec<Argument>,
    output: String,
    asynchronous: bool,
}

#[derive(Debug)]
struct Argument {
    name: String,
    ty: String,
    borrowed: bool,
    copy: bool,
}

// Spell the wire types with absolute paths on *both* sides. Local aliases
// and shadowed prelude names must never silently change the byte format.
fn wire(ty: &Type) -> Option<String> {
    let Type::Path(p) = ty else {
        let Type::Tuple(tuple) = ty else { return None };
        if tuple.elems.len() > 4 {
            return None;
        }
        let mut out = String::from("(");
        for item in &tuple.elems {
            out.push_str(&wire(item)?);
            out.push(',');
        }
        out.push(')');
        return Some(out);
    };
    if p.qself.is_some() {
        return None;
    }
    let seg = p.path.segments.last()?;
    let name = seg.ident.to_string();
    let (module, arity) = match name.as_str() {
        "String" => ("string", 0),
        "Option" => ("option", 1),
        "Result" => ("result", 2),
        "Vec" => ("vec", 1),
        "bool" | "char" | "u8" | "u16" | "u32" | "u64" | "u128" | "usize" | "i8" | "i16"
        | "i32" | "i64" | "i128" | "isize" | "f32" | "f64" => ("primitive", 0),
        _ => return None,
    };
    if p.path.segments.len() != 1
        && !(p.path.segments.len() == 3
            && p.path.segments[0].ident == "std"
            && p.path.segments[1].ident == module)
    {
        return None;
    }
    let mut out = format!("::std::{module}::{name}");
    if arity == 0 {
        return matches!(seg.arguments, syn::PathArguments::None).then_some(out);
    }
    let syn::PathArguments::AngleBracketed(params) = &seg.arguments else {
        return None;
    };
    if params.args.len() != arity {
        return None;
    }
    out.push('<');
    for arg in &params.args {
        let syn::GenericArgument::Type(t) = arg else {
            return None;
        };
        out.push_str(&wire(t)?);
        out.push(',');
    }
    out.push('>');
    Some(out)
}

impl Bridge {
    pub(super) fn inspect(f: &ItemFn) -> Option<Self> {
        let s = &f.sig;
        // Leave entry points, long-lived service loops and unsupported
        // signatures in the host. Only ordinary named functions get slots.
        if s.ident == "main"
            || s.abi.is_some()
            || s.constness.is_some()
            || !matches!(s.safety, syn::Safety::Default)
            || s.variadic.is_some()
            || !s.generics.params.is_empty()
            || s.generics.where_clause.is_some()
            || f.attrs.iter().any(|a| {
                matches!(a.style, syn::AttrStyle::Inner(_))
                    || !["doc", "allow", "inline", "must_use"]
                        .iter()
                        .any(|n| a.path().is_ident(n))
            })
        {
            return None;
        }
        let ReturnType::Type(_, ret) = &s.output else {
            return None;
        };
        let output = wire(ret)?;
        let mut args = Vec::new();
        for a in &s.inputs {
            let FnArg::Typed(a) = a else { return None };
            let Pat::Ident(p) = a.pat.as_ref() else {
                return None;
            };
            if !a.attrs.is_empty()
                || p.by_ref.is_some()
                || p.subpat.is_some()
                || p.ident.to_string().starts_with("__wz_")
            {
                return None;
            }
            let (ty, borrowed, copy) = match a.ty.as_ref() {
                Type::Reference(r) if r.mutability.is_none() && r.lifetime.is_none() => {
                    match r.elem.as_ref() {
                        Type::Path(p) if p.path.is_ident("str") => {
                            ("::std::string::String".into(), true, true)
                        }
                        Type::Slice(s) => {
                            (format!("::std::vec::Vec<{}>", wire(&s.elem)?), true, true)
                        }
                        t => (wire(t)?, true, false),
                    }
                }
                t => (wire(t)?, false, false),
            };
            args.push(Argument {
                name: p.ident.to_string(),
                ty,
                borrowed,
                copy,
            });
        }
        Some(Self {
            args,
            output,
            asynchronous: s.asyncness.is_some(),
        })
    }

    pub(super) fn host(&self, id: usize) -> (String, &'static str) {
        let mut encode = String::new();
        for arg in &self.args {
            let name = &arg.name;
            let value = if arg.copy {
                format!("&::std::borrow::ToOwned::to_owned({name})")
            } else if arg.borrowed {
                name.clone()
            } else {
                format!("&{name}")
            };
            encode.push_str(&format!(
                "<{} as ::wz_native_gate::Value>::put({value}, &mut __wz_bytes);",
                arg.ty
            ));
        }
        let output = &self.output;
        let call = if self.asynchronous {
            "run(__wz_bytes).await"
        } else {
            "call(__wz_bytes)"
        };
        let dispatch = format!(
            "if let ::std::option::Option::Some(__wz_entry) = ::wz_native_gate::lookup({id}) {{
            #[allow(unused_mut)] let mut __wz_bytes = ::std::vec::Vec::new();
            {encode} let __wz_result: {output} = __wz_entry.{call}; return __wz_result;
        }}"
        );
        if self.asynchronous {
            (
                format!("::wz_native_gate::scoped(async move {{ {dispatch} "),
                "}).await",
            )
        } else {
            (
                format!("let __wz_guard = ::wz_native_gate::enter(); {dispatch} "),
                "",
            )
        }
    }

    pub(super) fn export(&self, key: &str, id: usize, name: &str) -> String {
        let mut decode = String::new();
        let mut args = Vec::new();
        for (i, arg) in self.args.iter().enumerate() {
            let var = format!("__wz_arg{i}");
            decode.push_str(&format!(
                "let {var}: {} = crate::__wz::abi::Value::get(&mut __wz_in);",
                arg.ty
            ));
            args.push(if arg.borrowed { format!("&{var}") } else { var });
        }
        let output = &self.output;
        let args = args.join(",");
        let (start, wait) = if self.asynchronous {
            (
                "let bytes=bytes.to_vec();
    crate::__wz::guest::start(async move {
        let mut __wz_in=bytes.as_slice();",
                ".await",
            )
        } else {
            ("crate::__wz::guest::start_sync(bytes, |mut __wz_in| {", "")
        };
        // This source can also be compiled as an rlib for a dependent
        // image. Only the defining image should emit the entry point.
        format!(
            r#"
#[cfg(wz_image_{key})]
#[unsafe(no_mangle)]
pub unsafe extern "C" fn wz_{key}_{id}(p:*const ::std::primitive::u8, n: ::std::primitive::usize)->crate::__wz::abi::Task {{
    let bytes=unsafe{{::std::slice::from_raw_parts(p,n)}};
    {start}
        {decode}
        ::std::assert!(__wz_in.is_empty());
        let result: {output} = self::{name}({args}){wait};
        let mut out=::std::vec::Vec::new();
        crate::__wz::abi::Value::put(&result,&mut out);
        out
    }})
}}
"#
        )
    }
}
