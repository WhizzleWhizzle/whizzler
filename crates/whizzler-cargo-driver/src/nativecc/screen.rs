//! Screens for hidden inputs (§2.2 item 2): opaque environment, the keyed tool and
//! locale environment, and the source/header text scans (clock macros, `#embed`,
//! assembler includes, `__builtin_FILE`, clang module and GCC PCH pragmas), plus the
//! `__has_include` probes whose answers depend on files that may not exist.

use memchr::memmem;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::nativecc::argscan::WALLCLOCK_MACRO_NAMES;

/// Variables that feed the compiler options, inputs or outputs we cannot see.
pub const UNSEEN_COMPILER_VARS: &[&str] = &[
    "CCC_OVERRIDE_OPTIONS",
    "CCC_ADD_ARGS",
    "GCC_EXEC_PREFIX",
    "COMPILER_PATH",
    "DEPENDENCIES_OUTPUT",
    "SUNPRO_DEPENDENCIES",
    "CC_PRINT_OPTIONS",
    "CC_PRINT_HEADERS",
    "CC_LOG_DIAGNOSTICS",
    "CC_PRINT_PROC_STAT",
    "GCC_COMPARE_DEBUG",
    "RC_DEBUG_OPTIONS",
    "RC_DEBUG_PREFIX_MAP",
    "QA_OVERRIDE_GCC3_OPTIONS",
    "LD_PRELOAD",
    "DYLD_INSERT_LIBRARIES",
];

/// Variables that change code generation, search paths or messages: keyed by value.
const KEYED_ENV: &[&str] = &[
    names::SDKROOT,
    names::DEVELOPER_DIR,
    "TOOLCHAINS",
    "LANG",
    "LC_ALL",
    "LC_MESSAGES",
    "LC_CTYPE",
    names::SOURCE_DATE_EPOCH,
    "CPATH",
    "C_INCLUDE_PATH",
    "CPLUS_INCLUDE_PATH",
    "OBJC_INCLUDE_PATH",
    "LD_LIBRARY_PATH",
    "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH",
    "ZERO_AR_DATE",
    "GCC_COLORS",
    "CLICOLOR_FORCE",
    "NO_COLOR",
];

/// The first opaque variable that is set (even to an empty value).
pub fn opaque_env_hit(env: &ConductorEnv) -> Option<&'static str> {
    UNSEEN_COMPILER_VARS.iter().copied().find(|name| env.get(name).is_some())
}

/// The keyed environment, sorted by name; `Err` when a keyed value is not UTF-8.
pub fn keyed_env_rows(env: &ConductorEnv) -> Result<Vec<(String, Option<String>)>, String> {
    let mut rows = Vec::new();
    let mut add = |name: &str, value: Option<&std::ffi::OsStr>| -> Result<(), String> {
        let value = match value {
            Some(v) => Some(v.to_str().ok_or_else(|| format!("{name} is not UTF-8"))?.to_string()),
            None => None,
        };
        rows.push((name.to_string(), value));
        Ok(())
    };
    for name in KEYED_ENV {
        add(name, env.get(name))?;
    }
    for (name, value) in env.pairs() {
        let Some(name) = name.to_str() else { continue };
        if name.ends_with(names::DEPLOYMENT_TARGET_SUFFIX) && !name.starts_with("__") {
            add(name, Some(&value))?;
        }
    }
    rows.sort();
    rows.dedup();
    Ok(rows)
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn skip_blanks(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() && matches!(bytes[at], b' ' | b'\t') {
        at += 1;
    }
    at
}

fn step_past_whitespace(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() && bytes[at].is_ascii_whitespace() {
        at += 1;
    }
    at
}

/// `#` blanks `word` followed by a non-identifier byte (a directive such as `#embed`).
fn has_directive(bytes: &[u8], word: &[u8]) -> bool {
    memchr::memchr_iter(b'#', bytes).any(|hash| {
        let at = skip_blanks(bytes, hash + 1);
        bytes[at..].starts_with(word) && bytes.get(at + word.len()).is_none_or(|b| !is_ident_byte(*b))
    })
}

/// `.incbin` / `.include` followed by blanks and a quote (assembler or inline asm).
fn has_asm_include(bytes: &[u8]) -> bool {
    [&b".incbin"[..], &b".include"[..]].iter().any(|word| {
        memmem::find_iter(bytes, word).any(|at| {
            let after = at + word.len();
            let next = skip_blanks(bytes, after);
            next > after && bytes.get(next).is_some_and(|b| matches!(b, b'"' | b'<' | b'\\'))
        })
    })
}

/// `clang` blanks `module` (the `#pragma clang module` family, also via `_Pragma`).
fn has_clang_module_pragma(bytes: &[u8]) -> bool {
    memmem::find_iter(bytes, b"clang").any(|at| {
        let next = skip_blanks(bytes, at + 5);
        next > at + 5 && bytes[next..].starts_with(b"module")
    })
}

/// Why this text must not be cached, if anything. `source` adds the rules that only
/// apply to the compiled file itself (`__builtin_FILE`).
pub fn text_taint(bytes: &[u8], source: bool) -> Option<&'static str> {
    for clock in WALLCLOCK_MACRO_NAMES {
        if memmem::find(bytes, clock.as_bytes()).is_some() {
            return Some(clock);
        }
    }
    if has_directive(bytes, b"embed") || memmem::find(bytes, b"__has_embed").is_some() {
        return Some("#embed");
    }
    if has_asm_include(bytes) {
        return Some("an assembler .incbin/.include");
    }
    if source && memmem::find(bytes, b"__builtin_FILE").is_some() {
        return Some("__builtin_FILE");
    }
    if has_clang_module_pragma(bytes) {
        return Some("#pragma clang module");
    }
    if memmem::find(bytes, b"pch_preprocess").is_some() {
        return Some("a GCC PCH pragma");
    }
    None
}

/// One `__has_include` question: the spelled name and whether it was quoted.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct IncludeProbe {
    pub name: String,
    pub quoted: bool,
}

/// Every literal `__has_include(…)` / `__has_include_next(…)` in the text. `Err` when
/// one is computed from a macro (its answer cannot be recorded).
pub fn include_probes(bytes: &[u8]) -> Result<Vec<IncludeProbe>, String> {
    let mut found = Vec::new();
    for at in memmem::find_iter(bytes, b"__has_include") {
        let mut next = at + b"__has_include".len();
        if bytes[next..].starts_with(b"_next") {
            next += 5;
        }
        if bytes.get(next).is_some_and(|b| is_ident_byte(*b)) {
            continue;
        }
        next = step_past_whitespace(bytes, next);
        if bytes.get(next) != Some(&b'(') {
            continue; // `defined(__has_include)` and friends
        }
        next = step_past_whitespace(bytes, next + 1);
        let (close, quoted) = match bytes.get(next) {
            Some(b'<') => (b'>', false),
            Some(b'"') => (b'"', true),
            _ => return Err("a __has_include argument is computed".into()),
        };
        let rest = &bytes[next + 1..];
        let end = memchr::memchr(close, rest).ok_or("an unterminated __has_include")?;
        let name = std::str::from_utf8(&rest[..end]).map_err(|_| "a __has_include name is not UTF-8")?;
        if name.is_empty() || name.contains('\n') {
            return Err("a malformed __has_include".into());
        }
        found.push(IncludeProbe { name: name.to_string(), quoted });
    }
    found.sort();
    found.dedup();
    Ok(found)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;

    fn env_of(pairs: &[(&str, &str)]) -> ConductorEnv {
        ConductorEnv::seeded_with(pairs.iter().map(|(k, v)| (OsString::from(k), OsString::from(v))))
    }

    #[test]
    fn nativecc_opaque_env_refuses_even_empty_values() {
        assert_eq!(opaque_env_hit(&env_of(&[("PATH", "/bin")])), None);
        assert_eq!(opaque_env_hit(&env_of(&[("CCC_OVERRIDE_OPTIONS", "#^-O3")])), Some("CCC_OVERRIDE_OPTIONS"));
        assert_eq!(opaque_env_hit(&env_of(&[("GCC_EXEC_PREFIX", "")])), Some("GCC_EXEC_PREFIX"));
        for name in ["COMPILER_PATH", "DEPENDENCIES_OUTPUT", "SUNPRO_DEPENDENCIES"] {
            assert_eq!(opaque_env_hit(&env_of(&[(name, "x")])), Some(name));
        }
    }

    #[test]
    fn nativecc_keyed_env_follows_tool_and_locale_variables() {
        let rows = keyed_env_rows(&env_of(&[("MACOSX_DEPLOYMENT_TARGET", "11.0"), ("LANG", "C"), ("HOME", "/h")])).unwrap();
        assert!(rows.contains(&("MACOSX_DEPLOYMENT_TARGET".into(), Some("11.0".into()))));
        assert!(rows.contains(&("LANG".into(), Some("C".into()))));
        assert!(rows.contains(&("SDKROOT".into(), None)));
        assert!(!rows.iter().any(|(n, _)| n == "HOME"));
        let other = keyed_env_rows(&env_of(&[("MACOSX_DEPLOYMENT_TARGET", "12.0"), ("LANG", "C")])).unwrap();
        assert_ne!(rows, other);
    }

    #[test]
    fn nativecc_clock_macros_and_hidden_inputs_are_found() {
        assert_eq!(text_taint(b"int main(void){return 0;}\n", true), None);
        assert_eq!(text_taint(b"const char *d = __DATE__;", true), Some("__DATE__"));
        assert_eq!(text_taint(b"const char *t = __TIME__;", false), Some("__TIME__"));
        assert_eq!(text_taint(b"const char *s = __TIMESTAMP__;", false), Some("__TIMESTAMP__"));
        assert_eq!(text_taint(b"static const char d[] = {\n#  embed \"blob.bin\"\n};", true), Some("#embed"));
        assert_eq!(text_taint(b"asm(\".incbin \\\"blob\\\"\");", true), Some("an assembler .incbin/.include"));
        assert_eq!(text_taint(b"  .include \"macros.inc\"\n", true), Some("an assembler .incbin/.include"));
        assert_eq!(text_taint(b"const char *f = __builtin_FILE();", true), Some("__builtin_FILE"));
        assert_eq!(text_taint(b"const char *f = __builtin_FILE();", false), None, "only the source is refused");
        assert_eq!(text_taint(b"#pragma clang module import Foo\n", false), Some("#pragma clang module"));
        assert_eq!(text_taint(b"#pragma GCC pch_preprocess \"x.gch\"\n", false), Some("a GCC PCH pragma"));
        assert_eq!(text_taint(b"#include <embedded.h>\nint embed_count;\n", true), None);
    }

    #[test]
    fn nativecc_include_probes_are_read_or_refused() {
        let probes = include_probes(b"#if __has_include(<opt.h>) && __has_include_next( \"local.h\" )\n#endif\n#ifdef __has_include\n").unwrap();
        assert_eq!(
            probes,
            vec![IncludeProbe { name: "local.h".into(), quoted: true }, IncludeProbe { name: "opt.h".into(), quoted: false }]
        );
        assert!(include_probes(b"#if __has_include(HEADER)\n").is_err());
    }
}
