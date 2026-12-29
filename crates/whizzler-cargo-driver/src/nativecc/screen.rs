//! Screens for hidden inputs (§2.2 item 2): opaque environment, the keyed tool and
//! locale environment, and the source/header text scans (clock macros, `#embed`,
//! assembler includes, `__builtin_FILE`, clang module and GCC PCH pragmas), plus the
//! `__has_include` probes whose answers depend on files that may not exist.

use std::sync::LazyLock;

use memchr::memmem;

use crate::envplan::child::ConductorEnv;
use crate::envplan::names;
use crate::nativecc::argscan::WALLCLOCK_MACRO_NAMES;

static FIND_DOUBLE_UNDERSCORE: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__"));
static FIND_DATE: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__DATE__"));
static FIND_TIME: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__TIME__"));
static FIND_TIMESTAMP: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__TIMESTAMP__"));
static FIND_HAS_EMBED: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__has_embed"));
static FIND_BUILTIN_FILE: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__builtin_FILE"));
static FIND_HAS_INCLUDE: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"__has_include"));
static FIND_INCBIN: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b".incbin"));
static FIND_INCLUDE_ASM: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b".include"));
static FIND_CLANG: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"clang"));
static FIND_MODULE: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"module"));
static FIND_PCH_PREPROCESS: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"pch_preprocess"));
static FIND_BLOCK_END: LazyLock<memmem::Finder<'static>> =
    LazyLock::new(|| memmem::Finder::new(b"*/"));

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
    if env.get(names::CC_METAL) == Some(std::ffi::OsStr::new("0")) {
        add(names::CC_METAL, Some(std::ffi::OsStr::new("0")))?;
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

fn is_ident_start(b: u8) -> bool {
    b.is_ascii_alphabetic() || b == b'_'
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
    if memchr::memchr(b'.', bytes).is_none() {
        return false;
    }
    [(&*FIND_INCBIN, b".incbin".len()), (&*FIND_INCLUDE_ASM, b".include".len())]
        .into_iter()
        .any(|(finder, len)| {
            finder.find_iter(bytes).any(|at| {
                let after = at + len;
                let next = skip_blanks(bytes, after);
                next > after && bytes.get(next).is_some_and(|b| matches!(b, b'"' | b'<' | b'\\'))
            })
        })
}

fn skip_line_continuation(bytes: &[u8], at: usize) -> Option<usize> {
    if bytes.get(at) != Some(&b'\\') {
        return None;
    }
    match bytes.get(at + 1) {
        Some(b'\n') => Some(at + 2),
        Some(b'\r') if bytes.get(at + 2) == Some(&b'\n') => Some(at + 3),
        _ => None,
    }
}

fn skip_block_comment(bytes: &[u8], start: usize) -> usize {
    match FIND_BLOCK_END.find(&bytes[start + 2..]) {
        Some(rel) => start + 2 + rel + 2,
        None => bytes.len(),
    }
}

fn skip_line_comment(bytes: &[u8], mut at: usize) -> usize {
    at += 2;
    while at < bytes.len() {
        if let Some(next) = skip_line_continuation(bytes, at) {
            at = next;
            continue;
        }
        if bytes[at] == b'\n' {
            return at;
        }
        at += 1;
    }
    at
}

fn skip_quoted_literal(bytes: &[u8], start: usize, quote: u8) -> usize {
    let mut at = start + 1;
    while at < bytes.len() {
        if bytes[at] == b'\\' {
            if let Some(next) = skip_line_continuation(bytes, at) {
                at = next;
                continue;
            }
            at += 1;
            while let Some(next) = skip_line_continuation(bytes, at) {
                at = next;
            }
            if at < bytes.len() {
                at += 1;
            }
            continue;
        }
        if bytes[at] == quote {
            return at + 1;
        }
        if bytes[at] == b'\n' {
            return at;
        }
        at += 1;
    }
    at
}

fn parse_raw_string_literal(bytes: &[u8], quote_at: usize) -> Option<(&[u8], usize)> {
    if bytes.get(quote_at) != Some(&b'"') {
        return None;
    }
    let delim_start = quote_at + 1;
    let mut open = delim_start;
    while open < bytes.len() && open - delim_start <= 16 {
        let b = bytes[open];
        if b == b'(' {
            let delim = &bytes[delim_start..open];
            let body_start = open + 1;
            let mut pos = body_start;
            while let Some(rel) = memchr::memchr(b')', &bytes[pos..]) {
                let close = pos + rel;
                let after_delim = close + 1 + delim.len();
                if bytes.get(close + 1..after_delim) == Some(delim) && bytes.get(after_delim) == Some(&b'"') {
                    return Some((&bytes[body_start..close], after_delim + 1));
                }
                pos = close + 1;
            }
            return None;
        }
        if b == b')' || b == b'\\' || b.is_ascii_whitespace() {
            return None;
        }
        open += 1;
    }
    None
}

/// Skips horizontal whitespace, backslash-newline continuations, and `/* ... */` comments.
fn skip_directive_space(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() {
        if matches!(bytes[at], b' ' | b'\t' | b'\x0b' | b'\x0c' | b'\r') {
            at += 1;
        } else if let Some(next) = skip_line_continuation(bytes, at) {
            at = next;
        } else if bytes[at] == b'/' && bytes.get(at + 1) == Some(&b'*') {
            at = skip_block_comment(bytes, at);
        } else {
            break;
        }
    }
    at
}

/// Skips any whitespace, line continuations, and line/block comments.
fn skip_c_space(bytes: &[u8], mut at: usize) -> usize {
    while at < bytes.len() {
        if bytes[at].is_ascii_whitespace() {
            at += 1;
        } else if let Some(next) = skip_line_continuation(bytes, at) {
            at = next;
        } else if bytes[at] == b'/' && bytes.get(at + 1) == Some(&b'*') {
            at = skip_block_comment(bytes, at);
        } else if bytes[at] == b'/' && bytes.get(at + 1) == Some(&b'/') {
            at = skip_line_comment(bytes, at);
        } else {
            break;
        }
    }
    at
}

fn match_ident_word(bytes: &[u8], at: usize, word: &[u8]) -> Option<usize> {
    if bytes[at..].starts_with(word) && bytes.get(at + word.len()).is_none_or(|b| !is_ident_byte(*b)) {
        Some(at + word.len())
    } else {
        None
    }
}

fn pragma_body_is_clang_module(bytes: &[u8], start: usize, allow_newlines: bool) -> bool {
    let skip = |pos| if allow_newlines { skip_c_space(bytes, pos) } else { skip_directive_space(bytes, pos) };
    let at = skip(start);
    let Some(after_clang) = match_ident_word(bytes, at, b"clang") else {
        return false;
    };
    let at = skip(after_clang);
    match_ident_word(bytes, at, b"module").is_some()
}

fn matches_pragma_clang_module(bytes: &[u8], hash_at: usize) -> bool {
    let at = skip_directive_space(bytes, hash_at + 1);
    let Some(after_pragma) = match_ident_word(bytes, at, b"pragma") else {
        return false;
    };
    pragma_body_is_clang_module(bytes, after_pragma, false)
}

fn matches_pragma_operator_clang_module(bytes: &[u8], after_op: usize) -> bool {
    let at = skip_c_space(bytes, after_op);
    if bytes.get(at) != Some(&b'(') {
        return false;
    }
    let mut at = skip_c_space(bytes, at + 1);
    let mut raw = false;
    if bytes[at..].starts_with(b"u8R\"") {
        at += 3;
        raw = true;
    } else if matches!(bytes.get(at), Some(b'L' | b'u' | b'U')) && bytes[at + 1..].starts_with(b"R\"") {
        at += 2;
        raw = true;
    } else if bytes[at..].starts_with(b"R\"") {
        at += 1;
        raw = true;
    } else if bytes[at..].starts_with(b"u8\"") {
        at += 2;
    } else if matches!(bytes.get(at), Some(b'L' | b'u' | b'U')) && bytes.get(at + 1) == Some(&b'"') {
        at += 1;
    }
    if bytes.get(at) != Some(&b'"') {
        return false;
    }
    if raw {
        return parse_raw_string_literal(bytes, at).is_some_and(|(body, _)| pragma_body_is_clang_module(body, 0, true));
    }
    let mut destringized = Vec::new();
    let mut pos = at + 1;
    while pos < bytes.len() {
        if bytes[pos] == b'\\' {
            if let Some(next) = skip_line_continuation(bytes, pos) {
                pos = next;
                continue;
            }
            pos += 1;
            while let Some(next) = skip_line_continuation(bytes, pos) {
                pos = next;
            }
            if let Some(&esc) = bytes.get(pos) {
                if matches!(esc, b'"' | b'\\') {
                    destringized.push(esc);
                } else {
                    destringized.push(b'\\');
                    destringized.push(esc);
                }
                pos += 1;
                continue;
            }
            return false;
        }
        if bytes[pos] == b'"' {
            return pragma_body_is_clang_module(&destringized, 0, true);
        }
        if bytes[pos] == b'\n' {
            return false;
        }
        destringized.push(bytes[pos]);
        pos += 1;
    }
    false
}

/// Real `#pragma clang module ...` directives and `_Pragma("clang module ...")` operators,
/// ignoring line/block comments and ordinary string literals.
fn has_clang_module_pragma(bytes: &[u8]) -> bool {
    if FIND_CLANG.find(bytes).is_none() || FIND_MODULE.find(bytes).is_none() {
        return false;
    }
    let mut i = 0;
    let mut at_line_start = true;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\x0b' | b'\x0c' | b'\r' => i += 1,
            b'\n' => {
                at_line_start = true;
                i += 1;
            }
            b'\\' => {
                if let Some(next) = skip_line_continuation(bytes, i) {
                    i = next;
                } else {
                    at_line_start = false;
                    i += 1;
                }
            }
            b'/' if bytes.get(i + 1) == Some(&b'/') => i = skip_line_comment(bytes, i),
            b'/' if bytes.get(i + 1) == Some(&b'*') => i = skip_block_comment(bytes, i),
            quote @ (b'"' | b'\'') => {
                at_line_start = false;
                i = skip_quoted_literal(bytes, i, quote);
            }
            b'#' => {
                if at_line_start && matches_pragma_clang_module(bytes, i) {
                    return true;
                }
                at_line_start = false;
                i += 1;
            }
            b'0'..=b'9' => {
                at_line_start = false;
                i += 1;
                while i < bytes.len()
                    && (is_ident_byte(bytes[i])
                        || (bytes[i] == b'\'' && bytes.get(i + 1).is_some_and(|n| is_ident_byte(*n))))
                {
                    i += 1;
                }
            }
            b if is_ident_start(b) => {
                let start = i;
                i += 1;
                while i < bytes.len() && is_ident_byte(bytes[i]) {
                    i += 1;
                }
                let ident = &bytes[start..i];
                at_line_start = false;
                if ident == b"_Pragma" && matches_pragma_operator_clang_module(bytes, i) {
                    return true;
                }
                if matches!(ident, b"R" | b"LR" | b"uR" | b"UR" | b"u8R")
                    && bytes.get(i) == Some(&b'"')
                    && let Some((_, end)) = parse_raw_string_literal(bytes, i)
                {
                    i = end;
                }
            }
            _ => {
                at_line_start = false;
                i += 1;
            }
        }
    }
    false
}

/// Why this text must not be cached, if anything. `source` adds the rules that only
/// apply to the compiled file itself (`__builtin_FILE`).
pub fn text_taint(bytes: &[u8], source: bool) -> Option<&'static str> {
    debug_assert_eq!(WALLCLOCK_MACRO_NAMES, ["__DATE__", "__TIME__", "__TIMESTAMP__"]);
    let has_dunder = FIND_DOUBLE_UNDERSCORE.find(bytes).is_some();
    if has_dunder {
        if FIND_DATE.find(bytes).is_some() {
            return Some(WALLCLOCK_MACRO_NAMES[0]);
        }
        if FIND_TIME.find(bytes).is_some() {
            return Some(WALLCLOCK_MACRO_NAMES[1]);
        }
        if FIND_TIMESTAMP.find(bytes).is_some() {
            return Some(WALLCLOCK_MACRO_NAMES[2]);
        }
    }
    if has_directive(bytes, b"embed") || (has_dunder && FIND_HAS_EMBED.find(bytes).is_some()) {
        return Some("#embed");
    }
    if has_asm_include(bytes) {
        return Some("an assembler .incbin/.include");
    }
    if source && has_dunder && FIND_BUILTIN_FILE.find(bytes).is_some() {
        return Some("__builtin_FILE");
    }
    if has_clang_module_pragma(bytes) {
        return Some("#pragma clang module");
    }
    if FIND_PCH_PREPROCESS.find(bytes).is_some() {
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
    for at in FIND_HAS_INCLUDE.find_iter(bytes) {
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
    fn nativecc_clang_module_pragma_ignores_comments_and_strings_but_catches_real_directives() {
        // Exact block comment from Xcode 17's `usr/lib/clang/17/include/stddef.h`.
        let xcode17_stddef = br#"/*
 * This header is designed to be included multiple times.
 *
 * When clang modules are enabled, this header is a textual header to support
 * the multiple include behavior. As such, it doesn't directly declare anything
 * so that it doesn't add duplicate declarations to all of its includers'
 * modules.
 */
typedef __SIZE_TYPE__ size_t;
"#;
        assert!(!has_clang_module_pragma(xcode17_stddef));
        assert_eq!(text_taint(xcode17_stddef, false), None);

        // Comments and string literals must not trigger false positives.
        for benign in [
            &b"// #pragma clang module import foo\n"[..],
            &b"// continued comment \\\n#pragma clang module import foo\n"[..],
            &b"/* #pragma clang module import foo */\n"[..],
            &b"/* #pragma clang module */\nint x;\n"[..],
            &b"const char *s = \"#pragma clang module import foo\";\n"[..],
            &b"const char *s = \"_Pragma(\\\"clang module import foo\\\")\";\n"[..],
            &b"const char *s = R\"(#pragma clang module import foo)\";\n"[..],
            &b"int x; #pragma clang module import foo\n"[..],
            &b"int x; /* multi\nline */ #pragma clang module import foo\n"[..],
            &b"#pragma clang diagnostic ignored \"-Wunused\"\n"[..],
            &b"#pragma clang modules\n"[..],
            &b"void my_Pragma(const char *s);\nvoid f(void) { my_Pragma(\"clang module import foo\"); }\n"[..],
            &b"#\npragma clang module import foo\n"[..],
        ] {
            assert!(!has_clang_module_pragma(benign), "expected false for {:?}", String::from_utf8_lossy(benign));
            assert_eq!(text_taint(benign, false), None);
        }

        // Real preprocessor directives and `_Pragma(...)` operators must still be caught.
        for tainted in [
            &b"#pragma clang module import foo\n"[..],
            &b"#  pragma clang   module begin\n"[..],
            &b"  \t #pragma\tclang\tmodule end\n"[..],
            &b"/* leading */ #pragma /* a */ clang /* b */ module load foo\n"[..],
            &b"#pragma \\\n  clang \\\n  module import foo\n"[..],
            &b"_Pragma(\"clang module import foo\")\n"[..],
            &b"_Pragma ( \"  clang   module  begin\" )\n"[..],
            &b"#define M _Pragma(\"clang module import foo\")\n"[..],
            &b"_Pragma(\n  L\"clang\tmodule import foo\"\n)\n"[..],
            &b"int x = 1'000; _Pragma(\"clang module import foo\");\n"[..],
            &b"const char *s = \"hello\\\\\nn\"; _Pragma(\"clang module import foo\");\n"[..],
            &b"_Pragma(R\"(clang module import foo)\")\n"[..],
        ] {
            assert!(has_clang_module_pragma(tainted), "expected true for {:?}", String::from_utf8_lossy(tainted));
            assert_eq!(text_taint(tainted, false), Some("#pragma clang module"));
        }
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
