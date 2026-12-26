//! The compile line of one C/C++ call (§2.2 item 2): what it compiles, where it
//! writes, and whether every word is on the allow-list. Anything this module does
//! not recognise makes the call uncacheable; the real compiler then runs unchanged.

use std::ffi::OsString;

/// The source language as the driver will see it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CcLang {
    C,
    Cxx,
    /// Plain assembler: no preprocessing, so no headers and no depfile.
    Asm,
    /// Assembler run through the preprocessor (`.S`, `.sx`).
    AsmCpp,
}

impl CcLang {
    /// The `-x` spelling (used for the search-list probe).
    pub fn x_word(self) -> &'static str {
        match self {
            CcLang::AsmCpp => "assembler-with-cpp",
            CcLang::Asm => "assembler",
            CcLang::Cxx => "c++",
            CcLang::C => "c",
        }
    }
}

/// One cacheable compile line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CcLine {
    /// Every word except `-c`, `-o <x>` and the `-M*` family, in order (the source included).
    pub tokens: Vec<String>,
    /// Every word except `-c` and `-o <x>` (with `-M*`): the probe run for the search list.
    pub probe_words: Vec<String>,
    pub source: String,
    pub object: String,
    pub lang: CcLang,
    pub debug: bool,
    /// The caller's `-MF` (only with `-MD`).
    pub depfile: Option<String>,
    /// `-MT` / `-MQ` / `-MP` words: they shape the caller's depfile.
    pub dep_shape: Vec<String>,
    pub roots: Vec<LineRoot>,
    /// `-isysroot` / `--sysroot` value.
    pub sysroot: Option<String>,
    /// `-include` / `-imacros` files.
    pub forced: Vec<String>,
}

/// Where a search root came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RungFlavor {
    Quote,
    Angle,
    System,
    After,
    Framework,
}

/// An include search root named on the command line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LineRoot {
    pub dir: String,
    pub kind: RungFlavor,
}

/// What an `-i…` flag's value is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum IWord {
    Forced,
    Root(RungFlavor),
    Sysroot,
}

/// `-i…` flags, longest first: `Some(kind)` takes a value, `None` is refused.
const I_FAMILY: &[(&str, Option<IWord>)] = &[
    ("-include-pch", None),
    ("-iframeworkwithsysroot", None),
    ("-iwithprefixbefore", None),
    ("-iwithprefix", None),
    ("-iwithsysroot", None),
    ("-isystem-after", None),
    ("-ivfsoverlay", None),
    ("-iapinotes-modules", None),
    ("-imultilib", None),
    ("-imultiarch", None),
    ("-iprefix", None),
    ("-include", Some(IWord::Forced)),
    ("-imacros", Some(IWord::Forced)),
    ("-isystem", Some(IWord::Root(RungFlavor::System))),
    ("-iquote", Some(IWord::Root(RungFlavor::Quote))),
    ("-idirafter", Some(IWord::Root(RungFlavor::After))),
    ("-isysroot", Some(IWord::Sysroot)),
    ("-iframework", Some(IWord::Root(RungFlavor::Framework))),
];

/// Single-word flags allowed as they are.
const PLAIN_ALLOWED: &[&str] = &[
    "-ansi",
    "-pedantic",
    "-pedantic-errors",
    "-pthread",
    "-pipe",
    "-w",
    "-undef",
    "-nostdinc",
    "-nostdinc++",
    "-nostdlibinc",
    "-nobuiltininc",
    "-Qunused-arguments",
    "-integrated-as",
    "-no-integrated-as",
];

/// Clock macros (§2.2): never in the options, the source or a dependency.
pub const WALLCLOCK_MACRO_NAMES: [&str; 3] = ["__DATE__", "__TIME__", "__TIMESTAMP__"];

fn language_of_leaf(source: &str, cxx_driver: bool) -> Result<CcLang, String> {
    let ext = std::path::Path::new(source).extension().and_then(|e| e.to_str()).unwrap_or("");
    let lang = match ext {
        "c" if cxx_driver => CcLang::Cxx,
        "c" => CcLang::C,
        "cc" | "cp" | "cxx" | "cpp" | "CPP" | "c++" | "C" => CcLang::Cxx,
        "s" => CcLang::Asm,
        "S" | "sx" => CcLang::AsmCpp,
        _ => return Err(format!("{source} is not a C, C++ or assembler source")),
    };
    Ok(lang)
}

fn language_of_x(word: &str) -> Result<Option<CcLang>, String> {
    Ok(Some(match word {
        "none" => return Ok(None),
        "c" => CcLang::C,
        "c++" => CcLang::Cxx,
        "assembler" => CcLang::Asm,
        "assembler-with-cpp" => CcLang::AsmCpp,
        other => return Err(format!("-x {other} is not C, C++ or assembler")),
    }))
}

/// A `-f…` flag that may be cached.
fn f_flag_allowed(word: &str) -> bool {
    // Substrings that refuse a `-f` flag (hidden inputs, extra outputs, randomness).
    const REFUSED: [&str; 25] = [
        "profile",
        "coverage",
        "sanitize",
        "plugin",
        "module",
        "lto",
        "pch",
        "dump",
        "record",
        "time-",
        "xray",
        "stack-usage",
        "callgraph",
        "crash",
        "embed-offload",
        "depfile",
        "opt-info",
        "report",
        "save-",
        "apinotes",
        "session",
        "validate-ast",
        "=list=",
        "openmp-targets",
        "proc-stat",
    ];
    word.starts_with("-fno-") || REFUSED.iter().all(|bad| !word.contains(bad))
}

/// A `-g…` flag that may be cached.
fn g_flag_allowed(word: &str) -> bool {
    !["split-dwarf", "modules", "record", "embed-source"].iter().any(|bad| word.contains(bad))
}

/// True when a `-Wa,…` word is safe and deterministic to cache:
/// `-Wa,--noexecstack` (empty non-exec stack note) or a single validated
/// `-Wa,--debug-prefix-map=<from>=<to>` path mapping with no extra smuggled options.
pub(crate) fn wa_flag_allowed(word: &str) -> bool {
    if word == "-Wa,--noexecstack" {
        return true;
    }
    let Some(mapping) = word.strip_prefix("-Wa,--debug-prefix-map=") else {
        return false;
    };
    if mapping.contains(',') {
        return false;
    }
    matches!(mapping.split_once('='), Some((from, _to)) if !from.is_empty())
}

/// Derives GCC/Clang's default `-MD` depfile path when `-MF` is omitted:
/// replaces the last extension of `object`'s filename with `.d` (or appends `.d`).
fn default_md_depfile(object: &str) -> String {
    let slash = object.rfind('/');
    let leaf_start = slash.map_or(0, |idx| idx + 1);
    let leaf = &object[leaf_start..];
    if let Some(dot) = leaf.rfind('.').filter(|&pos| pos > 0) {
        format!("{}.d", &object[..leaf_start + dot])
    } else {
        format!("{object}.d")
    }
}

/// True when `-O…` is an optimisation level.
fn o_level(word: &str) -> bool {
    word.strip_prefix("-O").is_some_and(|rest| rest.len() <= 5 && rest.chars().all(|c| c.is_ascii_alphanumeric()))
}

/// The value of a flag given glued (`-Ifoo`) or as the next word (`-I foo`).
fn take_value(word: &str, flag: &str, words: &[String], at: &mut usize) -> Result<String, String> {
    if word.len() > flag.len() {
        return Ok(word[flag.len()..].trim_start_matches('=').to_string());
    }
    *at += 1;
    words.get(*at).cloned().ok_or_else(|| format!("{flag} has no value"))
}

/// Reads one compile line. `Err` says why the call is not cacheable.
pub fn read_cc_line(driver: &str, args: &[OsString]) -> Result<CcLine, String> {
    let mut words = Vec::with_capacity(args.len());
    for arg in args {
        words.push(arg.to_str().ok_or("an argument is not UTF-8")?.to_string());
    }
    let cxx_driver = matches!(driver, "c++" | "g++" | "clang++");
    let mut line = CcLine {
        tokens: Vec::new(),
        probe_words: Vec::new(),
        source: String::new(),
        object: String::new(),
        lang: CcLang::C,
        debug: false,
        depfile: None,
        dep_shape: Vec::new(),
        roots: Vec::new(),
        sysroot: None,
        forced: Vec::new(),
    };
    let mut compile = false;
    let mut objects = 0usize;
    let mut sources: Vec<(String, Option<CcLang>)> = Vec::new();
    let mut x_lang: Option<CcLang> = None;
    let mut arches = 0usize;
    let mut md = false;
    let mut at = 0usize;
    while at < words.len() {
        let word = words[at].clone();
        if WALLCLOCK_MACRO_NAMES.iter().any(|m| word.contains(m)) {
            return Err(format!("{word} uses a clock macro"));
        }
        if word.starts_with('@') {
            return Err("a response file is used".into());
        }
        if word.ends_with("=native") {
            return Err(format!("{word} depends on the build machine"));
        }
        if !word.starts_with('-') || word == "-" {
            if word == "-" {
                return Err("the source is stdin".into());
            }
            sources.push((word.clone(), x_lang));
            line.tokens.push(word.clone());
            line.probe_words.push(word);
            at += 1;
            continue;
        }
        // Words kept for the key and the probe (with their values).
        let mut kept: Vec<String> = vec![word.clone()];
        if word == "-c" {
            compile = true;
            at += 1;
            continue;
        } else if word.starts_with("-o") {
            line.object = take_value(&word, "-o", &words, &mut at)?;
            objects += 1;
            at += 1;
            continue;
        } else if word.starts_with("-M") {
            // The depfile family: never keyed as tokens, never given to the search-list probe.
            match word.as_str() {
                "-MD" => md = true,
                "-MP" => line.dep_shape.push(word.clone()),
                "-MMD" => return Err("-MMD leaves system headers out of the depfile".into()),
                w if w.starts_with("-MF") => {
                    if line.depfile.is_some() {
                        return Err("more than one -MF".into());
                    }
                    line.depfile = Some(take_value(w, "-MF", &words, &mut at)?);
                }
                w if w.starts_with("-MT") || w.starts_with("-MQ") => {
                    let flag = &w[..3];
                    let value = take_value(w, flag, &words, &mut at)?;
                    line.dep_shape.push(format!("{flag}{value}"));
                }
                other => return Err(format!("{other} is not a consistent depfile flag")),
            }
            at += 1;
            continue;
        } else if word.starts_with("-x") {
            let value = take_value(&word, "-x", &words, &mut at)?;
            x_lang = language_of_x(&value)?;
            kept = vec!["-x".into(), value];
        } else if word.starts_with("-I") {
            let dir = take_value(&word, "-I", &words, &mut at)?;
            if dir == "-" {
                return Err("-I- is not supported".into());
            }
            line.roots.push(LineRoot { dir: dir.clone(), kind: RungFlavor::Angle });
            kept = vec![format!("-I{dir}")];
        } else if word.starts_with("-F") {
            let dir = take_value(&word, "-F", &words, &mut at)?;
            line.roots.push(LineRoot { dir: dir.clone(), kind: RungFlavor::Framework });
            kept = vec![format!("-F{dir}")];
        } else if word.starts_with("-D") || word.starts_with("-U") {
            let flag = &word[..2];
            let value = take_value(&word, flag, &words, &mut at)?;
            kept = vec![format!("{flag}{value}")];
        } else if word.starts_with("-i") {
            let Some((flag, kind)) = I_FAMILY.iter().find(|(flag, _)| word.starts_with(flag)) else {
                return Err(format!("{word} is not on the allow-list"));
            };
            let Some(kind) = kind else {
                return Err(format!("{word} is not on the allow-list"));
            };
            let value = take_value(&word, flag, &words, &mut at)?;
            match kind {
                IWord::Forced => line.forced.push(value.clone()),
                IWord::Root(k) => line.roots.push(LineRoot { dir: value.clone(), kind: *k }),
                IWord::Sysroot => line.sysroot = Some(value.clone()),
            }
            kept = vec![flag.to_string(), value];
        } else if word == "--sysroot" || word.starts_with("--sysroot=") {
            let value = take_value(&word, "--sysroot", &words, &mut at)?;
            line.sysroot = Some(value.clone());
            kept = vec![format!("--sysroot={value}")];
        } else if word == "-target" {
            at += 1;
            let value = words.get(at).ok_or("-target has no value")?.clone();
            kept = vec![word.clone(), value];
        } else if word == "-arch" {
            at += 1;
            let value = words.get(at).ok_or("-arch has no value")?.clone();
            arches += 1;
            kept = vec![word.clone(), value];
        } else if word == "--param" {
            at += 1;
            let value = words.get(at).ok_or("--param has no value")?.clone();
            kept = vec![word.clone(), value];
        } else if word.starts_with("-g") {
            if !g_flag_allowed(&word) {
                return Err(format!("{word} is not on the allow-list"));
            }
            if word != "-g0" {
                line.debug = true;
            }
        } else if word.starts_with("-W") {
            if word.starts_with("-Wl,")
                || word.starts_with("-Wp,")
                || (word.starts_with("-Wa,") && !wa_flag_allowed(&word))
            {
                return Err(format!("{word} passes options past the compiler"));
            }
        } else if word.starts_with("-f") {
            if !f_flag_allowed(&word) {
                return Err(format!("{word} is not on the allow-list"));
            }
        } else if word.starts_with("-m") {
            if word == "-mllvm" {
                return Err("-mllvm is not on the allow-list".into());
            }
        } else if !(o_level(&word)
            || PLAIN_ALLOWED.contains(&word.as_str())
            || word.starts_with("-std=")
            || word.starts_with("-stdlib=")
            || word.starts_with("--target=")
            || word.starts_with("--param="))
        {
            return Err(format!("{word} is not on the allow-list"));
        }
        line.tokens.extend(kept.iter().cloned());
        line.probe_words.extend(kept);
        at += 1;
    }
    if !compile {
        return Err("not a -c compile".into());
    }
    if objects != 1 || line.object.is_empty() || line.object == "-" {
        return Err("not exactly one -o".into());
    }
    if [".gch", ".pch", ".pcm"].iter().any(|ext| line.object.ends_with(ext)) {
        return Err("precompiled header output is not cacheable".into());
    }
    let [(source, lang_at)] = sources.as_slice() else {
        return Err("not exactly one source".into());
    };
    if arches > 1 {
        return Err("a universal (multi -arch) build".into());
    }
    if !md && (line.depfile.is_some() || !line.dep_shape.is_empty()) {
        return Err("depfile flags are not consistent".into());
    }
    if md && line.depfile.is_none() {
        line.depfile = Some(default_md_depfile(&line.object));
    }
    if line.depfile.as_deref() == Some(line.object.as_str()) || line.object == *source {
        return Err("outputs overlap".into());
    }
    line.lang = match lang_at {
        Some(lang) => *lang,
        None => language_of_leaf(source, cxx_driver)?,
    };
    line.source = source.clone();
    Ok(line)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(driver: &str, words: &str) -> Result<CcLine, String> {
        let args: Vec<OsString> = words.split_whitespace().map(OsString::from).collect();
        read_cc_line(driver, &args)
    }

    #[test]
    fn nativecc_allow_list_accepts_a_cc_crate_line() {
        let got = line(
            "cc",
            "-O0 -ffunction-sections -fdata-sections -fPIC -g -gdwarf-2 -fno-omit-frame-pointer \
             --target=arm64-apple-macosx -mmacosx-version-min=11.0 -Wall -Wextra -I include -DFOO=1 \
             -o /t/out/x-foo.o -c src/foo.c",
        )
        .unwrap();
        assert_eq!(got.source, "src/foo.c");
        assert_eq!(got.object, "/t/out/x-foo.o");
        assert_eq!(got.lang, CcLang::C);
        assert!(got.debug);
        assert_eq!(got.depfile, None);
        assert_eq!(got.roots, vec![LineRoot { dir: "include".into(), kind: RungFlavor::Angle }]);
        assert!(!got.tokens.iter().any(|t| t == "-c" || t == "-o" || t.contains("x-foo.o")));
        assert!(got.tokens.contains(&"-Iinclude".to_string()));
    }

    #[test]
    fn nativecc_allow_list_refuses_hidden_inputs_and_odd_shapes() {
        for bad in [
            "-Wl,-rpath,x -c a.c -o a.o",
            "-Wp,-MD,x -c a.c -o a.o",
            "-fprofile-generate -c a.c -o a.o",
            "-fsanitize=address -c a.c -o a.o",
            "-fplugin=x.so -c a.c -o a.o",
            "-mllvm -x86-asm-syntax=intel -c a.c -o a.o",
            "-march=native -c a.c -o a.o",
            "-fmodules -c a.c -o a.o",
            "-flto -c a.c -o a.o",
        ] {
            assert!(line("cc", bad).is_err(), "{bad} was accepted");
        }
        let odd_shapes = [
            "-arch arm64 -arch x86_64 -c a.c -o a.o",
            "@args.rsp -c a.c -o a.o",
            "a.c -o a.o",
            "-c a.c b.c -o a.o",
            "-c a.c -o a.o -o b.o",
            "-c a.m -o a.o",
            "-x objective-c -c a.c -o a.o",
            "-include-pch x.pch -c a.c -o a.o",
            "-MMD -MF a.d -c a.c -o a.o",
            "-MF a.d -c a.c -o a.o",
            "-MT x -c a.c -o a.o",
            "-M -c a.c -o a.o",
            "-E a.c -o a.o",
            "-c - -o a.o",
            "-Xclang -load -c a.c -o a.o",
            "-B /x -c a.c -o a.o",
            "-gsplit-dwarf -c a.c -o a.o",
            "-frecord-command-line -c a.c -o a.o",
            "-ftime-trace -c a.c -o a.o",
            "-DSTAMP=__DATE__ -c a.c -o a.o",
            "-DT=__TIME__ -c a.c -o a.o",
            "-DT=__TIMESTAMP__ -c a.c -o a.o",
        ];
        let accepted: Vec<&str> = odd_shapes.into_iter().filter(|odd| line("cc", odd).is_ok()).collect();
        assert!(accepted.is_empty(), "accepted: {accepted:?}");
    }

    #[test]
    fn nativecc_allow_list_reads_languages_roots_and_depfiles() {
        let got = line("c++", "-MD -MF out/a.d -MT tgt -MP -iquote q -isystem s -idirafter late -c a.c -o a.o").unwrap();
        assert_eq!(got.lang, CcLang::Cxx, "a C++ driver compiles .c as C++");
        assert_eq!(got.depfile.as_deref(), Some("out/a.d"));
        assert_eq!(got.dep_shape, vec!["-MTtgt".to_string(), "-MP".to_string()]);
        assert!(!got.tokens.iter().any(|t| t.starts_with("-M") || t == "out/a.d" || t == "tgt"));
        let kinds: Vec<RungFlavor> = got.roots.iter().map(|r| r.kind).collect();
        assert_eq!(kinds, vec![RungFlavor::Quote, RungFlavor::System, RungFlavor::After]);
        assert_eq!(line("cc", "-c x.s -o x.o").unwrap().lang, CcLang::Asm);
        assert_eq!(line("cc", "-c x.S -o x.o").unwrap().lang, CcLang::AsmCpp);
        assert_eq!(line("cc", "-x c++ -c x.inc -o x.o").unwrap().lang, CcLang::Cxx);
        let sys = line("cc", "-isysroot /sdk -include pre.h -c a.c -o a.o").unwrap();
        assert_eq!(sys.sysroot.as_deref(), Some("/sdk"));
        assert_eq!(sys.forced, vec!["pre.h".to_string()]);
        let implicit_md = line("cc", "-MD -MP -c src/rdkafka.c -o out/rdkafka.o").unwrap();
        assert_eq!(implicit_md.depfile.as_deref(), Some("out/rdkafka.d"));
        assert_eq!(implicit_md.dep_shape, vec!["-MP".to_string()]);
        let implicit_pic = line("cc", "-MD -c src/a.c -o out/a.pic.o").unwrap();
        assert_eq!(implicit_pic.depfile.as_deref(), Some("out/a.pic.d"));
        let implicit_noext = line("cc", "-MD -c src/a.c -o out/a_obj").unwrap();
        assert_eq!(implicit_noext.depfile.as_deref(), Some("out/a_obj.d"));
    }

    #[test]
    fn nativecc_allow_list_accepts_validated_wa_debug_prefix_map_and_rejects_other_wa() {
        let empty_to = line("cc", "-Wa,--debug-prefix-map=/work/aws-lc-sys= -c asm/a.S -o out/a.o").unwrap();
        assert_eq!(empty_to.lang, CcLang::AsmCpp);
        assert!(empty_to.tokens.contains(&"-Wa,--debug-prefix-map=/work/aws-lc-sys=".to_string()));

        let mapped_to = line("cc", "-Wa,--debug-prefix-map=/work/aws-lc-sys=/wz-src -c asm/a.S -o out/a.o").unwrap();
        assert!(mapped_to.tokens.contains(&"-Wa,--debug-prefix-map=/work/aws-lc-sys=/wz-src".to_string()));

        let noexec = line("cc", "-Wa,--noexecstack -c asm/a.S -o out/a.o").unwrap();
        assert!(noexec.tokens.contains(&"-Wa,--noexecstack".to_string()));

        for bad in [
            "-Wa,-alh -c a.S -o a.o",
            "-Wa,--debug-prefix-map=/work=,-alh -c a.S -o a.o",
            "-Wa,--debug-prefix-map=/work -c a.S -o a.o",
            "-Wa,--debug-prefix-map==/wz -c a.S -o a.o",
            "-Wa,--debug-prefix-map= -c a.S -o a.o",
            "-Wa,--debug-prefix-map=/work=native -c a.S -o a.o",
            "-c a.c -o a.pch",
            "-c a.c -o a.gch",
            "-c a.c -o a.pcm",
        ] {
            assert!(line("cc", bad).is_err(), "{bad} should be rejected");
        }
    }
}
