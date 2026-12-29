//! Standalone rustc wrapper used only by the private Cargo build. Cargo
//! runs build scripts and compiles all proc macros and dependencies. Keep
//! its real binary as a validation build, then link one additional image
//! with that exact invocation's environment, paths, flags and externs.
use std::{
    env, fs, io,
    os::unix::process::CommandExt,
    path::PathBuf,
    process::{Command, ExitCode},
};

fn main() -> io::Result<ExitCode> {
    let mut args = env::args_os().skip(1);
    let compiler = args
        .next()
        .ok_or_else(|| io::Error::other("missing rustc"))?;
    let mut args: Vec<_> = args.collect();
    let marker =
        env::var_os("WZ_IMAGE_MARKER").ok_or_else(|| io::Error::other("missing image key"))?;
    // Cargo can append lint flags and dependency search paths after
    // the arguments supplied to cargo rustc.
    let compile = || {
        if let Some(analyzer) = env::var_os("WZ_IMAGE_ANALYZER") {
            let mut cmd = Command::new(analyzer);
            cmd.arg("--live-analysis").arg(&compiler);
            cmd
        } else {
            Command::new(&compiler)
        }
    };
    let Some(index) = args.iter().position(|arg| arg == &marker) else {
        return Err(compile().args(args).exec());
    };
    args.remove(index);
    if !Command::new(&compiler).args(&args).status()?.success() {
        return Ok(ExitCode::FAILURE);
    }

    let dir = env::current_exe()?.parent().unwrap().to_owned();
    let source = PathBuf::from(env::var_os("WZ_IMAGE_ROOT").unwrap());
    let shadow = PathBuf::from(env::var_os("WZ_IMAGE_SOURCE").unwrap());
    let mut replacement = compile();
    replacement.env("WZ_NATIVE_IMAGE", "1");
    let mut bin = false;
    let mut root = false;
    let mut args = args.into_iter();
    while let Some(arg) = args.next() {
        let value = arg.to_str().unwrap_or_default();
        match value {
            "--crate-type" => {
                if args.next().as_deref() != Some("bin".as_ref()) || bin {
                    return Err(io::Error::other("unexpected Cargo crate type"));
                }
                bin = true;
            }
            "--out-dir" | "--emit" | "--error-format" | "--json" | "-o" => {
                args.next();
            }
            "-C" | "--codegen" => {
                let flag = args
                    .next()
                    .ok_or_else(|| io::Error::other("missing codegen flag"))?;
                if !matches!(
                    flag.to_string_lossy().split('=').next(),
                    Some("incremental" | "extra-filename" | "metadata" | "split-debuginfo")
                ) {
                    replacement.arg(arg).arg(flag);
                }
            }
            _ if value.starts_with("--emit=")
                || value.starts_with("--error-format=")
                || value.starts_with("--json=") => {}
            _ if value.ends_with(".rs")
                && fs::canonicalize(&arg).ok().as_ref() == Some(&source) =>
            {
                root = true;
                replacement.arg(&shadow);
            }
            _ => {
                replacement.arg(arg);
            }
        }
    }
    if !bin || !root || shadow.parent() != source.parent() {
        return Err(io::Error::other("unexpected Cargo image target"));
    }
    // Do not let Cargo reuse a product of the bin as a cdylib (or vice versa).
    let product = dir.join("image").with_extension(env::consts::DLL_EXTENSION);
    fs::hard_link(dir.join("image-source"), &shadow)?;
    let status = replacement
        .args([
            "--crate-type=cdylib",
            "--emit=link",
            "--cap-lints=allow",
            "-Cpanic=unwind",
        ])
        .arg("--cfg")
        .arg(env::var_os("WZ_IMAGE_CFG").unwrap())
        .arg("--extern")
        .arg(format!(
            "wz_native_guest={}",
            dir.join("guest/libwz_native_guest.rlib").display()
        ))
        .arg(format!(
            "-Cincremental={}",
            dir.join("image.incremental").display()
        ))
        .arg("-o")
        .arg(&product)
        .status();
    fs::remove_file(&shadow)?;
    Ok(if status?.success() && product.is_file() {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}
