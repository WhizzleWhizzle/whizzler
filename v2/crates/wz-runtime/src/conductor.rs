//! Clean-room conductor and depot runtime helpers (`sha256`, `driver_contract`, `env_registry`).
//!
//! Backs `whizzler-conductor` and `whizzler-depot` strictly on audited crates (`sha2`,
//! `blake3`) with zero legacy retired names or Forge-derived dependencies.

use std::ffi::OsStr;

/// Audited SHA-256 streaming wrapper (Apple CommonCrypto on macOS, `sha2::Sha256` elsewhere)
/// with length-prefixed `field(...)` framing.
pub mod sha256 {
    use crate::hash::Sha256Engine;

    /// Incremental SHA-256 digest state backed by CommonCrypto on macOS and `sha2::Sha256`
    /// elsewhere.
    #[derive(Clone, Default)]
    pub struct Sha256 {
        state: Sha256Engine,
    }

    impl Sha256 {
        pub fn new() -> Self {
            Self::default()
        }

        pub fn update(&mut self, bytes: &[u8]) {
            self.state.update(bytes);
        }

        /// Absorbs an explicit 64-bit little-endian byte count before the payload slice so
        /// consecutive fields cannot collide across boundaries.
        pub fn field(&mut self, value: impl AsRef<[u8]>) {
            let slice = value.as_ref();
            let prefix = (slice.len() as u64).to_le_bytes();
            self.state.update(&prefix);
            self.state.update(slice);
        }

        pub fn finish(self) -> [u8; 32] {
            self.state.finalize_into()
        }

        pub fn hex(self) -> String {
            crate::hash::hex(&self.finish())
        }
    }

    /// Formats arbitrary bytes as lowercase hexadecimal.
    pub fn hex(bytes: &[u8]) -> String {
        crate::hash::hex(bytes)
    }

    /// Computes the lowercase hexadecimal SHA-256 digest of `bytes`.
    pub fn hex_of(bytes: &[u8]) -> String {
        crate::hash::sha256_hex(bytes)
    }
}

/// Shared driver/conductor artifact-path, FNV-1a berth hashing, and `-Zthreads` helpers.
///
/// Canonical definitions live in [`crate::driver_contract`].
pub mod driver_contract {
    pub use crate::driver_contract::{
        DELTA_DIR_NAME, delta_dir_for, fnv1a64, hashed_delta_dir_for, path_hash64,
        pruned_incremental_dir, wants_parallel_frontend, wants_parallel_frontend_with_env,
    };
}

/// Clean-room conductor/depot/compiler environment registry (`whizzler help env` and cache keys).
pub mod env_registry {
    use super::OsStr;

    /// Classification of how a registered `WHIZZLER_*` variable affects build outputs.
    #[derive(Debug, Hash, Eq, PartialEq, Copy, Clone)]
    pub enum EnvClass {
        /// Can change compiled output; MUST fold into depot and unit cache keys.
        AffectsCodegen,
        /// Controls driver/depot behavior only; not part of codegen output itself.
        DriverOnly,
        /// Pure diagnostics/logging/verification; excluded from build-shaping cache keys.
        Diagnostic,
    }

    /// Set of subsystems that consult a registered `WHIZZLER_*` variable.
    #[derive(Debug, Hash, Eq, PartialEq, Copy, Clone)]
    pub struct Readers {
        bits: u8,
    }

    impl Readers {
        pub const DRIVER: Self = Self { bits: 0b0000_0001 };
        pub const COMPILER: Self = Self { bits: 0b0000_0010 };
        pub const STORE: Self = Self { bits: 0b0000_0100 };
        pub const BUILD: Self = Self { bits: 0b0000_1000 };
        pub const BUILD_TIME: Self = Self::BUILD;
        pub const TEST: Self = Self { bits: 0b0001_0000 };
        pub const TESTS: Self = Self::TEST;

        /// Combines two subsystem masks.
        pub const fn union(self, other: Self) -> Self {
            Self {
                bits: self.bits | other.bits,
            }
        }

        /// Returns `true` when every subsystem flag in `other` is present in `self`.
        pub const fn contains(self, other: Self) -> bool {
            (self.bits & other.bits) == other.bits
        }
    }

    /// Metadata record describing one registered `WHIZZLER_*` environment variable.
    #[derive(Debug, Eq, PartialEq, Copy, Clone)]
    pub struct EnvVar {
        pub name: &'static str,
        pub doc: &'static str,
        pub class: EnvClass,
        pub lto_cache_safe: bool,
        pub readers: Readers,
    }

    /// Authoritative clean-room registry of `WHIZZLER_*` environment variables.
    ///
    /// Derived directly from the single canonical table in [`crate::env_registry`] so
    /// `EnvRegistry::global()` and `conductor::env_registry::REGISTRY` cannot drift.
    pub const REGISTRY: &[EnvVar] = &crate::env_registry::CONDUCTOR_REGISTRY_STORAGE;

    /// Looks up a registered variable by exact name.
    pub fn lookup(name: &str) -> Option<&'static EnvVar> {
        let index = REGISTRY.iter().position(|entry| entry.name == name)?;
        REGISTRY.get(index)
    }

    /// Returns the cache-key class of a registered variable, if present.
    pub fn class_of(name: &str) -> Option<EnvClass> {
        Some(lookup(name)?.class)
    }

    /// Reports whether `name` is registered with [`EnvClass::AffectsCodegen`].
    pub fn affects_codegen(name: &str) -> bool {
        matches!(class_of(name), Some(EnvClass::AffectsCodegen))
    }

    /// Evaluates an off-by-default flag: only unset, empty, or `"0"` disable it.
    pub fn flag_is_on(value: Option<&OsStr>) -> bool {
        match value {
            None => false,
            Some(raw) if raw.is_empty() => false,
            Some(raw) => raw != OsStr::new("0"),
        }
    }

    /// Evaluates an on-by-default flag: only an explicit `"0"` disables it.
    pub fn default_on_flag_is_on(value: Option<&OsStr>) -> bool {
        !matches!(value, Some(raw) if raw == OsStr::new("0"))
    }

    /// Reads `name` from the process environment using off-by-default semantics.
    pub fn env_flag(name: &str) -> bool {
        let current = std::env::var_os(name);
        flag_is_on(current.as_deref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sha2::Digest as _;

    #[test]
    fn registry_has_unique_names_and_zero_internal_prefix() {
        assert_eq!(env_registry::REGISTRY.len(), 103);
        for (i, a) in env_registry::REGISTRY.iter().enumerate() {
            assert!(
                !a.name.starts_with("__WHIZZLER_"),
                "internal variable leaked into REGISTRY: {}",
                a.name
            );
            for b in &env_registry::REGISTRY[i + 1..] {
                assert_ne!(a.name, b.name, "duplicate registry entry: {}", a.name);
            }
        }
    }

    #[test]
    fn registry_lookups_and_reader_masks_match_contract() {
        use env_registry::{EnvClass, Readers};

        assert_eq!(Readers::BUILD_TIME, Readers::BUILD);
        assert_eq!(Readers::TESTS, Readers::TEST);

        let ds = Readers::DRIVER.union(Readers::STORE);
        assert!(ds.contains(Readers::DRIVER));
        assert!(ds.contains(Readers::STORE));
        assert!(!ds.contains(Readers::COMPILER));
        assert!(!ds.contains(Readers::BUILD));
        assert!(!ds.contains(Readers::TEST));
        assert!(Readers::DRIVER.contains(Readers::DRIVER));

        let home = env_registry::lookup("WHIZZLER_HOME").expect("WHIZZLER_HOME present");
        assert_eq!(home.class, EnvClass::DriverOnly);
        assert_eq!(home.readers, ds);
        assert!(home.lto_cache_safe);

        let opt = env_registry::lookup("WHIZZLER_OPT_LEVEL").expect("WHIZZLER_OPT_LEVEL present");
        assert_eq!(opt.class, EnvClass::AffectsCodegen);
        assert_eq!(opt.readers, Readers::COMPILER);
        assert!(!opt.lto_cache_safe);

        assert_eq!(env_registry::class_of("WHIZZLER_OPT_LEVEL"), Some(EnvClass::AffectsCodegen));
        assert_eq!(env_registry::class_of("WHIZZLER_EXPLAIN"), Some(EnvClass::Diagnostic));
        assert_eq!(env_registry::class_of("WHIZZLER_LIVE_TRACE"), Some(EnvClass::Diagnostic));
        assert_eq!(env_registry::class_of("WHIZZLER_NO_SUCH_VAR"), None);

        assert!(env_registry::affects_codegen("WHIZZLER_OPT_LEVEL"));
        assert!(env_registry::affects_codegen("WHIZZLER_LTO"));
        assert!(!env_registry::affects_codegen("WHIZZLER_HOME"));
        assert!(!env_registry::affects_codegen("WHIZZLER_VERIFY"));
        assert!(!env_registry::affects_codegen("WHIZZLER_NO_SUCH_VAR"));
    }

    #[test]
    fn flag_helpers_preserve_exact_semantics() {
        let on = |s: &str| env_registry::flag_is_on(Some(OsStr::new(s)));
        let def_on = |s: &str| env_registry::default_on_flag_is_on(Some(OsStr::new(s)));

        assert!(!env_registry::flag_is_on(None));
        assert!(!on(""));
        assert!(!on("0"));
        assert!(on("1"));
        assert!(on("false"));
        assert!(on("00"));
        assert!(on(" 0"));

        assert!(env_registry::default_on_flag_is_on(None));
        assert!(def_on(""));
        assert!(!def_on("0"));
        assert!(def_on("1"));
        assert!(def_on("false"));

        #[cfg(windows)]
        {
            use std::ffi::OsString;
            use std::os::windows::ffi::OsStringExt;
            let non_utf8 = OsString::from_wide(&[0xD800]);
            assert!(env_registry::flag_is_on(Some(non_utf8.as_os_str())));
            assert!(env_registry::default_on_flag_is_on(Some(non_utf8.as_os_str())));
        }

        #[cfg(unix)]
        {
            use std::ffi::OsString;
            use std::os::unix::ffi::OsStringExt;
            let non_utf8 = OsString::from_vec(vec![0xFF, 0xFE]);
            assert!(env_registry::flag_is_on(Some(non_utf8.as_os_str())));
            assert!(env_registry::default_on_flag_is_on(Some(non_utf8.as_os_str())));
        }

        assert!(!env_registry::env_flag("__WZ_UNSET_FLAG_CONTRACT_CHECK"));
    }

    #[test]
    fn sha256_field_framing_and_hex_helpers_match_contract() {
        assert_eq!(
            sha256::hex_of(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256::hex_of(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(sha256::hex(b"\x00\x0a\xff"), "000aff");

        // Exact framing: 8-byte LE length prefix immediately followed by value bytes (no tag).
        let mut framed = sha256::Sha256::new();
        framed.field(b"abc");
        let mut raw = sha2::Sha256::new();
        raw.update(3u64.to_le_bytes());
        raw.update(b"abc");
        let expected: [u8; 32] = raw.finalize().into();
        assert_eq!(framed.clone().finish(), expected);
        assert_eq!(framed.hex(), sha256::hex(&expected));

        // Boundary collision resistance between adjacent length-prefixed fields.
        let mut f1 = sha256::Sha256::new();
        f1.field("a");
        f1.field("bc");
        let mut f2 = sha256::Sha256::new();
        f2.field("ab");
        f2.field("c");
        assert_ne!(f1.finish(), f2.finish());

        // `update` matches one-shot `hex_of`.
        let mut stream = sha256::Sha256::new();
        stream.update(b"a");
        stream.update(b"bc");
        assert_eq!(stream.hex(), sha256::hex_of(b"abc"));
    }

    #[test]
    fn delta_dir_and_fnv1a64_and_parallel_frontend_match_contract() {
        use std::path::{Path, PathBuf};
        assert_eq!(
            driver_contract::delta_dir_for(Path::new("/w/target/debug/deps/app-1a2b")),
            PathBuf::from("/w/target/debug/.whizzler-delta")
        );
        assert_eq!(
            driver_contract::delta_dir_for(Path::new("/w/target/debug/examples/demo")),
            PathBuf::from("/w/target/debug/.whizzler-delta")
        );
        assert_eq!(
            driver_contract::delta_dir_for(Path::new("/w/target/debug/incremental/app")),
            PathBuf::from("/w/target/debug/.whizzler-delta")
        );
        assert_eq!(
            driver_contract::delta_dir_for(Path::new("/w/target/debug/build/pkg/h123/out/app")),
            PathBuf::from("/w/target/debug/.whizzler-delta")
        );
        assert_eq!(
            driver_contract::delta_dir_for(Path::new("/w/target/debug/app")),
            PathBuf::from("/w/target/debug/.whizzler-delta")
        );
        assert_eq!(driver_contract::fnv1a64(b""), 0xcbf2_9ce4_8422_2325);
        assert_eq!(driver_contract::fnv1a64(b"foobar"), 0x8594_4171_f739_67e8);
        assert!(driver_contract::wants_parallel_frontend(&[
            "-Zthreads=4".to_string()
        ]));
        assert!(driver_contract::wants_parallel_frontend(&[
            "-Z".to_string(),
            "threads=2".to_string(),
        ]));
        assert!(!driver_contract::wants_parallel_frontend(&[
            "-Zthreads=4".to_string(),
            "-Zthreads=1".to_string()
        ]));
        assert!(!driver_contract::wants_parallel_frontend(&[
            "--".to_string(),
            "-Zthreads=4".to_string(),
        ]));
    }
}
