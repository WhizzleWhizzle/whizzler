//! Cooperative updates for a running dev build. The `modules` feature
//! supports a Rust file or a local library with an owned text interface.
//! Keep application state in the caller. Each call takes a snapshot of the
//! current module so a save can never replace code halfway through a call.

#![deny(unsafe_code)]

mod functions;
pub use functions::Scalar;

#[cfg(any(unix, windows))]
pub mod channel;
#[cfg(any(unix, windows))]
pub use channel::{LiveListener, LiveStream};
pub mod checkpoint;
pub use checkpoint::Checkpoint;
#[cfg(any(unix, windows))]
pub mod handoff;
#[cfg(any(unix, windows))]
pub use handoff::{DrainSignal, HandoffSession, inherited_tcp_listener};
#[cfg(any(unix, windows))]
mod session;
#[cfg(any(unix, windows))]
#[doc(hidden)]
pub use session::Session;

#[cfg(feature = "modules")]
mod rich;
#[cfg(feature = "modules")]
pub use rich::LiveModule;

/// Define a module of reloadable scalar functions in `src/hot.rs`.
///
/// ```ignore
/// whizzler_live::hot! {
///     pub fn step(n: i64) -> i64 { n + 1 }
///     pub fn active(n: i64) -> bool { n > 0 }
/// }
/// ```
///
/// Run from the package directory with `whizzler live --hot`. Edits may
/// change function bodies, keeping their names, visibility and types.
/// Use primitive integers through 64 bits, bool, f32 and f64. Functions
/// must be self-contained and free of side effects. Outside a session the
/// original Rust bodies run natively. Release builds omit the dispatch.
#[macro_export]
macro_rules! hot {
    ($( $vis:vis fn $name:ident ( $( $arg:ident : $ty:ident ),* $(,)? ) -> $ret:ident $body:block )+) => {
        #[cfg(all(any(unix, windows), debug_assertions))]
        static __WHIZZLER_LIVE: $crate::Session = $crate::Session::new(
            ::core::env!("CARGO_MANIFEST_DIR"),
            ::core::file!(),
            ::core::include_bytes!("hot.rs"),
            &[$(::core::concat!("__wz_live.", ::core::stringify!($name), ".", ::core::stringify!($vis),
                $(".", ::core::stringify!($ty),)* ".to.", ::core::stringify!($ret))),+],
        );

        $(
            const _: () = {
                fn scalar<T: $crate::Scalar>() {}
                $(let _ = scalar::<$ty>;)*
                let _ = scalar::<$ret>;
            };

            #[forbid(unsafe_code)]
            $vis fn $name( $( $arg: $ty ),* ) -> $ret {
                #[cfg(all(any(unix, windows), debug_assertions))]
                if let ::core::option::Option::Some(value) = __WHIZZLER_LIVE.call::<$ret>(
                    ::core::concat!("__wz_live.", ::core::stringify!($name), ".", ::core::stringify!($vis),
                        $(".", ::core::stringify!($ty),)* ".to.", ::core::stringify!($ret)),
                    &[$(<$ty as $crate::Scalar>::to_interp($arg)),*],
                ) {
                    return value;
                }
                $body
            }
        )+
    };
}
