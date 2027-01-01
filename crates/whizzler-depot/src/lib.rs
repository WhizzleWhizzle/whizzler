//! The whizzler depot: the content-addressed build cache of the whizzler toolchain.
//!
//! The public API is re-exported here; see the design's D2.2 for the contract.

mod cast;
mod cow;
mod cow_dir;
mod edition;
mod fault;
mod fsguard;
mod hexkey;
mod hoard;
mod latch;
mod layout;
mod ledger;
mod notices;
mod pgo;
mod pinbook;
mod relay;
mod restock;
mod sickbay;
mod squeeze;
mod upkeep;
mod whereabouts;
mod yields;

#[cfg(test)]
mod testkit;

pub use cast::{
    build_env_names, dep_info_inputs, frozen_roots, hot_shape_print, listed_test_metadata, listed_units,
    listing_reports_compile, listing_stderr_excerpt, prewarm_exe_identity, run_cast_recorder, script_link_feeds,
    script_watches, CargoFacts, CastPlan, CastRecording, CastRequest, CastTry, HotShapeFacts, ListedBuildScript,
    ListedHarness, ListedTestMeta, ListedUnit, Lister, NoopSealCapture, ScriptWatch, UnitRole, LISTING_ONLY_ENV,
};
pub use cow::{
    bytecopy_into, clones_switched_off, duplicate_into, frozen_exec_leaf, hardlink_deps_enabled, readonly_dep_leaf,
    stage_for_shelve, try_reflink_into, Duplication,
};
pub use edition::{claim_root_dir, inspect_root, RootState, EDITION, EDITION_AREA, EDITION_MARKER, EDITION_TEXT};
pub use fault::{DepotError, DepotResult, IntegrityFault, PinFault};
pub use fsguard::{
    after_mkparents, artifact_stamp, artifact_stamp_if_file, hard_link_count, has_quiesced, iec_size, mint_owner_dirs,
    mint_owner_file, open_unfollowed, reclaimable_bytes, refresh_mtime, same_file_identity, scratch_twin,
    straddles_devices, swap_in_owner_file, swap_in_owner_note, unix_now, unlink_readonly_preserving_links,
    verify_on_read_requested, InodeStamp,
};
pub use hexkey::{digest_file, hash_of_bytes, HexKey};
pub use hoard::{ObjectForm, PutReceipt};
pub use latch::{Latch, LatchKind};
pub use layout::{plugin_object_path, Depot, DepotOptions};
pub use ledger::{
    FoundUnit, Payload, UnitOutput, UnitRecord, UnitScan, UnitSource, UnitSpot, WriteOutcome, INLINE_PACKED_LIMIT_BYTES,
    INLINE_RAW_LIMIT_BYTES, UNIT_RECORD_LIMIT_BYTES,
};
pub use notices::{route_notices, warn_legacy_settings_once, EXDEV_TAG};
pub use pgo::{PgoEntry, PGO_EXT, PGO_INDEX_LEAF};
pub use pinbook::{
    absolutise_cli_path, absolutise_under_home, expand_pin_value, load_pins_lenient, load_pins_strict, pin_book_path,
    save_pins, PinBook, PIN_BOOK_FILE, PIN_BOOK_LIMIT_BYTES,
};
pub use relay::{
    upstream_from_env, Fetched, HttpMirror, ShareServer, Upstream, SHARE_DEFAULT_BIND, RELAY_SLOT_LIMIT,
};
pub use restock::{PendingPlacement, Placed};
pub use upkeep::measure_footprint;
pub use upkeep::{
    auto_cap_bytes_for_volume, auto_trim_due, format_cap_policy, mark_auto_trim_ran, mark_sweep_ran, parse_cap_spec,
    resolve_depot_cap, serialize_cap_policy, sweep_due, sweep_has_candidates, sweep_profile_dir, sweep_stamp_path,
    AreaCheck, AuditMode, AuditProblem,
    AuditReason, AuditReport, AuditResult, CapOrigin, Count, DepotCapPolicy, DiskBudget, DoctorReport, Footprint,
    OrphanWorktreeSummary, ResolvedCap, Survey, SweepPlan, SweepReport, Tally, TrimPlan, TrimReport,
    AUTO_CAP_FALLBACK_BYTES, AUTO_CAP_MAX_BYTES, AUTO_CAP_MIN_BYTES, AUTO_TRIM_COOLDOWN, ENV_STORE_MAX_SIZE,
    ENV_TARGET_SWEEP, SWEEP_COOLDOWN, SWEEP_GRACE,
};
pub use whereabouts::{
    claim_root, handed_root, home_base, home_base_with, home_depot_path, legacy_settings_file, locate_root,
    locate_root_with, ClaimedRoot, RootChoice, RootOrigin, HOME_DEPOT_LEAF, ROOT_HANDOFF_VAR,
};
pub use yields::{
    materialize_build_script_shim, read_build_script_shim, run_build_script_shim, wears_shim, wrap_build_script,
    ShimOutcome,
};
