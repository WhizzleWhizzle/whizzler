# Extended Floating Point (`f16` & `f128`)

## Current Representation & Target Capabilities

`wz-ir` models half-precision and quad-precision scalar types as `TypeId::F16` and `TypeId::F128` (and `LaneType::F16` for vector lane descriptors), and `wz-mir` maps Rust `f16`/`f128` types to them during lowering.

In `WzCodegenBackend::target_config` ([`v2/crates/wz-mir/src/driver.rs`](../v2/crates/wz-mir/src/driver.rs)), the v2 backend reports all extended-float reliability flags to `rustc` as `false`:

- `has_reliable_f16: false`
- `has_reliable_f16_math: false`
- `has_reliable_f16b: false`
- `has_reliable_f128: false`
- `has_reliable_f128_math: false`

---

## Backend Support & Fail-Closed Behavior

- **AArch64 ([`v2/crates/wz-arm64/`](../v2/crates/wz-arm64)):** Lowers scalar **`f16` (`TypeId::F16`)** natively on base ARMv8.0-A (no `FEAT_FP16` required): `f16` loads/stores (`ldrh`/`strh`), register moves, `f16` ABI argument/return registers (`v0..=v7`, 2-byte Darwin stack slots), constant materialization, `f16`↔`f32`/`f64`/integer conversions via `fcvt`, and `f16` arithmetic/comparisons promoted through `f32`/`f64` `fcvt` (allowing crates such as `rustc_proc_macro` and `half` to compile natively under `WHIZZLER_STRICT=1`). Scalar **`f128`** and **`LaneType::F16` SIMD vectors** remain fail-closed (`CodegenError::unsupported(...)`).
- **x86-64 ([`v2/crates/wz-x86_64/`](../v2/crates/wz-x86_64)):** Rejects scalar `f16`, scalar `f128`, and `LaneType::F16` SIMD lanes fail-closed with `CodegenError::unsupported(...)` so `whizzler` falls back cleanly to LLVM (or fails loudly under `WHIZZLER_STRICT=1`).

> Native `FEAT_FP16` arithmetic instructions, scalar `f128` software/hardware lowering, x86-64 `f16` lowering, and vector `LaneType::F16` intrinsics are **not** implemented in Whizzler v2 today.

---

## Testing

Run the workspace test suite or exercise both machine backends directly:

```sh
cargo test --workspace --locked
cargo test -p wz-arm64 -p wz-x86_64 --locked
```
