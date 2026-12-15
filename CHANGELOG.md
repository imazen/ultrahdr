# Changelog

[![commits since latest release](https://img.shields.io/github/commits-since/imazen/ultrahdr/latest?style=flat-square)](https://github.com/imazen/ultrahdr/releases)

All notable changes to the two crates and shared tooling are documented here.

## [Unreleased]

### QUEUED BREAKING CHANGES

- Remove the `ultrahdr-rs` compatibility stub for the old `ffi-tests` feature in a future breaking release.

## ultrahdr-core

### [0.7.0]

#### Breaking changes

- Align the public pixel and gain-map types with zenpixels 0.6 and zencodec 0.2.
  The existing type aliases now refer to `PixelBuf`, `PixelView`, `PixelViewMut`,
  `SampleLayout`, `Primaries`, and `Transfer`. Use views and image specs for
  pixel access and supply an HLG mode when selecting the HLG transfer function.
- Gain-map metadata carries exact rational values and is no longer `Copy`.
  Use its checked constructors and accessors, and borrow or explicitly clone it.
- With `tonemap-bt2446a`, use `measure_content_light_level` and `measure_peak`
  with an explicit diffuse-white anchor and optional HLG rendering parameters.
  MaxRGB uses native primaries and luminance uses BT.2020 working RGB.

#### Fixed

- Shepard gain-map reconstruction interpolates the encoded samples before
  applying gain on odd-sized images. Batch, row, and streaming reconstruction
  share the zenpixels-convert implementation (#42).
- Computed gain-map metadata now describes the quantization grid actually used
  by the batch, row, and streaming encoders (#33). Affected files encoded by
  0.6.0 or earlier can render too dark. Re-encode from the original HDR source
  to recover the correct rendition when the stored grid was wrong.
- HDR reconstruction preserves straight alpha, uses negative weights for HDR
  bases, and bypasses gain and offset at the base endpoint. A single-channel
  map can drive the separate RGB gain parameters independently. Row and
  streaming decoders also accept linear RGBA rows.
- Apple MakerNote and binary-plist parsing now use zenmeta. Existing Ultra HDR
  Apple types, entry points, and compatibility behavior are retained, with
  checked offsets and limits on value expansion.

#### Added

- `compute_gainmap_content_fit` measures the gain range within configured
  bounds and uses it to select the quantization grid. The original
  `compute_gainmap` continues to use the configured grid.
- `tonemap_image_to_srgb8_with_stop` checks for cancellation between rows.
- Pixel-plane access supports banded buffers as well as contiguous buffers.
- All packed pixel/color conversions (`compute_gainmap`, `apply_gainmap`,
  `tonemap_image_to_srgb8`, and `AdaptiveTonemapper`) now delegate directly to
  `zenpixels-convert` (row-streaming `RowPlan` / `PixelPlan`), removing all
  hand-rolled pixel unpack/pack, transfer, gamut, alpha, and `f16` loops and
  dropping the optional `half` dependency from `ultrahdr-core` (the `f16`
  feature gate is preserved). Supported inputs now include `RGB10A2`
  (PQ/HLG/Linear/sRGB), `RGBF32`, 16-bit integer (`RGB16`, `RGBA16`, `BGR*`,
  `RGBX*`, `U10_LSB`, `U12_LSB`, `P010` interleaved, `RGB565`), 8-bit
  `BGRA8`/`BGR8`/`RGBX8`/`BGRX8`, grayscale + alpha (`GRAY*`, `GRAYA*`),
  narrow studio range, wide-gamut/custom primaries (`AdobeRgb`, `DciP3`,
  `ColorSpace::RgbCustom`), and natively substitutable matrix+TRC ICC profiles.
  Also fixes pre-existing bugs where `apply_gainmap` ignored `Transfer::Srgb`
  on `GRAY8` and `tonemap_image_to_srgb8` applied a spurious BT.2020→BT.709
  matrix to linear inputs.
- `pixel_buffer_from_planar` and `pixel_buffer_from_planar_with_stop` for
  multi-plane `PlanarView` inputs (`P010` PQ/HLG, `NV12`, planar YCbCr/RGB,
  and monochrome), outputting BT.2408-anchored linear `RGBAF32`.
- Explicit color validation refuses `ColorSpace::Untagged`,
  `Primaries::Unknown`, `Transfer::Unknown`, unspecified YCbCr matrices, and
  non-substitutable LUT ICC profiles rather than silently assuming color
  semantics; `descriptor_for` now sets `ColorSpace::Gray` for `GrayAlpha` and
  `AlphaMode::Undefined` for `RGBX`/`BGRX` padding layouts.

### [0.6.0] - 2026-07-24

First publish since 0.5.0. Drafted incrementally since 2026-06-23 (Cargo.toml
was pre-bumped to 0.6.0 then, `cargo publish` never ran); everything below
through this section ships together now, including the f16-gating and
`wide`-removal work that was still sitting under `[Unreleased]`.

#### QUEUED BREAKING CHANGES
<!-- Breaking changes queued for the next major (or minor for 0.x) release.
     Batch them here instead of shipping piecemeal. -->
- Move `gainmap::apply_simd` module to `pub(crate)` (6 items: 3 in submodule + 3 flat `gainmap::apply_gain_row_*` re-exports). Zero external consumers per the 2026-06-11 ablation (`docs/public-api/ABLATION-ultrahdr-core.md`); high-level `apply_gainmap` / `apply_gainmap_slice` cover every public use.
- Move `metadata::bplist` module to `pub(crate)` (10 items: `PlistValue` enum + `parse_bplist`). Apple plist parsing is an implementation detail of `metadata::apple::parse_apple_makernote`; zero external consumers per the same ablation.
- f16 pixel support is now gated behind the new default-off `f16` feature. In a default build, `HdrOutputFormat::LinearF16` is no longer compiled (it leaves the default public-API surface) and `RgbaF16`/`RgbF16` input is rejected with `Error::UnsupportedFormat` instead of decoded. Enable `features = ["f16"]` to restore the previous behavior. Queued because removing the `LinearF16` variant from the default surface is a semver break.

#### Added
- `f16` Cargo feature (default-off) — gates f16 (IEEE 754 half-precision) pixel I/O (`RgbaF16`/`RgbF16` input) and the `HdrOutputFormat::LinearF16` decode output via the `half` crate. `half` is now an **optional** dependency with `default-features = false`, keeping the `--no-default-features --features f16` build no_std-clean (`half`'s `std` folds into the crate's `std` feature). Without the feature, f16 input formats are rejected with a loud `Error::UnsupportedFormat` rather than silently decoded to black.

#### Removed
- Dropped the unused `wide` dependency. Explicit SIMD is provided by `magetypes` (`gainmap::apply_simd`, behind the `simd` feature); `wide` was declared in the manifest but never referenced in source.

#### Changed
- Bumped `zenpixels-convert` to `>=0.2.16, <0.3` (was pinned to an unpublished git rev) now that 0.2.16 is on crates.io.

### [0.6.0-draft] - 2026-06-23 (folded into 0.6.0 above)

#### Breaking changes
- `Result<T>` now carries a source location: `Result<T, whereat::At<Error>>` (was `Result<T, Error>`), for server-side error stack traces. Match the inner error with `e.error()` (borrow) or `e.decompose().0` (owned); read the capture site with `e.location()`. The bare `Error` type is unchanged, so `#[from] ultrahdr_core::Error` keeps working. `ultrahdr-rs` is instrumented in lockstep. (commit 813ec59)

#### Added
- `color::audited` — production-recommended HDR→SDR primitives behind the new `tonemap-bt2446a` Cargo feature (default-off). Re-exports `Bt2446A` (ITU-R BT.2446 Method A tone curve), `CllMeasure` + `LightLevelMethod` (`measure_max` peak measurement), `ContentLightLevel`, and `DiffuseWhite` from `zenpixels-convert::hdr`. Empirical basis: the 2026-06-22 audited HDR→SDR shootout (76 imazen-26 samples × 20 curves × 4 peak methods) — `Bt2446A` wins mean ΔE2000 by 2-5× over every channel-independent curve tested; `measure_max` wins 3 of 6 ranking criteria including `pct_above_de5` by 11 % over the closest alternative. See `zen/zentone/benchmarks/shootout_2026-06-22_findings_v2.md`. Default-off because `zenpixels-convert` brings `archmage` / `magetypes` / `garb` / `libm` beyond the crate's minimal-deps mandate. (commit 2449aeda)
- Crate root re-exports for `Bt2446A`, `CllMeasure`, `LightLevelMethod`, `ContentLightLevel`, `DiffuseWhite` under the same feature gate, so consumers can `use ultrahdr_core::Bt2446A;` directly. (commit 2449aeda)
- `metadata::apple` — Apple iOS MakerNote HDR headroom parser. Extracts `0x21 HDRHeadroom`, `0x30 HDRGain`, `0x0a HDRImageType` (per exiftool `Apple.pm`) from EXIF TIFF bytes, computes HDR headroom via the Apple stops formula, and maps to `GainMapMetadata` (`from_apple_headroom`). Validated against 49 real iPhone 8/13/16/17 HEIC captures (parsed values match exiftool, tol 1e-3). `no_std` + `alloc`, zero new deps. Public API: `parse_exif_for_apple_hdr`, `parse_apple_makernote`, `from_apple_headroom`, `AppleHdrInfo`. (commit f346b6d)
- `metadata::bplist` — minimal `bplist00` (Apple binary property list) reader for bplist-encoded MakerNote values (`RunTime`, AE state, …). Depth-bounded against cyclic refs. Public API: `parse_bplist`, `PlistValue`. (commit f346b6d)
- `full_reconstruction_boost(&GainMapMetadata) -> f32` — canonical f32 boost route for the `GainMapRender::ReconstructHdr { target_headroom: None }` semantics. Adapters must use this (not `2f32.powf(stops as f32)`) so reconstructions of the same parameters are bit-identical across codecs (heic#20). (commit d538e40)

#### Fixed
- **bplist parser: bound attacker-controlled allocations.** The Apple binary plist reader (`metadata/bplist.rs`) called `Vec::with_capacity(count)` with an untrusted `count` for arrays/sets/dicts (no preceding length bound) and could overflow `count * 2` / `count * ref_size`, defeating the slice bound. Reservations are now capped by the input length and the multiplies are `checked_*`; the element loops already fail fast on the first out-of-range reference. No behavior change on well-formed input. (commit 025f754)
- Bound gain-map metadata magnitudes via `validate_gainmap_magnitude` and `validate_gainmap_metadata`; the gain-map LUT and decode pipeline now reject non-spec-compliant metadata whose `f64` values would cast to `f32` `±inf` / `NaN` and silently poison the HDR output buffer (#21). (commit e62d9a3)
- Tag reconstruction output with the BT.2408 diffuse-white anchor so downstream tone-mapping math (e.g. `Bt2446A` + `measure_max` in `decode_full_sdr`) reads the canonical 203 cd/m² white point instead of guessing. (commit ea26361)
- Fixed two broken intra-doc-links (`[color::audited]` in the crate root and `[0,1]` in `color::tonemap::decode_gain_value` — markdown intent, not a doc reference). (this prep)

#### Changed
- Exclude `tests/` and `benches/` from published package to slim the tarball; local `cargo test`/`cargo bench` are unaffected (target declarations kept intact).

### [0.5.0] - 2026-04-26

#### Breaking changes
- Removed `RawImage`, `RawImageRef`, `RawImageRefMut`. All kernels now take
  `zenpixels::PixelBuffer` (owning) and `zenpixels::PixelSlice` /
  `PixelSliceMut` (borrowed) directly. Replace:
  - `RawImage::new(w, h, fmt)` → `ultrahdr_core::new_pixel_buffer(w, h, fmt, primaries, transfer)`
  - `RawImage::from_data(w, h, fmt, primaries, transfer, data)` →
    `ultrahdr_core::pixel_buffer_from_vec(data, w, h, fmt, primaries, transfer)`
    (note: `data` is now the first argument)
  - Field access `img.data` / `img.stride` / `img.width` / `img.height` /
    `img.format` / `img.gamut` / `img.transfer` →
    `img.as_slice().as_strided_bytes()` / `img.stride()` / `img.width()` /
    `img.height()` / `img.descriptor().pixel_format()` /
    `img.descriptor().primaries` / `img.descriptor().transfer()`.
  - `img.clone()` on a `PixelBuffer` → `ultrahdr_core::clone_pixel_buffer(&img)`
    (zenpixels intentionally doesn't derive `Clone` on `PixelBuffer` to
    discourage silent large-pixel copies).
  - `RawImageRef<'_>` / `RawImageRefMut<'_>` → `PixelSlice<'_>` /
    `PixelSliceMut<'_>`.
- **Deletions queued** (marked `#[doc(hidden)]` in the current release,
  dropped in 0.5.0). None of these are reached from ultrahdr-rs's
  documented decode/encode paths. If you use any of these, switch now.
  - `color::transfer::{SrgbEotfLut, PqEotfLut, HlgOetfInvLut}` — dead LUT
    types. Callers needing per-byte linearization should call
    `linear_srgb::tf::*` directly (no setup cost).
  - `color::transfer::{apply_oetf, apply_eotf}` — generic dispatchers
    with silent sRGB fallback on unknown transfers (footgun).
  - `color::transfer::{pq_to_nits, nits_to_pq}` — trivial `* 10000` /
    `/ 10000`; inline at call sites.
  - `color::transfer::hlg_oetf` (forward direction). The only useful
    direction is `hlg_oetf_inv` (decode); use `linear_srgb::tf::linear_to_hlg`
    directly if you need the forward path.
  - `color::streaming_tonemap::*` — pass-through re-export of
    `zentone::experimental::{StreamingTonemapConfig, StreamingTonemapper}`.
    Import directly from `zentone` instead.
  - `color::tonemap` zentone re-exports: `Bt2408Tonemapper`, `EetfSpace`,
    `CompiledFilmicSpline`, `FilmicSplineConfig`, `AgxLook`, `ToneMap`,
    `ToneMapCurve`, and the named curve functions (`aces_ap1`,
    `agx_tonemap`, `bt2390_tonemap`, `bt2390_tonemap_ext`,
    `filmic_narkowicz`, `hable_filmic`, `reinhard_extended`,
    `reinhard_jodie`, `reinhard_simple`). Pure pass-throughs; import
    from `zentone` / `zentone::curves` directly.
  - `gainmap::streaming::*` — `RowEncoder`, `StreamEncoder`,
    `RowDecoder`, `StreamDecoder` (+ their configs and stats types).
    The per-row kernels these wrap (`sample_gainmap_row_lut`,
    `apply_gain_row_presampled`) stay; the state-machine/ring-buffer
    glue is Ultra-HDR-specific and doesn't generalize (no imageflow or
    zenjpeg consumer for it).

#### Changed
- Re-introduced the `tonemap` feature flag (default-on) gating the
  zentone re-exports at the crate root (`LumaToneMap`,
  `LumaGainMapSplitter`, etc.). Decoder-only consumers can build with
  `--no-default-features --features std` to drop the transitive zentone
  dependency. Replaces the prior `zentone` feature that was removed in
  the splitter consolidation; this version gates only the re-exports
  (no in-core splitter to fall back on when off).

#### Added
- `HdrOutputFormat::LinearF16` — linear f16 RGBA HDR output.
  Mirrors libultrahdr's `UHDR_IMG_FMT_64bppRGBAHalfFloat`. 8 bytes/pixel
  vs `LinearFloat`'s 16. Use for direct compositor / GPU-texture handoff.
- `RgbaF16` and `RgbF16` accepted as encode HDR input (`compute_gainmap`)
  and as decode SDR input (`apply_gainmap`). PQ / HLG / sRGB transfers
  on float inputs are now properly EOTF-decoded — previously RgbaF32
  silently assumed Linear regardless of `descriptor().transfer()`.
- Reference parity tests against libultrahdr and libavif goldens
  (`tests/reference_parity.rs`). 5 tests: bit-exact agreement on
  `applyGain` (105 rows from libultrahdr), `applyGainCore` (35 rows
  from libavif), `avifGetGainMapWeight` (6 rows), a 35-point cross-check
  proving libultrahdr/libavif/ours all agree on shared inputs, and a
  documented-divergence test for libultrahdr's `computeGain` near-black
  clamp (we don't replicate it; ours uses configurable `min_boost`/
  `max_boost` from `GainMapConfig`).
- `gainmap::apply::calculate_weight` is now `pub` (was `pub(crate)`).
  Mirrors `avifGetGainMapWeight`; useful for callers that want to
  precompute the apply weight without going through `apply_gainmap`.
- Shepard's Inverse Distance Weighting upsample for gain map apply
  with integer-scale precomputed weight LUT, plus shared weights across
  channels and row-hoisted constants in the float fallback. Bit-exact
  parity with libultrahdr's CPU `sampleMap` (see ddc0d3d).
- Re-export `PixelBuffer`, `PixelSlice`, `PixelSliceMut` at the crate root.
- `new_pixel_buffer(w, h, fmt, primaries, transfer)` — allocate a
  zero-filled `PixelBuffer` with ultrahdr-core's stricter
  dimension/format caps applied.
- `pixel_buffer_from_vec(data, w, h, fmt, primaries, transfer)` — wrap
  an existing `Vec<u8>` as a `PixelBuffer` with the same validators.
- `clone_pixel_buffer(&buf)` — deep-copy a `PixelBuffer` for callers that
  need an owned duplicate.
- `validate_ultrahdr_dimensions`, `validate_ultrahdr_image`,
  `validate_ultrahdr_slice`, `require_supported_format`,
  `descriptor_for` — the validator/descriptor helpers used internally
  at public entry points.
- New `apply_gainmap_slice(sdr: PixelSlice, ...)` — the borrowed
  counterpart to `apply_gainmap(&PixelBuffer, ...)`.
- New `compute_gainmap_slice(hdr: PixelSlice, sdr: PixelSlice, ...)` —
  the borrowed counterpart to `compute_gainmap(&PixelBuffer, ...)`.

#### Removed
- `RawImage`, `RawImageRef`, `RawImageRefMut` — eliminated in favor of
  zenpixels types. (~1,100 LOC removed from `types.rs`.)
- `gainmap::splitter::*` (`LumaGainMapSplitter`, `SplitConfig`,
  `SplitStats`, `LumaToneMap`, `LumaFn`, `HableFilmic`) — moved to
  `zentone`; ultrahdr-core re-exports them at the crate root for
  back-compat. Use `zentone::LumaGainMapSplitter` etc. directly.
- `gainmap::compute::compute_gainmap_tonemap` — niche HDR-only compute
  with explicit tone-curve injection. Callers should drive
  `zentone::LumaGainMapSplitter::new(curve, config).split_row(hdr,
  sdr_out, gain_out, channels, &mut stats)` per row, then call
  `compute_gainmap(hdr, sdr, …)` (or pack the gain map themselves) on
  the resulting SDR.

#### Changed
- The `zentone` dependency is gated behind the new `tonemap` feature
  (default-on). The luma gain map splitter API + curve catalog comes
  from zentone; ultrahdr-core re-exports `LumaGainMapSplitter`,
  `SplitConfig`, `SplitStats`, `LumaToneMap`, `LumaFn`, `HableFilmic`,
  `Bt2408Yrgb`, and `ExtendedReinhardLuma` at the crate root when the
  feature is on. Decoder-only consumers can build with
  `--no-default-features --features std` to drop the transitive
  zentone dep. (Replaces the old `zentone` Cargo feature; same shape,
  renamed and rewired.)
- `color::gamut` owns `apply_matrix` / `apply_matrix_row` /
  `soft_clip_gamut` directly rather than re-exporting from zentone.

#### Fixed
- `gainmap::compute` now imports `alloc::vec` so the
  `--no-default-features` (no_std + alloc) build of `cargo build -p
  ultrahdr-core` compiles. Was a regression from earlier refactor work.
- `gainmap::streaming::RowEncoder` no longer keeps an internal
  `Vec<Vec<u8>>` of per-row gainmap bytes alongside the rows it returns
  for streaming output. Replaced with a single preallocated
  `gainmap_data: Vec<u8>` written in place by `compute_gainmap_row`;
  saves one full per-row `Vec` allocation per gainmap row (~50% fewer
  allocs in the streaming encode path; ~3 MB churn per 4K multi-channel
  encode).

## ultrahdr-rs

### [0.4.2]

This is the first crates.io release after 0.3.5. Version 0.4.0 was yanked, and
an existing GitHub release uses the 0.4.1 tag for the July 2026 snapshot.

#### Breaking changes

- License changed for `ultrahdr-rs` from `Apache-2.0` to
  `AGPL-3.0-only OR LicenseRef-Imazen-Commercial` (`ultrahdr-rs/LICENSE-AGPL3`
  and `ultrahdr-rs/LICENSE-COMMERCIAL`). `ultrahdr-core` remains `Apache-2.0`.
- Encode and decode use the zenpixels 0.6 pixel types. Use the checked gain-map
  metadata constructors, and borrow or explicitly clone metadata.
- Fallible APIs return `whereat::At<Error>`. Use `error()` to inspect the inner
  error and `into_inner()` to take ownership of it.
- The old public container and MPF helpers were retired. Use
  `zenjpeg::container` for JPEG framing and `zencodec::gainmap` for shared
  gain-map contracts. `Encoder` no longer implements `UnwindSafe` or
  `RefUnwindSafe`.
- Half-precision input and `HdrOutputFormat::LinearF16` require `f16`. The
  `ffi-tests` feature remains a compatibility stub after removal of the FFI
  test binding. The independent tests use the libultrahdr executable.
- The minimum Rust version is 1.93, as required by zenjpeg 0.9.0.

#### Fixed

- Encode HDR-only and HDR+SDR inputs with the correct quantization grid (#33).
  The default grid fits the measured range within the configured bounds. Use
  `set_content_fit_grid(false)` to select the configured grid explicitly.
- Decode RGB gain maps with their independent channel parameters. Prefer valid
  secondary ISO 21496-1 metadata and preserve its exact rational records.
  Gain-map discovery can fall back to JPEG boundaries when the MPF index is
  unusable.
- Bound decode allocations and check output-size arithmetic. Cancellation
  remains typed, including during HDR-to-SDR tone mapping. Banded and
  contiguous input are covered by byte- and pixel-parity checks.

#### Added

- `Decoder::new_with_limits` sets pixel and memory caps. Decode and encode
  offer cooperative cancellation through their `*_with_stop` methods.
- With `zencodec`, incremental decoding provides an early header and emits
  decoded rows once the complete Ultra HDR JPEG is available.
  `UltraHdrReader` exposes zenjpeg's streaming reader.
- `encode_ultrahdr_with_metadata_policy` filters source metadata in both
  JPEG components while regenerating the required gain-map metadata.
- With `tonemap-bt2446a`, `decode_full_sdr` converts the reconstructed HDR
  rendition to SDR with BT.2446 Method A.
- `Encoder::set_hdr_planar` and `Encoder::set_sdr_planar` (plus crate-root
  re-exports `pixel_buffer_from_planar` and `pixel_buffer_from_planar_with_stop`)
  for `P010` PQ/HLG, `NV12`, and planar YCbCr/RGB/monochrome inputs.
- All pixel, alpha, luma-collapse, BT.2446A (`decode_full_sdr`), and ICC
  (`cms-lcms`) conversions in `Encoder` and `Decoder` now delegate to
  `zenpixels-convert` (`RowPlan`/`PixelPlan`), fixing `decode_full_sdr`'s
  missing BT.2020 working-gamut conversion and eliminating hand-rolled
  `RGB↔RGBA`, `Gray→RGBA`, `RGB→Gray`, and `Bt2446A` pixel loops.
  `get_icc_profile_for_gamut` embeds explicit sRGB, Display P3, and BT.2020/sRGB
  profiles from `zenpixels-convert` 0.6.2 and drops the direct `moxcms` dependency.
- Bidirectional `libultrahdr` (`ultrahdr_app`) parity tests for `RGBA1010102`
  PQ/HLG and `P010` PQ/HLG, plus compiling `examples/format_conversions.rs`.

#### Changed

- Container assembly, gain-map JPEG compression, and XMP parsing use the
  published zenjpeg 0.9.0 release.

### [0.3.5] - 2026-04-10

#### Changed
- Yanked 0.4.0 — `cargo semver-checks` confirmed no breaking changes vs 0.3.4, so this is a patch release instead (74a315b)
- Pinned `moxcms` to a concrete version for crates.io publish (890d9a3)

### [0.3.0] - 2026-03-29

#### Changed
- Added explicit `zenjpeg 0.7` version constraint (ec23a0b)
- Updated to `zencodec` 0.1.8 API (8467788)
- Required `zenpixels` 0.2.1 for gamut matrix, serde, ICC profiles, and bug fixes (edaab89)

### [0.2.0] - 2026-02-21

#### Changed
- Adapted to new zenjpeg API and refreshed deps (2b9fcea)
- Updated README code examples for the 0.2.0 API (ee5ab90)

### [0.1.1] - 2026-01-23

#### Added
- Streaming encode/decode pipelines and tonemapper exposed through the top-level crate (30ff182, 8887946, 6f10dc2)
- `set_existing_gainmap()` for gain map reuse (7b1f3c0)

#### Changed
- Renamed the `ultrahdr` crate to `ultrahdr-rs` to free the `ultrahdr` name on crates.io (b027007)

### [0.1.0] - 2026-01-13

#### Added
- Initial pure-Rust Ultra HDR encoder/decoder built on zenjpeg (6256770)
- WASM build and test infrastructure (66e6939, f255df4)
- FFI parity test suite against libultrahdr (03f2687)

## Workspace

### With core 0.7.0 and rs 0.4.2

- Use registry packages throughout the workspace and standalone fuzz graph.
- Replay committed fuzz regression seeds through the stable test harness.
- Confirm the no-default core build on freestanding x86-64 and WebAssembly.
  Keep separate native and WASI checks for the default build.
- Install each crate's license files in its package (`Apache-2.0` for
  `ultrahdr-core`; `AGPL-3.0-only` and `LicenseRef-Imazen-Commercial` for
  `ultrahdr-rs`) and exclude test and benchmark sources from the archives.

### 2026-06 — Publish prep

- Versioned public-API surface snapshots: `docs/public-api/<crate>.txt` for `ultrahdr-core` and `ultrahdr-rs`, regenerated by `ultrahdr-core/tests/public_api_doc.rs` on every `cargo test` (`ZEN_API_DOC=check` verified by the new ci.yml `api-doc` job, `=off` elsewhere; `just api-doc` / `api-doc-check` recipes; `just fmt` regenerates).
- Credits / Acknowledgments section in README for Google's Ultra HDR spec and the libultrahdr reference implementation.
- `.gitignore` entry for the `.workongoing` agent coordination marker.
- Cleaned up `unused manifest key` warnings by removing redundant `path =` / `version =` overrides on workspace dependencies in `ultrahdr-core` and `ultrahdr-rs`.
- Removed the stale `.github/workflows/ffi-tests.yml` workflow — its `cargo test --features ffi-tests` step targeted a feature that no longer enables anything (the soft-removed `ffi-tests` stub) and the platform-matrix `base-tests` job duplicated `ci.yml`. The CI Gain Map Interop workflow remains the live integration test against Google's `ultrahdr_app`.

### 2026-04 — Tooling

- Nightly fuzz workflow: 60 s on push, 5 min nightly (d6117ad)
- Added 5 cargo-fuzz targets plus a custom JPEG dictionary (1b1a480)
- Committed fuzz infrastructure — seeds, dictionary, lockfile (81d15da)
- Gitignored tooling noise (`.superwork/`, `.zenbench/`, etc.) and excluded it from published packages (acb2a23)

### 2026-03 — CI & Deps

- Tested the `zencodec` feature in CI alongside XMP / ISO 21496 parity tests (eca276d)
- Fixed `wasm-bench` build flags for edition 2024 and WASI cap-lints (7d8177a, 7bb494b, 642db55, f07c1b8, cd094fb, 944f19f)
- Replaced local path dependencies with crates.io versions across the workspace (c8c1740)

### 2026-01 — Initial Infrastructure

- Added cross-platform SIMD benchmarking via archmage / magetypes (9972955)
- Added criterion benchmarks for core gain map operations (6566ced)
- Added WASI benchmark testing with wasmtime (48ca3e9)
- Added WASM SIMD128 build support and `justfile` targets (8afd076)
