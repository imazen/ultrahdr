# <img src="https://raw.githubusercontent.com/imazen/ultrahdr/main/assets/icon.svg" width="32" height="32" align="absmiddle" alt=""> ultrahdr

<!-- crates.io:skip-start -->
[![crates.io](https://img.shields.io/crates/v/ultrahdr-core?style=flat-square)](https://crates.io/crates/ultrahdr-core)
[![docs.rs](https://img.shields.io/docsrs/ultrahdr-core/latest?style=flat-square)](https://docs.rs/ultrahdr-core/latest/ultrahdr_core/)
[![MSRV](https://img.shields.io/badge/MSRV-1.92-52525b?style=flat-square)](https://github.com/imazen/ultrahdr/blob/main/Cargo.toml)
[![codecov](https://img.shields.io/codecov/c/github/imazen/ultrahdr/main?style=flat-square)](https://codecov.io/gh/imazen/ultrahdr)
<!-- crates.io:skip-end -->

<!-- crates.io:skip-start -->
<a href="#license--support">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://www.imazen.io/badges/ultrahdr-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="https://www.imazen.io/badges/ultrahdr-light.svg">
    <img alt="Imazen Support ultrahdr spec plate" src="https://www.imazen.io/badges/ultrahdr.svg">
  </picture>
</a>
<!-- crates.io:skip-end -->

Read and write Ultra HDR JPEGs in Rust with `ultrahdr-rs`. Standard JPEG viewers show the SDR image, and HDR-capable viewers use the embedded gain map to reconstruct the HDR rendition.

Use `ultrahdr-core` to compute and apply gain maps when you already have decoded pixels.

## Quick start

Add the crate you need:

```toml
[dependencies]
ultrahdr-rs = "0.4.2"      # JPEG encoder and decoder via zenjpeg
# or
ultrahdr-core = "0.7"      # gain-map math and metadata
```

### Decode an Ultra HDR JPEG

```rust
use ultrahdr_rs::Decoder;

fn decode(bytes: &[u8]) -> ultrahdr_rs::Result<()> {
    let decoder = Decoder::new(bytes)?;
    if !decoder.is_ultrahdr() {
        return Ok(()); // plain SDR JPEG
    }

    // 4× display boost = a typical "HDR display" target. 1.0 = SDR.
    let hdr = decoder.decode_hdr(4.0)?;        // PixelBuffer, RgbaF32, linear
    let sdr = decoder.decode_sdr()?;           // PixelBuffer, Rgba8, sRGB

    let _meta = decoder.metadata().cloned();   // GainMapMetadata, log2 domain
    let _ = (hdr, sdr);
    Ok(())
}
```

#### Resource limits (untrusted input)

`Decoder::new` uses default resource limits. For server-side or
user-upload decoding, use `Decoder::new_with_limits` to set tighter limits. JPEG header
dimensions are checked against a pixel/memory budget *before* any pixel
allocation. Over-budget input returns `Error::LimitExceeded`; the caps clamp
to the crate-wide hard limits (500 MP) and can only tighten them. The pixel decode methods and `Encoder::encode` have `*_with_stop` variants taking an
[`enough::Stop`](https://lib.rs/crates/enough) token for cooperative
cancellation (`Error::Stopped`).

```rust
use ultrahdr_rs::{Decoder, ResourceLimits};

fn decode_untrusted(bytes: &[u8]) -> ultrahdr_rs::Result<()> {
    let limits = ResourceLimits::new()
        .with_max_pixels(100_000_000)  // 100 MP
        .with_max_memory(1 << 30);     // 1 GiB output-allocation cap
    let decoder = Decoder::new_with_limits(bytes, limits)?;
    let _sdr = decoder.decode_sdr()?;
    Ok(())
}
```

### Errors (for a server)

Decode/encode return `ultrahdr_rs::Result<T>` = `Result<T, whereat::At<Error>>` —
a `#[non_exhaustive]` `Error` enum wrapped in a [`whereat::At`](https://docs.rs/whereat/latest/whereat/struct.At.html) that captures the
call site for server-side stack traces. Get the inner error with `e.error()`
(borrow) or `e.into_inner()` / `e.decompose().0` (owned). Map it to an HTTP
status:

```rust
use ultrahdr_rs::{Decoder, Error};

fn http_status(bytes: &[u8]) -> u16 {
    match Decoder::new(bytes).and_then(|d| d.decode_hdr(4.0)) {
        Ok(_hdr) => 200,
        Err(at_err) => match at_err.error() {
            Error::LimitExceeded(_) | Error::AllocationFailed(_) => 413, // Payload Too Large
            Error::UnsupportedFormat(_) => 415,                          // Unsupported Media Type
            Error::NotUltraHdr => 415,  // valid JPEG but no gain map — decode it as plain SDR
            Error::Stopped(_) => 499,   // cancelled
            // malformed: DecodeError, IsoParse, JpegDecode, MpfParse, XmpParse, InvalidMetadata, ...
            _ => 400,                   // Bad Request
        },
    }
}
```

### Encode HDR + SDR into an Ultra HDR JPEG

```rust
use ultrahdr_rs::{
    ColorPrimaries, Encoder, PixelFormat, TransferFunction, new_pixel_buffer,
};

fn encode_hdr_plus_sdr() -> ultrahdr_rs::Result<Vec<u8>> {
    // HDR linear-light, BT.2020 primaries.
    let hdr = new_pixel_buffer(
        1920, 1080,
        PixelFormat::RGBAF32,
        ColorPrimaries::Bt2020,
        TransferFunction::Linear,
    )?;

    // SDR sRGB 8-bit, BT.709.
    let sdr = new_pixel_buffer(
        1920, 1080,
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )?;

    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr)
        .set_sdr_image(sdr)
        .set_quality(90, 85)            // base, gainmap
        .set_gainmap_scale(4)            // gain map at 1/4 resolution
        .set_target_display_peak(1000.0); // nits
    enc.encode()
}
```

### Encode HDR-only (auto-generate the SDR base)

If you don't supply an SDR image, the encoder tone-maps HDR → SDR using the curves in `ultrahdr_core::color::tonemap` (filmic by default). The same `Encoder` API otherwise:

```rust
use ultrahdr_rs::{
    ColorPrimaries, Encoder, PixelFormat, TransferFunction, new_pixel_buffer,
};

fn encode_hdr_only() -> ultrahdr_rs::Result<Vec<u8>> {
    let hdr = new_pixel_buffer(
        1920, 1080,
        PixelFormat::RGBAF32,
        ColorPrimaries::Bt2020,
        TransferFunction::Pq,         // PQ-encoded HDR, EOTF'd before tone mapping
    )?;
    let mut enc = Encoder::new();
    enc.set_hdr_image(hdr).set_quality(90, 85);
    enc.encode()
}
```

For finer control over the SDR generation, build the SDR yourself with `ultrahdr_core::color::tonemap` (BT.2408 / BT.2446 A/B/C / AgX / Reinhard family / Hable / ACES AP1 / darktable filmic spline) or `zentone::LumaGainMapSplitter`, then pass both to the encoder.

### Apply a gain map directly (math only)

If you've already parsed an Ultra HDR JPEG (or are pulling a gain map out of an AVIF / JXL container), `ultrahdr_core::gainmap::apply_gainmap` does the per-pixel reconstruction. No JPEG codec involved.

```rust
use ultrahdr_core::{
    ColorPrimaries, GainMap, GainMapMetadata, HdrOutputFormat, PixelFormat,
    TransferFunction, Unstoppable,
    gainmap::apply::apply_gainmap,
};

fn reconstruct(
    sdr_bytes: Vec<u8>,
    sdr_w: u32,
    sdr_h: u32,
    gainmap: GainMap,
    metadata: GainMapMetadata,
) -> ultrahdr_core::Result<()> {
    let sdr = ultrahdr_core::pixel_buffer_from_vec(
        sdr_bytes, sdr_w, sdr_h,
        PixelFormat::RGBA8,
        ColorPrimaries::Bt709,
        TransferFunction::Srgb,
    )?;
    let _hdr = apply_gainmap(
        &sdr,
        &gainmap,
        &metadata,
        4.0,                              // display boost
        HdrOutputFormat::LinearFloat,     // RgbaF32, linear
        Unstoppable,
    )?;
    Ok(())
}
```

## Cross-format gain maps

For workflows that handle several formats, use the shared [`zencodec`](https://docs.rs/zencodec/0.2.0/zencodec/) API and [`zenpixels::GainMapMetadata`](https://docs.rs/zenpixels/0.6.0/zenpixels/). [`zencodecs`](https://github.com/imazen/zenpipe) dispatches across codecs by format.

| Format | Crate | Container Carrier | Decode / Reconstruct HDR | Extract & Transcode | Encode |
|---|---|---|---|---|---|
| **JPEG UltraHDR** | [`zenjpeg`](https://github.com/imazen/zenjpeg) | MPF + ISO 21496-1 APP2 / XMP | Yes | Yes | Yes |
| **AVIF** | [`zenavif`](https://github.com/imazen/zenavif) | ISO 21496-1 `tmap` derived item | Yes | Yes | Yes |
| **JPEG XL** | [`zenjxl`](https://github.com/imazen/zenjxl) | `jhgm` gain-map box | Yes | Yes | Yes |
| **HEIC / HEIF** | [`heic`](https://github.com/imazen/heic) | ISO 21496-1 `tmap` / Apple HDR | Yes | Yes | Decode-only |

### 1. Decode & Reconstruct HDR (JPEG, AVIF, JXL, or HEIC)

The same `zencodec::gainmap::GainMapRender` call works across `zenjpeg`, `zenavif`, `zenjxl`, `heic`, and unified `zencodecs::DecodeRequest`:

```rust
use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
use zencodec::gainmap::GainMapRender;

// Works identically with zenjpeg::JpegDecoderConfig, zenavif::AvifDecoderConfig,
// zenjxl::JxlDecoderConfig, or heic::HeicDecoderConfig:
fn decode_hdr_any<C: DecoderConfig>(config: &C, encoded: &[u8]) -> Result<zencodec::decode::DecodeOutput, C::Error> {
    let info = config.probe(encoded)?;
    let render = if info.gain_map.is_present() {
        // 4.0x linear display headroom (1.0 = SDR, None = full encoded max headroom)
        GainMapRender::ReconstructHdr { target_headroom: Some(4.0) }
    } else {
        GainMapRender::BaseOnly
    };

    config
        .clone()
        .job()
        .with_gain_map_render(render)
        .decoder(std::borrow::Cow::Borrowed(encoded), &[])?
        .decode()
}
```

Or with automatic format detection via [`zencodecs`](https://github.com/imazen/zenpipe) (handles JPEG, AVIF, JXL, and HEIC in one call):

```rust
use zencodecs::{DecodeRequest, GainMapRender};

let output = DecodeRequest::new(encoded_bytes)
    .with_gain_map_render(GainMapRender::ReconstructHdr { target_headroom: Some(4.0) })
    .decode_full_frame()?;
```

### 2. Extract & Transcode Gain Maps Across Formats (e.g. HEIC/AVIF/JXL → JPEG or JPEG → AVIF/JXL)

Decode with `GainMapRender::Components` to obtain both the SDR base pixels and the normalized `zencodec::gainmap::DecodedGainMap` (`zenpixels::PixelBuf` + `zencodec::gainmap::GainMapInfo`), then hand it to any `zencodec::encode::EncodeJob` via `with_gain_map_pixels` (or `with_gain_map_encoded` for zero-reencode same-format pass-through):

```rust
use zencodec::decode::{Decode, DecodeJob, DecoderConfig};
use zencodec::encode::{EncodeJob, Encoder, EncoderConfig};
use zencodec::gainmap::DecodedGainMap;
use zencodec::gainmap::GainMapRender;

fn transcode_with_gain_map<D: DecoderConfig, E: EncoderConfig>(
    dec_cfg: &D,
    enc_cfg: &E,
    input: &[u8],
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    // 1. Decode SDR base + extract normalized gain map (works from HEIC, AVIF, JXL, or JPEG)
    let mut decoded = dec_cfg
        .clone()
        .job()
        .with_gain_map_render(GainMapRender::Components)
        .decoder(std::borrow::Cow::Borrowed(input), &[])?
        .decode()?;

    // 2. Attach gain map pixels + ISO 21496-1 metadata to target encoder (JPEG, AVIF, or JXL)
    let mut job = enc_cfg.clone().job();
    if let Some(gm) = decoded.take_extras::<DecodedGainMap>() {
        job = job.with_gain_map_pixels(gm)?;
    }

    let out = job.encoder()?.encode(decoded.pixels())?;
    Ok(out.into_vec())
}
```

For HDR-to-SDR tone mapping and gamut compression when building gain maps from scratch, use `zenpixels_convert::{Bt2446A, SoftCompress, LightLevelHistogram}`.

## What's supported

Pixel inputs (gain map math kernels in `ultrahdr-core` and `Encoder` in `ultrahdr-rs`):

- **Packed RGB & Gray inputs (HDR & SDR)**: `Rgba8`, `Rgb8`, `Bgra8`, `Bgr8`, `Rgbx8`, `Bgrx8`, `Rgba16`, `Rgb16`, `Bgra16`, `Bgr16`, `Rgbx16`, `Bgrx16` (including `U10_LSB`, `U12_LSB`, `P010` interleaved, and `Rgb565`), `Rgb10A2` (10:10:10:2 packed PQ/HLG/Linear/sRGB), `RgbaF32`, `RgbF32`, `Gray8`, `Gray16`, `GrayF32`, `GrayA8`, `GrayA16`, and `GrayAF32`, across both `SignalRange::Full` and `SignalRange::Narrow`. Declared primaries, transfer functions, signal range, and alpha mode are honored via `zenpixels-convert`; existing `Rgba8`/`Rgb8`/`RgbaF32`/`Gray8` (and `f16`) full-range inputs run on the untouched bit-exact fast paths.
- **Half-precision (`f16`) inputs**: `RgbaF16`, `RgbF16`, `GrayF16`, and `GrayAF16` when the default-off `f16` feature is enabled. Without `f16`, those layouts are rejected with `Error::UnsupportedFormat` (never silently decoded); callers without `f16` can convert first using `zenpixels-convert`.
- **Multi-plane inputs (`PlanarView`)**: 10-bit semi-planar `P010` (`PQ` / `HLG`, narrow or full range), `NV12`, YCbCr 4:2:0/4:2:2/4:4:4, planar RGB, and monochrome via `pixel_buffer_from_planar` / `pixel_buffer_from_planar_with_stop` (and `Encoder::set_hdr_planar` / `Encoder::set_sdr_planar` in `ultrahdr-rs`).
- **Wide-gamut & ICC inputs**: Wide-gamut/custom primaries (`AdobeRgb`, `DciP3`, `ColorSpace::RgbCustom`) and recognized matrix+TRC `ColorSpace::Icc` profiles work directly in `ultrahdr-core` with no CMS dependency. `ultrahdr-rs::Encoder` also converts arbitrary non-substitutable ICC profiles (`u8`/`u16`/`f16`/`f32`, including `AbsoluteColorimetric` and ICC v4 float MPE) via `zenpixels-convert`'s pure-Rust `lcms` backend (`cms-lcms`). For arbitrary LUT/CLUT ICC profiles in `ultrahdr-core`, convert explicitly with `zenpixels-convert` (`Lcms` via `cms-lcms`) before passing in.
- **Color honesty**: `ColorSpace::Untagged`, `Primaries::Unknown`, `Transfer::Unknown`, unspecified YCbCr matrices, and `CMYK` are always refused rather than silently relabeled. `apply_gainmap` also requires straight or opaque alpha (premultiplied alpha is rejected).

Output formats from `apply_gainmap` (`HdrOutputFormat`):

- `LinearFloat` — linear f32 RGBA, 16 bytes/pixel, tagged with `DiffuseWhite::BT2408` (`1.0` = 203 cd/m² SDR white).
- `LinearF16` *(requires the `f16` feature)* — linear f16 RGBA, 8 bytes/pixel. Mirrors libultrahdr's `UHDR_IMG_FMT_64bppRGBAHalfFloat`.
- `Srgb8` — sRGB 8-bit RGBA, clipped to SDR range.

To convert `LinearFloat` decode output to `RGB10A2` PQ/HLG, `RGB16` PQ, or `P010` (`PlanarCapturePlan`) — or to run explicit CMS ICC conversion and zero-reencode metadata reassembly — see the compiling example [`ultrahdr-rs/examples/format_conversions.rs`](https://github.com/imazen/ultrahdr/blob/main/ultrahdr-rs/examples/format_conversions.rs).

Color spaces (`ColorPrimaries`):

- Native Ultra HDR working gamuts: BT.709 / sRGB, Display P3, BT.2020 / BT.2100
- Additional explicit input gamuts (converted via `zenpixels-convert`): Adobe RGB, DCI-P3, BT.601, BT.470, SMPTE 240M, EBU 3213, and `ColorSpace::RgbCustom`

Transfer functions (`TransferFunction`):

- Native: sRGB (IEC 61966-2-1), PQ / ST.2084 (HDR10), HLG (BT.2100), Linear
- Additional explicit input transfers (converted via `zenpixels-convert`): BT.709, Gamma 2.2 / 2.8 / custom gamma, Adobe RGB, BT.601, BT.2020 10/12-bit

Tone mapping curves (in `ultrahdr_core::color::tonemap`, gated by the `tonemap` feature):

- BT.2408 (PQ-domain, YRGB or MaxRGB)
- BT.2446 Methods A, B, C
- AgX (with `AgxLook` presets)
- Reinhard simple, Reinhard extended, Reinhard-Jodie, "tuned" Reinhard
- Hable filmic
- ACES AP1
- Filmic Narkowicz
- Darktable / Blender-style filmic spline (`CompiledFilmicSpline`)
- BT.2390 (with extended min-luminance form)
- An adaptive tone mapper (`AdaptiveTonemapper`) that fits an existing HDR/SDR pair and replays the curve

For row-based tone mapping, use `zentone::experimental::StreamingTonemapper`. For streaming Ultra HDR JPEG input, use `ultrahdr_rs::UltraHdrReader`.

Container support (`ultrahdr-rs`):

- Read and write XMP (Adobe `hdrgm:` namespace, GContainer directory)
- Read and write ISO 21496-1 APP2 binary (the version-only primary marker plus the full secondary payload)
- MPF (Multi-Picture Format) directory parsing and emission
- ICC profile injection for the primary JPEG's color space

## Comparison with libultrahdr

This is a partial port aimed at the encode/decode and gain-map-application paths a web/server use case actually exercises. Scope differences:

| | `ultrahdr` (this) | `libultrahdr` |
|---|---|---|
| HDR + SDR → Ultra HDR | yes | yes |
| HDR-only (auto SDR) | yes | yes |
| Multi-channel gain map | yes | yes |
| Ultra HDR → HDR reconstruct | yes | yes |
| Display boost parameter | yes | yes |
| Adaptive tone mapping (fit a curve from existing HDR/SDR) | yes | no |
| 10:10:10:2 / P010 pixel formats | yes (PQ/HLG input; output via `zenpixels-convert`) | yes |
| In-place metadata edit API | zero-reencode reassembly (`encode_ultrahdr_with_metadata_policy`); no mutable handle | yes |
| GPU acceleration | no | yes (OpenGL) |
| Pure Rust, no C deps | yes | C++ |
| WASM build target | yes (`ultrahdr-core`) | no |
| `no_std + alloc` build | yes (`ultrahdr-core`) | no |

Bit-exact `applyGain` and `applyGainCore` parity against libultrahdr and libavif goldens is enforced in `ultrahdr-core/tests/reference_parity.rs` (5 reference parity tests, see CHANGELOG entry for 0.5.0). One documented divergence: libultrahdr's `computeGain` clamps near-black pixels with hardcoded constants; this crate uses configurable `min_boost` / `max_boost` from `GainMapConfig` instead.

## Features

`ultrahdr-core`:

- `std` (default) — enables `std`-dependent transitive features in `enough`, `linear-srgb`, `archmage`, `magetypes`, `zentone`.
- `tonemap` (default) — gates the `zentone` re-exports at the crate root and the `color::tonemap` module. Decoder-only consumers can build with `--no-default-features --features std` to drop the transitive `zentone` dep.
- `tonemap-bt2446a` — exposes `Bt2446A`, `measure_content_light_level`, `measure_peak` and their types. Off by default.
- `simd` — enables explicit SIMD via `archmage` / `magetypes` (NEON, SSE4, AVX2, AVX-512, WASM SIMD128).
- `f16` — f16 (IEEE 754 half-precision) pixel support via `zenpixels-convert`. Default-off. Enables `RgbaF16`/`RgbF16`/`GrayF16`/`GrayAF16` input and the `HdrOutputFormat::LinearF16` decode output; without it those formats are rejected with `Error::UnsupportedFormat`.
- `resize` — compatibility feature that enables the optional `zenresize` dependency. The gain-map kernels use the same resampling with either setting.

`ultrahdr-rs`:

- `simd` — forwards to `ultrahdr-core/simd`.
- `f16` — forwards to `ultrahdr-core/f16`. Enables `RgbaF16`/`RgbF16`/`GrayF16`/`GrayAF16` input and `decode_hdr_with_format(boost, HdrOutputFormat::LinearF16)`. Default-off.
- `tonemap-bt2446a` — adds `Decoder::decode_full_sdr` for HDR-to-SDR conversion with BT.2446 Method A. Off by default.
- `__pixel-parity` — runs pixel-parity tests against the libultrahdr `ultrahdr_app` subprocess (CI only, requires the binary on `PATH`).
- `zencodec` — opt-in `zencodec` trait integration for the unified codec dispatch in `zencodecs`.

## Compatibility

- Minimum Rust 1.92 for `ultrahdr-core`, or 1.93 with `resize`. `ultrahdr-rs` requires Rust 1.93.
- Edition 2024.
- `#![forbid(unsafe_code)]` in both crates.
- CI tests: Linux x86_64, Linux aarch64, Windows x86_64, Windows aarch64 (`windows-11-arm`), macOS aarch64, plus `i686-unknown-linux-gnu` (32-bit), WASM, and a Gain Map Interop workflow that runs pixel-parity tests against the libultrahdr `ultrahdr_app`.

## Production supply chain

Both crates use `zenpixels` for pixel and gain-map types, `zencodec` and
`zenmeta` for shared metadata, and `zenpixels-convert` for all pixel, transfer,
gamut, planar, tone-map, and `f16` conversions. `ultrahdr-rs` uses `zenjpeg`
for JPEG coding and `zenpixels-convert` (`cms-lcms` + `icc-db`) for ICC input
transforms and Display P3 / BT.2020 ICC profile embedding; `moxcms` is retained
solely for `get_icc_profile_for_gamut(Bt709)` until `zenpixels-convert` exports
an sRGB ICC profile byte slice. The converter uses `once_cell`'s `no_std`
support for shared caches. Direct external dependencies also include
`bytemuck`, `imgref`, `rgb`, `num-traits` (`no_std` math), and `thiserror`.

## Acknowledgments

Built on the foundation of the [Ultra HDR Image Format specification](https://developer.android.com/media/platform/hdr-image-format) and the [libultrahdr](https://github.com/google/libultrahdr) reference implementation (BSD-3-Clause) by Dichen Zhang, Ram Mohan and contributors. The gain map math, ISO 21496-1 metadata layout, and most of the algorithm choices follow libultrahdr directly. This Rust port would not exist without that work.

The wire format is also defined by ISO/IEC 21496-1 (Gain map metadata for image conversion), which formalizes the on-disk gain map interchange.

## Links

- API docs: [`ultrahdr-core`](https://docs.rs/ultrahdr-core) · [`ultrahdr-rs`](https://docs.rs/ultrahdr-rs)
- [`CHANGELOG.md`](https://github.com/imazen/ultrahdr/blob/main/CHANGELOG.md)
- [Ultra HDR Image Format spec (Android)](https://developer.android.com/media/platform/hdr-image-format)
- [ISO/IEC 21496-1](https://www.iso.org/standard/86775.html) (Gain map metadata for image conversion)
- [`libultrahdr`](https://github.com/google/libultrahdr) (reference implementation)

## License & Support
**Imazen-Supported:** Tier 3 — Best-Effort / Niche · **API (Semver):** Evolving

Sustainably maintained by [Imazen](https://www.imazen.io). Our business, for the last 15 years, has been entirely focused on providing reliable OSS libraries, tools, and imaging servers to developers. Your support, through commercial licenses and support plans, enables this.

**Engineering & QA:** `#![forbid(unsafe_code)]`, `no_std + alloc` (`ultrahdr-core`), x86/ARM/WASM CI, bidirectional `libultrahdr` pixel parity, semver-checked API snapshots.

This workspace publishes two crates under separate licenses:

- **`ultrahdr-core`** — **Apache-2.0**. See [`ultrahdr-core/LICENSE`](https://github.com/imazen/ultrahdr/blob/main/ultrahdr-core/LICENSE) (and repository root [`LICENSE`](https://github.com/imazen/ultrahdr/blob/main/LICENSE)).
- **`ultrahdr-rs`** — dual-licensed under a [commercial permissive license](https://github.com/imazen/ultrahdr/blob/main/ultrahdr-rs/LICENSE-COMMERCIAL) (`LicenseRef-Imazen-Commercial`) or [AGPL-3.0-only](https://github.com/imazen/ultrahdr/blob/main/ultrahdr-rs/LICENSE-AGPL3):
  - **Commercial permissive — All Products Pack ($1+):** For as little as $1 (startup/OSS tiers, sliding scale by org size, 40% off for charities), buy a permissive-style (Apache-ish) license to use **ALL** of our products — every `zen*` crate, [Imageflow](https://github.com/imazen/imageflow), and [ImageResizer](https://github.com/imazen/resizer) — in closed-source and SaaS projects with no source-sharing requirement. [Pricing & 60-day free trial →](https://www.imazen.io/pricing)
  - **AGPL-3.0-only:** Free for open use; requires sharing source if you distribute or serve over a network/SaaS.

## AI-Generated Code Notice

Parts of this library were developed with assistance from Claude (Anthropic). The implementation has been tested against reference Ultra HDR images, libultrahdr / libavif goldens, and the libultrahdr `ultrahdr_app` for pixel parity. Not all code has been manually reviewed — please review critical paths before production use.

## Part of the Imazen Ecosystem

| | |
|:--|:--|
| **Codecs** ¹ | [zenjpeg] · [zenpng] · [zenwebp] · [zengif] · [zenavif] · [zenjxl] · [zenjxl-decoder] · [jxl-encoder] · [zenbitmaps] · [zentiff] · **ultrahdr** |
| Internals & compression | [rav1d-safe] · [zenavif-parse] · [zenavif-serialize] · [zenav1-svt] · [zenflate] · [zenzstd] · [zenhash] |
| Processing & color | [zenresize] · [zenquant] · [zenblend] · [zenfilters] · [zensally] · [zentone] · [zenpixels] · [zenpixels-convert] · [linear-srgb] · [garb] · [zenyuv] · [lcms] |
| Pipeline, metrics & ML | [zenpipe] · [zencodec] · [zencodecs] · [zenlayout] · [zennode] · [zenwasm] · [zensim] · [zensim-regress] · [fast-ssim2] · [butteraugli] · [zenanalyze] · [zenpredict] · [zenpicker] · [zenanalyze-api] · [imazen-26] |
| Rust foundations | [archmage] · [magetypes] · [magemath] · [enough] · [how-far] · [how-far-really] · [whereat] · [zenbench] · [winarm-cpufeatures] · [cargo-copter] · [cargo-read] |
| Products & catalog | [Imageflow] ([.NET][imageflow-dotnet] · [Node][imageflow-node] · [Go][imageflow-go]) · [Imageflow Server] · [ImageResizer] (C#) · [All 80+ crates & support tiers](https://www.imazen.io/open-source) · [All Products Pack](https://www.imazen.io/pricing) |

<sub>¹ 100% safe, pure-Rust codecs</sub>

[Imazen Open Source](https://www.imazen.io/open-source) · [All Products Pack ($1+)](https://www.imazen.io/pricing) · [@imazen](https://github.com/imazen) · [@lilith](https://github.com/lilith) · [lib.rs/~lilith](https://lib.rs/~lilith)

[zenjpeg]: https://github.com/imazen/zenjpeg
[zenpng]: https://github.com/imazen/zenpng
[zenwebp]: https://github.com/imazen/zenwebp
[zengif]: https://github.com/imazen/zengif
[zenavif]: https://github.com/imazen/zenavif
[zenjxl]: https://github.com/imazen/zenjxl
[zenjxl-decoder]: https://github.com/imazen/zenjxl-decoder
[jxl-encoder]: https://github.com/imazen/jxl-encoder
[zenbitmaps]: https://github.com/imazen/zenbitmaps
[zentiff]: https://github.com/imazen/zenextras
[rav1d-safe]: https://github.com/imazen/rav1d-safe
[zenavif-parse]: https://github.com/imazen/zenavif
[zenavif-serialize]: https://github.com/imazen/zenavif
[zenav1-svt]: https://github.com/imazen/zenav1-svt
[zenflate]: https://github.com/imazen/zenflate
[zenzstd]: https://github.com/imazen/zenzstd
[zenhash]: https://github.com/imazen/zenhash
[zenresize]: https://github.com/imazen/zenresize
[zenquant]: https://github.com/imazen/zenquant
[zenblend]: https://github.com/imazen/zenblend
[zenfilters]: https://github.com/imazen/zenpipe
[zensally]: https://github.com/imazen/zensally
[zentone]: https://github.com/imazen/zentone
[zenpixels]: https://github.com/imazen/zenpixels
[zenpixels-convert]: https://github.com/imazen/zenpixels
[linear-srgb]: https://github.com/imazen/linear-srgb
[garb]: https://github.com/imazen/garb
[zenyuv]: https://github.com/imazen/zenjpeg
[lcms]: https://github.com/imazen/lcms
[zenpipe]: https://github.com/imazen/zenpipe
[zencodec]: https://github.com/imazen/zencodec
[zencodecs]: https://github.com/imazen/zenpipe
[zenlayout]: https://github.com/imazen/zenpipe
[zennode]: https://github.com/imazen/zennode
[zenwasm]: https://github.com/imazen/zenwasm
[zensim]: https://github.com/imazen/zensim
[zensim-regress]: https://github.com/imazen/zensim
[fast-ssim2]: https://github.com/imazen/fast-ssim2
[butteraugli]: https://github.com/imazen/butteraugli
[zenanalyze]: https://github.com/imazen/zenanalyze
[zenpredict]: https://github.com/imazen/zenanalyze
[zenpicker]: https://github.com/imazen/zenanalyze
[zenanalyze-api]: https://github.com/imazen/zenanalyze
[imazen-26]: https://github.com/imazen/imazen-26
[archmage]: https://github.com/imazen/archmage
[magetypes]: https://github.com/imazen/archmage
[magemath]: https://github.com/imazen/archmage
[enough]: https://github.com/imazen/enough
[how-far]: https://github.com/imazen/how-far
[how-far-really]: https://github.com/imazen/how-far
[whereat]: https://github.com/lilith/whereat
[zenbench]: https://github.com/imazen/zenbench
[winarm-cpufeatures]: https://github.com/imazen/winarm-cpufeatures
[cargo-copter]: https://github.com/imazen/cargo-copter
[cargo-read]: https://github.com/imazen/cargo-read
[Imageflow]: https://github.com/imazen/imageflow
[Imageflow Server]: https://github.com/imazen/imageflow-dotnet-server
[ImageResizer]: https://github.com/imazen/resizer
[imageflow-dotnet]: https://github.com/imazen/imageflow-dotnet
[imageflow-node]: https://github.com/imazen/imageflow-node
[imageflow-go]: https://github.com/imazen/imageflow-go
